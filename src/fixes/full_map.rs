//! The full-screen area map drawn across the whole screen: its terrain, fog
//! of war, icons and the two dark bands span the output, so more of the area
//! shows at the sides, while the name plate, legend, compass, guide bar and
//! buttons stay in the fit rect, where the mouse is accepted.
//!
//! [`crate::fixes::scene::fix_full_map`] installs these after its backdrop
//! hooks; they follow its Insert switch through [`wide`].

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::Relaxed};

use crate::fixes::commands;
use crate::fixes::scene::WIDE_MAP;
use crate::utils::{ModuleInfo, SignatureHook, find, hook_at, read, rip_target, write};

/// Whether every hook of this module is in.
static INSTALLED: AtomicBool = AtomicBool::new(false);
/// Whether the map's 2D draw in progress is on the whole-screen canvas.
static SCOPE_OPEN: AtomicBool = AtomicBool::new(false);
/// R+0x644e8 as the open scope found it.
static SAVED_SCALE: AtomicU32 = AtomicU32::new(0);

/// R+0x644e8, f32: canvas units per back-buffer pixel, the x divisor of the
/// 2D converters.
const CANVAS_SCALE: usize = 0x644e8;
/// The most vertices one fog draw may copy: 0xC0000 bytes of 24-byte
/// vertices, under the 1 MB dynamic vertex buffer.
const FOG_CHUNK: i32 = 32768;

/// Whether the map is drawn across the whole screen: every hook is in and
/// Insert has not switched the wide map off.
pub fn wide() -> bool {
    INSTALLED.load(Relaxed) && WIDE_MAP.load(Relaxed)
}

/// The fog's extent factor for a view `aspect` wide: vanilla's 16/9, which
/// covers the half diagonal of its 30/17 view, scaled to this view's half
/// diagonal.
fn fog_extent(aspect: f32) -> f32 {
    const VANILLA_VIEW: f32 = 30.0 / 17.0;
    16.0 / 9.0 * (aspect * aspect + 1.0).sqrt() / (VANILLA_VIEW * VANILLA_VIEW + 1.0).sqrt()
}

/// Splits a triangle strip of `count` vertices into strips of at most
/// [`FOG_CHUNK`]: calls `draw` with the first vertex of each full one and
/// returns the first vertex and the count of the last. Each strip starts on
/// an even vertex, two before the end of the one before, so no triangle is
/// lost and none changes winding.
fn split_strip(count: i32, mut draw: impl FnMut(i32)) -> (i32, i32) {
    let mut first = 0;
    while count - first > FOG_CHUNK {
        draw(first);
        first += FOG_CHUNK - 2;
    }
    (first, count - first)
}

/// Installs the wide map, or nothing if a site is missing. `aspect` is the
/// output's width over height, `region` the fit rect.
pub fn install(module: &ModuleInfo, aspect: f32, w: i32, h: i32, region: (i32, i32, i32, i32)) -> bool {
    // The fog's draw is split before anything can enlarge the fog.
    let installed = split_fog_draw(module)
        && widen_terrain(module, aspect)
        && widen_fog(module, aspect)
        && widen_icons(module, w, h, region);
    INSTALLED.store(installed, Relaxed);
    installed
}

/// Projects and culls the map's terrain for the output aspect.
///
/// # How it was found
///
/// `MinimapCamera_Build` (0x1401fcdc0) builds the projection the terrain,
/// the fog and the popups share (camera +0x100). While the map is open (flag
/// 0x1bc == 1) it loads the aspect 30/17 where the minimap disc keeps 1.0,
/// and both paths meet at the call:
///
/// ```text
/// CMP   EAX,0x1                 ; flag 0x1bc
/// JNZ   build
/// ...
/// MOVSS XMM9,[30/17]            ; 0x1401fcf97
/// build:
///                               <- hook (0x1401fcfa0)
/// MOVSS XMM3,[100.0]
/// LEA   RCX,[RBX+0x100]
/// MOVSS XMM1,[0.01745]          ; fov, 1 degree
/// MOVAPS XMM2,XMM9              ; aspect
/// CALL  Mtx_Perspective43
/// ```
///
/// `Camera_SelectActive` (0x140208e20) builds the cull planes of the same
/// camera, in its map branch from a second constant:
///
/// ```text
/// MOVSS XMM9,[2.3529408]        ; cull aspect (0x14020905f)
///                               <- hook (0x140209068)
/// DIVSS XMM7,XMM6               ; focal 0.75 / tan(0.5 deg)
/// CALL  Balance_GetValue
/// ```
///
/// # Why it works
///
/// The camera's height above the map makes the view `range * zoom` world
/// units tall, the height the icons are laid out for (1080 canvas units).
/// With the output's width over height as the aspect, a world unit is as wide
/// as it is tall across the whole-screen viewport the terrain is drawn in,
/// so the terrain keeps the icons' scale out to the screen's edges. At the
/// meeting point XMM9 holds 30/17 only on the map's path, so the hook
/// replaces that value alone and the disc keeps 1.0. The cull aspect is
/// scaled by the same ratio the view widens by, output aspect over 16/9, so
/// the planes keep their margin around what is visible.
fn widen_terrain(module: &ModuleInfo, aspect: f32) -> bool {
    const ASPECT_SIG: &str = "F3 44 0F 10 0D ?? ?? ?? ??    F3 0F 10 1D ?? ?? ?? ??    48 8D 8B 00 01 00 00";
    const CULL_SIG: &str = "F3 44 0F 10 0D ?? ?? ?? ??    F3 0F 5E FE    E8";
    const AFTER_LOAD: usize = 9;

    let tag = "full_map (terrain aspect)";
    let site = |signature| find(module, &SignatureHook { tag, signature, offset: 0 });
    let (Some(aspect_load), Some(cull_load)) = (site(ASPECT_SIG), site(CULL_SIG)) else {
        return false;
    };
    let boxed = unsafe { read::<f32>(rip_target(aspect_load, 5, 9)) };
    hook_at(module, tag, aspect_load + AFTER_LOAD, move |ctx| {
        if wide() && ctx.xmm9.f32()[0] == boxed {
            ctx.xmm9.f32()[0] = aspect;
        }
    }) && hook_at(module, tag, cull_load + AFTER_LOAD, move |ctx| {
        if wide() {
            ctx.xmm9.f32()[0] *= aspect / (16.0 / 9.0);
        }
    })
}

/// Draws the map's fog of war in batches that fit the dynamic vertex buffer.
///
/// # How it was found
///
/// `Minimap_DrawHUD` (0x1402b2a60) builds the fog as one triangle strip
/// (`Minimap_BuildFogMesh`, 0x14027e500, rows joined by repeated vertices,
/// on the heap) and draws it with one call:
///
/// ```text
/// MOV  [RSP+0x38],EDI           ; primitive type 1, triangle strip
/// MOV  [RSP+0x30],EAX           ; vertex count
/// MOV  RAX,[CGlobal]
/// MOV  [RSP+0x28],R13           ; vertices, 24 bytes each
/// MOV  [RSP+0x20],RSI           ; projection
///                               <- hook (0x1402b35d0)
/// MOV  EDX,[RAX+0x1721e0]       ; texture
/// CALL TexMgr_DrawPoly3D        ; (RCX texmgr, EDX, R8 world, R9 view, ...)
/// ...
/// MOV  RDX,R13                  ; the mesh is freed through R13
/// ```
///
/// `TexMgr_DrawPoly3D` (0x1400066b0) hands the batch to `FUN_14001b9c0`,
/// which copies it into the current 1 MB dynamic vertex buffer. It moves to
/// the next buffer of the ring when the batch does not fit the space left,
/// but copies each batch in one piece, so a batch over 1 MB runs past the
/// buffer's end.
///
/// # Why it works
///
/// The hook draws the strip's leading [`FOG_CHUNK`]-vertex pieces itself,
/// through the same function with the arguments the game has set up, and
/// leaves the last piece's pointer and count in the two stack slots for the
/// game's own call. Every piece is at most 0xC0000 bytes, so each fits a
/// buffer whole. A piece starts two vertices before the end of the one
/// before, on an even vertex: the triangle that spans the cut is drawn by
/// the later piece and the winding alternates as in the whole strip. A fog
/// that already fits is left as one draw.
fn split_fog_draw(module: &ModuleInfo) -> bool {
    const FOG_DRAW_SIG: &str =
        "8B 90 E0 21 17 00    E8 ?? ?? ?? ??    49 8B 4E 28    33 D2    E8 ?? ?? ?? ??    49 8B 8E F8 1B 25 00";
    const CALL: usize = 6;
    const TEXTURE: usize = 0x1721e0;
    const VERTEX_SIZE: usize = 24;
    type DrawPoly3D =
        unsafe extern "win64" fn(u64, i32, u64, u64, u64, usize, i32, i32, u64, u64, u64, i32) -> u64;

    let sig = SignatureHook { tag: "full_map (fog draw)", signature: FOG_DRAW_SIG, offset: 0 };
    let Some(site) = find(module, &sig) else {
        return false;
    };
    let draw: DrawPoly3D = unsafe { std::mem::transmute(rip_target(site + CALL, 1, 5)) };
    hook_at(module, sig.tag, site, move |ctx| unsafe {
        let stack = ctx.rsp as usize;
        let arg = |i: usize| read::<u64>(stack + 0x20 + i * 8);
        let texture = read::<i32>(ctx.rax as usize + TEXTURE);
        let vertices = arg(1) as usize;
        let (first, count) = split_strip(arg(2) as i32, |first| {
            let piece = vertices + first as usize * VERTEX_SIZE;
            draw(ctx.rcx, texture, ctx.r8, ctx.r9, arg(0), piece, FOG_CHUNK, arg(3) as i32, arg(4), arg(5), arg(6), arg(7) as i32);
        });
        write(stack + 0x28, vertices + first as usize * VERTEX_SIZE);
        write(stack + 0x30, count);
    })
}

/// Extends the map's fog of war over the whole-screen view.
///
/// # How it was found
///
/// `Minimap_DrawHUD` sizes the fog's world square around the map's centre
/// from one factor, kept in XMM6:
///
/// ```text
/// MOVSS XMM6,[RAX+0x2648]       ; the field camera's aspect (0x1402b3018)
/// LEA   EDX,[R13+0x52]
/// MULSS XMM6,[1.2]
///                               <- hook (0x1402b302c)
/// CALL  Balance_GetValue        ; range
/// ...
/// MULSS XMM1,XMM6               ; half side = range * zoom * scale * 0.5 * XMM6
/// ```
///
/// [`crate::fixes::hud::fix_map_fog_extent`] feeds the load 16/9, vanilla's
/// value. The square is drawn through the map camera, whose view is
/// `range * zoom * scale` tall and, in vanilla, 30/17 as wide, and it turns
/// with the camera's yaw, so it has to cover the view's diagonal: 16/9 * 1.2
/// is 1.052 times the 30/17 view's half diagonal.
///
/// # Why it works
///
/// With [`widen_terrain`] the view is the output aspect wide, so the factor
/// is scaled by the ratio of the two half diagonals ([`fog_extent`]), which
/// keeps vanilla's margin at any yaw. The mesh grows with the square's area;
/// [`split_fog_draw`] keeps its draw inside the vertex buffers. The hook
/// sets XMM6 after the multiply, so it carries the 1.2 itself, and only
/// while the map's whole-screen scope is open.
fn widen_fog(module: &ModuleInfo, aspect: f32) -> bool {
    const AFTER_EXTENT_SIG: &str =
        "E8 ?? ?? ?? ??    48 8B 05 ?? ?? ?? ??    41 8D 55 52    0F 28 C8    45 8B C5    F3 0F 10 45 88";

    let extent = fog_extent(aspect) * 1.2;
    let sig = SignatureHook { tag: "full_map (fog extent)", signature: AFTER_EXTENT_SIG, offset: 0 };
    let Some(site) = find(module, &sig) else {
        return false;
    };
    hook_at(module, sig.tag, site, move |ctx| {
        if SCOPE_OPEN.load(Relaxed) {
            ctx.xmm6.f32()[0] = extent;
        }
    })
}

/// Lays the map's fog, popups, icons and bands out on a canvas that spans
/// the screen.
///
/// # How it was found
///
/// `Minimap_DrawHUD` (0x1402b2a60) draws the full-screen map when the draw
/// latch CGame+0x2f2048 is 2. That path sets the icon origin (416: the left
/// edge of the 1088 unit span one view height covers under the 30/17
/// projection, where icons and terrain coincide) and the layout width
/// (1920), draws the fog, projects and draws the popups, then the icons, and
/// last the furniture, which opens with the two dark bands:
///
/// ```text
/// MOVSS [RBP-0x34],XMM9         ; layout width 1920
/// MOVSS XMM0,[416.0]
/// MOVSS [RBP-0x64],XMM0         ; icon origin
/// CMP   [R14+0x2c7284],R12D     <- hook: open (0x1402b2f7b); R14 = CGame
/// JNZ   after_fog
/// ...                           ; fog, popups
/// MOVSS XMM14,[RBP-0x64]
/// ...
/// ADDSS XMM14,[-416.0]          ; cull left = origin - 416 = 0
///                               <- hook: origin and width (0x1402b44a8)
/// DIVSS XMM9,XMM0
/// JMP   store_cull_left
/// ...                           ; icons, marker, cone, trail, objectives
/// MOVSS XMM7,[1920.0]           ; the bands' right edge
/// ...
///                               <- hook: band width (0x1402b7057)
/// MOVSS [RSP+0x28],XMM0
/// MOVSS [RSP+0x20],XMM7
/// CALL  Draw2D_SoftRect         ; top band
/// ...
/// CALL  Draw2D_SoftRect         ; bottom band, XMM7 again
/// MOV   RSI,[R14+0x251bf8]      <- hook: close (0x1402b70d8)
/// ```
///
/// No jump leaves the path between the open and the close. Every draw in it
/// ends in `R2D_DrawTexturedPrims` (0x140019cb0) or `R2D_BuildColorVertices`
/// (0x14001ad60), which compute `x * (1 / R[+0x644e8]) / (R[+0x64498] / 2) -
/// 1`, reading R+0x644e8 at each call, or is the fog, a 3D draw through the
/// map camera. The icon code reloads the origin and the width from the two
/// locals at each use. XMM7 is loaded again on both paths after the close.
///
/// `MMapPopup_Project` (0x14033ad20) projects the popups through the map
/// camera onto a rect it builds from a width and a height:
///
/// ```text
/// MOVSS XMM6,[1920.0]           ; width, when the latch is not 1
/// MOVSS XMM7,[1080.0]
///                               <- hook (0x14033adc8)
/// XORPS XMM8,XMM8
/// XORPS XMM9,XMM9
/// ```
///
/// # Why it works
///
/// Between the open and the close the viewport is the whole screen. Its
/// canvas is `span = 1920 + 2s` units wide (`s` = the fit-rect x in canvas
/// units) and starts at the screen's left edge, so a canvas unit keeps its
/// size in pixels and nothing is stretched. Scaling R+0x644e8 by `span /
/// 1920` makes the converters map x to `2x / span - 1`. An icon's x is the
/// origin plus 540 plus its offset from the view's centre at 1080 units per
/// view height, the scale [`widen_terrain`] projects the terrain at around
/// the screen's centre, `960 + s`. So the origin becomes `420 + s`, which
/// centres the 1080 unit icon square on the screen like the terrain, and
/// the width `span`: icons sit on their terrain points and are culled and
/// edge-clamped against the screen instead of the fit rect. The origin is
/// replaced after the cull's left edge is derived from it, so that edge
/// stays 0, the canvas's left.
/// The popups' rect takes `span` as its width, which puts them on their
/// terrain points. The bands run from 0 to `span`. The close records the fit
/// rect again and restores R+0x644e8, so the furniture that follows is laid
/// out as in vanilla, under the mouse rects that test it. The close goes in
/// before the open, and the other hooks act only while the scope is open.
fn widen_icons(module: &ModuleInfo, w: i32, h: i32, region: (i32, i32, i32, i32)) -> bool {
    const OPEN_SIG: &str = "45 39 A6 84 72 2C 00    0F 85 ?? ?? ?? ??    48 8D 4D 88";
    const LAYOUT_SIG: &str = "F3 44 0F 58 35 ?? ?? ?? ??    F3 44 0F 5E C8    E9";
    const AFTER_CULL_LEFT: usize = 9;
    const BAND_SIG: &str = "F3 0F 11 44 24 28    F3 0F 11 7C 24 20    E8 ?? ?? ?? ??    48 8D 45 B4    45 8B CF";
    const CLOSE_SIG: &str = "E8 ?? ?? ?? ??    49 8B B6 F8 1B 25 00    F3 44 0F 10 35";
    const AFTER_BANDS: usize = 5;
    const POPUP_SIG: &str = "F3 0F 10 3D ?? ?? ?? ??    45 0F 57 C0    45 0F 57 C9    44 0F 28 D6";
    const AFTER_SIZE: usize = 8;
    const ICON_ORIGIN: usize = 0x64;
    const LAYOUT_WIDTH: usize = 0x34;

    let tag = "full_map (wide canvas)";
    let site = |signature, offset| find(module, &SignatureHook { tag, signature, offset });
    let (Some(open), Some(layout), Some(band), Some(close), Some(popup)) = (
        site(OPEN_SIG, 0),
        site(LAYOUT_SIG, AFTER_CULL_LEFT),
        site(BAND_SIG, 0),
        site(CLOSE_SIG, AFTER_BANDS),
        site(POPUP_SIG, AFTER_SIZE),
    ) else {
        return false;
    };

    let (x, y, fit_w, fit_h) = region;
    let side = x as f32 * 1920.0 / fit_w as f32;
    let span = 1920.0 + 2.0 * side;
    let renderer = |cgame: u64| unsafe { read::<usize>(cgame as usize + 0x28) };

    hook_at(module, tag, close, move |ctx| {
        if SCOPE_OPEN.swap(false, Relaxed) {
            let renderer = renderer(ctx.r14);
            commands::record_viewport(renderer, x, y, fit_w, fit_h);
            unsafe { write(renderer + CANVAS_SCALE, f32::from_bits(SAVED_SCALE.load(Relaxed))) };
        }
    }) && hook_at(module, tag, layout, move |ctx| {
        if SCOPE_OPEN.load(Relaxed) {
            unsafe {
                write(ctx.rbp as usize - ICON_ORIGIN, 420.0 + side);
                write(ctx.rbp as usize - LAYOUT_WIDTH, span);
            }
        }
    }) && hook_at(module, tag, band, move |ctx| {
        if SCOPE_OPEN.load(Relaxed) {
            ctx.xmm7.f32()[0] = span;
        }
    }) && hook_at(module, tag, popup, move |ctx| {
        if SCOPE_OPEN.load(Relaxed) {
            ctx.xmm6.f32()[0] = span;
        }
    }) && hook_at(module, tag, open, move |ctx| {
        if wide() {
            let renderer = renderer(ctx.r14);
            commands::record_viewport(renderer, 0, 0, w, h);
            let scale = unsafe { read::<f32>(renderer + CANVAS_SCALE) };
            SAVED_SCALE.store(scale.to_bits(), Relaxed);
            unsafe { write(renderer + CANVAS_SCALE, scale * span / 1920.0) };
            SCOPE_OPEN.store(true, Relaxed);
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fog_covers_the_view_with_vanillas_margin() {
        assert!((fog_extent(30.0 / 17.0) - 16.0 / 9.0).abs() < 1e-5);
        for aspect in [21.0 / 9.0, 32.0 / 9.0, 48.0 / 9.0] {
            let half_diagonal = (aspect * aspect + 1.0f32).sqrt() / 2.0;
            assert!((fog_extent(aspect) * 1.2 / 2.0 / half_diagonal - 1.052).abs() < 1e-3);
        }
    }

    #[test]
    fn split_strip_keeps_every_triangle() {
        for count in [0, 3, FOG_CHUNK, FOG_CHUNK + 1, 3 * FOG_CHUNK - 4, 3 * FOG_CHUNK - 3, 125_600] {
            let mut pieces = Vec::new();
            let last = split_strip(count, |first| pieces.push((first, FOG_CHUNK)));
            pieces.push(last);
            // Triangle i uses vertices i..i + 3; a piece draws first..first + len - 2.
            let mut next_triangle = 0;
            for (first, len) in pieces {
                assert_eq!(first, next_triangle);
                assert_eq!(first % 2, 0);
                assert!(len <= FOG_CHUNK);
                next_triangle = first + (len - 2).max(0);
            }
            assert_eq!(next_triangle, (count - 2).max(0));
        }
    }
}
