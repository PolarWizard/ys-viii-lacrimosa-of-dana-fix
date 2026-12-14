//! Keeping the 2D pass in the fit rect, placing world-anchored UI over what it
//! belongs to, also in the side areas, drawing the fishing speed lines across
//! the whole screen, and the one 2D element whose geometry depends on the
//! camera aspect: the full-screen map's fog of war.

use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicUsize, Ordering::Relaxed};

use windows::Win32::UI::Input::KeyboardAndMouse::VK_END;

use crate::fixes::commands;
use crate::fixes::window::{dev_key, game_in_front};
use crate::utils::{
    ModuleInfo, SignatureHook, find, hook_at, inject_hook, log, log_error, pattern_scan, read, rip_target, write,
};

/// The renderer R, noted at every 2D pass entry by [`fix_hud_viewport`].
static RENDERER: AtomicUsize = AtomicUsize::new(0);
/// Whether [`show_world_ui_in_side_areas`] is on: on until End switches it.
static SIDE_AREAS: AtomicBool = AtomicBool::new(true);
static KEY_DOWN: AtomicBool = AtomicBool::new(false);
/// The world-UI draw in progress, one of the scopes below.
static SCOPE: AtomicU8 = AtomicU8::new(NO_SCOPE);
/// R+0x644e8 as the open scope found it.
static SAVED_SCALE: AtomicU32 = AtomicU32::new(0);

const NO_SCOPE: u8 = 0;
/// Projected inside the scope, onto a canvas that starts at the screen's left edge.
const PROJECTED_INSIDE: u8 = 1;
/// Projected before the draw, onto the canvas of the fit rect.
const PROJECTED_BEFORE: u8 = 2;

/// R+0x644e8, f32: canvas units per back-buffer pixel, the x divisor of the
/// 2D converters.
const CANVAS_SCALE: usize = 0x644e8;

/// Restores the fit-rect viewport for the in-game 2D pass.
///
/// # How it was found
///
/// All in-game 2D (HUD, minimap, damage numbers, dialogue, fades, field menus)
/// is recorded by `FUN_14028d8e0` (debug marker "DRAW_GAME2D"), called through
/// the scene's draw2 slot right after the 3D pass. It never binds a render
/// target of its own, so it inherits the composite's viewport, which
/// [`crate::fixes::scene::fix_scene_viewport`] makes full-screen.
///
/// ```text
/// MOV  [RSP+0x8],RCX          <- hook; RCX = game object
/// PUSH RBP / PUSH RSI / PUSH R14
/// LEA  RBP,[RSP-0x200]
/// SUB  RSP,0x300
/// MOV  RSI,RCX
/// LEA  RDX,["DRAW_GAME2D"]
/// MOV  RCX,[RCX+0x28]         ; renderer
/// ```
///
/// # Why it works
///
/// The 2D converters are viewport-relative, so a fit-rect viewport recorded at
/// entry places the canvas exactly where vanilla does. Render-target switches
/// inside the pass (portrait blur chain, menu model views, RSF layers) re-bind
/// the back buffer and resolve to the fit rect by the game's own rule, so one
/// command at entry covers the pass. Hooking the callee rather than the call
/// site also catches the modal yes/no loops, which invoke the same slot.
pub fn fix_hud_viewport(module: &ModuleInfo, region: (i32, i32, i32, i32)) -> bool {
    const HUD_PASS_SIG: &str = "48 89 4C 24 08    55    56    41 56    48 8D AC 24 00 FE FF FF    \
         48 81 EC 00 03 00 00    48 8B F1    48 8D 15 ?? ?? ?? ??    48 8B 49 28";

    let (x, y, w, h) = region;
    let sig = SignatureHook { tag: "hud_viewport", signature: HUD_PASS_SIG, offset: 0 };
    inject_hook(true, module, &sig, move |ctx| {
        let renderer = commands::game_renderer(ctx.rcx as usize);
        RENDERER.store(renderer, Relaxed);
        commands::record_viewport(renderer, x, y, w, h);
    })
}

/// Places world-anchored UI (speech bubbles, damage numbers, overhead gauges,
/// the lock-on reticle, text popups, hit sparks) over the character or point it
/// belongs to.
///
/// # How it was found
///
/// Every one of these is projected on the CPU into the 1920x1080 canvas by one
/// function, `FUN_1401cfed0(out, pos, rect, proj, view, world, useCache)`,
/// mostly through the wrapper `FUN_1401ccbc0`, which passes the rect
/// `{0, 0, 1920, 1080}` and the field camera's matrices. The projector maps NDC
/// onto the rect:
///
/// ```text
/// out.x = (c.x + 1) * (rect.r - rect.l) / 2 + rect.l
/// out.y = (1 - c.y) * (rect.b - rect.t) / 2 + rect.t
/// ```
///
/// The field camera's projection is GameMain+0x1e18. GameMain is cached in a
/// global by `FUN_14024a920`, the one place that loads it from the game object:
///
/// ```text
/// MOV RAX,[RAX+0x251bf8]      ; game object -> GameMain
/// MOV [DAT_1406cac30],RAX     ; <- address read from this store
/// ```
///
/// The projector's other callers pass another rect (camera and AI logic,
/// 480x272) or other matrices (camera framing, the minimap camera at
/// GameMain+0x1f18, the map screen's own camera), and are left alone.
///
/// # Why it works
///
/// With [`crate::fixes::scene::fix_camera_aspect`] the camera spans the whole
/// screen, but the canvas is drawn into the fit rect, so a projected x lands
/// at `o + x * fit_w / 1920` instead of its true screen position (`o` = fit-rect
/// x). Projecting onto `{-s, 0, 1920 + s, 1080}` with `s = o * 1920 / fit_w`
/// cancels that: `o + (-s + (n + 1) / 2 * (1920 + 2s)) * fit_w / 1920 =
/// (n + 1) / 2 * W`. Sizes built around the anchor stay in canvas units. The
/// rect pointer in R8 is swapped for one owned here, so callers' rects (some
/// constants) are never written. Anchors outside the fit rect are clamped to
/// it (message-window bubbles) or clipped by its viewport, except in the draws
/// that [`show_world_ui_in_side_areas`] opens to the whole screen: there the
/// rect is `{0, 0, 1920 + 2s, 1080}`, the canvas of that full-screen viewport.
pub fn fix_world_anchored_ui(module: &ModuleInfo, region: (i32, i32, i32, i32)) -> bool {
    const GAME_MAIN_STORE_SIG: &str = "48 89 05 ?? ?? ?? ??    0F 57 C9    48 8B 80 F8 1B 25 00    48 89 05 ?? ?? ?? ??";
    const GAME_MAIN_STORE: usize = 17;
    const PROJECT_SIG: &str = "48 8B C4    55    48 8D 68 B9    48 81 EC D0 00 00 00    48 C7 45 0F FE FF FF FF             48 89 58 08    48 89 70 10    48 89 78 18";
    const FIELD_CAMERA: usize = 0x1e18;

    let Some(hit) = pattern_scan(module.address, GAME_MAIN_STORE_SIG) else {
        log_error("world_anchored_ui: GameMain store not found");
        return false;
    };
    let game_main = rip_target(hit + GAME_MAIN_STORE, 3, 7);

    let side = side_canvas(region);
    let wide_rect: &'static [f32; 4] = Box::leak(Box::new([-side, 0.0, 1920.0 + side, 1080.0]));
    let wide_rect = wide_rect.as_ptr() as u64;
    let screen_rect: &'static [f32; 4] = Box::leak(Box::new([0.0, 0.0, 1920.0 + 2.0 * side, 1080.0]));
    let screen_rect = screen_rect.as_ptr() as u64;

    let sig = SignatureHook { tag: "world_anchored_ui", signature: PROJECT_SIG, offset: 0 };
    inject_hook(true, module, &sig, move |ctx| {
        let rect = unsafe { *(ctx.r8 as *const [f32; 4]) };
        // The wrapper builds r/b as size * (1920/size), so allow float rounding.
        let canvas = rect[0] == 0.0 && rect[1] == 0.0 && (rect[2] - 1920.0).abs() < 0.5 && (rect[3] - 1080.0).abs() < 0.5;
        let field_camera = unsafe { *(game_main as *const usize) } + FIELD_CAMERA;
        if canvas && ctx.r9 as usize == field_camera {
            ctx.r8 = if SCOPE.load(Relaxed) == PROJECTED_INSIDE { screen_rect } else { wide_rect };
        }
    })
}

/// The width `s` of one side area in canvas units: the fit-rect x, scaled
/// like the fit rect maps the canvas.
fn side_canvas(region: (i32, i32, i32, i32)) -> f32 {
    let (x, _, fit_w, _) = region;
    x as f32 * 1920.0 / fit_w as f32
}

/// Called once per drawn frame from the main loop: End, edge-triggered with
/// the game window in front, switches [`show_world_ui_in_side_areas`] off and
/// on.
pub fn poll_key() {
    let down = dev_key(VK_END);
    if down && !KEY_DOWN.swap(down, Relaxed) && game_in_front() {
        let on = !SIDE_AREAS.fetch_xor(true, Relaxed);
        log(&format!("hud: world UI in the side areas {} (End)", if on { "on" } else { "off" }));
    }
    KEY_DOWN.store(down, Relaxed);
}

/// What a world-UI scope switches: the output size, the fit rect, and the
/// canvas width that spans the output, `1920 + 2s`.
#[derive(Clone, Copy)]
struct SideAreas {
    screen: (i32, i32),
    region: (i32, i32, i32, i32),
    span: f32,
}

impl SideAreas {
    /// Opens `scope`: a full-screen viewport, and R+0x644e8 scaled so that
    /// the textured and colour converters map `span` canvas units onto it.
    fn open(self, scope: u8) {
        if !SIDE_AREAS.load(Relaxed) {
            return;
        }
        let renderer = RENDERER.load(Relaxed);
        let (w, h) = self.screen;
        commands::record_viewport(renderer, 0, 0, w, h);
        let scale = unsafe { read::<f32>(renderer + CANVAS_SCALE) };
        SAVED_SCALE.store(scale.to_bits(), Relaxed);
        unsafe { write(renderer + CANVAS_SCALE, scale * self.span / 1920.0) };
        SCOPE.store(scope, Relaxed);
    }

    /// Closes the open scope, if any: the fit rect and R+0x644e8 come back.
    fn close(self) {
        if SCOPE.swap(NO_SCOPE, Relaxed) == NO_SCOPE {
            return;
        }
        let renderer = RENDERER.load(Relaxed);
        let (x, y, w, h) = self.region;
        commands::record_viewport(renderer, x, y, w, h);
        unsafe { write(renderer + CANVAS_SCALE, f32::from_bits(SAVED_SCALE.load(Relaxed))) };
    }
}

/// The x centre `FUN_1401da820` takes in `scope`, whose canvas is `span`
/// units wide, or `None` outside a scope.
fn quad_centre(scope: u8, span: f32) -> Option<f32> {
    match scope {
        NO_SCOPE => None,
        PROJECTED_INSIDE => Some(span / 2.0),
        _ => Some(960.0),
    }
}

/// Draws the overhead HP gauges, part and rock gauges, overhead ailment
/// icons and timers, damage numbers and lock-on sights of characters in the
/// side areas too, while the rest of the 2D pass stays in the fit rect. On
/// until End switches it off and on, with the game window in front.
///
/// # How it was found
///
/// [`fix_world_anchored_ui`] puts these anchors at their true screen x, so
/// for a character in a side area they fall outside the fit rect, and the
/// fit-rect viewport clips them. They come from three draws in DRAW_GAME2D
/// (`FUN_14028d8e0`), each with its own bounds:
///
/// - The world block of `FUN_1402affd0`, the per-actor status draw (enemies,
///   parts, objects, the leader's event gauge), from the gate on its 5th
///   argument to the HUD block that only the leader's call runs. Every exit
///   from the block jumps to the HUD block's first instruction, and the rock
///   gauges (`FUN_1404a8df0`) are drawn from inside it. It projects through
///   `FUN_1401ccbc0`, draws bars and rings with `FUN_1401d9b50` (ending in
///   `FUN_14001ad60`), and icons with `FUN_1401da820`:
///
///   ```text
///   JZ    hud_block                 ; 5th argument 0: no world block
///   MOVZX EAX,byte [RSP+0x80]
///   TEST  EAX,EAX
///   JZ    hud_block
///   MOV   RAX,[RSP+0x4b8]           <- hook: open (0x1402b069e)
///   ...
///   CALL  FUN_1402afcc0             ; the HP bar, last draw of the block
///   hud_block:
///   MOVZX EAX,byte [RSP+0x4d0]      <- hook: close (0x1402b18c1)
///   ```
///
/// - The damage numbers, `FUN_14026b6b0`, the first call of the battle HUD
///   root `FUN_1402af0e0`. They are projected once, in the step
///   (`FUN_14026ae50`), so they hold canvas positions of the fit rect, and
///   they draw only through `FUN_1401da820`:
///
///   ```text
///   ADD   RCX,0x2a40                <- hook: open (0x1402af106)
///   CALL  FUN_14026b6b0
///   MOVSS XMM0,[RBP+0x1857ac]       <- hook: close (0x1402af112)
///   ```
///
/// - The lock-on sights, `FUN_140269200`, which project through
///   `FUN_1401ccbc0` and draw through `FUN_1401d94e0` (ending in
///   `FUN_140019cb0`):
///
///   ```text
///   MOV   ECX,-1                    <- hook: open (0x14028db01)
///   CALL  FUN_140269200
///   MOV   ECX,-1                    <- hook: close (0x14028db0b)
///   CALL  FUN_14026a100             ; clears the sights
///   ```
///
/// The textured and colour converters (`FUN_140019cb0`, `FUN_14001ad60`)
/// compute `x * (1 / R[+0x644e8]) / (R[+0x64498] / 2) - 1`, reading R+0x644e8
/// at each call. `FUN_1401da820` instead loads fixed constants:
///
/// ```text
/// MOVSS XMM2,[960.0]
/// MOVAPS XMM4,XMM2                  ; x centre
/// ...
/// MOVSS XMM7,[1/960]                ; x scale, also kept at [RSP+0x60]
/// MOVSS [RSP+0x60],XMM7
/// ...
/// MOV   RAX,[RDI+0xb7ca8]           <- hook (0x1401daa35)
/// CMP   dword [RAX+0x644c8],0x4     ; render target bound: own constants
/// ```
///
/// and maps each corner to `(x - XMM4) * scale`, through XMM7 or the stack
/// copy.
///
/// # Why it works
///
/// Inside each scope the viewport is the whole screen. Its canvas is `span =
/// 1920 + 2s` units wide, starting at the left edge, so a canvas unit keeps
/// its size in pixels. Scaling R+0x644e8 by `span / 1920` makes the two
/// converters map x to `2x / span - 1`; the converters' `- 1` pins canvas 0 to
/// the viewport's left edge, so anchors projected inside the scope use the
/// rect `{0, 0, span, 1080}` (see [`fix_world_anchored_ui`]). For
/// `FUN_1401da820` the hook sets the scale to `2 / span` and the centre to
/// `span / 2` for those anchors, or to 960 for the damage numbers, whose fit-
/// rect canvas `x = 960 + n (960 + s)` then maps to NDC `n` as well. Closing
/// records the fit rect again and restores R+0x644e8, both read only by the
/// draws that follow. Each close hook goes in before its open hook, and the
/// converter hook before both, so a partial install never leaves a scope open.
pub fn show_world_ui_in_side_areas(module: &ModuleInfo, w: i32, h: i32, region: (i32, i32, i32, i32)) -> bool {
    const QUAD_SIG: &str = "F3 0F 10 3D ?? ?? ?? ??    F3 0F 11 7C 24 60    F3 44 0F 10 25 ?? ?? ?? ??    \
         F3 44 0F 11 A5 E8 00 00 00    48 8B 87 A8 7C 0B 00    83 B8 C8 44 06 00 04";
    const QUAD_HOOK: usize = 32;
    const QUAD_SCALE: usize = 0x60;
    const WORLD_OPEN_SIG: &str = "0F 84 ?? ?? ?? ??    0F B6 84 24 80 00 00 00    85 C0    0F 84 ?? ?? ?? ??    \
         48 8B 84 24 B8 04 00 00    48 8B 00";
    const WORLD_OPEN: usize = 22;
    const WORLD_CLOSE_SIG: &str = "E8 ?? ?? ?? ??    0F B6 84 24 D0 04 00 00    85 C0    74 24    \
         48 8B 84 24 B0 04 00 00    48 8B 80 00 1E 00 00";
    const WORLD_CLOSE: usize = 5;
    const NUMBERS_SIG: &str = "48 81 C1 40 2A 00 00    E8 ?? ?? ?? ??    F3 0F 10 85 AC 57 18 00";
    const NUMBERS_CLOSE: usize = 12;
    const SIGHTS_SIG: &str = "41 0F 28 CD    B9 FF FF FF FF    E8 ?? ?? ?? ??    B9 FF FF FF FF";
    const SIGHTS_OPEN: usize = 4;
    const SIGHTS_CLOSE: usize = 14;

    let tag = "side_areas";
    let site = |signature, offset| find(module, &SignatureHook { tag, signature, offset });
    let (Some(quad), Some(world_open), Some(world_close), Some(numbers), Some(sights)) = (
        site(QUAD_SIG, QUAD_HOOK),
        site(WORLD_OPEN_SIG, WORLD_OPEN),
        site(WORLD_CLOSE_SIG, WORLD_CLOSE),
        site(NUMBERS_SIG, 0),
        site(SIGHTS_SIG, 0),
    ) else {
        return false;
    };

    let span = 1920.0 + 2.0 * side_canvas(region);
    let areas = SideAreas { screen: (w, h), region, span };
    let scope = |open: usize, close: usize, kind: u8| {
        hook_at(module, tag, close, move |_| areas.close()) && hook_at(module, tag, open, move |_| areas.open(kind))
    };
    hook_at(module, tag, quad, move |ctx| {
        let Some(centre) = quad_centre(SCOPE.load(Relaxed), span) else {
            return;
        };
        ctx.xmm4.f32()[0] = centre;
        ctx.xmm7.f32()[0] = 2.0 / span;
        unsafe { write(ctx.rsp as usize + QUAD_SCALE, 2.0 / span) };
    }) && scope(world_open, world_close, PROJECTED_INSIDE)
        && scope(numbers, numbers + NUMBERS_CLOSE, PROJECTED_BEFORE)
        && scope(sights + SIGHTS_OPEN, sights + SIGHTS_CLOSE, PROJECTED_INSIDE)
}

/// One vertex of the fishing speed lines: ARGB colour, canvas x and y, and a
/// word the draw does not change.
#[repr(C)]
struct RayVertex {
    colour: u32,
    x: f32,
    y: f32,
    _rest: u32,
}

/// Moves the speed-line triangles onto a full-screen viewport `aspect` times
/// as wide as the fit rect, so that each ray keeps its size in pixels around
/// the screen centre, and pushes the far end of each ray out along its own
/// triangle, with the alpha the ray reaches there, until it clears the
/// screen's corners.
fn widen_rays(rays: &mut [RayVertex], aspect: f32) {
    // Rays run from 0.375 to 2 half-sizes out and are at most 8 degrees wide,
    // so a far edge is at least 2 cos 4 = 1.995 half-sizes out.
    let reach = (((aspect * aspect + 1.0).sqrt() - 0.375) / (1.995 - 0.375)).max(1.0);
    for ray in rays.as_chunks_mut::<3>().0 {
        let (x0, y0) = (ray[0].x, ray[0].y);
        for v in &mut ray[1..] {
            v.x = x0 + (v.x - x0) * reach;
            v.y = y0 + (v.y - y0) * reach;
            let alpha = ((v.colour >> 24) as f32 * reach).round().min(255.0) as u32;
            v.colour = v.colour & 0xff_ffff | alpha << 24;
        }
        for v in ray {
            v.x = 960.0 + (v.x - 960.0) / aspect;
        }
    }
}

/// Draws the fishing speed lines, the white rays that wash over the screen
/// while the player reels a fish in, across the whole screen at their 16:9
/// size.
///
/// # How it was found
///
/// `FUN_1401525e0` runs every fishing step and, while the rays' alpha at
/// fishing manager +0x326c is above 0, fills the buffer at +0x3260 (count
/// +0x3268) with up to 360 triangles around the full circle, each with its
/// apex 0.375 half-sizes from the canvas centre (960, 540) at alpha 0 and
/// its far edge 2 half-sizes out at alpha 0x20, between 1 and 8 degrees
/// wide. `FUN_140159f20`, the fishing GUI draw in the HUD (RSI the fishing
/// manager), allocates a copy in the frame arena with `FUN_1400169b0`,
/// copies the buffer into it with `FUN_140530d30` and draws the copy with
/// `FUN_1401d9b50`, so the fit-rect viewport cuts the rays off at the side
/// areas. RDI holds the copy and R8D the triangle count; the global the
/// draw loads holds the object whose +0x10 is the renderer (the draw passes
/// that +0x10 to the render-state setter `FUN_14002d430`):
///
/// ```text
/// CALL FUN_1400169b0             ; (0x140159f7e) frame-arena allocation, RAX the copy
/// ...
/// MOV  RDX,[RSI+0x3260]          ; the rays
/// MOV  RDI,RAX
/// ...
/// CALL FUN_140530d30             ; (0x140159fbc) memcpy of the rays into the copy
/// ...
/// MOV  RCX,[DAT_1406ca9d0]
/// ...
/// MOV  dword ptr [RSP+0x20],EBP  <- hook (0x14015a00d): rays, full-screen viewport
/// MOV  RDX,RDI
/// CALL FUN_1401d9b50             ; draws the copy
/// LEA  RDI,[RSI+0x25d0]          <- hook (0x14015a019): fit-rect viewport (also the no-rays branch target)
/// ```
///
/// # Why it works
///
/// The 2D vertices are converted relative to the viewport active at replay,
/// so under a full-screen viewport the canvas spans the screen, `aspect` =
/// screen width / fit-rect width times wider than in the fit rect. Pulling
/// every x towards 960 by that factor puts each ray where it was in pixels,
/// centred on the screen. The far edges then end inside the corners of a
/// screen wider than about 3:1, so they are pushed out by scaling each far
/// vertex away from its triangle's apex; the colour is interpolated linearly
/// from the apex's alpha 0, so scaling the far alpha by the same factor keeps
/// the alpha at every point that was drawn before. The copy is the frame's
/// own, so the rays the game keeps are never changed. Re-recording the fit
/// rect on frames without rays changes nothing.
pub fn widen_fishing_speed_lines(module: &ModuleInfo, w: i32, h: i32, region: (i32, i32, i32, i32)) -> bool {
    const RAYS_DRAW_SIG: &str = "48 8B 0D ?? ?? ?? ??    B8 56 55 55 55    F7 AE 68 32 00 00    89 6C 24 30    \
         48 81 C1 90 87 06 00    44 8B C2    89 5C 24 28    41 C1 E8 1F    45 33 C9    44 03 C2    89 6C 24 20    \
         48 8B D7    E8 ?? ?? ?? ??    48 8D BE D0 25 00 00";
    const BEFORE_DRAW: usize = 46;
    const AFTER_DRAW: usize = 58;

    let sig = SignatureHook { tag: "fishing_speed_lines", signature: RAYS_DRAW_SIG, offset: 0 };
    let Some(site) = find(module, &sig) else {
        return false;
    };
    let global = rip_target(site, 3, 7);
    let renderer = move || unsafe { read::<usize>(global) } + 0x10;
    let (x, y, fit_w, fit_h) = region;
    let aspect = w as f32 / fit_w as f32;
    // The fit rect goes back in first, so a failed install never leaves the pass full-screen.
    hook_at(module, sig.tag, site + AFTER_DRAW, move |_| {
        commands::record_viewport(renderer(), x, y, fit_w, fit_h);
    }) && hook_at(module, sig.tag, site + BEFORE_DRAW, move |ctx| {
        let count = ctx.r8 as u32 as usize * 3;
        widen_rays(unsafe { std::slice::from_raw_parts_mut(ctx.rdi as *mut RayVertex, count) }, aspect);
        commands::record_viewport(renderer(), 0, 0, w, h);
    })
}

/// Makes the fit rect span the whole screen (`[hud] enable = false`): 3D and
/// 2D alike are drawn full-width, with the 2D stretched.
///
/// # How it was found
///
/// `FUN_1401b3690` derives the fit rect from the back-buffer size (the render
/// resolution in borderless mode) using one constant, 9/16, loaded once and
/// used both ways:
///
/// ```text
/// CMP   dword ptr [RCX+0x44],0x2   ; borderless: use the render resolution
/// ...
/// MOVSS XMM2,[0.5625]              <- hook after load: h/w
/// ...
/// MULSS XMM0,XMM2                  ; fit h = w * 9/16
/// ...
/// DIVSS XMM0,XMM2                  ; fit w = h / (9/16)
/// ```
///
/// # Why it works
///
/// With the output's own h/w in XMM2 the fit rect degenerates to the full back
/// buffer, and every consumer follows: the viewport, the screen captures, and
/// the mouse rect set at the end of the same function. The height is
/// truncated from `w * XMM2`, and the nearest f32 to h/w gives h - 1 at many
/// sizes (2608x1440, 4400x1440), so XMM2 gets the next f32 up, which gives h
/// at every size. The value is replaced
/// in the register, not in `.rdata`: six other functions read that constant,
/// including the party HUD `FUN_1402abfb0`, where it is an atlas texture
/// coordinate.
pub fn fill_fit_rect(module: &ModuleInfo, height_over_width: f32) -> bool {
    const FIT_ASPECT_SIG: &str = "83 79 44 02    44 8B 51 14    44 8B 41 18    0F 29 74 24 30    75 08    \
         44 8B 51 2C    44 8B 41 30    F3 0F 10 15 ?? ?? ?? ??";
    const AFTER_LOAD: usize = 35;

    let ratio = f32::from_bits(height_over_width.to_bits() + 1);
    let sig = SignatureHook { tag: "fill_fit_rect", signature: FIT_ASPECT_SIG, offset: AFTER_LOAD };
    inject_hook(true, module, &sig, move |ctx| {
        ctx.xmm2.f32()[0] = ratio;
    })
}

/// Pins the full-screen map's fog-of-war extent to 16:9.
///
/// # How it was found
///
/// With [`crate::fixes::scene::fix_camera_aspect`] applied, opening the
/// full-screen map crashes. The port's crash handler (`FUN_14003aed0`) leaves a
/// minidump in `%TEMP%\Ys8\`: a write AV just past the end of the 1 MB dynamic
/// vertex buffer, in the vertex builder `FUN_14001b9c0`, reached through
/// TexMgr_Draw3DPrims (`FUN_1400066b0`) from the fog-of-war draw in the map HUD
/// function `FUN_1402b2a60`.
/// That function sizes the fog's world rect from GameMain+0x2648, on both
/// axes:
///
/// ```text
/// MOVSS XMM6,[RAX+0x2648]   ; RAX = GameMain
///                           <- hook after load: 16/9
/// LEA   EDX,[R13+0x52]
/// MULSS XMM6,[1.2]
/// ...                       ; half extent = balance row 0x55 * zoom * scale * 0.5 * XMM6
/// ```
///
/// GameMain+0x2648 is camera+0x830 (field camera at GameMain+0x1e18), i.e. the
/// aspect [`crate::fixes::scene::fix_camera_aspect`] widens.
///
/// # Why it works
///
/// `FUN_14027e500` tessellates the explored-cell grid (6.25-unit cells) inside
/// that rect, so the vertex count scales with its area: 4x at 32:9. The builder
/// rolls to a fresh buffer when the next batch does not fit, but writes each
/// batch contiguously, so a batch larger than the buffer overruns it. Vanilla
/// always has 16/9 here, so feeding this one load 16/9 restores the vanilla mesh
/// size, which covers the map's own 30/17 view; [`crate::fixes::full_map`]
/// enlarges it for a map drawn across the screen. The field's other
/// readers, the sun shafts (`FUN_140282000`) and light-direction quads
/// (`FUN_140277b80`), keep the wide aspect.
pub fn fix_map_fog_extent(module: &ModuleInfo) -> bool {
    const FOG_ASPECT_SIG: &str = "F3 0F 10 B0 48 26 00 00    41 8D 55 52    F3 0F 59 35";
    const AFTER_LOAD: usize = 8;

    let sig = SignatureHook { tag: "map_fog_extent", signature: FOG_ASPECT_SIG, offset: AFTER_LOAD };
    inject_hook(true, module, &sig, move |ctx| {
        ctx.xmm6.f32()[0] = 16.0 / 9.0;
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `FUN_1401cfed0`'s x: NDC `n` onto the rect's left and right.
    fn project(n: f32, left: f32, right: f32) -> f32 {
        (n + 1.0) * (right - left) / 2.0 + left
    }

    #[test]
    fn scoped_draws_put_anchors_at_their_screen_x() {
        for (w, h) in [(7680, 2160), (5120, 1440), (3440, 1440), (2560, 1080)] {
            let region = crate::hud_region(w, h);
            let side = side_canvas(region);
            let span = 1920.0 + 2.0 * side;
            let quad = |scope, x: f32| (x - quad_centre(scope, span).unwrap()) * 2.0 / span;
            for n in [-1.0, -0.6, 0.0, 0.3, 1.0] {
                let inside = project(n, 0.0, span);
                // The textured and colour converters, R+0x644e8 = 1920 / w scaled by span / 1920.
                let scale = 1920.0 / w as f32 * span / 1920.0;
                assert!((inside / scale / (w >> 1) as f32 - 1.0 - n).abs() < 1e-4);
                assert!((quad(PROJECTED_INSIDE, inside) - n).abs() < 1e-4);
                assert!((quad(PROJECTED_BEFORE, project(n, -side, 1920.0 + side)) - n).abs() < 1e-4);
            }
        }
        assert_eq!(quad_centre(NO_SCOPE, 3840.0), None);
    }

    #[test]
    fn speed_lines_keep_their_size_and_clear_the_corners() {
        // Rays as FUN_1401525e0 builds them, 8 degrees wide, around the corner of 32:9 (2, 1 half-sizes).
        let at = |angle: f32, r: f32, alpha: u32| RayVertex {
            colour: alpha << 24 | 0xff_ffff,
            x: (angle.cos() * r + 1.0) * 960.0,
            y: (1.0 - angle.sin() * r) * 540.0,
            _rest: 0,
        };
        let (w, fit_w) = (7680.0, 3840.0);
        let corner = 1.0f32.atan2(2.0);
        for step in 0..=8 {
            let a = corner + (step as f32 - 8.0).to_radians();
            let b = a + 8f32.to_radians();
            let vanilla = [at(a, 0.375, 0), at(b, 2.0, 0x20), at(a, 2.0, 0x20)];
            let mut rays = [at(a, 0.375, 0), at(b, 2.0, 0x20), at(a, 2.0, 0x20)];
            widen_rays(&mut rays, w / fit_w);
            // Full screen: 1920 canvas units span w pixels; fit rect: they span fit_w from (w - fit_w) / 2.
            let apex = |v: &RayVertex| v.x * w / 1920.0;
            assert!((apex(&rays[0]) - ((w - fit_w) / 2.0 + vanilla[0].x * fit_w / 1920.0)).abs() < 0.01);
            assert_eq!(rays[0].y, vanilla[0].y);
            for t in 0..=10 {
                let t = t as f32 / 10.0;
                let x = rays[1].x + (rays[2].x - rays[1].x) * t;
                let y = rays[1].y + (rays[2].y - rays[1].y) * t;
                assert!(!(0.0..=1920.0).contains(&x) || !(0.0..=1080.0).contains(&y));
            }
            assert_eq!(rays[1].colour >> 24, 37);
        }
    }
}
