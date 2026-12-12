//! The world map (the warp menu, menu type 1): its 3D map across the whole
//! screen, its panels and text in the fit rect.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering::Relaxed};

use windows::Win32::UI::Input::KeyboardAndMouse::{GetAsyncKeyState, VK_PAUSE};

use crate::fixes::commands;
use crate::fixes::window::game_in_front;
use crate::utils::{
    ModuleInfo, SignatureHook, detour_at, find, hook_at, log, log_error, pattern_scan_all, read, rip_target, write,
};

/// `FUN_140313590(menu)`: the world map's draw.
type DrawFn = unsafe extern "system" fn(usize);
/// `FUN_1401dbe50(texture manager, pattern, x0, y0, x1, y1, feather x,
/// feather y, colour, alpha)`: a flat or feathered rect in canvas units.
type SoftRectFn = unsafe extern "system" fn(usize, u32, f32, f32, f32, f32, f32, f32, u32, f32);

static DRAW: OnceLock<DrawFn> = OnceLock::new();
static SOFT_RECT: OnceLock<SoftRectFn> = OnceLock::new();

/// Whether the world map spans the screen: set once every hook is in; Pause
/// turns it off to compare with the map boxed to 16:9.
static WIDE: AtomicBool = AtomicBool::new(false);
static KEY_DOWN: AtomicBool = AtomicBool::new(false);
/// The menu object while its draw runs with [`WIDE`] on, else 0.
static MENU: AtomicUsize = AtomicUsize::new(0);
/// The renderer R, noted when the map bodies are about to be drawn.
static RENDERER: AtomicUsize = AtomicUsize::new(0);
/// Whether the full-screen canvas is open.
static SCOPE: AtomicBool = AtomicBool::new(false);
/// R+0x644e8 as the open scope found it.
static SAVED_SCALE: AtomicU32 = AtomicU32::new(0);
/// The addresses of the output width and height globals.
static OUTPUT_WIDTH: AtomicUsize = AtomicUsize::new(0);
static OUTPUT_HEIGHT: AtomicUsize = AtomicUsize::new(0);

/// R+0x644e8, f32: canvas units per back-buffer pixel, the x divisor of the
/// 2D converters.
const CANVAS_SCALE: usize = 0x644e8;
/// The projections of the world view and of an area page, in the menu object.
const WORLD_PROJECTION: usize = 0x4a8;
const PAGE_PROJECTION: usize = 0x5e8;

/// The output size, the fit rect, the width `side` of one side area in
/// canvas units and the canvas width `span = 1920 + 2 side` of the output.
#[derive(Clone, Copy)]
struct Layout {
    screen: (i32, i32),
    region: (i32, i32, i32, i32),
    side: f32,
    span: f32,
}

impl Layout {
    fn of(w: i32, h: i32) -> Self {
        let region = crate::hud_region(w, h);
        let side = region.0 as f32 * 1920.0 / region.2 as f32;
        Self { screen: (w, h), region, side, span: 1920.0 + 2.0 * side }
    }

    /// The layout of the game's current output size.
    fn current() -> Self {
        let (w, h) = unsafe { (read(OUTPUT_WIDTH.load(Relaxed)), read(OUTPUT_HEIGHT.load(Relaxed))) };
        Self::of(w, h)
    }

    /// A fit-rect canvas x as the canvas x whose `(x - 960) / 960` is its
    /// NDC in the full-screen view.
    fn pick_x(self, x: f32) -> f32 {
        960.0 + (x - 960.0) * self.region.2 as f32 / self.screen.0 as f32
    }

    /// The x range, on the full-screen canvas, of a rect that touches an edge
    /// of the fit-rect canvas: a touching side moves to the screen's edge,
    /// the other stays where it is. `None` for a rect that touches neither.
    fn strip_x(self, x0: f32, x1: f32) -> Option<(f32, f32)> {
        let (left, right) = (x0 <= 0.0, x1 >= 1920.0);
        (left || right)
            .then(|| (if left { x0 } else { x0 + self.side }, if right { self.span } else { x1 + self.side }))
    }
}

/// Opens the full-screen canvas: a full-screen viewport, and R+0x644e8
/// scaled so that the 2D converters map `span` canvas units onto it.
fn open() {
    let renderer = RENDERER.load(Relaxed);
    let layout = Layout::current();
    let (w, h) = layout.screen;
    commands::record_viewport(renderer, 0, 0, w, h);
    let scale = unsafe { read::<f32>(renderer + CANVAS_SCALE) };
    SAVED_SCALE.store(scale.to_bits(), Relaxed);
    unsafe { write(renderer + CANVAS_SCALE, scale * layout.span / 1920.0) };
    SCOPE.store(true, Relaxed);
}

/// Closes the full-screen canvas, if open: the fit rect and R+0x644e8 come back.
fn close() {
    if !SCOPE.swap(false, Relaxed) {
        return;
    }
    let renderer = RENDERER.load(Relaxed);
    let (x, y, w, h) = Layout::current().region;
    commands::record_viewport(renderer, x, y, w, h);
    unsafe { write(renderer + CANVAS_SCALE, f32::from_bits(SAVED_SCALE.load(Relaxed))) };
}

/// Pause, edge-triggered with the game window in front, switches the wide
/// world map off and on. Polled from the map's draw, so only with it open.
fn poll_key() {
    let down = unsafe { GetAsyncKeyState(i32::from(VK_PAUSE.0)) } as u16 & 0x8000 != 0;
    #[cfg(feature = "autotest")]
    let down = down || crate::fixes::autotest::key_down(i32::from(VK_PAUSE.0));
    if down && !KEY_DOWN.swap(down, Relaxed) && game_in_front() {
        let on = !WIDE.fetch_xor(true, Relaxed);
        log(&format!("warp_menu: wide world map {} (Pause)", if on { "on" } else { "off" }));
    }
    KEY_DOWN.store(down, Relaxed);
}

unsafe extern "system" fn draw(menu: usize) {
    poll_key();
    MENU.store(if WIDE.load(Relaxed) { menu } else { 0 }, Relaxed);
    unsafe { DRAW.get().unwrap()(menu) };
    MENU.store(0, Relaxed);
}

unsafe extern "system" fn soft_rect(
    textures: usize,
    pattern: u32,
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    feather_x: f32,
    feather_y: f32,
    colour: u32,
    alpha: f32,
) {
    let original = SOFT_RECT.get().unwrap();
    let strip = if MENU.load(Relaxed) != 0 && !SCOPE.load(Relaxed) { Layout::current().strip_x(x0, x1) } else { None };
    unsafe {
        match strip {
            Some((left, right)) => {
                open();
                original(textures, pattern, left, y0, right, y1, feather_x, feather_y, colour, alpha);
                close();
            }
            None => original(textures, pattern, x0, y0, x1, y1, feather_x, feather_y, colour, alpha),
        }
    }
}

/// Shows the world map's 3D map across the whole screen, so that a wider
/// screen sees more of the island at the sides, and keeps its panels, text
/// and buttons in the fit rect. On until Pause switches it off and on, with
/// the world map open and the game window in front; off, the whole menu is
/// boxed to the fit rect.
///
/// # How it was found
///
/// The world map menu (object "WarpMenu" at GameMain+0x1e10, menu type 1) is
/// drawn by `FUN_140313590` from the DRAW_MENU branch of `FUN_14028e4b0`,
/// with the fit-rect viewport that branch's state commands select. It first
/// draws one of two 3D bodies, then the 2D chrome:
///
/// ```text
/// FUN_140313590 (R14 = renderer, RDI = menu):
///   MOV  EAX,[R15+0x2c73b0]       <- hook: open (0x1403136c6)
///   MOV  RCX,RDI
///   MOV  [RBP-0x5c],EAX
///   CALL FUN_1403169d0            ; area page: backdrop, picture, grid, icons
///   MOV  RCX,RDI
///   CALL FUN_14031b850            ; world view: sea, picture, area model, icons
///   XOR  R9D,R9D
///   MOV  dword [RSP+0x20],0       <- hook: close (0x1403136e3)
///   ...
///   CALL FUN_1401dbe50            ; bottom band (0, 1026)-(1920, 1080)
///   CALL FUN_1401dbe50            ; top band (0, -4)-(1920, 54)
///   ...                           ; strips, panels, text, key glyphs
/// ```
///
/// Both bodies are a camera over planes: a look-at onto the map plane and
/// `FUN_1401cef80(fov 0.7854, aspect, near 10, far 3000)`, which keeps the
/// vertical field of view and widens the horizontal one with the aspect.
/// Zoom (menu+0x54: 2..6 on an area page, camera distance 300 / zoom;
/// 1.75..6 in the world view, distance 600 / zoom), tilt (menu+0x50,
/// 0.5236..1.0472 rad) and the target pan the camera;
/// the backdrop planes reach 1000 map units past the picture on every side.
/// The aspect is computed at two sites with the same instructions, in
/// `FUN_1403169d0` from the output size (`DAT_14068d034`/`DAT_14068d038`)
/// and in the step `FUN_14030f290` from the internal render size
/// (`DAT_1406ca9c0`/`DAT_1406ca9c4`):
///
/// ```text
/// MOVD     XMM2,[width]
/// CVTDQ2PS XMM2,XMM2
/// MOVD     XMM0,[height]
/// CVTDQ2PS XMM0,XMM0
/// DIVSS    XMM2,XMM0              ; aspect = width / height
///                                 <- hook (0x140316d3b, 0x14030f47d)
/// MOVSS    XMM1,[3000.0]
/// ...
/// CALL     FUN_1401cef80
/// ```
///
/// Each body ends with the cursor reticle, in canvas units. It projects the
/// cursor through `FUN_1401ccbc0`, the wrapper that passes the projector
/// `FUN_1401cfed0` the rect `{0, 0, 1920, 1080}`, then `FUN_140319120` draws
/// a frame around that point and four lines from it to x = 0, x = 1920,
/// y = 0 and y = 1080 through `FUN_1401d94e0`:
///
/// ```text
/// FUN_1401ccbc0 (R9 = projection, rect at RSP+0x40):
///   MOVSS [RSP+0x48],XMM0         ; rect right
///   ...
///   MOV   [RSP+0x20],RBX
///   MOVSS [RSP+0x4c],XMM1         <- hook (0x1401ccc44); rect bottom
///   CALL  FUN_1401cfed0
/// FUN_140319120:
///   MOVSS XMM6,[1920.0]           ; its only load of 1920
///   LEA   RCX,[RBP+0x2e8]         <- hook (0x140319bb7)
/// ```
///
/// The chrome's one projected element, the name bubble of the icon under the
/// cursor (`FUN_140319ea0`), goes through the same wrapper, with the same
/// projections: menu+0x4a8 (world view) or menu+0x5e8 (area page).
///
/// The bands and the title, statistics, help and mission strips are drawn by
/// `FUN_1401dbe50`, each from or to an edge of the canvas (x0 = 0 or
/// x1 = 1920); every other piece of chrome is anchored inside it.
///
/// With the left button held, the steps (`FUN_14030d930`, `FUN_14030f290`)
/// move the cursor to the map point under the pointer through
/// `FUN_14031c810(menu, canvas x, canvas y, ...)`, which takes
/// `((x - 960) / 960, (y - 540) / -540)` as NDC and inverts the active
/// body's view and projection.
///
/// # Why it works
///
/// Between the open and close hooks the viewport is the whole screen, so the
/// bodies, which draw through their own matrices, fill it; with the aspect
/// left at width / height the picture keeps its proportions and the wider
/// view shows more of the planes, which at 32:9 extend past the view at
/// every zoom and tilt: the farthest visible corner is about 820 units to
/// the side of the target, in the world view at zoom 1.75 and tilt 0.5236
/// with `FUN_1401cef80`'s y scale 1.3333 / tan(fov / 2), against a
/// 1000-unit margin. Off, both aspect hooks write 16/9, the aspect of the
/// fit rect the menu is then boxed to.
///
/// The full-screen canvas is `span = 1920 + 2s` units wide from the screen's
/// left edge (`s` = the fit-rect x in canvas units), so a canvas unit keeps
/// its size: R+0x644e8, which the textured and colour converters
/// (`FUN_140019cb0`, `FUN_14001ad60`) read at each call, is scaled by
/// `span / 1920` while it is open. The reticle is drawn on it: the wrapper
/// hook gives the map's projections the rect `{0, 0, span, 1080}`, and the
/// reticle's 1920 becomes `span`, so its right-hand line ends at the
/// screen's edge. Outside the scope the same hook gives the rect
/// `{-s, 0, 1920 + s, 1080}`, which puts the name bubble, drawn in the fit
/// rect, over its icon. The rect is the wrapper's own stack copy.
///
/// `FUN_1401dbe50` is detoured and acts only inside the detoured
/// `FUN_140313590`: a rect touching a canvas edge is drawn on the
/// full-screen canvas with that side at the screen's edge and the other side
/// where it was (`x + s`), so the bands span the screen and each strip runs
/// from its panel to the nearer screen edge with its feather unchanged.
///
/// The pointer stays in the fit rect, where canvas x is pixel `o + x fit_w /
/// 1920`; its NDC in the full-screen view is `(x - 960) / 960 * fit_w / W`,
/// so the pick hook passes `960 + (x - 960) fit_w / W`. The chrome's hit
/// rects are in fit-rect canvas units and still match what is drawn there.
///
/// Each close goes in before its open, and the scope opens only once every
/// hook is in.
pub fn widen(module: &ModuleInfo) -> bool {
    const ASPECT_SIG: &str =
        "66 0F 6E 15 ?? ?? ?? ??    0F 5B D2    66 0F 6E 05 ?? ?? ?? ??    0F 5B C0    F3 0F 5E D0    F3 0F 10 0D";
    const HEIGHT_LOAD: usize = 11;
    const AFTER_DIVIDE: usize = 26;
    const PAGE_BODY_SIG: &str = "48 8B C4    55    53    56    57    41 54    41 55    41 56    41 57    \
         48 8D A8 88 FB FF FF    48 81 EC 48 05 00 00";
    const PAGE_BODY_SIZE: usize = 0x1700;
    const BODIES_SIG: &str = "41 8B 87 B0 73 2C 00    48 8B CF    89 45 A4    E8 ?? ?? ?? ??    48 8B CF    \
         E8 ?? ?? ?? ??    45 33 C9    C7 44 24 20 00 00 00 00    49 8B CE";
    const BODIES_CLOSE: usize = 29;
    const PROJECT_SIG: &str =
        "33 C0    89 44 24 30    48 89 44 24 28    48 89 5C 24 20    F3 0F 11 4C 24 4C    E8";
    const PROJECT_HOOK: usize = 16;
    const RECT_LEFT: usize = 0x40;
    const RECT_RIGHT: usize = 0x48;
    const RETICLE_SIG: &str = "C6 44 24 30 FF    F3 0F 10 35 ?? ?? ?? ??    48 8D 8D E8 02 00 00    0F 28 CE";
    const RETICLE_HOOK: usize = 13;
    const PICK_SIG: &str = "48 8B C4    55    48 8D 68 A8    48 81 EC 50 01 00 00    48 C7 45 B0 FE FF FF FF    \
         48 89 58 08    48 89 78 10    0F 29 70 E8";
    const DRAW_SIG: &str =
        "48 8B C4    55    56    57    41 56    41 57    48 8D A8 38 FF FF FF    48 81 EC A0 01 00 00    8B 51 0C";
    const SOFT_RECT_SIG: &str = "48 89 5C 24 08    48 89 74 24 10    48 89 7C 24 18    4C 89 64 24 20    55    \
         41 56    41 57    48 8D AC 24 30 FE FF FF    48 81 EC D0 02 00 00    45 33 D2    0F 28 E3    0F 28 EA";

    let tag = "warp_menu";
    let site = |signature, offset| find(module, &SignatureHook { tag, signature, offset });
    let aspects = pattern_scan_all(module.address, ASPECT_SIG);
    if aspects.len() != 2 {
        log_error(&format!("{tag}: expected 2 perspective sites, found {}", aspects.len()));
        return false;
    }
    if !aspects.iter().all(|&at| {
        hook_at(module, tag, at + AFTER_DIVIDE, |ctx| {
            if !WIDE.load(Relaxed) {
                ctx.xmm2.f32()[0] = 16.0 / 9.0;
            }
        })
    }) {
        return false;
    }
    let (Some(page_body), Some(bodies), Some(project), Some(reticle), Some(pick), Some(draw_at), Some(soft_rect_at)) = (
        site(PAGE_BODY_SIG, 0),
        site(BODIES_SIG, 0),
        site(PROJECT_SIG, PROJECT_HOOK),
        site(RETICLE_SIG, RETICLE_HOOK),
        site(PICK_SIG, 0),
        site(DRAW_SIG, 0),
        site(SOFT_RECT_SIG, 0),
    ) else {
        return false;
    };
    // The site inside the page body is the one that loads the output size.
    let Some(&output) = aspects.iter().find(|&&at| (page_body..page_body + PAGE_BODY_SIZE).contains(&at)) else {
        log_error(&format!("{tag}: no perspective site in the page body"));
        return false;
    };
    OUTPUT_WIDTH.store(rip_target(output, 4, 8), Relaxed);
    OUTPUT_HEIGHT.store(rip_target(output + HEIGHT_LOAD, 4, 8), Relaxed);

    let hooks = hook_at(module, tag, project, |ctx| {
        let menu = MENU.load(Relaxed);
        let projection = ctx.r9 as usize;
        if menu == 0 || (projection != menu + WORLD_PROJECTION && projection != menu + PAGE_PROJECTION) {
            return;
        }
        let Layout { side, span, .. } = Layout::current();
        let (left, right) = if SCOPE.load(Relaxed) { (0.0, span) } else { (-side, 1920.0 + side) };
        unsafe {
            write(ctx.rsp as usize + RECT_LEFT, left);
            write(ctx.rsp as usize + RECT_RIGHT, right);
        }
    }) && hook_at(module, tag, reticle, |ctx| {
        if SCOPE.load(Relaxed) {
            ctx.xmm6.f32()[0] = Layout::current().span;
        }
    }) && hook_at(module, tag, pick, |ctx| {
        if WIDE.load(Relaxed) {
            let x = ctx.xmm1.f32()[0];
            ctx.xmm1.f32()[0] = Layout::current().pick_x(x);
        }
    }) && hook_at(module, tag, bodies + BODIES_CLOSE, |_| close())
        && hook_at(module, tag, bodies, |ctx| {
            if MENU.load(Relaxed) != 0 {
                RENDERER.store(ctx.r14 as usize, Relaxed);
                open();
            }
        });
    if !hooks {
        return false;
    }
    let Some(original) = detour_at(module, tag, soft_rect_at, soft_rect as *const u8) else {
        return false;
    };
    let _ = SOFT_RECT.set(unsafe { std::mem::transmute::<usize, SoftRectFn>(original) });
    let Some(original) = detour_at(module, tag, draw_at, draw as *const u8) else {
        return false;
    };
    let _ = DRAW.set(unsafe { std::mem::transmute::<usize, DrawFn>(original) });
    WIDE.store(true, Relaxed);
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_screen_canvas_matches_the_fit_rect_canvas() {
        for (w, h) in [(7680, 2160), (5120, 1440), (3440, 1440)] {
            let layout = Layout::of(w, h);
            let (fit_x, _, fit_w, _) = layout.region;
            // A fit-rect canvas x and its full-screen canvas x are the same pixel.
            let pixel = |x: f32| fit_x as f32 + x * fit_w as f32 / 1920.0;
            let wide_pixel = |x: f32| x * w as f32 / layout.span;
            for x in [0.0, 526.0, 960.0, 1920.0] {
                assert!((wide_pixel(x + layout.side) - pixel(x)).abs() < 0.01);
                // The pick's NDC is the pointer's pixel in the full-screen view.
                let ndc = (layout.pick_x(x) - 960.0) / 960.0;
                assert!((ndc - (pixel(x) / (w as f32 / 2.0) - 1.0)).abs() < 1e-4);
            }
            assert_eq!(layout.strip_x(0.0, 1920.0), Some((0.0, layout.span)));
            assert_eq!(layout.strip_x(0.0, 526.0), Some((0.0, 526.0 + layout.side)));
            assert_eq!(layout.strip_x(1300.0, 1920.0), Some((1300.0 + layout.side, layout.span)));
            assert_eq!(layout.strip_x(500.0, 900.0), None);
        }
        assert_eq!(Layout::of(7680, 2160).span, 3840.0);
    }
}
