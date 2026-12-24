//! The world map (the warp menu, menu type 1): its 3D map across the whole
//! screen, up to 4.3:1, its panels and text in the fit rect.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering::Relaxed};

use crate::fixes::commands;
use crate::utils::{ModuleInfo, SignatureHook, detour_at, find, hook_at, log_error, pattern_scan_all, write};

/// `FUN_140313590(menu)`: the world map's draw.
type DrawFn = unsafe extern "system" fn(usize);
/// `FUN_1401dbe50(texture manager, pattern, x0, y0, x1, y1, feather x,
/// feather y, colour, alpha)`: a flat or feathered rect in canvas units.
type SoftRectFn = unsafe extern "system" fn(usize, u32, f32, f32, f32, f32, f32, f32, u32, f32);

static DRAW: OnceLock<DrawFn> = OnceLock::new();
static SOFT_RECT: OnceLock<SoftRectFn> = OnceLock::new();
/// The output's layout, set before any hook goes in.
static LAYOUT: OnceLock<Layout> = OnceLock::new();

/// Whether every hook is in.
static INSTALLED: AtomicBool = AtomicBool::new(false);
/// The menu object while its draw runs, else 0.
static MENU: AtomicUsize = AtomicUsize::new(0);
/// The renderer R, noted when the map bodies are about to be drawn.
static RENDERER: AtomicUsize = AtomicUsize::new(0);
/// Whether the view's canvas is open.
static SCOPE: AtomicBool = AtomicBool::new(false);
/// R+0x644e8 as the open scope found it.
static SAVED_SCALE: AtomicU32 = AtomicU32::new(0);

/// The projections of the world view and of an area page, in the menu object.
const WORLD_PROJECTION: usize = 0x4a8;
const PAGE_PROJECTION: usize = 0x5e8;
/// The widest view the map is shown in: wider, the camera sees past the
/// backdrop planes.
const MAX_ASPECT: f32 = 4.3;

/// The view the map is shown in (the whole screen, or its centred 4.3:1 part
/// on a wider one), the fit rect, the width `side` between the view's edge
/// and the fit rect in canvas units, and the view's canvas width `span =
/// 1920 + 2 side`.
#[derive(Clone, Copy)]
struct Layout {
    view: (i32, i32, i32, i32),
    region: (i32, i32, i32, i32),
    side: f32,
    span: f32,
}

impl Layout {
    fn of(w: i32, h: i32) -> Self {
        let region = crate::hud_region(w, h);
        let view_x = (w - (h as f32 * MAX_ASPECT) as i32).max(0) / 2;
        // The fit rect's place inside the view.
        let side = commands::side_canvas((region.0 - view_x, region.1, region.2, region.3));
        Self { view: (view_x, 0, w - 2 * view_x, h), region, side, span: 1920.0 + 2.0 * side }
    }

    /// A fit-rect canvas x as the canvas x whose `(x - 960) / 960` is its
    /// NDC in the view.
    fn pick_x(self, x: f32) -> f32 {
        960.0 + (x - 960.0) * self.region.2 as f32 / self.view.2 as f32
    }

    /// The x range, on the view's canvas, of a rect that spans the fit-rect
    /// canvas from edge to edge (a band): the whole view. `None` for a
    /// narrower rect, which stays in the fit rect.
    fn band_x(self, x0: f32, x1: f32) -> Option<(f32, f32)> {
        (x0 <= 0.0 && x1 >= 1920.0).then_some((0.0, self.span))
    }
}

/// Opens the view's canvas: the view's viewport, and R+0x644e8 scaled so
/// that the 2D converters map `span` canvas units onto it.
fn open(layout: Layout) {
    let saved = commands::open_wide_canvas(RENDERER.load(Relaxed), layout.view, layout.span);
    SAVED_SCALE.store(saved.to_bits(), Relaxed);
    SCOPE.store(true, Relaxed);
}

/// Closes the view's canvas, if open: the fit rect and R+0x644e8 come back.
fn close(layout: Layout) {
    if SCOPE.swap(false, Relaxed) {
        let saved = f32::from_bits(SAVED_SCALE.load(Relaxed));
        commands::close_wide_canvas(RENDERER.load(Relaxed), layout.region, saved);
    }
}

/// Whether the world map spans the screen: every hook is in.
fn wide() -> bool {
    INSTALLED.load(Relaxed)
}

unsafe extern "system" fn draw(menu: usize) {
    MENU.store(menu, Relaxed);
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
    let layout = *LAYOUT.get().unwrap();
    let band = if MENU.load(Relaxed) != 0 && !SCOPE.load(Relaxed) { layout.band_x(x0, x1) } else { None };
    unsafe {
        match band {
            Some((left, right)) => {
                open(layout);
                original(textures, pattern, left, y0, right, y1, feather_x, feather_y, colour, alpha);
                close(layout);
            }
            None => original(textures, pattern, x0, y0, x1, y1, feather_x, feather_y, colour, alpha),
        }
    }
}

/// Writes `aspect()` over the aspect of both of the world map's perspectives,
/// at the two sites [`widen`] describes.
fn set_aspect(module: &ModuleInfo, tag: &str, aspect: impl Fn() -> f32 + Copy + Send + 'static) -> bool {
    const ASPECT_SIG: &str =
        "66 0F 6E 15 ?? ?? ?? ??    0F 5B D2    66 0F 6E 05 ?? ?? ?? ??    0F 5B C0    F3 0F 5E D0    F3 0F 10 0D";
    const AFTER_DIVIDE: usize = 26;

    let sites = pattern_scan_all(module.address, ASPECT_SIG);
    if sites.len() != 2 {
        log_error(&format!("{tag}: expected 2 perspective sites, found {}", sites.len()));
        return false;
    }
    sites.iter().all(|&at| hook_at(module, tag, at + AFTER_DIVIDE, move |ctx| ctx.xmm2.f32()[0] = aspect()))
}

/// Shows the world map's area page in its right proportions on a screen
/// narrower than 16:9.
///
/// # How it was found
///
/// The area page (`FUN_1403169d0`) divides the output width by the output
/// height for its perspective (`DAT_14068d034 / DAT_14068d038`, at
/// 0x140316d21), but the menu is drawn with the fit-rect viewport, which
/// `FUN_1401b3690` makes 16:9 on every output: `(int)(w * 0.5625)` tall and
/// centred on one narrower than 16:9. A 16:10 view in it is stretched by
/// (16/9) / (16/10) = 1.11 across, a 4:3 one by 1.33. The world view's site
/// (0x14030f463) divides the internal render size, which `FUN_1401b5910`
/// brings to 16:9 only when it is under 1.7678 or over 1.7878, so it is at
/// most 0.6% off.
///
/// # Why it works
///
/// Both sites get 16/9, the aspect of the rect the map is drawn in. The page
/// builds its projection once per draw and draws the picture, the grid, the
/// icons and the party's arrow through it. The reticle, the icon's name
/// bubble (through `FUN_1401ccbc0`) and the mouse pick (`FUN_14031c810`,
/// which inverts it) read the same matrix at menu+0x5e8, so they follow; the
/// canvas they count in already spans the fit rect.
pub fn keep_proportions(module: &ModuleInfo) -> bool {
    set_aspect(module, "menus (world map proportions)", || 16.0 / 9.0)
}

/// Shows the world map's 3D map across the whole screen, so that a wider
/// screen sees more of the island at the sides, and keeps its panels, text
/// and buttons in the fit rect. A screen wider than 4.3:1 shows the map in
/// its centred 4.3:1 part. Until every hook is in, the whole menu stays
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
/// Between the open and close hooks the viewport is the view: the whole
/// screen, or its centred 4.3:1 part on a wider one. The bodies, which draw
/// through their own matrices, fill it, and both aspect hooks write the
/// view's width / height, so the picture keeps its proportions and a wider
/// view shows more of the planes. The farthest point the camera sees to the
/// side of the target is in the world view at zoom 1.75 and tilt 0.5236:
/// with `FUN_1401cef80`'s y scale 1.3333 / tan(fov / 2) it is about 820
/// units out at 32:9, and the distance grows with the aspect, to about 990
/// units at 4.3:1, inside the planes' 1000-unit margin. Off, both aspect
/// hooks write 16/9, the aspect of the fit rect the menu is then boxed to.
///
/// The view's canvas is `span = 1920 + 2s` units wide from the view's left
/// edge (`s` = the distance from that edge to the fit rect, in canvas
/// units), so a canvas unit keeps its size: R+0x644e8, which the textured
/// and colour converters (`FUN_140019cb0`, `FUN_14001ad60`) read at each
/// call, is scaled by `span / 1920` while it is open. The reticle is drawn
/// on it: the wrapper hook gives the map's projections the rect `{0, 0,
/// span, 1080}`, and the reticle's 1920 becomes `span`, so its right-hand
/// line ends at the view's edge. Outside the scope the same hook gives the
/// rect `{-s, 0, 1920 + s, 1080}`, which puts the name bubble, drawn in the
/// fit rect, over its icon. The rect is the wrapper's own stack copy.
///
/// `FUN_1401dbe50` is detoured and acts only inside the detoured
/// `FUN_140313590`: a rect from canvas edge to canvas edge is drawn on the
/// view's canvas from edge to edge, so the bands span the view with their
/// feather unchanged. The strips touch one edge only and stay in the fit
/// rect with the rest of the chrome.
///
/// The pointer stays in the fit rect, where canvas x is pixel `o + x fit_w /
/// 1920`; the fit rect is centred in the view, so its NDC in the view is
/// `(x - 960) / 960 * fit_w / V`, with `V` the view's width, and the pick
/// hook passes `960 + (x - 960) fit_w / V`. The chrome's hit rects are in
/// fit-rect canvas units and still match what is drawn there.
///
/// Each close goes in before its open, and the scope opens only once every
/// hook is in.
pub fn widen(module: &ModuleInfo, w: i32, h: i32) -> bool {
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

    let tag = "menus (wide world map)";
    let layout = Layout::of(w, h);
    let _ = LAYOUT.set(layout);
    let aspect = layout.view.2 as f32 / h as f32;
    let site = |signature, offset| find(module, &SignatureHook { tag, signature, offset });
    if !set_aspect(module, tag, move || if wide() { aspect } else { 16.0 / 9.0 }) {
        return false;
    }
    let (Some(bodies), Some(project), Some(reticle), Some(pick), Some(draw_at), Some(soft_rect_at)) = (
        site(BODIES_SIG, 0),
        site(PROJECT_SIG, PROJECT_HOOK),
        site(RETICLE_SIG, RETICLE_HOOK),
        site(PICK_SIG, 0),
        site(DRAW_SIG, 0),
        site(SOFT_RECT_SIG, 0),
    ) else {
        return false;
    };
    let Layout { side, span, .. } = layout;
    let hooks = hook_at(module, tag, project, move |ctx| {
        let menu = MENU.load(Relaxed);
        let projection = ctx.r9 as usize;
        if menu == 0 || (projection != menu + WORLD_PROJECTION && projection != menu + PAGE_PROJECTION) {
            return;
        }
        let (left, right) = if SCOPE.load(Relaxed) { (0.0, span) } else { (-side, 1920.0 + side) };
        unsafe {
            write(ctx.rsp as usize + RECT_LEFT, left);
            write(ctx.rsp as usize + RECT_RIGHT, right);
        }
    }) && hook_at(module, tag, reticle, move |ctx| {
        if SCOPE.load(Relaxed) {
            ctx.xmm6.f32()[0] = span;
        }
    }) && hook_at(module, tag, pick, move |ctx| {
        if wide() {
            let x = ctx.xmm1.f32()[0];
            ctx.xmm1.f32()[0] = layout.pick_x(x);
        }
    }) && hook_at(module, tag, bodies + BODIES_CLOSE, move |_| close(layout))
        && hook_at(module, tag, bodies, move |ctx| {
            if MENU.load(Relaxed) != 0 {
                RENDERER.store(ctx.r14 as usize, Relaxed);
                open(layout);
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
    INSTALLED.store(true, Relaxed);
    true
}
