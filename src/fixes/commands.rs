//! The one engine function the fixes call: the render-command recorder.
//!
//! # How it was found
//!
//! The game's viewport setter `FUN_1403a5570(renderer, l, t, r, b)` stores the
//! rect in the renderer and then records the command:
//!
//! ```text
//! MOV  [RCX+0x64498],EAX   ; viewport width  (divisor in the 2D NDC conversion)
//! ...
//! MOV  EDX,0xd             ; command type: viewport
//! MOV  [RCX+0x6449c],EAX   ; viewport height (divisor in the 2D NDC conversion)
//! LEA  R8D,[RDX+0x3]       ; payload size 0x10
//! CALL FUN_140012180       ; record(renderer, type, size, &{l, t, r, b})
//! ```
//!
//! On replay, type 0xd is `RSSetScissorRects` + `RSSetViewports({l, t, r-l,
//! b-t, 0, 1})`.
//!
//! # Why the recorder and not the setter
//!
//! The setter's width/height stores change the divisor in the 2D conversion
//! (`x * (1920/output_w) / (+0x64498 / 2) - 1`) for everything recorded after
//! it. The recorder only appends the entry: for type 0xd it has no side
//! effects, and `FUN_140012280` copies the payload into the list's own arena,
//! so a stack payload is fine.
//!
//! # Screen size
//!
//! The viewports, fit rects and canvas widths the fixes record, and the h/w
//! of [`crate::fixes::hud::fill_fit_rect`], are computed once, at start-up,
//! from the configured resolution that
//! [`crate::fixes::resolution::force_resolution`] makes the game use. The
//! game can change its back buffer and fit rect later (the Resolution option,
//! `FUN_1400ca5b0` calling `FUN_1401b2d60`; resizing or maximising the
//! window), and these do not follow: the config sets the resolution, and a
//! change to it takes a restart.

use std::sync::OnceLock;

use grapnel::Context;

use crate::utils::{ModuleInfo, SignatureHook, find, hook_at, log, read, rip_target, write};

/// R+0x644e8, f32: canvas units per back-buffer pixel, the x divisor of the
/// 2D converters.
pub const CANVAS_SCALE: usize = 0x644e8;

/// CGlobal+0x172178: the game object, CGame.
pub const CGAME: usize = 0x172178;
/// R+0x172168: the same CGame pointer, reached from the renderer R
/// (CGlobal+0x10).
pub const R_CGAME: usize = 0x172168;
/// CGame+0x251bf8: the game manager, GameMain.
pub const GAME_MAIN: usize = 0x251bf8;
/// GameMain+0x1e00: back to CGame.
pub const GM_CGAME: usize = 0x1e00;
/// CGame+0x2c7100, i32: 1 while the full-screen map is open.
pub const MAP_MODE: usize = 0x2c7100;

/// `FUN_140012180(renderer, type, size, payload)`.
type RecordCommandFn = unsafe extern "system" fn(renderer: usize, kind: i32, size: u32, payload: *const i32);

static RECORD_COMMAND: OnceLock<RecordCommandFn> = OnceLock::new();

/// Resolves the recorder from the `CALL rel32` at the end of the viewport
/// setter. The recorder's own prologue is too generic to sign; the setter's
/// tail (type 0xd, the height store, size `0xd + 3`) is unique.
pub fn init(module: &ModuleInfo) -> bool {
    const RECORDER_CALL_SIG: &str = "BA 0D 00 00 00    89 81 ?? ?? ?? ??    44 8D 42 03    E8 ?? ?? ?? ??";
    const CALL_OFFSET: usize = 15;

    let Some(hit) = find(module, &SignatureHook { tag: "commands", signature: RECORDER_CALL_SIG, offset: 0 }) else {
        return false;
    };
    let recorder = rip_target(hit + CALL_OFFSET, 1, 5);
    let _ = RECORD_COMMAND.set(unsafe { std::mem::transmute::<usize, RecordCommandFn>(recorder) });
    log(&format!("commands: recorder @ {}+{:x}", module.name, module.rva(recorder)));
    true
}

/// The renderer of the game object (CGame): its +0x28, which DRAW_GAME2D
/// (`FUN_14028d8e0`) loads as `MOV RCX,[RCX+0x28]`.
pub fn game_renderer(game: usize) -> usize {
    unsafe { read(game + 0x28) }
}

/// Records a viewport command for `(x, y, w, h)` into `renderer`'s command list.
pub fn record_viewport(renderer: usize, x: i32, y: i32, w: i32, h: i32) {
    record(renderer, 0xd, &[x, y, x + w, y + h]);
}

/// Records a command of type `kind` with `payload`, copied, into `renderer`'s
/// command list.
pub fn record(renderer: usize, kind: i32, payload: &[i32]) {
    let Some(record) = RECORD_COMMAND.get() else { return };
    unsafe { record(renderer, kind, size_of_val(payload) as u32, payload.as_ptr()) };
}

/// The width `s` of one side area in canvas units: the fit-rect x, scaled
/// like the fit rect maps the canvas.
pub fn side_canvas(region: (i32, i32, i32, i32)) -> f32 {
    let (x, _, fit_w, _) = region;
    x as f32 * 1920.0 / fit_w as f32
}

/// Opens a canvas `span` units wide on the viewport `view`: records the
/// viewport and scales R+0x644e8 by `span / 1920`, so that the textured and
/// colour converters (`FUN_140019cb0`, `FUN_14001ad60`), which compute
/// `x * (1 / R[+0x644e8]) / (R[+0x64498] / 2) - 1` at each call, map x to
/// `2x / span - 1` on it. Returns R+0x644e8 as it was, for
/// [`close_wide_canvas`].
pub fn open_wide_canvas(renderer: usize, view: (i32, i32, i32, i32), span: f32) -> f32 {
    let (x, y, w, h) = view;
    record_viewport(renderer, x, y, w, h);
    let scale = unsafe { read::<f32>(renderer + CANVAS_SCALE) };
    unsafe { write(renderer + CANVAS_SCALE, scale * span / 1920.0) };
    scale
}

/// Closes a canvas [`open_wide_canvas`] opened: records the fit rect `region`
/// and puts R+0x644e8 back to `saved`.
pub fn close_wide_canvas(renderer: usize, region: (i32, i32, i32, i32), saved: f32) {
    let (x, y, w, h) = region;
    record_viewport(renderer, x, y, w, h);
    unsafe { write(renderer + CANVAS_SCALE, saved) };
}

/// Draws whatever the game records between `before` and `after` with a
/// full-screen viewport, then records the fit rect back.
///
/// Every 2D call records its own draw command in order, and 2D vertices are
/// converted relative to the viewport active at replay, so a full-canvas draw
/// between the two spans the screen. The fit-rect hook goes in first, so a
/// failed install never leaves the 2D pass full-screen.
pub fn full_screen_between(
    module: &ModuleInfo,
    tag: &str,
    before: usize,
    after: usize,
    renderer: fn(&Context) -> usize,
    screen: (i32, i32),
    region: (i32, i32, i32, i32),
) -> bool {
    let (w, h) = screen;
    let (x, y, rw, rh) = region;
    hook_at(module, tag, after, move |ctx| record_viewport(renderer(ctx), x, y, rw, rh))
        && hook_at(module, tag, before, move |ctx| record_viewport(renderer(ctx), 0, 0, w, h))
}
