//! Cutscene effects drawn across the whole screen. They are full-canvas 2D,
//! which the 2D pass maps onto the fit rect (see [`crate::fixes`]), so each
//! one gets a full-screen viewport for its own draw and the fit rect back
//! right after it.

use crate::fixes::commands;
use crate::utils::{ModuleInfo, SignatureHook, find, hook_at};

/// The renderer of the game manager (GameMain) a cutscene draw runs on:
/// GameMain+0x1e00 is the game object, whose +0x28 is the renderer.
fn renderer_of(game_main: u64) -> usize {
    unsafe {
        let game = *((game_main as usize + 0x1e00) as *const usize);
        *((game + 0x28) as *const usize)
    }
}

/// Stretches the subtitle band, the dark gradient behind cutscene subtitles,
/// across the whole screen.
///
/// # How it was found
///
/// Cutscene scripts set `STOPFLAG_SUPERIMPOSE`, which ramps a factor at
/// GameMain+0x1857c0. `FUN_1402a82c0`, called from DRAW_GAME2D right after the
/// fade, draws the band while that factor is above 0: six colour vertices
/// spanning canvas x 0..1920, transparent at y 802, 65% black from y 898 down to
/// 1080, submitted in one `FUN_1401d9b50` call. RDI holds GameMain throughout.
///
/// ```text
/// CALL FUN_1401cc400           ; last vertex
/// XOR  R9D,R9D                 <- hook: full-screen viewport
/// ...
/// CALL FUN_1401d9b50           ; the band
/// LEA  RCX,[RDI+0x1c380]       <- hook: fit-rect viewport (also the skip target)
/// CALL FUN_1402806a0
/// ```
///
/// # Why it works
///
/// Every 2D call records its own draw command in order, and the 2D vertices are
/// converted relative to the viewport active at replay. Viewport commands
/// recorded on either side of the call make the band's 0..1920 span the
/// screen. The band is a vertical gradient, so the horizontal stretch does not
/// show. The second hook sits where the draw and its skip branch meet, so it
/// also runs on frames without a band, where re-recording the fit rect changes
/// nothing.
pub fn stretch_subtitle_band(module: &ModuleInfo, w: i32, h: i32, region: (i32, i32, i32, i32)) -> bool {
    const BAND_DRAW_SIG: &str = "45 33 C9    C7 44 24 30 00 00 00 00    C7 44 24 28 FF FF FF FF    48 8D 54 24 50    \
         48 8B CE    C7 44 24 20 01 00 00 00    45 8D 41 04    E8 ?? ?? ?? ??    48 8D 8F 80 C3 01 00";
    const AFTER_DRAW: usize = 44;

    let sig = SignatureHook { tag: "subtitle_band", signature: BAND_DRAW_SIG, offset: 0 };
    let Some(before) = find(module, &sig) else {
        return false;
    };
    let (x, y, rw, rh) = region;
    // The fit rect goes back in first, so a failed install never leaves the pass full-screen.
    hook_at(module, "subtitle_band (fit rect)", before + AFTER_DRAW, move |ctx| {
        commands::record_viewport(renderer_of(ctx.rdi), x, y, rw, rh);
    }) && hook_at(module, "subtitle_band (full screen)", before, move |ctx| {
        commands::record_viewport(renderer_of(ctx.rdi), 0, 0, w, h);
    })
}
