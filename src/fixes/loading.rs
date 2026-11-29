//! Loading screens.

use crate::utils::{ModuleInfo, SignatureHook, find, hook_at, rip_target};

/// `FUN_14002d430(renderer, op, a, b, c)`: records one system command.
type SystemCommandFn = unsafe extern "system" fn(renderer: usize, op: i32, a: i32, b: i32, c: i32) -> u64;

/// Clears the screen to black under the loading screen, so the side areas
/// show black bars instead of stale game frames.
///
/// # How it was found
///
/// A zone change starts a loading screen: `FUN_140026b50` captures the screen
/// into its own buffer (R+0x648e0, texture `_lcstex` R+0x648e8) and starts a
/// worker thread that calls `FUN_140026610` every 5 ms while the main thread
/// loads. Each call binds the screen and draws the capture as a 1920x1080
/// sprite, darkening it to black over 15 frames, then presents. RBX holds the
/// renderer:
///
/// ```text
/// MOV  RCX,RBX
/// LEA  EDX,[RSI+0x19]          ; op 0x19: bind the screen
/// CALL FUN_14002d430
///                              <- hook
/// LEA  EDX,[RSI+0x7]           ; op 7, then op 0 (4), then the sprite
/// ```
///
/// Nothing in that frame clears the screen, and the sprite resolves to the fit
/// rect, so the side areas keep whatever the two swap-chain screens last held:
/// the last two game frames, alternating on every present (the side areas
/// jitter). The game's own black bars (menus, movies) come from a clear,
/// `FUN_14002d430(renderer, 0x16, 0, 0, 1)`: op 0x16 replays as
/// `ClearRenderTargetView` with colour 0, and `c = 1` marks a game-area clear.
///
/// # Why it works
///
/// `ClearRenderTargetView` ignores the viewport, so recording that clear right
/// after the bind blacks out the whole screen each loading frame. As a
/// game-area clear it also resolves the bind to the fit rect, as the sprite
/// itself would, so the capture is drawn exactly as before.
pub fn black_bars(module: &ModuleInfo) -> bool {
    const SCREEN_BIND_SIG: &str = "33 F6    45 33 C9    45 33 C0    89 74 24 20    48 8B CB    8D 56 19    E8 ?? ?? ?? ??    \
         45 33 C9    89 74 24 20    45 33 C0    8D 56 07";
    const BIND_CALL: usize = 18;
    const AFTER_BIND: usize = 23;
    const CLEAR: i32 = 0x16;

    let sig = SignatureHook { tag: "loading (black bars)", signature: SCREEN_BIND_SIG, offset: 0 };
    let Some(hit) = find(module, &sig) else {
        return false;
    };
    let record = rip_target(hit + BIND_CALL, 1, 5);
    let record = unsafe { std::mem::transmute::<usize, SystemCommandFn>(record) };
    hook_at(module, sig.tag, hit + AFTER_BIND, move |ctx| unsafe {
        record(ctx.rbx as usize, CLEAR, 0, 0, 1);
    })
}
