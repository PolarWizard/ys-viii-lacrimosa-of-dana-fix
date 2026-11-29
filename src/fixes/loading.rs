//! Loading screens.

use crate::fixes::commands;
use crate::utils::{ModuleInfo, SignatureHook, inject_hook};

/// Draws the loading screen across the whole screen: the last frame,
/// captured in full by [`crate::fixes::scene::capture_full_screen`], shown 1:1
/// as it darkens to black or fades to white.
///
/// # How it was found
///
/// A zone change starts a loading screen: `FUN_140026b50` captures the screen
/// into its own buffer (R+0x648e0, texture `_lcstex` R+0x648e8) and starts a
/// worker thread that calls `FUN_140026610` every 5 ms while the main thread
/// loads. Each call binds the screen and draws the capture as a 1920x1080
/// sprite, darkened over 15 frames (or overlaid with a white rect fading in,
/// in the white-transition mode), then presents. The loading icon and tips
/// follow in a second block with a bind of their own. RBX holds the renderer:
///
/// ```text
/// MOV  RCX,RBX
/// LEA  EDX,[RSI+0x19]          ; op 0x19: bind the screen
/// CALL FUN_14002d430
///                              <- hook
/// LEA  EDX,[RSI+0x7]           ; op 7, then op 0 (4), then the sprite
/// ```
///
/// # Why it works
///
/// A viewport command recorded right after the bind is the first command
/// after it, so the bind takes the full-target branch and the command sets
/// `(0, 0, w, h)`: the capture and the white rect span the screen, and the
/// capture maps back 1:1. The block ends there; the icon and tips block binds
/// again and resolves to the fit rect as before.
pub fn widen_loading_screen(module: &ModuleInfo, w: i32, h: i32) -> bool {
    const SCREEN_BIND_SIG: &str = "33 F6    45 33 C9    45 33 C0    89 74 24 20    48 8B CB    8D 56 19    E8 ?? ?? ?? ??    \
         45 33 C9    89 74 24 20    45 33 C0    8D 56 07";
    const AFTER_BIND: usize = 23;

    let sig = SignatureHook { tag: "loading", signature: SCREEN_BIND_SIG, offset: AFTER_BIND };
    inject_hook(true, module, &sig, move |ctx| {
        commands::record_viewport(ctx.rbx as usize, 0, 0, w, h);
    })
}
