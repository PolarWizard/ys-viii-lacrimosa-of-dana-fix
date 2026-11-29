//! The game window.

use crate::utils::{ModuleInfo, log, log_error, pattern_scan, write_code};

/// Keeps the game running and audible while its window is in the background.
///
/// # How it was found
///
/// The window procedure `FUN_14000f8e0` keeps an "application active" flag at
/// CWindow+0x10 (`DAT_14068e100`). WM_SIZE sets it to wParam != SIZE_MINIMIZED,
/// and WM_ACTIVATEAPP stores the activation wParam:
///
/// ```text
/// MOV  dword ptr [RCX+0x10],R15D   ; WM_ACTIVATEAPP: flag = wParam  <- NOP
/// CALL <PC-system getter>
/// MOV  RBX,RAX
/// CMP  byte ptr [RAX+0x61],0x0
/// ```
///
/// Its readers make up the background pause: the frame wait `FUN_1400272b0`
/// pumps messages and `Sleep(1)`s until the flag is set again (no update, no
/// draw); `FUN_14040a0b0` turns it into the system pause that `FUN_140288610`
/// maps to the PAUSE overlay (GameMain+0x185768 |= 0x20); `FUN_14041f9d0` and
/// `FUN_14041e7b0` fade the master volume towards 0; and the XInput read
/// `FUN_14001eb40` returns no buttons.
///
/// # Why it works
///
/// Without the WM_ACTIVATEAPP store the flag only follows WM_SIZE, so losing
/// focus no longer pauses, fades the sound or blocks the pad, while
/// minimising still does. Keyboard and mouse input stays with the window:
/// keys come from `GetKeyboardState`/`GetKeyState` (this thread's message
/// queue) and the mouse from window messages.
pub fn keep_running_unfocused(module: &ModuleInfo) -> bool {
    const ACTIVATE_STORE_SIG: &str = "44 89 79 10    E8 ?? ?? ?? ??    48 8B D8    80 78 61 00    0F 84";

    let Some(store) = pattern_scan(module.address, ACTIVATE_STORE_SIG) else {
        log_error("window: WM_ACTIVATEAPP store not found");
        return false;
    };
    write_code(store, &[0x90; 4]);
    log(&format!("window: background pause removed @ {}+{:x}", module.name, module.rva(store)));
    true
}
