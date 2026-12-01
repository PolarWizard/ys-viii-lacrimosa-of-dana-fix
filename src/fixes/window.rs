//! The game window.

use windows::Win32::System::Threading::GetCurrentProcessId;
use windows::Win32::UI::WindowsAndMessaging::{GetForegroundWindow, GetWindowThreadProcessId};

use crate::utils::{ModuleInfo, SignatureHook, find, hook_at, log, log_error, pattern_scan, write_code};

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
/// minimising still does. [`ignore_keyboard_unfocused`] keeps keys typed in
/// other windows out of the game.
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

/// Whether the foreground window belongs to this process.
fn game_in_front() -> bool {
    let mut pid = 0;
    unsafe { GetWindowThreadProcessId(GetForegroundWindow(), Some(&mut pid)) };
    pid == unsafe { GetCurrentProcessId() }
}

/// Ignores the keyboard while another application's window is in front, so
/// typing elsewhere does not play the game in the background.
///
/// # How it was found
///
/// The DirectInput keyboard (created on GUID_SysKeyboard in `FUN_140028010`,
/// device at input+0x7b0) is read twice per frame, each time into a 256-byte
/// buffer:
///
/// ```text
/// FUN_14001eb40 (key bindings, resolved by FUN_140012740):
///   CALL [RAX+0x48]            ; GetDeviceState(0x100, local buffer)
///                              <- hook 1: EAX = failure when not in front
///   TEST EAX,EAX
///   JZ   use_buffer
///   ...  memset(buffer, 0, 0x100)
///
/// FUN_140022660 (pressed-this-frame edges):
///   ...  copy input+0x48e to input+0x58e (previous frame)
///   CALL [RAX+0x48]            ; GetDeviceState(0x100, input+0x48e)
///                              <- hook 2: clear input+0x48e when not in front
///   LEA  RDX,[RBX+0x68e]       ; edges = current XOR previous
/// ```
///
/// The device asks for DISCL_FOREGROUND, yet both reads keep returning keys
/// in the background. The vanilla game never polls there: losing focus stops
/// its frame loop, which `keep_running_unfocused` removes.
///
/// # Why it works
///
/// While the foreground window belongs to another process, the first read
/// takes the game's own path for a lost keyboard (the buffer is cleared) and
/// the second buffer is cleared after the read, so every key reads as
/// released and no press edges form. Coming back to the game, the next
/// frame's reads are used as before.
pub fn ignore_keyboard_unfocused(module: &ModuleInfo) -> bool {
    const BINDINGS_READ_SIG: &str = "48 8B 8E B0 07 00 00    48 85 C9    74 ??    48 8B 01    4C 8D 45 80             41 BF 00 01 00 00    41 8B D7    FF 50 48    85 C0    74";
    const AFTER_BINDINGS_READ: usize = 31;
    const EDGES_READ_SIG: &str = "FF 50 48    48 8D 93 8E 06 00 00    41 BB 00 01 00 00";
    const AFTER_EDGES_READ: usize = 3;
    const KEYS: usize = 0x48e;

    let tag = "window (background keyboard)";
    let (Some(bindings), Some(edges)) = (
        find(module, &SignatureHook { tag, signature: BINDINGS_READ_SIG, offset: AFTER_BINDINGS_READ }),
        find(module, &SignatureHook { tag, signature: EDGES_READ_SIG, offset: AFTER_EDGES_READ }),
    ) else {
        return false;
    };
    hook_at(module, tag, bindings, |ctx| {
        if !game_in_front() {
            ctx.rax = 1;
        }
    }) && hook_at(module, tag, edges, |ctx| {
        if !game_in_front() {
            unsafe { std::ptr::write_bytes((ctx.rbx as usize + KEYS) as *mut u8, 0, 0x100) };
        }
    })
}
