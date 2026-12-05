//! The game window.

use std::sync::OnceLock;

use windows::Win32::System::Threading::GetCurrentProcessId;
use windows::Win32::UI::WindowsAndMessaging::{GetForegroundWindow, GetWindowThreadProcessId};

use crate::utils::{ModuleInfo, SignatureHook, detour_at, find, hook_at, log, log_error, pattern_scan, write_code};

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
/// `FUN_14041e7b0` fade the master volume towards 0; and the pad merger
/// `FUN_14001eb40` returns no input.
///
/// # Why it works
///
/// Without the WM_ACTIVATEAPP store the flag only follows WM_SIZE, so losing
/// focus no longer pauses, fades the sound or blocks the pad, while
/// minimising still does. [`ignore_input_unfocused`] keeps keys and pads used
/// in other windows out of the game.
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

/// The game's pad merger, `Input_ReadPad(input, n)`.
type ReadPadFn = unsafe extern "system" fn(usize, i32) -> u64;

static READ_PAD: OnceLock<ReadPadFn> = OnceLock::new();

/// Reads nothing from the pad merger while another application is in front.
unsafe extern "system" fn read_pad(input: usize, n: i32) -> u64 {
    if !game_in_front() {
        return 0;
    }
    unsafe { READ_PAD.get().unwrap()(input, n) }
}

/// Ignores the keyboard, the pads and the mouse buttons while another
/// application's window is in front, so typing or using a controller
/// elsewhere does not play the game in the background.
///
/// # How it was found
///
/// Every button and stick the game acts on comes from one merger,
/// `FUN_14001eb40` (`Input_ReadPad(input, n)`: n = 0 returns the button bits
/// of the bound keys, the DirectInput pad, XInput and the mouse buttons;
/// n = 1..4 the stick axes). It opens with the game's own background gate:
///
/// ```text
/// CMP  dword ptr [RAX+0x64490],0x0
/// JNZ  read
/// CMP  dword ptr [DAT_1407057c0],0x0
/// JNZ  nothing
/// CMP  dword ptr [DAT_14068e100],0x0  ; application active flag
/// JNZ  read
/// nothing: XOR EAX,EAX / RET
/// ```
///
/// `keep_running_unfocused` keeps that flag set, so the gate stays open and
/// the merger keeps reading every device in the background. The press edges
/// of menus come from a second keyboard read in `FUN_140022660`:
///
/// ```text
/// ...  copy input+0x48e to input+0x58e (previous frame)
/// CALL [RAX+0x48]            ; GetDeviceState(0x100, input+0x48e)
///                            <- hook: clear input+0x48e when not in front
/// LEA  RDX,[RBX+0x68e]       ; edges = current XOR previous
/// ```
///
/// # Why it works
///
/// While the foreground window belongs to another process, the detoured
/// merger returns 0 for every n, as the vanilla gate does for an inactive
/// window, and the edge read's buffer is cleared after the read, so every
/// key reads as released and no press edges form. Coming back to the game,
/// the next frame's reads are used as before.
pub fn ignore_input_unfocused(module: &ModuleInfo) -> bool {
    const READ_PAD_SIG: &str = "89 54 24 10    55 56 57    48 8D AC 24 30 FF FF FF    48 81 EC D0 01 00 00    48 8B 05 ?? ?? ?? ??    8B FA    48 8B F1    83 B8 90 44 06 00";
    const EDGES_READ_SIG: &str = "FF 50 48    48 8D 93 8E 06 00 00    41 BB 00 01 00 00";
    const AFTER_EDGES_READ: usize = 3;
    const KEYS: usize = 0x48e;

    let tag = "window (background input)";
    let (Some(merger), Some(edges)) = (
        find(module, &SignatureHook { tag, signature: READ_PAD_SIG, offset: 0 }),
        find(module, &SignatureHook { tag, signature: EDGES_READ_SIG, offset: AFTER_EDGES_READ }),
    ) else {
        return false;
    };
    let Some(original) = detour_at(module, tag, merger, read_pad as *const u8) else {
        return false;
    };
    let _ = READ_PAD.set(unsafe { std::mem::transmute::<usize, ReadPadFn>(original) });
    hook_at(module, tag, edges, |ctx| {
        if !game_in_front() {
            unsafe { std::ptr::write_bytes((ctx.rbx as usize + KEYS) as *mut u8, 0, 0x100) };
        }
    })
}
