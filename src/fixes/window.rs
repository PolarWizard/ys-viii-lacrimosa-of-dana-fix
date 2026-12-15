//! The game window.

use std::sync::OnceLock;
#[cfg(feature = "dev-keys")]
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

use windows::Win32::System::Threading::GetCurrentProcessId;
#[cfg(feature = "dev-keys")]
use windows::Win32::UI::Input::KeyboardAndMouse::GetAsyncKeyState;
use windows::Win32::UI::Input::KeyboardAndMouse::VIRTUAL_KEY;
use windows::Win32::UI::WindowsAndMessaging::{GetForegroundWindow, GetWindowThreadProcessId};

use crate::utils::{ModuleInfo, SignatureHook, detour_at, find, hook_at, hook_import, log, write_code};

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

    let tag = "window (background pause)";
    let Some(store) = find(module, &SignatureHook { tag, signature: ACTIVATE_STORE_SIG, offset: 0 }) else {
        return false;
    };
    write_code(store, &[0x90; 4]);
    log(&format!("{tag}: WM_ACTIVATEAPP store removed @ {}+{:x}", module.name, module.rva(store)));
    true
}

/// Whether the foreground window belongs to this process.
pub fn game_in_front() -> bool {
    if cfg!(feature = "autotest") {
        return true;
    }
    let mut pid = 0;
    unsafe { GetWindowThreadProcessId(GetForegroundWindow(), Some(&mut pid)) };
    pid == unsafe { GetCurrentProcessId() }
}

/// A developer hotkey and its edge trigger. The keys, and the A/B switches
/// on them, exist only in builds with the `dev-keys` feature.
#[cfg(feature = "dev-keys")]
pub struct DevKey {
    key: VIRTUAL_KEY,
    down: AtomicBool,
}

#[cfg(feature = "dev-keys")]
impl DevKey {
    pub const fn new(key: VIRTUAL_KEY) -> Self {
        Self { key, down: AtomicBool::new(false) }
    }

    /// Whether the key went down since the last call, with the game window
    /// in front. Call it once a frame.
    pub fn pressed(&self) -> bool {
        let down = unsafe { GetAsyncKeyState(i32::from(self.key.0)) } as u16 & 0x8000 != 0;
        #[cfg(feature = "autotest")]
        let down = down || super::autotest::key_down(i32::from(self.key.0));
        let was_down = self.down.swap(down, Relaxed);
        down && !was_down && game_in_front()
    }
}

/// An on/off state that starts as `DEFAULT` and that a developer hotkey
/// flips. Builds without the `dev-keys` feature have neither the key nor the
/// state: there `on` is the constant `DEFAULT`, so the code the other state
/// selects is not compiled in.
pub struct DevSwitch<const DEFAULT: bool> {
    #[cfg(feature = "dev-keys")]
    on: AtomicBool,
    #[cfg(feature = "dev-keys")]
    key: DevKey,
}

impl<const DEFAULT: bool> DevSwitch<DEFAULT> {
    #[cfg(feature = "dev-keys")]
    pub const fn new(key: VIRTUAL_KEY) -> Self {
        Self { on: AtomicBool::new(DEFAULT), key: DevKey::new(key) }
    }

    #[cfg(not(feature = "dev-keys"))]
    pub const fn new(_key: VIRTUAL_KEY) -> Self {
        Self {}
    }

    pub fn on(&self) -> bool {
        #[cfg(feature = "dev-keys")]
        return self.on.load(Relaxed);
        #[cfg(not(feature = "dev-keys"))]
        DEFAULT
    }

    #[cfg(feature = "dev-keys")]
    pub fn set(&self, on: bool) {
        self.on.store(on, Relaxed);
    }

    /// Flips the state if the key went down since the last call; the new
    /// state then. Call it once a frame.
    #[cfg(feature = "dev-keys")]
    pub fn poll(&self) -> Option<bool> {
        self.key.pressed().then(|| !self.on.fetch_xor(true, Relaxed))
    }
}

/// The game's pad merger, `Input_ReadPad(input, n)`.
type ReadPadFn = unsafe extern "system" fn(usize, i32) -> u64;

static READ_PAD: OnceLock<ReadPadFn> = OnceLock::new();

/// Reads nothing from the pad merger while another application is in front.
unsafe extern "system" fn read_pad(input: usize, n: i32) -> u64 {
    if !game_in_front() {
        return 0;
    }
    let read = unsafe { READ_PAD.get().unwrap()(input, n) };
    #[cfg(feature = "autotest")]
    let read = if n == 0 { read | u64::from(super::autotest::buttons()) } else { read };
    read
}

/// `GetKeyState` and `GetAsyncKeyState`.
type KeyStateFn = unsafe extern "system" fn(i32) -> i16;

static GET_KEY_STATE: OnceLock<KeyStateFn> = OnceLock::new();
static GET_ASYNC_KEY_STATE: OnceLock<KeyStateFn> = OnceLock::new();

/// Reports every key and mouse button up while another application is in front.
unsafe extern "system" fn get_key_state(key: i32) -> i16 {
    #[cfg(feature = "autotest")]
    if super::autotest::key_down(key) {
        return i16::MIN;
    }
    if !game_in_front() {
        return 0;
    }
    unsafe { GET_KEY_STATE.get().unwrap()(key) }
}

/// Reports every key and mouse button up while another application is in front.
unsafe extern "system" fn get_async_key_state(key: i32) -> i16 {
    #[cfg(feature = "autotest")]
    if super::autotest::key_down(key) {
        return i16::MIN;
    }
    if !game_in_front() {
        return 0;
    }
    unsafe { GET_ASYNC_KEY_STATE.get().unwrap()(key) }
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
/// The rest of the keyboard and the mouse buttons bypass DirectInput: the game
/// calls `GetKeyState` from 186 sites (keyboard movement in `FUN_1400ca070`,
/// camera keys in `FUN_140203860`, menus, the Flash UI's key natives such as
/// Esc in `FUN_1400e02c0`, the map, fishing, the save dialog) and
/// `GetAsyncKeyState` from 7 (F7, F10, Ctrl, Right Ctrl, Shift, the \ key), all
/// through its import table.
///
/// # Why it works
///
/// While the foreground window belongs to another process, the detoured
/// merger returns 0 for every n, as the vanilla gate does for an inactive
/// window, the edge read's buffer is cleared after the read, and the
/// imported `GetKeyState` and `GetAsyncKeyState` report every key up, so
/// every key reads as released and no press edges form. Only the game's own
/// calls go through its import table, so other modules in the process are
/// unaffected. Coming back to the game, the next frame's reads are used as
/// before.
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
    let (key_state, async_key_state) = (get_key_state as KeyStateFn, get_async_key_state as KeyStateFn);
    if !hook_import(module, tag, "USER32.dll", "GetKeyState", key_state, &GET_KEY_STATE)
        || !hook_import(module, tag, "USER32.dll", "GetAsyncKeyState", async_key_state, &GET_ASYNC_KEY_STATE)
    {
        return false;
    }
    hook_at(module, tag, edges, |ctx| {
        if !game_in_front() {
            unsafe { std::ptr::write_bytes((ctx.rbx as usize + KEYS) as *mut u8, 0, 0x100) };
        }
    })
}

static ASYNC_KEY_STATE_NEXT: OnceLock<KeyStateFn> = OnceLock::new();

/// Whether the game polls `key` only as a leftover debug key: F7
/// (`VK_F7`), Right Ctrl (`VK_RCONTROL`) or `\` (`VK_OEM_5`).
fn debug_key(key: i32) -> bool {
    matches!(key, 0x76 | 0xA3 | 0xDC)
}

/// Reports the game's leftover debug keys up and passes every other key on.
unsafe extern "system" fn get_async_key_state_no_debug(key: i32) -> i16 {
    if debug_key(key) {
        return 0;
    }
    unsafe { ASYNC_KEY_STATE_NEXT.get().unwrap()(key) }
}

/// Turns off three debug keys left in the game: F7 no longer replaces the
/// scene with the raw HBAO+ buffer, `\` no longer fakes a touch pinch, and
/// holding Right Ctrl no longer stops the recovery from a fall out of
/// bounds.
///
/// # How it was found
///
/// A byte scan of `.text` for RIP-relative references to the
/// `GetAsyncKeyState` import slot finds 7 calls, each with a constant key,
/// plus one jump thunk that nothing calls:
///
/// ```text
/// 0x140017895  F7         FUN_1400175e0, the HBAO+ pass: any bit set and
///                         CMOVNZ at 0x1400178bd sets the output blend mode
///                         to 0 (GFSDK_SSAO_OVERWRITE_RGB) instead of 1
///                         (MULTIPLY_RGB), so the AO term replaces the scene
/// 0x1401d3ad8  \          FUN_1401d37c0, the touch emulation: \ held starts
/// 0x1401d3cfd  \          a two-finger pinch about the screen centre
/// 0x1401d3d13  Shift      (pinch state 1); Shift reverses its direction
/// 0x1402cfc05  Right Ctrl FUN_1402cf580, the fall recovery: held, the JNZ
///                         at 0x1402cfc13 skips the void-out check
/// 0x14030fc6c  Ctrl       FUN_14030f290, the warp map: resets the camera
/// 0x14028a4c0  F10        FUN_140288610: in co-op, swaps player 2's pad slot
/// ```
///
/// No key binding goes through `GetAsyncKeyState`: those 7 calls are all
/// the game makes.
///
/// # Why it works
///
/// A second hook on the same import slot, in front of whatever the slot
/// pointed to, returns 0 (up, and not pressed since the last call) for
/// `VK_F7`, `VK_RCONTROL` and `VK_OEM_5`, and passes every other key on. The
/// HBAO+ blend then stays multiply, the touch emulation never starts a pinch
/// and ends one in progress (state 3), and the fall recovery runs as it does
/// with the key up. Shift, Ctrl (`VK_CONTROL`, either Ctrl key) and F10 still
/// read the keyboard. A key binding to any of the three keys keeps working,
/// because no binding reads `GetAsyncKeyState`. Only the game's own calls use
/// its import slot, so other modules in the process are unaffected. Nothing
/// here depends on the aspect ratio.
pub fn ignore_debug_keys(module: &ModuleInfo) -> bool {
    let hook = get_async_key_state_no_debug as KeyStateFn;
    hook_import(module, "window (debug keys)", "USER32.dll", "GetAsyncKeyState", hook, &ASYNC_KEY_STATE_NEXT)
}
