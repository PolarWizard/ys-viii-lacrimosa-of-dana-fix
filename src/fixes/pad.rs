//! XInput and DirectInput controllers.

use std::ffi::c_void;
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use crate::fixes::window::game_in_front;
use crate::utils::{
    ModuleInfo, SignatureHook, find, find_import, hook_at, log, log_error, pattern_scan, pattern_scan_all, read,
    write_code,
};

/// Gives pad rumble the strength the game asks for, instead of a scrambled
/// value that is close only at full strength.
///
/// # How it was found
///
/// `FUN_140030130` sets the rumble of the first connected XInput pad through
/// `FUN_140409e60`, which clamps both motor strengths to 0..1, scales them
/// by 65535.0 (`DAT_1405a8cec`, read from the exe), stores the 16-bit
/// results, then multiplies each by 0x101, the factor that widens an 8-bit
/// value to 16 bits (the function prints "USHRT_MAX = %d" and
/// "UCHAR_MAX = %d" just before), and sends the low 16 bits to
/// `XInputSetState`:
///
/// ```text
/// MULSS     XMM8,[DAT_1405a8cec]          ; 65535.0
/// MULSS     XMM7,[DAT_1405a8cec]
/// CVTTSS2SI EAX,XMM8 / MOV [DAT_14070579c],AX
/// CVTTSS2SI EAX,XMM7 / MOV [DAT_14070579e],AX
/// ...
/// MOVZX     EDX,word ptr [DAT_14070579c]  ; sig start, 0x140409fdd
/// MOV       ECX,0x101                     <- MOV ECX,0x1
/// MOVZX     EAX,CX
/// IMUL      EDX,EAX
/// MOVZX     EAX,CX
/// MOVZX     ECX,word ptr [DAT_14070579e]
/// IMUL      ECX,EAX
/// ...       store DX and CX back, CALL XInputSetState
/// ```
///
/// Truncated to 16 bits, `v * 0x101` is `(v + (v << 8)) mod 65536`. Full
/// strength (65535) comes out as 65279, close to right, but 0.1 (6553) comes
/// out as 45721, about 70%, and 0.5 (32767) as 32511. `FUN_14040ab50`
/// re-sends the stored words while the effect lasts.
///
/// # Why it works
///
/// With the immediate 1, both multiplies keep their value, so the motors get
/// `strength * 65535`, the 0..65535 range `XINPUT_VIBRATION` takes, and the
/// re-sent words match. The stop path (the separate `XInputSetState` with
/// zero speeds at 0x14040a047) and the DirectInput
/// force-feedback effect, which `FUN_140030130` sets from the clamped
/// floats, are unchanged. Nothing here depends on the aspect ratio.
pub fn fix_rumble_strength(module: &ModuleInfo) -> bool {
    const WIDEN_SIG: &str = "0F B7 15 ?? ?? ?? ??    B9 01 01 00 00    0F B7 C1    0F AF D0";
    const IMM_OFFSET: usize = 8;

    let Some(hit) = pattern_scan(module.address, WIDEN_SIG) else {
        log_error("pad (rumble strength): 0x101 widening not found");
        return false;
    };
    write_code(hit + IMM_OFFSET, &1u32.to_le_bytes());
    log(&format!("pad (rumble strength): widening removed @ {}+{:x}", module.name, module.rva(hit)));
    true
}

/// Counts LT and RT as pressed only past XInput's trigger threshold of 30
/// (`XINPUT_GAMEPAD_TRIGGER_THRESHOLD`), so a trigger that rests slightly
/// above zero no longer holds its action down.
///
/// # How it was found
///
/// `FUN_14001eb40` (`Input_ReadPad`) turns the triggers of all four XInput
/// slots into the button bits 0x80 (right) and 0x40 (left). It is the
/// game's only read of an XInput trigger: the other `XInputGetState` callers,
/// `FUN_14040abd0` and the co-op reads in `FUN_140288610`, test buttons
/// only.
///
/// ```text
/// CALL XInputGetState(slot, &state)   ; XINPUT_STATE at RSP+0x70
/// TEST EAX,EAX / JNZ next
///                                     ; sig start, 0x1400200eb
/// CMP  byte ptr [RSP+0x77],R14B       ; bRightTrigger, R14 = 0   <- CMP byte ptr [RSP+0x77],0x1E
/// JZ   +3                                                        <- JBE +3
/// OR   EBX,R15D                       ; right-trigger bit
/// CMP  byte ptr [RSP+0x76],R14B       ; bLeftTrigger             <- CMP byte ptr [RSP+0x76],0x1E
/// JZ   +3                                                        <- JBE +3
/// OR   EBX,0x40                       ; left-trigger bit
/// ```
///
/// # Why it works
///
/// Each 5-byte `CMP` against the zero register becomes a 5-byte `CMP`
/// against the immediate 30, and each `JZ` the 2-byte `JBE`, so a bit is set
/// only for a trigger value above 30, the test Microsoft's XInput guide
/// gives. Every instruction keeps its length, so both branch targets
/// (0x1400200f5 and 0x1400200ff) still start instructions. A full pull reads
/// 255, so every normal press still counts. The stack offsets of the two
/// trigger bytes are wildcarded in the signature and copied into the new
/// `CMP`s. Nothing here depends on the aspect ratio.
pub fn apply_trigger_threshold(module: &ModuleInfo) -> bool {
    const TRIGGER_TEST_SIG: &str = "44 38 74 24 ??    74 03    41 0B DF    44 38 74 24 ??    74 03    83 CB 40";
    const XINPUT_GAMEPAD_TRIGGER_THRESHOLD: u8 = 30;
    const JBE_SHORT: u8 = 0x76;

    let Some(hit) = pattern_scan(module.address, TRIGGER_TEST_SIG) else {
        log_error("pad (trigger threshold): trigger tests not found");
        return false;
    };
    for test in [hit, hit + 10] {
        let disp = unsafe { read::<u8>(test + 4) };
        write_code(test, &[0x80, 0x7C, 0x24, disp, XINPUT_GAMEPAD_TRIGGER_THRESHOLD, JBE_SHORT]);
    }
    log(&format!("pad (trigger threshold): threshold 30 @ {}+{:x}", module.name, module.rva(hit)));
    true
}

/// Gives the second co-op player's sticks XInput's left-stick default dead
/// zone, 7849 of 32768 (24%), on all four axes, instead of 12800 (39%), so a
/// full deflection reaches 120 of the first player's 127 instead of 96.
///
/// # How it was found
///
/// With a partner pad connected, the stick getters `FUN_1401d48c0`,
/// `FUN_1401d49c0` (left X, Y), `FUN_1401d4ad0`, `FUN_1401d4c10` (left X, Y
/// with the d-pad) and `FUN_1401d5f40`, `FUN_1401d6040` (right X, Y) read the
/// partner's raw stick from the XINPUT_STATE at CGame+0x2e620c. Each takes
/// its magnitude, removes a dead zone and divides by a constant:
///
/// ```text
/// MOVSX R8D,word ptr [RCX+0x2e6214]  ; sThumbLX (+0x2e6216 LY, +0x2e6218 RX, +0x2e621a RY)
/// MOV   EAX,R8D / CDQ / XOR EAX,EDX / SUB EAX,EDX   ; |x|
/// LEA   ECX,[RAX-0x3200]             ; sig start      <- LEA ECX,[RAX-0x1EA9]
/// MOV   EAX,0x13e22cbd               ; x / 206.6 (or its negation)
/// ```
///
/// The dead zone is 0x3200 = 12800, and the scale tops out at 96, where the
/// first player's values are rescaled past their dead zone to 127. The six
/// getters are the only code with this `LEA`.
///
/// # Why it works
///
/// The dead zone immediate becomes -7849, so a deflection past 24% moves the
/// partner, and a full deflection reaches 120; the divisor stays. The right
/// stick's two getters get the same value, a little under XInput's
/// right-stick default of 8689.
/// Only the 32-bit immediate changes, so every instruction keeps its length.
/// Nothing here depends on the aspect ratio.
pub fn match_partner_dead_zone(module: &ModuleInfo) -> bool {
    const DEAD_ZONE_SIG: &str = "8D 88 00 CE FF FF";
    const XINPUT_GAMEPAD_LEFT_THUMB_DEADZONE: i32 = 7849;
    const GETTERS: usize = 6;

    let sites = pattern_scan_all(module.address, DEAD_ZONE_SIG);
    if sites.len() != GETTERS {
        log_error(&format!("pad (partner dead zone): found {} sites, expected {GETTERS}", sites.len()));
        return false;
    }
    for &site in &sites {
        write_code(site + 2, &(-XINPUT_GAMEPAD_LEFT_THUMB_DEADZONE).to_le_bytes());
    }
    log(&format!("pad (partner dead zone): {GETTERS} stick-axis dead zones set to 7849 @ {}+{:x}", module.name, module.rva(sites[0])));
    true
}

/// Ignores the second co-op player's pad while another application's window
/// is in front.
///
/// # How it was found
///
/// `FUN_140288610` (`GameMain_Update`) reads the partner pad every update in
/// co-op. With a partner slot set it reads that slot:
///
/// ```text
/// MOV  ECX,[R14+0x2e6230]            ; partner slot
/// LEA  RDX,[R14+0x2e620c]            ; XINPUT_STATE
/// CALL XInputGetState
/// TEST byte ptr [R14+0x2e6210],0x10  ; sig +0xc: buttons, Start   <- hook
/// JZ   done
/// TEST byte ptr [R14+0x2e6220],0x10  ; previous state
/// ```
///
/// Without one (slot -1) it polls all four slots into an array at
/// `DAT_1406cb4c0` for a Start press, which makes that pad the partner:
///
/// ```text
/// CALL XInputGetState                ; slot EDI, state R12+RBX
/// TEST byte ptr [R12+RBX+0x4],0x10   ; join sig +0x5: Start    <- hook
/// LEA  RAX,[IMAGE_DOS_HEADER]
/// JZ   next
/// TEST byte ptr [RAX+RBX+0x6cb484],0x10  ; previous state
/// ```
///
/// The first player's pad goes through the pad merger, which stops reading
/// while another window is in front; these reads have no such gate, so the
/// partner keeps playing, and a Start press joins one, from the background.
///
/// # Why it works
///
/// Before each Start test, a hook clears the buttons, both triggers and the
/// four sticks of the state just read (CGame+0x2e6210..0x2e621b, or
/// R12+RBX+0x4..0xf) when the foreground window is not this process's, so
/// the pad reads as released and no press edge forms, Start included. R14 is
/// the CGame object; R12 and RBX survive the call. Back in front, the next
/// read fills them again. Nothing here depends on the aspect ratio.
pub fn ignore_partner_unfocused(module: &ModuleInfo) -> bool {
    const PARTNER_READ_SIG: &str = "49 8D 96 0C 62 2E 00    E8 ?? ?? ?? ??    41 F6 86 10 62 2E 00 10    0F 84 ?? ?? ?? ??    41 F6 86 20 62 2E 00 10";
    const AFTER_READ: usize = 12;
    const JOIN_READ_SIG: &str = "E8 ?? ?? ?? ??    41 F6 44 1C 04 10    48 8D 05 ?? ?? ?? ??    74 1C    F6 84 18 ?? ?? ?? ?? 10";
    const AFTER_JOIN_READ: usize = 5;
    const GAMEPAD: usize = 0x2e6210;
    const GAMEPAD_IN_STATE: usize = 4;
    const GAMEPAD_LEN: usize = 12;

    let tag = "pad (partner background input)";
    let (Some(partner), Some(join)) = (
        find(module, &SignatureHook { tag, signature: PARTNER_READ_SIG, offset: AFTER_READ }),
        find(module, &SignatureHook { tag, signature: JOIN_READ_SIG, offset: AFTER_JOIN_READ }),
    ) else {
        return false;
    };
    hook_at(module, tag, partner, |ctx| {
        if !game_in_front() {
            unsafe { std::ptr::write_bytes((ctx.r14 as usize + GAMEPAD) as *mut u8, 0, GAMEPAD_LEN) };
        }
    }) && hook_at(module, tag, join, |ctx| {
        if !game_in_front() {
            let state = (ctx.r12 + ctx.rbx) as usize;
            unsafe { std::ptr::write_bytes((state + GAMEPAD_IN_STATE) as *mut u8, 0, GAMEPAD_LEN) };
        }
    })
}

type XInputGetStateFn = unsafe extern "system" fn(u32, *mut c_void) -> u32;

const XUSER_MAX_COUNT: usize = 4;
const ERROR_DEVICE_NOT_CONNECTED: u32 = 1167;
const XINPUT_STATE_LEN: usize = 16;
/// How long a slot found empty is reported empty without asking XInput.
const EMPTY_SLOT_RETRY: Duration = Duration::from_secs(1);

static XINPUT_GET_STATE: OnceLock<XInputGetStateFn> = OnceLock::new();
/// Per XInput slot, when XInput last reported it empty.
static EMPTY_SINCE: Mutex<[Option<Instant>; XUSER_MAX_COUNT]> = Mutex::new([None; XUSER_MAX_COUNT]);

/// Whether a slot XInput reported empty at `empty_since` is still taken as
/// empty at `now`, without a new read.
fn still_empty(empty_since: Option<Instant>, now: Instant) -> bool {
    empty_since.is_some_and(|at| now.saturating_duration_since(at) < EMPTY_SLOT_RETRY)
}

/// `XInputGetState` that asks XInput about an empty slot once a second.
unsafe extern "system" fn xinput_get_state(slot: u32, state: *mut c_void) -> u32 {
    let next = XINPUT_GET_STATE.get().unwrap();
    let slot = slot as usize;
    if slot >= XUSER_MAX_COUNT {
        return unsafe { next(slot as u32, state) };
    }
    if still_empty(EMPTY_SINCE.lock().unwrap()[slot], Instant::now()) {
        unsafe { std::ptr::write_bytes(state.cast::<u8>(), 0, XINPUT_STATE_LEN) };
        return ERROR_DEVICE_NOT_CONNECTED;
    }
    let result = unsafe { next(slot as u32, state) };
    EMPTY_SINCE.lock().unwrap()[slot] = (result == ERROR_DEVICE_NOT_CONNECTED).then(Instant::now);
    result
}

/// Asks XInput about an empty controller slot once a second instead of on
/// every read.
///
/// # How it was found
///
/// The game imports `XInputGetState` from `XINPUT9_1_0.dll` (import slot
/// 0x1405a7718, thunk 0x1404cc8e0) and calls it for slots 0 to 3 from
/// `FUN_14001eb40` (`Input_ReadPad`, 0x1400200e2), which the input update
/// `FUN_1401d2cc0` runs five times per update, from `FUN_14040abd0` (the
/// rumble pad search), and in co-op from `FUN_140288610` (0x14028a3cc,
/// 0x14028a4eb). No caller remembers that a slot was empty:
///
/// ```text
/// XOR  EAX,EAX / LEA RDX,[RSP+0x70] / MOV ECX,EDI   ; slot 0..3
/// MOV  [RSP+0x70],RAX / MOV [RSP+0x78],RAX          ; state = 0
/// CALL XInputGetState                               ; 0x1400200e2
/// TEST EAX,EAX / JNZ next
/// ```
///
/// With one pad, three of every four calls ask about a slot with no
/// controller, which makes XInput look for a device each time; Microsoft's
/// XInput guide says to avoid that on every frame.
///
/// # Why it works
///
/// The import slot points at a wrapper that calls the function the slot held
/// before. When that returns `ERROR_DEVICE_NOT_CONNECTED` (1167) for a slot,
/// the wrapper returns 1167 itself for the next second, with the state
/// zeroed, which reads as no buttons to the co-op callers that do not test
/// the result. Then the next call asks XInput again, so a pad switched on or
/// plugged in is found within a second. A connected slot is read on every
/// call as before. Nothing here depends on the aspect ratio.
pub fn skip_empty_slots(module: &ModuleInfo) -> bool {
    let tag = "pad (empty slots)";
    let Some(slot) = find_import(module, tag, "XINPUT9_1_0.dll", "XInputGetState") else {
        return false;
    };
    // The original must be in place before the slot sends calls to the wrapper.
    let _ = XINPUT_GET_STATE.set(unsafe { std::mem::transmute::<usize, XInputGetStateFn>(read::<usize>(slot)) });
    write_code(slot, &(xinput_get_state as *const () as usize).to_le_bytes());
    log(&format!("{tag} : Hooked import XInputGetState @ {}+{:x}", module.name, module.rva(slot)));
    true
}

/// `IDirectInput8::EnumDevices(this, type, callback, context, flags)`.
type EnumDevicesFn = unsafe extern "system" fn(usize, u32, usize, usize, u32) -> i32;

/// A device enumeration callback that ends the enumeration at once
/// (`DIENUM_STOP`).
unsafe extern "system" fn stop_enumeration(_instance: *const c_void, _context: *mut c_void) -> i32 {
    0
}

/// Opens a DirectInput gamepad, when one is attached, before any other kind
/// of game controller, so a wheel, a flight stick or a virtual joystick that
/// Windows lists first no longer takes the game's one controller slot.
///
/// # How it was found
///
/// The game keeps one DirectInput device, at input+0x7a8. It looks for it in
/// two places, at startup in `FUN_140028010` and once a second while there is
/// none in the thread `FUN_140019800`, both with the same call:
///
/// ```text
/// MOV  RCX,[RBX+0x7a0]          ; IDirectInput8 (the thread also loads RAX = [RCX])
/// LEA  R8,[FUN_14001e8a0]       ; sig start, 0x1400280ff and 0x14001987d
/// MOV  R9,RBX                   ; the input object
/// MOV  dword ptr [RSP+0x20],1   ; DIEDFL_ATTACHEDONLY
/// MOV  EDX,4                    ; DI8DEVCLASS_GAMECTRL        <- hook
/// CALL [RAX+0x20]               ; EnumDevices
/// ```
///
/// The callback `FUN_14001e8a0` calls `CreateDevice(instance GUID,
/// &input+0x7a8, NULL)` and returns `DIENUM_STOP` when that succeeds, so the
/// first device of the whole game-controller class that can be created is
/// the one the game reads, whatever it is. XInput pads are read separately
/// in every slot; a pad that only speaks DirectInput is not read at all when
/// another controller comes first.
///
/// # Why it works
///
/// Before each of the two calls, the hook runs the same enumeration through
/// the same vtable slot with the game's callback and context, restricted to
/// `DI8DEVTYPE_GAMEPAD` (0x15). If that left a new device in input+0x7a8,
/// the hook points R8 at a callback that returns `DIENUM_STOP`, so the
/// game's own call enumerates one device, opens nothing and returns success
/// as it does after a successful open. With no gamepad attached the slot is
/// unchanged and the game's call runs as before over every class of
/// controller. At the hook RCX, R8, R9 and the fifth argument at [RSP+0x20]
/// are already set, and the hook restores every register but R8. Nothing
/// here depends on the aspect ratio.
pub fn open_gamepads_first(module: &ModuleInfo) -> bool {
    const ENUM_SIG: &str = "4C 8D 05 ?? ?? ?? ??    4C 8B CB    C7 44 24 20 01 00 00 00    BA 04 00 00 00";
    const DEVICE_CLASS_LOAD: usize = 18;
    const ENUM_DEVICES: usize = 0x20;
    const DEVICE: usize = 0x7a8;
    const DI8DEVTYPE_GAMEPAD: u32 = 0x15;
    const DIEDFL_ATTACHEDONLY: u32 = 1;
    const SITES: usize = 2;

    let tag = "pad (gamepads first)";
    let sites = pattern_scan_all(module.address, ENUM_SIG);
    if sites.len() != SITES {
        log_error(&format!("{tag}: found {} sites, expected {SITES}", sites.len()));
        return false;
    }
    sites.into_iter().all(|site| {
        hook_at(module, tag, site + DEVICE_CLASS_LOAD, |ctx| {
            let (direct_input, input) = (ctx.rcx as usize, ctx.r9 as usize);
            unsafe {
                let before = read::<usize>(input + DEVICE);
                let enum_devices: EnumDevicesFn =
                    std::mem::transmute(read::<usize>(read::<usize>(direct_input) + ENUM_DEVICES));
                enum_devices(direct_input, DI8DEVTYPE_GAMEPAD, ctx.r8 as usize, input, DIEDFL_ATTACHEDONLY);
                let after = read::<usize>(input + DEVICE);
                if after != 0 && after != before {
                    ctx.r8 = stop_enumeration as *const () as u64;
                }
            }
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_empty_slot_is_asked_again_after_a_second() {
        let found_empty = Instant::now();
        assert!(!still_empty(None, found_empty));
        assert!(still_empty(Some(found_empty), found_empty));
        assert!(still_empty(Some(found_empty), found_empty + Duration::from_millis(999)));
        assert!(!still_empty(Some(found_empty), found_empty + EMPTY_SLOT_RETRY));
    }
}
