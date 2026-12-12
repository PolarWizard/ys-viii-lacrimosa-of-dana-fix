//! Key and button state shared by the keyboard, the mouse and the pads.

use std::sync::OnceLock;

use crate::fixes::window::game_in_front;
use crate::utils::{ModuleInfo, SignatureHook, detour_at, find, read, rip_target};

/// `FUN_140012740(input, action, key bytes)`.
type BoundKeyDownFn = unsafe extern "system" fn(usize, i32, usize) -> i32;
/// `FUN_1400304a0()`.
type PcSystemFn = unsafe extern "system" fn() -> usize;

/// The action bindings, one `i32` code per action, in the input object.
const BINDINGS: usize = 0x114;
/// The keyboard's press-edge bytes in the input object.
const KEY_EDGES: usize = 0x68e;
/// The mouse event word in the PC system object.
const MOUSE_EVENTS: usize = 0xa4;
/// Binding code of the left mouse button; right and middle follow.
const MOUSE_LEFT: i32 = 0x6e;
/// The held bit of the left, right and middle button in the event word.
const MOUSE_HELD: [u32; 3] = [0x2, 0x10, 0x200];

static BOUND_KEY_DOWN: OnceLock<BoundKeyDownFn> = OnceLock::new();
static PC_SYSTEM: OnceLock<PcSystemFn> = OnceLock::new();

/// The held bit a mouse binding `code` reads in the event word, if `code`
/// is a mouse button.
fn mouse_held_bit(code: i32) -> Option<u32> {
    MOUSE_HELD.get(usize::try_from(code.checked_sub(MOUSE_LEFT)?).ok()?).copied()
}

/// `FUN_140012740` with the mouse buttons read as held when the caller
/// passes held key bytes, and as up while another window is in front.
unsafe extern "system" fn bound_key_down(input: usize, action: i32, keys: usize) -> i32 {
    let code = unsafe { read::<i32>(input + BINDINGS + action as usize * 4) };
    if let Some(held) = mouse_held_bit(code) {
        if !game_in_front() {
            return 0;
        }
        if keys != input + KEY_EDGES {
            let events = unsafe { read::<u32>(PC_SYSTEM.get().unwrap()() + MOUSE_EVENTS) };
            return (events & held != 0) as i32;
        }
    }
    unsafe { BOUND_KEY_DOWN.get().unwrap()(input, action, keys) }
}

/// Makes an action bound to a mouse button stay down while the button is
/// held, as one bound to a key does, instead of for the click's frame only.
///
/// # How it was found
///
/// `FUN_140012740(input, action, key bytes)` tells whether an action's
/// binding (the code at input+0x114+action*4) is down. Codes 1 to 0x5e test
/// one byte of the `key bytes` its caller passes, so the caller chooses what
/// "down" means: `FUN_14001eb40` (`Input_ReadPad`) passes the keyboard state
/// it just read, the held keys, and builds the button mask from the answers;
/// `FUN_140022500` passes the press-edge bytes input+0x68e, or the held
/// bytes input+0x48e for actions 16, 19, 29 and 43. Codes 0x6e, 0x6f and
/// 0x70, the left, right and middle mouse button, ignore the argument and
/// test the mouse event word at PC system+0xa4 (`FUN_1400304a0` returns the
/// PC system object):
///
/// ```text
/// case 0x6e: CALL FUN_1400304a0 / MOV EAX,[RAX+0xa4] / AND EAX,1          ; 0x140012d53
/// case 0x6f: CALL FUN_1400304a0 / MOV EAX,[RAX+0xa4] / SHR EAX,3 / AND 1  ; 0x140012d66
/// case 0x70: CALL FUN_1400304a0 / MOV EAX,[RAX+0xa4] / SHR EAX,6 / AND 1  ; 0x140012d7c
/// ```
///
/// `FUN_14002ae30` rebuilds that word on every input update from the
/// DirectInput mouse state: bits 1, 8 and 0x40 from the buttons' press-edge
/// bytes (mouse+0x28..0x2a), bits 2, 0x10 and 0x200 from their level bytes
/// (mouse+0x14..0x16). The three cases read the edge bits, so in the button
/// mask a mouse-bound action is down for one update per click, and nothing
/// that needs the button held sees it. When the mouse read fails, as it
/// does while another window is in front (`JS` at 0x14002ae97), the word is
/// not rebuilt and keeps its last value.
///
/// # Why it works
///
/// The function is detoured. For a mouse code it returns the button's held
/// bit, unless the caller passed the press-edge bytes input+0x68e: that
/// caller asks for a new press and gets the original function's edge bit, so
/// an action it fires once per press still fires once per click. Every other
/// code goes to the original function. In the button mask the held button
/// now reads like a held key: the pad state takes the press from the mask's
/// rising edge and keeps the level while the button stays down. While the
/// foreground window is not this process's, a mouse code reads as up for
/// every caller, so a button that was down when the game lost the mouse does
/// not stay held from the word's last value. Nothing here depends on the
/// aspect ratio.
pub fn hold_mouse_binds(module: &ModuleInfo) -> bool {
    const BOUND_KEY_DOWN_SIG: &str = "48 83 EC 28    48 63 C2    4C 63 8C 81 14 01 00 00    41 83 F9 70";
    const MOUSE_CASES_SIG: &str = "8B 80 A4 00 00 00    83 E0 01    48 83 C4 28    C3    E8 ?? ?? ?? ??    8B 80 A4 00 00 00    C1 E8 03    83 E0 01";
    const PC_SYSTEM_CALL: usize = 14;

    let tag = "input (mouse binds)";
    let (Some(function), Some(call)) = (
        find(module, &SignatureHook { tag, signature: BOUND_KEY_DOWN_SIG, offset: 0 }),
        find(module, &SignatureHook { tag, signature: MOUSE_CASES_SIG, offset: PC_SYSTEM_CALL }),
    ) else {
        return false;
    };
    // Both must be in place before the detour sends calls to `bound_key_down`.
    let _ = PC_SYSTEM.set(unsafe { std::mem::transmute::<usize, PcSystemFn>(rip_target(call, 1, 5)) });
    let Some(original) = detour_at(module, tag, function, bound_key_down as *const u8) else {
        return false;
    };
    let _ = BOUND_KEY_DOWN.set(unsafe { std::mem::transmute::<usize, BoundKeyDownFn>(original) });
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mouse_codes_map_to_their_held_bits() {
        assert_eq!(mouse_held_bit(0x6d), None);
        assert_eq!(mouse_held_bit(0x6e), Some(0x2));
        assert_eq!(mouse_held_bit(0x6f), Some(0x10));
        assert_eq!(mouse_held_bit(0x70), Some(0x200));
        assert_eq!(mouse_held_bit(0x71), None);
        assert_eq!(mouse_held_bit(i32::MIN), None);
    }
}
