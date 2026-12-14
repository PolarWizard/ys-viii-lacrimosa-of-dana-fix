//! Key and button state shared by the keyboard, the mouse and the pads.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering};

use crate::fixes::window::game_in_front;
use crate::utils::{ModuleInfo, SignatureHook, detour_at, find, inject_hook, read, rip_target, write};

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

/// The buttons held without a break since before the pad state was last
/// cleared.
static KEPT: AtomicU32 = AtomicU32::new(0);
/// The button mask of the previous input update.
static LAST_MASK: AtomicU32 = AtomicU32::new(0);

/// The buttons that get no press edge on an update that reads `mask`:
/// `previous` is the pad state's previous mask, `last` the mask the update
/// before stored there, and `kept` the earlier answer. A `previous` of zero
/// after a non-zero `last` means the state was cleared in between; then only
/// the buttons that were already down before the clear and never released
/// stay without an edge.
fn kept_buttons(previous: u32, last: u32, kept: u32, mask: u32) -> u32 {
    let cleared = previous == 0 && last != 0;
    (if cleared { kept } else { previous }) & mask
}

/// Stops a button that was already held when an input lock began (a map
/// change, a save, the moments after a load) from counting as pressed again
/// when the lock ends.
///
/// # How it was found
///
/// The input update `FUN_1401d2cc0(pad state, .., CPad, &mask, ..)` reads
/// the button mask and hands it to `FUN_1401d71b0`, whose first call
/// `FUN_1401cba60` derives the presses from the mask the state kept at +0:
///
/// ```text
/// CALL FUN_14001eb40            ; Input_ReadPad(CPad, 0)
/// MOV  RCX,RBX                  ; sig start, 0x1401d2d2f
/// MOV  [R14],EAX                ; the mask
/// CALL FUN_140022660
/// MOVSS XMM7,[RSP+0xb0]         ; 0x1401d2d3a                 <- hook
/// MOV  RCX,RDI                  ; the pad state
/// MOV  EDX,[R14]
/// MOVAPS XMM2,XMM7
/// MOV  R15D,[RDI]               ; previous mask, for the d-pad presses
/// CALL FUN_1401d71b0            ; presses = mask & ~[RDI], then [RDI] = mask
/// ```
///
/// While GameMain+0x19a9c1 (GameMain at CGame+0x251bf8, read at
/// 0x1401c66d1), CGame+0x2c7064 or the countdown CGame+0x2c7280 (3 updates
/// after a load) is set, or the save worker runs, the frame function
/// `FUN_1401c5ec0` wipes the pad state before every update step:
///
/// ```text
/// LEA  RDX,[RDI+0x16c0c8] / LEA RCX,[RDI+0x120448]
/// CALL FUN_1401d7160            ; 0x1401c670c: memset(state, 0, 0x164), mask word = 0
/// LEA  RDX,[RDI+0x16c0c8] / LEA RCX,[RDI+0x120448]
/// CALL FUN_1401d6d60            ; 0x1401c671f: presses, levels, sticks, timers
/// ```
///
/// The first call zeroes the previous mask at +0 with everything else, so
/// on the next input update every button that is down counts as newly
/// pressed, and when the lock ends that press reaches the game. The second
/// call, `FUN_1401d6d60`, is the reset the game uses on its own in 12 other
/// places: it clears the same presses and levels but leaves +0, so after it
/// a held button needs a new press. The PC save dialog `FUN_14040ac30` keeps its own state
/// (`DAT_140707660`) from its own pad read and takes nothing from these
/// presses.
///
/// # Why it works
///
/// The hook runs on every input update, before the previous mask is read,
/// whichever caller runs the update. A previous mask of zero after an update
/// that stored a non-zero one means the state was wiped in between. Then the
/// hook writes back the buttons that were down before the wipe and have been
/// down on every update since, so they get no press; in the other case it
/// only notes which of the previous mask's buttons are still down. A button
/// first read down during the lock, or on the one update before a wipe, is
/// not in that set, because no step has seen its press: it counts as pressed
/// on every update until the lock ends, as before, so a press made just
/// before the end still arrives. The levels the hold actions and the cursor repeat read
/// come from the new mask and are unchanged. Nothing here depends on the
/// aspect ratio.
pub fn keep_held_buttons_held(module: &ModuleInfo) -> bool {
    const BEFORE_PRESSES_SIG: &str = "48 8B CB    41 89 06    E8 ?? ?? ?? ??    F3 0F 10 BC 24 B0 00 00 00    48 8B CF    41 8B 16    0F 28 D7    44 8B 3F    E8";
    const BEFORE_PRESSES: usize = 11;

    let sh = SignatureHook { tag: "input (held buttons)", signature: BEFORE_PRESSES_SIG, offset: BEFORE_PRESSES };
    inject_hook(true, module, &sh, |ctx| {
        let state = ctx.rdi as usize;
        let (previous, mask) = unsafe { (read::<u32>(state), read::<u32>(ctx.r14 as usize)) };
        let kept = kept_buttons(previous, LAST_MASK.load(Ordering::Relaxed), KEPT.load(Ordering::Relaxed), mask);
        // A zero previous mask with buttons kept is the wiped state.
        if previous == 0 && kept != 0 {
            unsafe { write(state, kept) };
        }
        KEPT.store(kept, Ordering::Relaxed);
        LAST_MASK.store(mask, Ordering::Relaxed);
    })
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

    /// Runs updates with the masks in `masks`; a `None` wipes the state as
    /// the lock does. Returns the presses of each update.
    fn presses(masks: &[Option<u32>]) -> Vec<u32> {
        let (mut state, mut last, mut kept) = (0, 0, 0);
        let mut out = Vec::new();
        for &mask in masks {
            let Some(mask) = mask else {
                state = 0;
                continue;
            };
            kept = kept_buttons(state, last, kept, mask);
            out.push(mask & !kept);
            (state, last) = (mask, mask);
        }
        out
    }

    #[test]
    fn a_button_held_through_a_wipe_is_not_pressed_again() {
        assert_eq!(presses(&[Some(1), Some(1), None, Some(1), None, Some(1), Some(1)]), [1, 0, 0, 0, 0]);
    }

    #[test]
    fn a_press_during_the_lock_arrives_when_it_ends() {
        // Button 2 goes down on the second locked update and is still down after the lock.
        assert_eq!(presses(&[Some(1), Some(1), None, Some(1), None, Some(3), None, Some(3), Some(3)]), [1, 0, 0, 2, 2, 0]);
    }

    #[test]
    fn a_release_during_the_lock_allows_a_new_press() {
        assert_eq!(presses(&[Some(1), Some(1), None, Some(0), None, Some(1), Some(1)]), [1, 0, 0, 1, 0]);
    }
}
