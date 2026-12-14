//! Script events and the map transitions that loading triggers start.

use std::ffi::{CStr, c_char};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::utils::{ModuleInfo, SignatureHook, detour_at, find, inject_hook, log_warn, read, write};

/// Clears a loading trigger's pending map entry when a save is loaded, so a
/// trigger touched on the frame the game paused cannot outlive the load and
/// block every loading trigger after it.
///
/// # How it was found
///
/// A loading trigger in `FUN_140237a40` that fires while no map entry is
/// pending (GameMain+0x19a3f8 < 0) stores its entry index there, zeroes the
/// transition timer GameMain+0x19a400, sets the transition flag (the game
/// object's +0x2c7068 = 1) and starts the fade. The transition in
/// `FUN_140288610` runs only while that flag is set and the game is not
/// paused (GameMain+0x185768 == 0). It counts the timer, pushes the new map,
/// and at its end resets both fields:
///
/// ```text
/// MOV  dword ptr [R14+0x2c7068],EBX            ; EBX = 0
/// MOV  RAX,qword ptr [R14+0x251bf8]            ; GameMain
/// MOV  dword ptr [RAX+0x19a3f8],0xffffffff
/// MOV  RAX,qword ptr [R14+0x251bf8]
/// MOV  dword ptr [RAX+0x19a400],EBX
/// ```
///
/// The save load `FUN_1402f5970(GameMain, mode, ...)` restores the game's
/// flag block from the save, which clears the transition flag, but leaves
/// the pending entry alone. Pausing on the frame a trigger fires and loading a
/// save from the pause menu therefore keeps the entry index with no
/// transition left to clear it. The map load `FUN_1402f0580` places the party
/// at that entry of the loaded map instead of the saved position, and every
/// loading trigger stays blocked. Outside a transition, only the title init
/// `FUN_140291820` sets the entry back to -1. A script `Entry` command
/// (`FUN_140456fc0`) replaces it with a transition of its own.
///
/// # Why it works
///
/// The hook on the save load's first instruction sets the pending entry to -1
/// and the timer to 0, the values the end of a transition leaves there,
/// before the load reads them. The map load then takes the saved position,
/// and the next trigger starts a transition as usual. The save load works
/// the same at every aspect ratio.
pub fn reset_entry_on_load(module: &ModuleInfo) -> bool {
    const LOAD_SIG: &str = "44 88 44 24 18    89 54 24 10    55    53    56    57    41 57    48 8D AC 24";
    const PENDING_ENTRY: usize = 0x19a3f8;
    const TIMER: usize = 0x19a400;

    let sig = SignatureHook { tag: "events (pending map entry)", signature: LOAD_SIG, offset: 0 };
    inject_hook(true, module, &sig, |ctx| unsafe {
        write(ctx.rcx as usize + PENDING_ENTRY, -1i32);
        write(ctx.rcx as usize + TIMER, 0.0f32);
    })
}

/// Slots in the game object's pending-event ring.
const QUEUE_SLOTS: i32 = 64;
/// Read and write indices of the ring, two `i32`s on the game object.
const QUEUE_INDICES: usize = 0x2ebba8;

/// `FUN_1401b6430(game, name, object)`, which queues a script event.
type EnqueueFn = unsafe extern "system" fn(usize, *const c_char, usize) -> u64;

static ENQUEUE: OnceLock<EnqueueFn> = OnceLock::new();
/// Set while the ring is full, so each run of refused events logs once.
static REFUSING: AtomicBool = AtomicBool::new(false);

/// Whether one more entry would make the ring's write index catch up with
/// its read index, which reads as an empty ring.
fn queue_full(read: i32, write: i32) -> bool {
    (write + 1) % QUEUE_SLOTS == read
}

/// Refuses the event while the ring is full, else queues it as the game does.
unsafe extern "system" fn enqueue(game: usize, name: *const c_char, object: usize) -> u64 {
    let [read_index, write_index] = unsafe { read::<[i32; 2]>(game + QUEUE_INDICES) };
    if !queue_full(read_index, write_index) {
        REFUSING.store(false, Ordering::Relaxed);
        return unsafe { ENQUEUE.get().unwrap()(game, name, object) };
    }
    if !REFUSING.swap(true, Ordering::Relaxed) {
        let name = unsafe { CStr::from_ptr(name) }.to_string_lossy();
        log_warn(&format!("events (queue overflow): {} events pending, refused '{name}'", QUEUE_SLOTS - 1));
    }
    0
}

/// Keeps the pending script events when a 64th one is queued, instead of
/// losing all of them.
///
/// # How it was found
///
/// `FUN_1401b6430(game, name, object)` handles a few names inline (`TBOX`,
/// `DOOR`, `MONSFISH`, the raid objects) and queues every other one in a ring
/// on the game object: 64 names of 32 bytes at +0x2eb1a8, 64 object pointers
/// at +0x2eb9a8, the read index at +0x2ebba8 and the write index at +0x2ebbac.
/// The tail stores the entry and advances the write index with no test
/// against the read index:
///
/// ```text
/// MOV   qword ptr [RBP+RAX*0x8+0x2eb9a8],RDI   ; object
/// INC   dword ptr [RBP+0x2ebbac]
/// MOV   EAX,dword ptr [RBP+0x2ebbac]
/// CMP   EAX,0x40
/// CMOVZ EAX,R14D                               ; wrap at 64
/// MOV   dword ptr [RBP+0x2ebbac],EAX
/// ```
///
/// The consumers (`FUN_14027b870` and `FUN_140288610`) pop one entry while
/// read != write and no main event runs. With 63 entries pending the next
/// one sets write = read, so the ring reads as empty and all 64 are lost.
/// Later ones overwrite slots that were never read. 51 sites queue events,
/// 49 calls and two tail jumps: interaction (`FUN_14025b290`, which queues a
/// camp bed's rest), triggers, deaths, doors, chests and script commands.
///
/// # Why it works
///
/// The detour reads both indices first and returns 0, the game's own "not
/// queued" result (as for a call during a map transition), when one more
/// entry would make them equal. The ring then keeps its 63 pending entries,
/// and the game pops them in order once its consumers run again. While the
/// ring is full the inline names are refused too, which happens only in that
/// state. The ring works the same at every aspect ratio.
pub fn refuse_full_queue(module: &ModuleInfo) -> bool {
    const ENQUEUE_SIG: &str = "48 89 6C 24 18    56    57    41 56    48 83 EC 20    8B 81 68 70 2C 00";

    let tag = "events (queue overflow)";
    let Some(addr) = find(module, &SignatureHook { tag, signature: ENQUEUE_SIG, offset: 0 }) else {
        return false;
    };
    let Some(original) = detour_at(module, tag, addr, enqueue as *const u8) else {
        return false;
    };
    let _ = ENQUEUE.set(unsafe { std::mem::transmute::<usize, EnqueueFn>(original) });
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_ring_is_full_one_entry_before_write_meets_read() {
        assert!(queue_full(0, 63));
        assert!(queue_full(10, 9));
        assert!(!queue_full(0, 0));
        assert!(!queue_full(10, 8));
        assert!(!queue_full(63, 63));
    }
}
