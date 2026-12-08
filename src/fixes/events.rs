//! Script events and the map transitions that loading triggers start.

use crate::utils::{ModuleInfo, SignatureHook, inject_hook, write};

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
/// loading trigger stays blocked. Only the title init `FUN_140291820` sets
/// the entry back to -1. A script `Entry` command (`FUN_140456fc0`) replaces
/// it with a transition of its own.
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
