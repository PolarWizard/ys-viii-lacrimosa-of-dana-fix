//! The fishing minigame.

use crate::utils::{ModuleInfo, SignatureHook, inject_hook, read, write};

/// Gives a fish of the highest strength the same time per button prompt as
/// every other fish, so the Ancient Abyss can be caught on the first try.
///
/// # How it was found
///
/// `FUN_140152f10` picks the fish that bites and copies its strength, 0 to
/// 255, to the fishing manager's +0x34c4. The fight's step `FUN_140174f00`
/// draws the length of the next prompt from it, in 60 Hz steps:
///
/// ```text
/// (1 - strength / 255) * 30 + random * 20 + 2      ; one direction
/// (1 - strength / 255) * 60 + random * 30 + 5      ; spin the stick
/// (1 - strength / 255) * 15 + random * 30 + 2      ; none
/// ```
///
/// The division is between integers (`IMUL` by 0x80808081), so it gives 0 up
/// to 254 and 1 at 255. Only the Ancient Abyss has 255: its prompts last 2 to
/// 22 steps where any other fish's last 32 to 52. A press counts double in the
/// prompt's direction and a quarter against it, so prompts too short to follow
/// lose more than mashing wins. Each further try takes 5 off the strength
/// (never below 60), which is why the second one behaves.
///
/// # Why it works
///
/// The hook sits where `FUN_140152f10` has the final strength in EAX, R14 the
/// fishing manager, and lowers the stored one to 254. The line's total and
/// drain are computed from EAX afterwards, so the fish stays as strong as it
/// was.
pub fn hold_prompts(module: &ModuleInfo) -> bool {
    const PICKED_SIG: &str = "41 C7 86 A8 39 00 00 CD CC 4C 3E";
    const STRENGTH: usize = 0x34c4;
    const LONGEST_PROMPTS: i32 = 254;

    let sig = SignatureHook { tag: "fishing (prompt time)", signature: PICKED_SIG, offset: 0 };
    inject_hook(module, &sig, |ctx| unsafe {
        let strength = ctx.r14 as usize + STRENGTH;
        write(strength, read::<i32>(strength).min(LONGEST_PROMPTS));
    })
}
