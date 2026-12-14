//! Monster behaviour.

use crate::utils::{ModuleInfo, SignatureHook, find, log, write_code};

/// Makes monsters that flee run straight away from the player, instead of
/// along the mirror image of the direction towards the player.
///
/// # How it was found
///
/// `CCharMgr::UpdateAI` (`FUN_14022e3a0`) turns an actor's move mode into a
/// yaw (actor+0x90c). The yaw `y` faces the direction `(-sin y, -cos y)`, and
/// the modes that face a direction `d` store `atan2(d.x, d.y) + pi`. The
/// ESCAPE mode (4, entered through `AIACT_ESC` by 28 regular monster AI
/// files) builds the direction towards the threat the same way, as a vector
/// at actor+0x11dc, then stores `pi - a` where `a` is its `atan2`:
///
/// ```text
/// MOVSS XMM0,[RSI+0x11dc]      ; sig start, 0x14022fac3
/// CALL  Math_Atan2             ; 0x14004c090, XMM0 = a
/// MOVSS XMM6,[DAT_1405b24cc]
/// MOVAPS XMM1,XMM8             ; XMM8 = pi    <- these 8 bytes become
/// SUBSS XMM1,XMM0              ;                 MOVAPS XMM1,XMM0 (3 bytes)
///                              ;                 and a 5-byte NOP
/// MOVSS [RSI+0x90c],XMM1       ; yaw
/// ```
///
/// `pi - a` faces the toward-threat direction mirrored in x, so a fleeing
/// monster runs away only when the player is directly beside it along x,
/// towards the player when the player is straight ahead or behind along y,
/// and sideways on diagonals.
///
/// # Why it works
///
/// The toward-threat direction is the one the other modes face with yaw
/// `a + pi`, so yaw `a` faces exactly away from the threat. The stored yaw is
/// wrapped to [-pi, pi] by the code that follows, and `a` already lies in it.
/// Nothing else in the mode changes: its timers, radius and the random
/// sidestep offset at actor+0x1210 apply as before. The eight bytes keep
/// their length, so no branch target moves, and nothing here depends on the
/// aspect ratio or the frame rate.
pub fn flee_straight_away(module: &ModuleInfo) -> bool {
    const HEADING_SIG: &str = "F3 0F 10 86 DC 11 00 00    E8 ?? ?? ?? ??    F3 0F 10 35 ?? ?? ?? ??    41 0F 28 C8    F3 0F 5C C8    F3 0F 11 8E 0C 09 00 00";
    const PI_MINUS_A: usize = 0x15;
    // MOVAPS XMM1,XMM0 then a 5-byte NOP.
    const YAW_IS_A: [u8; 8] = [0x0F, 0x28, 0xC8, 0x0F, 0x1F, 0x44, 0x00, 0x00];

    let Some(hit) = find(module, &SignatureHook { tag: "ai (flee heading)", signature: HEADING_SIG, offset: PI_MINUS_A }) else {
        return false;
    };
    write_code(hit, &YAW_IS_A);
    log(&format!("ai (flee heading): yaw = a @ {}+{:x}", module.name, module.rva(hit)));
    true
}
