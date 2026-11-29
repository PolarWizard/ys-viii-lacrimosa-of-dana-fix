//! How far away the world's placed objects and foliage stay drawn.

use crate::utils::{ModuleInfo, SignatureHook, find, hook_at};

/// How many times farther than the game's own setting groups stay drawn.
const DISTANCE_SCALE: f32 = 16.0;

/// Keeps placed objects and foliage drawn [`DISTANCE_SCALE`] times farther
/// from the camera than the game's draw-distance setting allows.
///
/// # How it was found
///
/// settings.ini `DrawDistance` (0..3) lands at PC settings +0x128, is copied
/// to the settings block +0x50, and is read only by `FUN_1401b58a0`, which
/// returns a scale: 0 -> 0.5, 2 -> 2.0, 3 -> 4.0, anything else 1.0. Three
/// object-group builders turn that scale into a per-group cell margin, a
/// short at group+0x30:
///
/// ```text
/// CALL  FUN_1401b58a0          ; XMM0 = scale
/// MULSS XMM0,[40.0]            <- hook   ; FUN_1404a99e0: margin = scale * 40
///
/// CALL  FUN_1401b58a0
/// MULSS XMM0,XMM6              <- hook   ; FUN_14042d970, FUN_14042f1b0 (XMM6 = 40.0)
/// CVTTSS2SI EAX,XMM0
/// SHL   AX,0x2                 ; margin = scale * 160
/// MOV   word ptr [RBX+0x30],AX
/// ```
///
/// `FUN_1404aafa0` reads the margin (`MOVSX EAX,word ptr [R14+0x30]`), pads
/// each 0x48-byte cell's XY box by it and tests the field camera's position
/// against the padded box (`FUN_1403feec0`). Inside, the cell's alpha
/// (cell+0x20) ramps up and its objects are processed; outside, it ramps down
/// at 0.075 per frame, which is the fade-out of distant foliage and props.
///
/// # Why it works
///
/// Scaling XMM0 before the multiply widens every group's margin, so cells
/// switch on and finish fading in [`DISTANCE_SCALE`] times farther away. The
/// setting's other readers (character activation ranges in `FUN_14021cb60`)
/// keep the game's values. The margin is a 16-bit short shifted left by 2 at
/// two sites, so scale * [`DISTANCE_SCALE`] * 40 must stay below 8192: the
/// setting's maximum, 4.0, gives 4 * 16 * 40 = 2560.
pub fn extend_draw_distance(module: &ModuleInfo) -> bool {
    const GROUP_SIG: &str = "F3 0F 59 05 ?? ?? ?? ??    48 8D 5F 70    33 ED    48 89 9C 24 A8 00 00 00";
    const GROUP_WIDE_SIG: &str = "F3 0F 59 C6    F3 0F 2C C0    66 C1 E0 02    66 89 43 30    48 83 ED 01";
    const GROUP_WIDE_R14_SIG: &str = "F3 0F 59 C6    F3 0F 2C C0    66 C1 E0 02    66 41 89 46 30    4C 8B 74 24 70";

    let sites = [GROUP_SIG, GROUP_WIDE_SIG, GROUP_WIDE_R14_SIG]
        .map(|signature| SignatureHook { tag: "draw_distance", signature, offset: 0 });
    let Some(found) = sites.iter().map(|sig| find(module, sig)).collect::<Option<Vec<_>>>() else {
        return false;
    };
    found.into_iter().all(|addr| {
        hook_at(module, "draw_distance", addr, |ctx| {
            ctx.xmm0.f32()[0] *= DISTANCE_SCALE;
        })
    })
}
