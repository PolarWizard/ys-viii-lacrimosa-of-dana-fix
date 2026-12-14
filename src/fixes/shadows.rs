//! Real-time shadows.

use std::sync::OnceLock;

use crate::utils::{ModuleInfo, SignatureHook, detour_at, find, read, rip_target};

/// `FUN_140241150(chr, matrix, view, proj, scale)`, the blob draw.
type BlobFn = unsafe extern "system" fn(usize, usize, usize, usize, f32);
/// `FUN_1400304a0()`: the PC-system singleton.
type PcSystemFn = unsafe extern "system" fn() -> usize;

static BLOB: OnceLock<BlobFn> = OnceLock::new();
static PC_SYSTEM: OnceLock<PcSystemFn> = OnceLock::new();

/// The PC system's `ShadowCasters` setting; 0 is off.
const SHADOW_CASTERS: usize = 0x10c;

/// The blob draw, run only while the shadow map pass is skipped.
unsafe extern "system" fn blob(chr: usize, matrix: usize, view: usize, proj: usize, scale: f32) {
    unsafe {
        if read::<i32>(PC_SYSTEM.get().unwrap()() + SHADOW_CASTERS) == 0
            && let Some(original) = BLOB.get()
        {
            original(chr, matrix, view, proj, scale);
        }
    }
}

/// Removes the round blob shadow drawn under every character while the game
/// draws its real shadow map, which already holds the characters' shadows.
/// With Shadow Casters off there is no shadow map, and the blob stays.
///
/// # How it was found
///
/// The blob is the engine's "丸影" (round shadow; `inc/def.h` keeps it apart
/// from the real shadow, `INFOFLAG_NOREALSHADOW`). `FUN_140241150` builds it as
/// a 12-segment vertex-coloured disc at the character's feet (radius from
/// char+0x8f0 with a height-above-ground falloff, colour from the map's shadow
/// colour) and submits it through `FUN_1400066b0`. It is virtual slot +0x60 of
/// the base character class, inherited by party members, NPCs and monsters,
/// and DRAW_GAME3D (`FUN_14028e4b0`) calls it for every character after the
/// shadow map pass, ignoring any return value:
///
/// ```text
/// (**(code **)(*chr + 0x60))(chr, matrix, view, proj, 1.0f);
///
/// FUN_140241150:
/// MOV  RAX,RSP                 <- detoured
/// MOV  [RAX+0x18],R8
/// ...
/// ```
///
/// No setting gates it (`UseAllShadowWrite`, `UseMapShadow` and
/// `ShadowCasters` are not read there); only per-character no-shadow flags do.
/// The shadow map pass, `FUN_1402988a0`, draws only while `ShadowCasters`
/// (PC system +0x10c, read from settings.ini by `FUN_1401afbb0` and set by
/// the Options menu through `FUN_1401b3fa0`) is not 0:
///
/// ```text
/// 1402988e4  CALL FUN_1400304a0        ; the PC system   <- sig +0xf
/// 1402988e9  MOV  RCX,RAX
/// 1402988ec  CALL FUN_1401af650        ; its settings, +0xd8
/// 1402988f1  MOV  RCX,RAX
/// 1402988f4  CALL FUN_1401b6340        ; CMP [RCX+0x34],0; SETZ AL
/// 1402988f9  XOR  R12D,R12D
/// 1402988fc  TEST AL,AL
/// 1402988fe  JNZ  140298b6e            ; skips RENDER_SHADOWMAP
/// ```
///
/// With it at 0 the same test also clears the receivers' shadow flag
/// GameMain+0x1df8 (`FUN_14030b070`), so the blob is then the only shadow a
/// character has.
///
/// # Why it works
///
/// The function is detoured. While `ShadowCasters` is not 0, the test the
/// shadow map pass makes, the detour returns before anything is built or
/// submitted, so no character draws the disc; the real shadow map is a
/// separate pass. While it is 0 the detour runs the original, so the
/// characters keep the disc as their shadow. The setting is read on every
/// call, so a change in the Options menu applies from the next frame. Two
/// small-object classes override the slot with their own fixed blob
/// (`FUN_140241810`), which is left alone.
pub fn remove_blob_shadows(module: &ModuleInfo) -> bool {
    const BLOB_DRAW_SIG: &str = "48 8B C4    4C 89 40 18    48 89 50 10    55    53    41 55    48 8D A8 18 FC FF FF    \
         48 81 EC D0 04 00 00    F3 0F 10 81 EC 0E 00 00";
    const SHADOW_PASS_SIG: &str = "C7 81 48 DD 01 00 01 00 00 00    E8 ?? ?? ?? ??    E8 ?? ?? ?? ??    48 8B C8    \
         E8 ?? ?? ?? ??    48 8B C8    E8 ?? ?? ?? ??    45 33 E4    84 C0    0F 85";
    const PC_SYSTEM_CALL: usize = 0xf;

    let tag = "shadows (blobs)";
    let (Some(draw), Some(call)) = (
        find(module, &SignatureHook { tag, signature: BLOB_DRAW_SIG, offset: 0 }),
        find(module, &SignatureHook { tag, signature: SHADOW_PASS_SIG, offset: PC_SYSTEM_CALL }),
    ) else {
        return false;
    };
    // The PC system must be in place before the detour sends calls to `blob`.
    let _ = PC_SYSTEM.set(unsafe { std::mem::transmute::<usize, PcSystemFn>(rip_target(call, 1, 5)) });
    let Some(original) = detour_at(module, tag, draw, blob as *const u8) else {
        return false;
    };
    let _ = BLOB.set(unsafe { std::mem::transmute::<usize, BlobFn>(original) });
    true
}
