//! Real-time shadows.

use crate::utils::{ModuleInfo, log, log_error, pattern_scan, write_code};

/// Removes the round blob shadow drawn under every character, which the
/// game draws on top of the real shadow map.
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
/// MOV  RAX,RSP                 <- patched to RET
/// MOV  [RAX+0x18],R8
/// ...
/// ```
///
/// No setting gates it (`UseAllShadowWrite`, `UseMapShadow` and
/// `ShadowCasters` are not read there); only per-character no-shadow flags do.
///
/// # Why it works
///
/// A `RET` at the function's entry returns before it builds or submits
/// anything, so no character draws the disc; the real shadow map is a separate
/// pass. Two small-object classes override the slot with their own fixed blob
/// (`FUN_140241810`), which is left alone.
pub fn remove_blob_shadows(module: &ModuleInfo) -> bool {
    const BLOB_DRAW_SIG: &str = "48 8B C4    4C 89 40 18    48 89 50 10    55    53    41 55    48 8D A8 18 FC FF FF    \
         48 81 EC D0 04 00 00    F3 0F 10 81 EC 0E 00 00";

    let Some(draw) = pattern_scan(module.address, BLOB_DRAW_SIG) else {
        log_error("blob_shadows: draw not found");
        return false;
    };
    write_code(draw, &[0xC3]);
    log(&format!("blob_shadows: removed @ {}+{:x}", module.name, module.rva(draw)));
    true
}
