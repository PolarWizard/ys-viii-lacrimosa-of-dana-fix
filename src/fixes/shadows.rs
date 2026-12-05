//! Real-time shadows.

use crate::utils::{ModuleInfo, log, log_error, pattern_scan, write_code};

/// Renders the shadow map at 16384x16384, the largest texture D3D11 allows,
/// whatever `ShadowResolution` says.
///
/// # How it was found
///
/// settings.ini `ShadowResolution` is read only through `FUN_1401b5f50`, which
/// maps it to the shadow map's side length:
///
/// ```text
/// MOV  EDX,[RCX+0x3c]          ; ShadowResolution
/// TEST EDX,EDX
/// JZ   -> MOV EAX,0x800; RET   ; 0: 2048
/// SUB  EDX,1
/// JZ   -> MOV EAX,0x1000; RET  ; 1: 4096
/// CMP  EDX,1
/// JNZ  -> RET                  ; other values: RAX unchanged
/// MOV  EAX,0x2000; RET         ; 2: 8192
/// ```
///
/// Its callers create the square shadow render target (`FUN_14027ed00`, which
/// also stores the size for the pass viewport at CGame+0x24ecf4/f8) and fit
/// the light camera (`FUN_1401ffaa0`). The fitter scales the shadow-texture
/// matrix by the stored size over the getter's value, per axis
/// (`(float)[CGame+0x24ecf4] / (float)FUN_1401b5f50(...)`); nothing in it
/// rounds the light camera to whole texels. The box it fits follows the
/// camera's position, yaw, pitch and field of view, not the map's extent.
///
/// # Why it works
///
/// Replacing the getter's first bytes with `MOV EAX,0x4000; RET` makes every
/// caller agree on 16384, so the size ratio stays 1.0 and the one
/// orthographic shadow map covers the same area with 4x the texels per side
/// of the game's highest setting (16x those of the default). It costs about
/// 1 GiB of video memory for a 32-bit depth map, and more fill when
/// rendering casters.
pub fn max_shadow_resolution(module: &ModuleInfo) -> bool {
    const RESOLUTION_GETTER_SIG: &str =
        "8B 51 3C    85 D2    74 16    83 EA 01    74 0B    83 FA 01    75 11    B8 00 20 00 00    C3";
    const RETURN_16384: [u8; 6] = [0xB8, 0x00, 0x40, 0x00, 0x00, 0xC3];

    let Some(getter) = pattern_scan(module.address, RESOLUTION_GETTER_SIG) else {
        log_error("shadow_resolution: getter not found");
        return false;
    };
    write_code(getter, &RETURN_16384);
    log(&format!("shadow_resolution: 16384 @ {}+{:x}", module.name, module.rva(getter)));
    true
}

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
