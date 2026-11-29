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
/// also stores the size for the pass viewport at CGame+0x24ecf4/f8) and snap
/// the light camera to whole texels (`FUN_1401ffaa0`).
///
/// # Why it works
///
/// Replacing the getter's first bytes with `MOV EAX,0x4000; RET` makes every
/// caller agree on 16384, so the one orthographic shadow map covers the same
/// area with 4x the texels per side of the game's highest setting (16x those
/// of the default). It costs about 1 GiB of video memory for a 32-bit depth
/// map, and more fill when rendering casters.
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
