//! Removing the three 16:9 locks on the 3D image (see [`crate::fixes`]):
//!
//! 1. [`unclamp_render_size`]: the internal render size.
//! 2. [`fix_camera_aspect`]: the field camera's aspect.
//! 3. [`fix_scene_viewport`]: the viewport the composite resolves to.
//!
//! [`fix_screen_copy_uv`] extends 3 to the blur/heat-haze copy.

use crate::fixes::commands;
use crate::utils::{ModuleInfo, SignatureHook, inject_hook, log, log_error, pattern_scan, pattern_scan_all, write_code};

/// Removes the 16:9 clamp on the internal 3D render size.
///
/// # How it was found
///
/// The scene render targets are sized from `DAT_14068d03c`/`DAT_14068e0e0`,
/// written once, in the graphics init `FUN_140023350`, from the output of
/// `FUN_1401b5910`. That function scales the configured resolution by the
/// RenderRes factor (0.5/1/1.5/2), then clamps the aspect:
///
/// ```text
/// +7c  COMISD XMM1,[1.7877777]   ; w/h, as double
/// +84  JBE    +a0
/// +86  SHL    ECX,4              ; w = h*16/9, the /9 via the 0x38e38e39
/// +89  MOV    EAX,0x38e38e39     ;   reciprocal-multiply idiom
///      ...                       ; store clamped w, RET
/// +a0  COMISD [1.7677777],XMM1   ; narrower than 16:9: h = w*9/16
/// ```
///
/// # Why it works
///
/// `JBE` -> `JMP` (`76` -> `EB`, same rel8) always takes the height branch,
/// which only clamps aspects below 1.7677777, so wide sizes return unclamped
/// and 16:9-or-narrower is unaffected. The render targets then match the
/// output aspect that [`fix_camera_aspect`] projects for. The function runs
/// only at startup (callers `FUN_1401c3f60`, `FUN_140023350`).
pub fn unclamp_render_size(module: &ModuleInfo) -> bool {
    const CLAMP_SIG: &str = "66 0F 2F 0D ?? ?? ?? ??    76 ??    C1 E1 04    B8 39 8E E3 38";
    const JBE_OFFSET: usize = 8;

    let Some(hit) = pattern_scan(module.address, CLAMP_SIG) else {
        log_error("render_size: clamp not found");
        return false;
    };
    write_code(hit + JBE_OFFSET, &[0xEB]);
    log(&format!("render_size: 16:9 clamp disabled @ {}+{:x}", module.name, module.rva(hit + JBE_OFFSET)));
    true
}

/// Sets the field camera's aspect to the output aspect.
///
/// # How it was found
///
/// Scanning for the 16/9 immediate (`0x3fe38e39`) in `MOV dword ptr
/// [reg+disp32],imm32` stores gives exactly two hits, both on camera+0x830:
///
/// ```text
/// FUN_1402061b0  C7 87 30 08 00 00 39 8E E3 3F   MOV [RDI+0x830],0x3fe38e39
/// FUN_140206980  C7 83 30 08 00 00 39 8E E3 3F   MOV [RBX+0x830],0x3fe38e39
/// ```
///
/// Both callers (GameMain's init `FUN_140291820`, and `FUN_1402f5970`) pass
/// `LEA RCX,[RDI+0x1e18]`, the field camera embedded in GameMain. Readers of
/// +0x830 are the perspective builds in `FUN_1401fbac0` and `FUN_1401fd170`
/// (passed as the aspect argument), `FUN_1401fef60`, and the frustum culling
/// `FUN_140208e20`.
///
/// # Why it works
///
/// A larger aspect lowers `m00` and widens the horizontal FOV at the same
/// vertical FOV. Culling reads the same field, so geometry at the sides is not
/// culled, and world-anchored 2D (damage numbers, enemy gauges) is projected
/// through the same camera matrices. The imm32 at +6 is patched in place; the
/// ModRM byte is wildcarded since the two sites use different base registers.
pub fn fix_camera_aspect(module: &ModuleInfo, aspect: f32) -> bool {
    const ASPECT_STORE_SIG: &str = "C7 ?? 30 08 00 00    39 8E E3 3F";
    const IMM_OFFSET: usize = 6;

    let hits = pattern_scan_all(module.address, ASPECT_STORE_SIG);
    for &hit in &hits {
        write_code(hit + IMM_OFFSET, &aspect.to_le_bytes());
        log(&format!("camera_aspect: 16/9 -> {aspect:.4} @ {}+{:x}", module.name, module.rva(hit)));
    }
    if hits.is_empty() {
        log_error("camera_aspect: 16/9 stores not found");
    }
    !hits.is_empty()
}

/// Makes COPY2FULLSCREEN, the composite of the scene render target onto the
/// back buffer, cover the whole back buffer instead of the fit rect.
///
/// # How it was found
///
/// Enumerating the `RSSetViewports` call sites (context vtable +0x160) leads to
/// the bind-resolution logic in `FUN_1400141d0` (see [`crate::fixes`]).
/// `FUN_14027cf10`, entered with the debug marker "COPY2FULLSCREEN", binds the
/// back buffer and then records render state. The depth-state entries it
/// records first are exempt from bind resolution, so the entry that resolves
/// the bind is alpha test off (type 2, sub 2), which selects the fit rect.
///
/// ```text
/// MOV  R14,RCX                  ; field object, [R14+0x1e00] = game object
/// ...
/// MOV  RCX,RDI                  ; renderer
/// CALL <SetRenderTargetCached>  ; bind back buffer
///                               <- hook
/// XOR  R9D,R9D
/// MOV  [RSP+0x20],R13D
/// LEA  EDX,[R13+0x7]            ; first render-state record
/// ```
///
/// # Why it works
///
/// A viewport command (type 0xd) recorded at the hook is the first command
/// after the bind. It is not a fit-rect trigger, so the bind resolves to the
/// full target, and the command then sets its own rect, `(0, 0, w, h)`. The
/// composite quad spans the full canvas, so it now fills the output.
/// DRAW_OVERLAYS and DRAW_BLUR&KAGERO inherit this viewport until
/// [`crate::fixes::hud::fix_hud_viewport`] restores the fit rect for the 2D
/// pass.
pub fn fix_scene_viewport(module: &ModuleInfo, w: i32, h: i32) -> bool {
    const SCENE_BIND_SIG: &str =
        "44 88 6C 24 20    48 8B CF    E8 ?? ?? ?? ??    45 33 C9    44 89 6C 24 20    41 8D 55 07";
    const AFTER_BIND: usize = 13;

    let sig = SignatureHook { tag: "scene_viewport", signature: SCENE_BIND_SIG, offset: AFTER_BIND };
    inject_hook(true, module, &sig, move |ctx| {
        commands::record_viewport(ctx.rdi as usize, 0, 0, w, h);
    })
}

/// Makes the DRAW_BLUR&KAGERO screen copy sample the whole back buffer.
///
/// # How it was found
///
/// Among the readers of the fit rect (PC-system +0x1c..+0x28), `FUN_1400137a0`
/// builds a full-viewport quad (NDC +-1) that copies the back-buffer texture
/// into a work texture, with UVs = fit rect / texture size:
///
/// ```text
/// CALL [RAX+0x50]           ; ID3D11Texture2D::GetDesc
/// CALL <PC-system getter>
/// MOV  EDX,[vb write offset]
/// MOV  ESI,[RAX+0x24]       ; fit x
/// MOV  R14D,[RAX+0x28]      ; fit y
/// MOV  R15D,[RAX+0x1c]      ; fit w
/// MOV  R12D,[RAX+0x20]      ; fit h
///                           <- hook
/// ```
///
/// # Why it works
///
/// With the composite widened, fit-rect UVs would copy only the centre 16:9
/// and stretch it across the screen. The back-buffer textures are allocated at
/// the swap-chain size (`FUN_14002a820`), so `(0, 0, w, h)` gives UVs 0..1.
pub fn fix_screen_copy_uv(module: &ModuleInfo, w: i32, h: i32) -> bool {
    const FIT_LOADS_SIG: &str =
        "E8 ?? ?? ?? ??    8B 15 ?? ?? ?? ??    8B 70 24    44 8B 70 28    44 8B 78 1C    44 8B 60 20";
    const AFTER_LOADS: usize = 26;

    let sig = SignatureHook { tag: "screen_copy_uv", signature: FIT_LOADS_SIG, offset: AFTER_LOADS };
    inject_hook(true, module, &sig, move |ctx| {
        ctx.rsi = 0;
        ctx.r14 = 0;
        ctx.r15 = w as u64;
        ctx.r12 = h as u64;
    })
}
