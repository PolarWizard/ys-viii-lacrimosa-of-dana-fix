//! The resolution the game renders at.

use std::sync::OnceLock;

use crate::utils::{ModuleInfo, SignatureHook, detour_at, find, inject_hook, log, log_warn};

/// Forces the configured output resolution, overriding `settings.ini`.
///
/// # How it was found
///
/// `ResolutionWidth` has a single xref, in the settings loader `FUN_1401afbb0`
/// (`GetPrivateProfileIntA("Settings", "ResolutionWidth", ...)`), which stores
/// width/height at PC-system +0xe0/+0xe4. Its only caller is the graphics init
/// `FUN_140023350`, which immediately fetches the settings block
/// (`FUN_1401af650`: `return this + 0xd8`, so width/height sit at block
/// +0x8/+0xc) and derives the frame size from it:
///
/// ```text
/// CALL FUN_1401afbb0          ; parse settings.ini
/// ...
/// CALL <PC-system getter>
/// MOV  RCX,RAX
/// CALL FUN_1401af650          ; RAX = settings block
///                             <- hook
/// LEA  RDX,[RSP+0x78]
/// MOV  RCX,RAX
/// CALL FUN_1401b5910          ; internal render size from block+0x8/+0xc
/// MOV  EAX,[RSP+0x78]
/// MOV  [DAT_14068d03c],EAX
/// ```
///
/// # Why it works
///
/// Nothing has consumed the two fields yet, and every size the frame depends on
/// is derived from them afterwards: the internal render size (next call), the
/// swap-chain globals `DAT_14068d034/038` (set from the block a few
/// instructions later), the startup window-mode apply `FUN_1401b2d60` (window
/// and back-buffer size, all window modes), and the second render-size
/// computation in `FUN_1401c3f60`, which runs after graphics init returns. The
/// hook fires once, during startup.
pub fn force_resolution(module: &ModuleInfo, w: u32, h: u32) -> bool {
    const SETTINGS_FETCH_SIG: &str = "E8 ?? ?? ?? ??    48 8B C8    E8 ?? ?? ?? ??    48 8D 54 24 ??    48 8B C8    \
         E8 ?? ?? ?? ??    8B 44 24 ??    89 05 ?? ?? ?? ??";
    const AFTER_FETCH: usize = 13;

    let sig = SignatureHook { tag: "force_resolution", signature: SETTINGS_FETCH_SIG, offset: AFTER_FETCH };
    inject_hook(true, module, &sig, move |ctx| {
        let settings = ctx.rax as usize;
        unsafe {
            *((settings + 0x8) as *mut u32) = w;
            *((settings + 0xc) as *mut u32) = h;
        }
        log(&format!("force_resolution: rendering at {w}x{h}"));
    })
}

/// The largest texture side a feature level 11_0 device accepts
/// (`D3D11_REQ_TEXTURE2D_U_OR_V_DIMENSION`).
const MAX_TEXTURE_SIDE: i32 = 16384;

/// `size` scaled down by one factor so that neither side exceeds
/// [`MAX_TEXTURE_SIDE`]; unchanged if neither does.
fn cap_to_texture_limit(size: [i32; 2]) -> [i32; 2] {
    let longest = size[0].max(size[1]);
    if longest <= MAX_TEXTURE_SIDE {
        return size;
    }
    size.map(|side| (i64::from(side) * i64::from(MAX_TEXTURE_SIDE) / i64::from(longest)) as i32)
}

/// `FUN_1401b5910(settings, out)`: writes the internal render size to `out`
/// and returns `out`.
type RenderSizeFn = unsafe extern "system" fn(usize, *mut [i32; 2]) -> *mut [i32; 2];

static RENDER_SIZE: OnceLock<RenderSizeFn> = OnceLock::new();

/// Runs the game's render-size computation, then caps its result.
unsafe extern "system" fn render_size(settings: usize, out: *mut [i32; 2]) -> *mut [i32; 2] {
    let out = unsafe { RENDER_SIZE.get().unwrap()(settings, out) };
    let size = unsafe { *out };
    let capped = cap_to_texture_limit(size);
    if capped != size {
        log_warn(&format!(
            "cap_render_size: {}x{} exceeds {MAX_TEXTURE_SIDE} per side, rendering at {}x{}",
            size[0], size[1], capped[0], capped[1]
        ));
        unsafe { *out = capped };
    }
    out
}

/// Caps the internal 3D render size at 16384 pixels per side, keeping its
/// aspect.
///
/// # How it was found
///
/// `FUN_1401b5910` computes the internal render size: the settings block's
/// width and height (+0x8/+0xc) times the RenderRes factor (+0x14: 0.5, 1,
/// 1.5 or 2), then the 16:9 clamp. It has no upper bound. Its callers are the
/// graphics init `FUN_140023350` (which stores the result in
/// `DAT_14068d03c`/`DAT_14068e0e0`, the size of the scene render targets),
/// `FUN_1401c3df0` and `FUN_1401c3f60`, all during startup. Its entry:
///
/// ```text
/// MOV   RAX,[RCX+0x8]         ; width and height     <- detour
/// MOV   R8,RDX                ; out
/// MOVSD XMM1,[1.0]
/// MOV   [RDX],RAX
/// MOV   EDX,[RCX+0x14]        ; RenderRes
/// TEST  EDX,EDX
/// ```
///
/// The device is created at feature level 11_0 only (`D3D11CreateDevice` at
/// 0x1400236a2 with one level, 0xb000), whose textures are at most 16384 per
/// side, so a 10240x2880 output at RenderRes 2.0 asks for 20480x5760 render
/// targets that `CreateTexture2D` rejects.
///
/// # Why it works
///
/// The detour runs the original, then scales both sides by
/// 16384 / (longest side) in integer arithmetic: the longest side becomes
/// exactly 16384 and the aspect holds to within one pixel, so the camera
/// aspect still matches. Sizes up to 16384 per side are returned unchanged.
/// It applies at every aspect ratio: at 16:9 and narrower the clamp lowers
/// only the height, so any output wider than 8192 pixels at RenderRes 2.0
/// exceeds the limit, and above 16:9 [`crate::fixes::scene::unclamp_render_size`]
/// keeps both sides.
pub fn cap_render_size(module: &ModuleInfo) -> bool {
    const RENDER_SIZE_SIG: &str = "48 8B 41 08    4C 8B C2    F2 0F 10 0D ?? ?? ?? ??    48 89 02    8B 51 14    85 D2";

    let tag = "cap_render_size";
    let Some(entry) = find(module, &SignatureHook { tag, signature: RENDER_SIZE_SIG, offset: 0 }) else {
        return false;
    };
    let Some(original) = detour_at(module, tag, entry, render_size as *const u8) else {
        return false;
    };
    let _ = RENDER_SIZE.set(unsafe { std::mem::transmute::<usize, RenderSizeFn>(original) });
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cap_keeps_sizes_within_the_limit() {
        assert_eq!(cap_to_texture_limit([15360, 4320]), [15360, 4320]);
        assert_eq!(cap_to_texture_limit([16384, 16384]), [16384, 16384]);
    }

    #[test]
    fn cap_scales_both_sides_by_the_longest() {
        assert_eq!(cap_to_texture_limit([20480, 5760]), [16384, 4608]);
        assert_eq!(cap_to_texture_limit([23040, 12960]), [16384, 9216]);
        assert_eq!(cap_to_texture_limit([4320, 32768]), [2160, 16384]);
    }
}
