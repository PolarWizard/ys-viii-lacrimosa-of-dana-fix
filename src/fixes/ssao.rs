//! The buffers of the game's own ambient occlusion (the SSAO setting; HBAO+
//! has its own).

use std::sync::atomic::{AtomicI32, Ordering::Relaxed};

use crate::utils::{ModuleInfo, SignatureHook, find, hook_at, read, write};

/// The internal render size, as the render-target creation stored it; the
/// game's own `_ssao` size until then.
static RENDER_SIZE: [AtomicI32; 2] = [AtomicI32::new(1920), AtomicI32::new(1080)];

/// The tallest `_ssao`: a taller render size (a render scale above 100 %)
/// keeps its aspect at this height. The game creates the three targets
/// whatever the ambient occlusion setting, and at 15360x4320 they would hold
/// 99.5 million pixels instead of the 24.9 million they hold at 7680x2160.
const MAX_HEIGHT: i32 = 2160;

/// The size of `_ssao`, and that of `_ssao2`/`_ssao3`.
fn buffer_sizes() -> ([i32; 2], [i32; 2]) {
    let [w, h] = [RENDER_SIZE[0].load(Relaxed), RENDER_SIZE[1].load(Relaxed)];
    let full = if h > MAX_HEIGHT { [(i64::from(w) * i64::from(MAX_HEIGHT) / i64::from(h)) as i32, MAX_HEIGHT] } else { [w, h] };
    (full, full.map(|side| side / 2))
}

/// Runs the game's SSAO at the internal render size, up to 2160 high, instead
/// of a fixed 1920x1080.
///
/// # How it was found
///
/// `FUN_14027da70` (0x14027da70) stores the internal render size in
/// CGame +0x24ecec/+0x24ecf0, fills 31 render-target descriptions of 0x30
/// bytes on its stack and creates them into the table CGame +0x251a90. All
/// take their size from the render size except three, which get immediates:
/// `_ssao` (entry 0x17) 1920x1080, `_ssao2` and `_ssao3` (0x18, 0x19) 960x540:
///
/// ```text
/// MOV dword ptr [RBP+0x3cc],0x780   ; _ssao width
/// MOV dword ptr [RBP+0x3d0],0x438
/// ...
/// MOV dword ptr [RBP+0x3fc],0x3c0   ; _ssao2
/// MOV dword ptr [RBP+0x400],0x21c
/// ...
/// MOV dword ptr [RBP+0x42c],0x3c0   ; _ssao3
/// MOV dword ptr [RBP+0x430],0x21c
///                                   <- hook, RSI = CGame
/// ```
///
/// The three passes between the profiler markers `DRAWSSAOBUF` and `DRAWSSAO`
/// in `FUN_14028e4b0` repeat those sizes as literals. They draw quads in
/// target pixels (the 2D scale is 1.0 on a render target):
///
/// * `FUN_1402870c0` renders the occlusion into `_ssao`: viewport
///   `(0, 0, 0x780, 0x438)` at 0x1402872a1, quad `floorf(1920.0)` x
///   `floorf(1080.0)` at 0x140287492. Its shader constants come from the
///   depth texture and the render size.
/// * `FUN_140277780` blurs `_ssao` into `_ssao2`, then `_ssao2` into
///   `_ssao3`: viewport `(0, 0, 0x3c0, 0x21c)` at 0x140277951, quad 960x540
///   (XMM10, XMM9), and the blur shader's `uvminmax` upper bound, the source
///   area over the source texture's size: 1920x1080 (XMM11, XMM12) for the
///   first pass, 960x540 for the second. The sample offsets are 2 / the
///   source texture's size.
/// * `FUN_140286cd0` multiplies `_ssao3` over the scene target with a quad
///   of the render size whose far corner has the texture coordinates
///   (960, 540), in texels, stored at 0x140286f4c and 0x140286f62.
///
/// `pcshader/custom/ssao_p.shd`, `ssao_vv.shd`, `blur_p.shd` and
/// `blur_vv.shd` hold none of 1920, 1080, 960, 540 or their reciprocals. No
/// other code uses the three targets.
///
/// # Why it works
///
/// One hook after the last immediate is stored overwrites the three
/// descriptions with the render size (at most 2160 high) and half of it, before
/// the creation loop reads them. Four hooks give the passes the same numbers:
/// the viewport arguments (R9D and the stack slot at RSP+0x20) and the quad
/// floats of the first two passes, the blur's source areas, and the composite's
/// texture coordinates. Viewport, quad and target then agree again, `uvminmax`
/// is the whole source texture as before, and the composite samples all of
/// `_ssao3`. At 1920x1080 every value equals the literal it replaces. The
/// buffers get the scene's aspect, so a texel covers the same share of the
/// screen in both directions at every aspect ratio, and the blur's two-texel
/// offsets shrink with the texel. The game creates the three targets whatever
/// the ambient occlusion setting, so they hold 1.5 times the pixels of the
/// render size, or of its aspect at 2160 high, instead of 3.1 million. The
/// composite stretches `_ssao3` over the render size whatever its size, as it
/// stretched 960x540 before.
///
/// Nothing is hooked unless all five sites are found. The pass hooks are
/// installed first and write the game's own numbers until the targets hook,
/// installed last, has stored a render size, so a failed install leaves the
/// passes and the targets in agreement.
pub fn match_render_size(module: &ModuleInfo) -> bool {
    const DESCS_SIG: &str = "C7 85 2C 04 00 00 C0 03 00 00    C7 85 30 04 00 00 1C 02 00 00";
    const AFTER_DESCS: usize = 20;
    const GENERATE_VIEWPORT_SIG: &str =
        "41 B9 80 07 00 00    45 33 C0    C7 44 24 20 38 04 00 00    33 D2    8B 08    89 8B ?? ?? ?? ??";
    const FILTER_VIEWPORT_SIG: &str =
        "41 B9 C0 03 00 00    45 33 C0    C7 44 24 20 1C 02 00 00    33 D2    48 8B 49 28";
    const AFTER_VIEWPORT_ARGS: usize = 17;
    const GENERATE_QUAD_SIG: &str = "E8 ?? ?? ?? ??    0F 28 F0    F3 0F 10 05 ?? ?? ?? ??    E8 ?? ?? ?? ??    \
         F3 0F 10 0D ?? ?? ?? ??    0F 57 DB    49 8B 8F ?? ?? ?? ??";
    const AFTER_QUAD_SIZE: usize = 29;
    const COMPOSITE_UV_SIG: &str = "F3 0F 10 1D ?? ?? ?? ??    F3 0F 11 44 24 48    66 0F 6E 90 ?? ?? ?? ??    \
         66 0F 6E 88 ?? ?? ?? ??    F3 0F 11 5C 24 40    88 5C 24 38";
    const AFTER_UV_STORES: usize = 36;

    const RENDER_SIZE_FIELD: usize = 0x24ecec;
    const SSAO_DESC_SIZE: usize = 0x3cc;
    const DESC_STRIDE: usize = 0x30;
    const VIEWPORT_HEIGHT_ARG: usize = 0x20;
    const UV_CORNER: usize = 0x40;

    let site = |tag, signature, offset| find(module, &SignatureHook { tag, signature, offset });
    let (Some(descs), Some(generate_viewport), Some(generate_quad), Some(filter), Some(composite)) = (
        site("ssao (render size, targets)", DESCS_SIG, AFTER_DESCS),
        site("ssao (render size, generate viewport)", GENERATE_VIEWPORT_SIG, AFTER_VIEWPORT_ARGS),
        site("ssao (render size, generate quad)", GENERATE_QUAD_SIG, AFTER_QUAD_SIZE),
        site("ssao (render size, blur)", FILTER_VIEWPORT_SIG, AFTER_VIEWPORT_ARGS),
        site("ssao (render size, composite)", COMPOSITE_UV_SIG, AFTER_UV_STORES),
    ) else {
        return false;
    };

    hook_at(module, "ssao (render size, generate viewport)", generate_viewport, |ctx| {
        let ([w, h], _) = buffer_sizes();
        ctx.r9 = w as u64;
        unsafe { write(ctx.rsp as usize + VIEWPORT_HEIGHT_ARG, h) };
    }) && hook_at(module, "ssao (render size, generate quad)", generate_quad, |ctx| {
        let ([w, h], _) = buffer_sizes();
        ctx.xmm0.f32()[0] = w as f32;
        ctx.xmm6.f32()[0] = h as f32;
    }) && hook_at(module, "ssao (render size, blur)", filter, |ctx| {
        let ([w, h], [half_w, half_h]) = buffer_sizes();
        ctx.r9 = half_w as u64;
        unsafe { write(ctx.rsp as usize + VIEWPORT_HEIGHT_ARG, half_h) };
        ctx.xmm10.f32()[0] = half_w as f32;
        ctx.xmm9.f32()[0] = half_h as f32;
        ctx.xmm11.f32()[0] = w as f32;
        ctx.xmm12.f32()[0] = h as f32;
    }) && hook_at(module, "ssao (render size, composite)", composite, |ctx| {
        let (_, [half_w, half_h]) = buffer_sizes();
        let corner = ctx.rsp as usize + UV_CORNER;
        unsafe {
            write(corner, half_w as f32);
            write(corner + 8, half_h as f32);
        }
    }) && hook_at(module, "ssao (render size, targets)", descs, |ctx| {
        let [w, h] = unsafe { read::<[i32; 2]>(ctx.rsi as usize + RENDER_SIZE_FIELD) };
        RENDER_SIZE[0].store(w, Relaxed);
        RENDER_SIZE[1].store(h, Relaxed);
        let (full, half) = buffer_sizes();
        let desc = ctx.rbp as usize + SSAO_DESC_SIZE;
        unsafe {
            write(desc, full);
            write(desc + DESC_STRIDE, half);
            write(desc + 2 * DESC_STRIDE, half);
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn buffers_follow_the_render_size_up_to_2160_high() {
        let sizes = |w, h| {
            RENDER_SIZE[0].store(w, Relaxed);
            RENDER_SIZE[1].store(h, Relaxed);
            buffer_sizes()
        };
        assert_eq!(sizes(7680, 2160), ([7680, 2160], [3840, 1080]));
        assert_eq!(sizes(15360, 4320), ([7680, 2160], [3840, 1080]));
        assert_eq!(sizes(1920, 1080), ([1920, 1080], [960, 540]));
    }
}
