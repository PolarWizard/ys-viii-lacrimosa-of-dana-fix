//! Sun shadows on the traced scene's surfaces through the game's own pixel
//! shaders: for each static receiver the game draws, and each character the
//! shadow pass drew that the game draws with its usual lift, its shadow
//! input is swapped for a screen-space mask that Vulkan encodes before the
//! draw from the sun's slot of the point lights' mask ([`super::point`]),
//! which traces the sun and softens it by the blockers' distance. On from
//! the config; in builds with developer keys Numpad 2 switches it.

use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::c_void;
use std::mem::ManuallyDrop;
#[cfg(feature = "autotest")]
use std::sync::atomic::AtomicU32;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering::Relaxed};
use std::sync::{LazyLock, Mutex};
use std::time::{Duration, Instant};

use ash::vk;
use grapnel::Context;
use windows::Win32::Graphics::Direct3D11::{
    D3D11_BIND_CONSTANT_BUFFER, D3D11_BIND_DEPTH_STENCIL, D3D11_BUFFER_DESC, D3D11_CPU_ACCESS_WRITE, D3D11_MAP_WRITE_DISCARD,
    D3D11_MAPPED_SUBRESOURCE, D3D11_REQ_TEXTURE2D_U_OR_V_DIMENSION, D3D11_TEXTURE2D_DESC, D3D11_USAGE_DYNAMIC, ID3D11Buffer, ID3D11Device,
    ID3D11DeviceContext1, ID3D11RenderTargetView, ID3D11ShaderResourceView, ID3D11Texture2D,
};
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8_UNORM;
use windows::core::Interface;

use super::super::gpu::{self, Res, bytes_of, compute_pipeline, err, wait};
use super::super::{INTEROP, Interop};
use super::capture::{MeshKey, SKINNED_FAMILIES, STATIC_FAMILIES, bound_shader, copy_mapped, instance_stream, shader_name};
use super::math::{multiply, wide};
use super::tracer::Image;
use super::TRACER;
use crate::utils::{ModuleInfo, SUMMARY_PERIOD, SignatureHook, find, hook_at, lock, log, log_error, log_warn, read};

/// The encode: it takes the visibility from the sun's slot of the point
/// lights' mask, which holds the shadow map's share of the casters the
/// scene lacks.
const ENCODE_SHADER: &[u8] = include_bytes!("../shaders/shadow_encode.spv");

/// Timestamps per mask pass: its start and the encode's end.
const STAMPS: u32 = 2;

/// The renderer's Present count.
pub(super) const PRESENTS: usize = 0x644fc;

/// `Gfx_RecordSetCB`'s stage numbers for the vertex and pixel shaders.
const VS: u32 = 5;
const PS: u32 = 6;

/// The largest constant buffer copied, and the size of the copies bound in
/// place of the game's.
const CB_SIZE: usize = 4096;

/// Where in a receiver's vertex shader cb0 the shadow matrix sits, and where
/// in its pixel shader cb0 the shadow filter mode does.
const SHADOW_MATRIX: usize = 0xc0;
const FILTER_MODE: usize = 0x2c;
/// The bytes of a vertex shader cb0 copy the draws read: the world, view and
/// projection matrices and the shadow matrix.
pub(super) const VS_READ: usize = SHADOW_MATRIX + 64;
/// The smallest pixel shader cb0 that holds the filter mode: six registers
/// before the lights. The 0x20- and 0x50-byte layouts of other materials
/// hold something else at `FILTER_MODE`.
const PS_LEAST: usize = 0x60;

/// How much nearer the sun, in the shadow map's depth before the divide, the
/// game reads the map for a character than for the other receivers, where it
/// lifts one: setting a draw's vertex constants, `Material_SetShaderConstants`
/// (0x140308e50) lowers the shadow matrix's depth translation by
/// 2 (offset + 0.22) at `ys8.exe+0x309170` to `+0x3091a4`. That code is the
/// default case of its switch on the draw's program slot (0x1403090e5),
/// and it runs only for a draw whose parameters hold flag 0x8000 at +0x48
/// (0x140308f49) or whose slot is 0x0a, 0x0e, 0x12 or 0x37 (the bit set
/// 0x80000000044400, 0x140308f62), and only while the scene constants
/// (0x1406cb660) have +0x48 clear and +0x4c set; any other draw goes on
/// unlifted (0x1403090e9). `ArgBase_DrawAllObjects` (0x1402744f0) sets +0x4c
/// around the objects' draws and puts each character's own +0x8f8 at +0x50,
/// the offset, before its draw (0x1402745b9). The offset is 0 unless an
/// event script sets it (`SetShadowOffsetChr`), so the lift is 0.44, about
/// 58 cm along the light on a field map: a body is shadowed by itself only
/// from farther than that. At the Baja Tower moat (mp6326) every character
/// is drawn unlifted, its shadow matrix the static receivers' own and its
/// offset 0, so one of those conditions fails there.
pub(super) const CHARACTER_LIFT: f32 = 0.44;

/// How far apart, in the shadow map's depth before the divide, two depth
/// translations may lie and count as `CHARACTER_LIFT` apart: well over f32's
/// rounding at the depths the matrix holds, hundreds, and under a hundredth
/// of the lift.
const LIFT_TOLERANCE: f32 = 0.004;

/// The traced shadows: on from the config, switched with Numpad 2 in builds
/// with developer keys.
pub(super) static TRACED: AtomicBool = AtomicBool::new(false);
/// Set once a target too large for the mask has been logged.
static TOO_LARGE: AtomicBool = AtomicBool::new(false);
/// Set once the game's shadow casters being off has been logged.
static CASTERS_OFF: AtomicBool = AtomicBool::new(false);
/// Set once both draw hooks are in: without them the key does nothing, as
/// nothing would clear the constant copies or put back a swap.
static INSTALLED: AtomicBool = AtomicBool::new(false);

/// For the test harness, the last main pass's: draws whose shadow input was
/// swapped, those of them with the shadow map at t2, receiver draws left
/// vanilla, the mask's size (width << 16 | height), the mask passes, and
/// their wait, flush and submit's CPU time in microseconds.
#[cfg(feature = "autotest")]
pub static LAST_SHADOW_SUBSTITUTED: AtomicU32 = AtomicU32::new(0);
#[cfg(feature = "autotest")]
pub static LAST_SHADOW_AT_T2: AtomicU32 = AtomicU32::new(0);
#[cfg(feature = "autotest")]
pub static LAST_SHADOW_VANILLA: AtomicU32 = AtomicU32::new(0);
#[cfg(feature = "autotest")]
pub static LAST_SHADOW_MASK: AtomicU32 = AtomicU32::new(0);
#[cfg(feature = "autotest")]
pub static LAST_SHADOW_PASSES: AtomicU32 = AtomicU32::new(0);
#[cfg(feature = "autotest")]
pub static LAST_SHADOW_SUBMIT_US: AtomicU32 = AtomicU32::new(0);
/// The mask passes' mean GPU time over the last log line's 5 seconds, in
/// microseconds.
#[cfg(feature = "autotest")]
pub static LAST_SHADOW_GPU_US: AtomicU32 = AtomicU32::new(0);
/// For the test harness, the sun's angular radius in degrees (f32 bits)
/// used in place of `SUN_RADIUS`, 0 included; NaN keeps it.
#[cfg(feature = "autotest")]
pub static TEST_SUN_RADIUS: AtomicU32 = AtomicU32::new(u32::MAX);

/// For the test harness, whether the mask keeps one texel row per pixel row
/// at any size.
#[cfg(feature = "autotest")]
pub static TEST_ONE_ROW: AtomicBool = AtomicBool::new(false);

/// For the test harness, whether the characters' draws keep the game's
/// shadow map.
#[cfg(feature = "autotest")]
pub static TEST_NO_CHARACTERS: AtomicBool = AtomicBool::new(false);

/// For the test harness, since it was last emptied: the main passes, and
/// their skinned receiver draws: all, those that read the mask, those whose
/// mesh the characters traced hold with a world matrix less than 0.1 from
/// theirs in every element, but not theirs, those whose mesh they do not
/// hold that near, and those whose mask was not written for the characters
/// or whose shadow matrix is not the lifted writer's; and the largest
/// element difference (f32 bits) of the second kind.
#[cfg(feature = "autotest")]
pub static TEST_MATCH: [AtomicU32; 7] = [const { AtomicU32::new(0) }; 7];
/// For the test harness: how many more skinned receiver draws that do not
/// read the mask, but whose mesh was traced nearly where they are drawn,
/// are logged.
#[cfg(feature = "autotest")]
pub static TEST_LOG_MATCH: AtomicU32 = AtomicU32::new(0);

/// For the test harness: switches the traced shadows, as Numpad 2 does;
/// whether they were on.
#[cfg(feature = "autotest")]
pub fn test_switch(on: bool) -> bool {
    TRACED.swap(on, Relaxed)
}

/// Whether the characters read a traced mask.
fn characters() -> bool {
    #[cfg(feature = "autotest")]
    return !TEST_NO_CHARACTERS.load(Relaxed);
    #[cfg(not(feature = "autotest"))]
    true
}

/// The sun's angular radius in degrees: `SUN_RADIUS`, or the harness's.
fn sun_radius() -> f64 {
    #[cfg(feature = "autotest")]
    if let Some(radius) = Some(f64::from(f32::from_bits(TEST_SUN_RADIUS.load(Relaxed)))).filter(|r| !r.is_nan()) {
        return radius;
    }
    SUN_RADIUS
}

/// Waits for every mask pass in flight.
pub(super) fn settle_all() -> Res<()> {
    MASKER.with(|slot| {
        let mut slot = slot.try_borrow_mut().map_err(|_| "shadow masker in use".to_string())?;
        let Some(masker) = slot.as_mut() else { return Ok(()) };
        (0..masker.slots.len()).try_for_each(|i| masker.settle(i))
    })
}

/// Frees the mask, after an error of the tracer's; the GPU must be done with
/// every mask pass.
pub(super) unsafe fn release() {
    let masker = MASKER.with(|slot| slot.try_borrow_mut().ok().and_then(|mut slot| slot.take()));
    if let Some(masker) = masker {
        unsafe { masker.release() };
    }
}

/// Settles the mask passes that are done, without waiting for the others, so
/// their GPU time is added up when no pass follows.
pub(super) fn settle_done() {
    MASKER.with(|slot| {
        let Ok(mut slot) = slot.try_borrow_mut() else { return };
        let Some(masker) = slot.as_mut() else { return };
        for i in 0..masker.slots.len() {
            if unsafe { masker.device.get_fence_status(masker.slots[i].fence) } == Ok(true) {
                let _ = masker.settle(i);
            }
        }
    });
}

/// Whether the traced shadows are on and their hooks are in, so the draws
/// are captured and the constants copied.
pub fn on() -> bool {
    INSTALLED.load(Relaxed) && TRACED.load(Relaxed)
}

/// Whether the draw hooks are in.
pub(super) fn installed() -> bool {
    INSTALLED.load(Relaxed)
}

/// Switches the traced shadows off, after an error.
pub fn off() {
    TRACED.store(false, Relaxed);
}

/// Constant buffer copies taken while the game records them, by (stage,
/// buffer, first constant): where in `bytes` and how many. One frame's worth,
/// cleared by the first record after a replay.
#[derive(Default)]
struct Copies {
    bytes: Vec<u8>,
    at: HashMap<(u32, usize, u32), (usize, usize)>,
    /// The shadow matrix of the first static receiver recorded.
    shadow: Option<[f32; 16]>,
}

impl Copies {
    fn get(&self, stage: u32, buffer: &ID3D11Buffer, first: u32) -> Option<&[u8]> {
        let &(at, len) = self.at.get(&(stage, buffer.as_raw() as usize, first))?;
        Some(&self.bytes[at..at + len])
    }
}

static COPIES: LazyLock<Mutex<Copies>> = LazyLock::new(Default::default);
/// Set by each replayed draw, so the next record starts a new frame's copies.
static REPLAYED: AtomicBool = AtomicBool::new(false);

/// Per entry of the game's shader table: 0 not seen yet, 1 a static
/// receiver, 2 none, 3 a skinned receiver.
static RECEIVERS: [AtomicU8; 0x240] = [const { AtomicU8::new(0) }; 0x240];

/// The shadow map's texture, once recognised.
static SHADOW_MAP: AtomicUsize = AtomicUsize::new(0);

/// Whether a vertex shader, by its file name, passes the world position
/// through the shadow matrix at cb0 rows 12-15, and if so whether it is a
/// skinned one: a static family's digits, then `_` or `u_`, or a skinned
/// family's, then `b_`, `ub_` or `v_`. The `r` variants hold three matrices,
/// so row 12 is a colour there, and family 40 does not read the rows.
fn receives(name: &[u8]) -> Option<bool> {
    let digits = name.iter().take_while(|c| c.is_ascii_digit()).count();
    let (family, rest) = name.split_at(digits);
    let variant = |variants: &[&[u8]]| variants.iter().any(|v| rest.starts_with(v));
    if family != b"40" && STATIC_FAMILIES.contains(&family) && variant(&[b"_", b"u_"]) {
        Some(false)
    } else if SKINNED_FAMILIES.contains(&family) && variant(&[b"b_", b"ub_", b"v_"]) {
        Some(true)
    } else {
        None
    }
}

/// Whether entry `index` of renderer `r`'s shader table is a receiver's
/// vertex shader, and if so whether a skinned one's. Logs each receiver the
/// first time it is seen.
unsafe fn receiver(r: usize, index: i32) -> Option<bool> {
    let seen = usize::try_from(index).ok().and_then(|i| RECEIVERS.get(i))?;
    match seen.load(Relaxed) {
        1 => return Some(false),
        2 => return None,
        3 => return Some(true),
        _ => {}
    }
    let name = unsafe { shader_name(r, index as usize) };
    let name = &name[..name.iter().position(|&c| c == 0).unwrap_or(name.len())];
    let kind = receives(name);
    seen.store(match kind {
        Some(false) => 1,
        None => 2,
        Some(true) => 3,
    }, Relaxed);
    if kind.is_some() {
        log(&format!("rt: vertex shader {} receives the shadow mask", String::from_utf8_lossy(name)));
    }
    kind
}

/// Whether the record hook copies the cb0s: for the light mask, which the
/// point pass traces for the point lights and the sun, or for the rays' hits
/// that are shaded by them. The swap hook starts each frame's copies anew,
/// so nothing is copied without it.
fn copying() -> bool {
    super::point::on() || installed() && super::hits_shaded()
}

/// Copies a receiver's vertex shader cb0 and every pixel shader cb0 that can
/// hold the filter mode while the game records them; `Gfx_RecordSetCB`'s
/// arguments are in `ctx`.
pub(super) unsafe fn record(ctx: &Context, mapped: usize, next: usize) {
    let (stage, slot) = (ctx.rdx as u32, ctx.r8 as u32);
    if !copying() || slot != 0 || (stage != VS && stage != PS) {
        return;
    }
    unsafe {
        let size = read::<u32>(ctx.rsp as usize + 0x28) as usize;
        let least = if stage == VS { SHADOW_MATRIX + 64 } else { PS_LEAST };
        if !(least..=CB_SIZE).contains(&size) {
            return;
        }
        // The vertex shader the draw being recorded binds: its program slot,
        // then that slot's shader index.
        let r = ctx.rcx as usize;
        let program = read::<i32>(r + 0x1ee8);
        let vertex = if program < 0 { -1 } else { read::<i32>(r + 0x1f58 + program as usize * 0x20) };
        if stage == VS && (program < 0 || !copies_vertex(r, vertex)) {
            return;
        }
        let base = read::<usize>(mapped);
        if base == 0 {
            return;
        }
        let first = ctx.r9 as u32;
        let mut copies = lock(&COPIES);
        if REPLAYED.swap(false, Relaxed) {
            copies.bytes.clear();
            copies.at.clear();
            copies.shadow = None;
        }
        let at = copies.bytes.len();
        copies.bytes.resize(at + size, 0);
        copy_mapped(base + first as usize * 16, &mut copies.bytes[at..]);
        copies.at.insert((stage, read::<usize>(next), first), (at, size));
        if stage == VS && copies.shadow.is_none() && receiver(r, vertex) == Some(false) {
            let bytes = &copies.bytes[at + SHADOW_MATRIX..at + SHADOW_MATRIX + 64];
            copies.shadow = Some(std::array::from_fn(|i| f32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap())));
        }
    }
}

/// Whether the vertex cb0 of the shader at `index` is copied: a receiver's,
/// or, with the point lights on, one their patched draws are drawn with.
unsafe fn copies_vertex(r: usize, index: i32) -> bool {
    if super::point::MODE.load(Relaxed) != super::point::OFF && unsafe { super::point::copies_vertex(r, index) } {
        return true;
    }
    unsafe { receiver(r, index) }.is_some()
}

/// The copies of the vertex and pixel shader cb0s bound on `context`, as
/// much of each as `vs` and `ps` hold, copied into them.
pub(super) fn bound_copies<'a>(context: &ID3D11DeviceContext1, vs: &'a mut [u8], ps: &'a mut [u8]) -> Option<(&'a [u8], &'a [u8])> {
    let (mut vs_buffer, mut vs_first, mut vs_num) = (None, 0u32, 0u32);
    unsafe { context.VSGetConstantBuffers1(0, 1, Some(&mut vs_buffer), Some(&mut vs_first), Some(&mut vs_num)) };
    let (mut ps_buffer, mut ps_first, mut ps_num) = (None, 0u32, 0u32);
    unsafe { context.PSGetConstantBuffers1(0, 1, Some(&mut ps_buffer), Some(&mut ps_first), Some(&mut ps_num)) };
    let copies = lock(&COPIES);
    let (vs_copy, ps_copy) = (copies.get(VS, vs_buffer.as_ref()?, vs_first)?, copies.get(PS, ps_buffer.as_ref()?, ps_first)?);
    let (v, p) = (vs_copy.len().min(vs.len()), ps_copy.len().min(ps.len()));
    vs[..v].copy_from_slice(&vs_copy[..v]);
    ps[..p].copy_from_slice(&ps_copy[..p]);
    Some((&vs[..v], &ps[..p]))
}

/// Runs `f` on the copy of the cb0 bound on `context` for its pixel shader,
/// or else its vertex shader; None when that cb0 was not copied.
pub(super) fn bound_copy<R>(context: &ID3D11DeviceContext1, pixel: bool, f: impl FnOnce(&[u8]) -> R) -> Option<R> {
    let (mut buffer, mut first) = (None, 0u32);
    unsafe {
        if pixel {
            context.PSGetConstantBuffers1(0, 1, Some(&mut buffer), Some(&mut first), None);
        } else {
            context.VSGetConstantBuffers1(0, 1, Some(&mut buffer), Some(&mut first), None);
        }
    }
    lock(&COPIES).get(if pixel { PS } else { VS }, buffer.as_ref()?, first).map(f)
}

/// The matrix taking a world position, as a row vector, to the mask's UV and
/// a depth of one half, as the game's pixel shader reads its shadow
/// coordinate, for a target of `target` pixels and a mask of `size` texels:
/// clip space by `view` and `projection`, then the pixel position, then the
/// mask's texel position, so that pixel centres land on texel corners, over
/// the mask's size; z/w = 0.5. With one texel row per pixel row the corners
/// are the padding plus half a texel past the centres; with four, a pixel
/// row's centre lands on the middle corner of its four rows.
fn mask_matrix(view: &[f32], projection: &[f32], target: (u32, u32), size: (u32, u32)) -> [f32; 16] {
    let rows = size.1 / padded(target.1);
    let axis = |n: u32, size: u32, rows: u32| {
        let half = if rows == 1 { 0.5 } else { 0.0 };
        (f64::from(rows * n) / 2.0 / f64::from(size), (f64::from(size - rows * n) / 2.0 + half) / f64::from(size))
    };
    let ((sx, ox), (sy, oy)) = (axis(target.0, size.0, 1), axis(target.1, size.1, rows));
    let screen = [sx, 0., 0., 0., 0., -sy, 0., 0., 0., 0., 0., 0., ox + sx, oy + sy, 0.5, 1.];
    multiply(&multiply(&wide(view), &wide(projection)), &screen).map(|x| x as f32)
}

/// `n` texels padded on each side by an eighteenth, so the first and last
/// pixel centres stay within the band the game's edge fade leaves whole,
/// 0.05 to 0.95 of the UV range.
fn padded(n: u32) -> u32 {
    n + 2 * n.div_ceil(18)
}

/// The mask's texel rows per pixel row for a target of `width` x `height`:
/// four while the mask then stays within D3D11's largest 2D texture and at
/// most half again as wide as tall, which keeps the receivers' diagonal taps
/// between two thirds of a row and a row above and below their centre;
/// else one, where those taps lie the mask's height over its width of a row
/// from a centre between two rows: within those two rows on a mask over
/// twice as wide as tall, in the two beyond them on a narrower one.
fn mask_rows(width: u32, height: u32) -> u32 {
    #[cfg(feature = "autotest")]
    if TEST_ONE_ROW.load(Relaxed) {
        return 1;
    }
    let tall = 4 * padded(height);
    if tall <= D3D11_REQ_TEXTURE2D_U_OR_V_DIMENSION && 2 * padded(width) <= 3 * tall { 4 } else { 1 }
}

/// The mask's size for a target of `width` x `height`: a texel per pixel
/// across and [`mask_rows`] per pixel row, padded. With four rows it is at
/// least as wide as tall, so the receivers' diagonal taps, a texel apart by
/// the mask's width, stay within a texel row of their centre; its width
/// keeps the target's parity, so the padding splits evenly.
fn mask_size(width: u32, height: u32) -> (u32, u32) {
    let rows = mask_rows(width, height);
    let tall = rows * padded(height);
    let wide = if rows == 4 { padded(width).max(tall + (tall + width) % 2) } else { padded(width) };
    (wide, tall)
}

/// Whether the mask for a target of `width` x `height` is within D3D11's
/// largest 2D texture; the game's highest render scales give larger targets.
pub(super) fn mask_fits(width: u32, height: u32) -> bool {
    let (width, height) = mask_size(width, height);
    width.max(height) <= D3D11_REQ_TEXTURE2D_U_OR_V_DIMENSION
}

/// The direction toward the sun of a shadow matrix, which takes a world
/// position (row vector) to the shadow map's UV and depth: the direction along
/// which both UV coordinates hold, turned against the one the depth grows
/// along, as a point farther from the sun lies deeper in the map.
fn sun_direction(shadow: &[f64; 16]) -> Option<[f64; 3]> {
    let column = |k: usize| [shadow[k], shadow[4 + k], shadow[8 + k]];
    let (u, v, z) = (column(0), column(1), column(2));
    let d = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
    let length = d.iter().map(|x| x * x).sum::<f64>().sqrt();
    let deeper: f64 = d.iter().zip(&z).map(|(a, b)| a * b).sum();
    if length < 1e-12 || deeper == 0.0 {
        return None;
    }
    Some(d.map(|x| -x * deeper.signum() / length))
}

/// The sun's angular radius in degrees, the real sun's. The point pass aims
/// every sun ray at the disc's centre and averages the traced texels'
/// occlusion by a gaussian whose deviation is half this radius's tangent
/// times the blocker's distance, so no ray samples the disc and a caster
/// thinner than its penumbra shades faintly instead of in specks.
const SUN_RADIUS: f64 = 0.267;

/// Toward the sun in the view space of `scene_view`, by a receiver's shadow
/// matrix `shadow`, and the tangent of its angular radius.
pub(super) fn toward_sun(shadow: &[f32; 16], scene_view: &[f32; 16]) -> Option<([f32; 3], f32)> {
    let sun = sun_direction(&wide(shadow))?;
    let scene_view = wide(scene_view);
    let light: [f64; 3] = std::array::from_fn(|j| (0..3).map(|i| sun[i] * scene_view[i * 4 + j]).sum());
    let length = light.iter().map(|x| x * x).sum::<f64>().sqrt();
    (length > 0.0).then(|| (light.map(|x| (x / length) as f32), sun_radius().to_radians().tan() as f32))
}

/// The shadow matrix of the first static receiver among the cb0s the
/// record hook copied since the last replay: the frame's first where the
/// game records the frame in one piece before replaying it, and none
/// where the receivers come in a later piece than the draw that asks.
pub(super) fn frame_shadow() -> Option<[f32; 16]> {
    lock(&COPIES).shadow
}

/// Whether renderer `r`'s draw is a static receiver's, not instanced.
pub(super) fn receives_sun(r: usize) -> bool {
    unsafe { receiver(r, bound_shader(r)) == Some(false) && instance_stream(r).is_none() }
}

/// The sun's inputs of a static receiver's draw on `context` with cb0
/// copies `vs` and `ps`, as its swap reads them: the shadow map bound at t1
/// or t2, the shadow matrix and the shadow filter value; none with the
/// casters off.
pub(super) fn sun_inputs(context: &ID3D11DeviceContext1, vs: &[u8], ps: &[u8]) -> Option<super::point::SunInputs> {
    let float = |bytes: &[u8], at: usize| f32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
    if vs.len() < SHADOW_MATRIX + 64 || ps.len() < PS_LEAST {
        return None;
    }
    let filter = float(ps, FILTER_MODE);
    if !known_filter(filter) {
        return None;
    }
    let mut views = [None, None];
    unsafe { context.PSGetShaderResources(1, Some(&mut views)) };
    let map: ID3D11Texture2D = unsafe { views.into_iter().flatten().find(is_shadow_map)?.GetResource() }.ok()?.cast().ok()?;
    Some((map, std::array::from_fn(|i| float(vs, SHADOW_MATRIX + 4 * i)), filter))
}

/// Whether a receiver's shadow filter value is one the swap reads:
/// `PcSettings_GetShadowFilterParam`'s, its 10.0 case as the sharp grass
/// shadows set it; below zero the casters are off.
fn known_filter(filter: f32) -> bool {
    [0.0, 1.0, 10.0, crate::fixes::grass_shadows::filter()].contains(&filter)
}

/// Whether a pixel shader resource is the shadow map: a square depth texture.
/// Logs each new one.
fn is_shadow_map(view: &ID3D11ShaderResourceView) -> bool {
    let Ok(resource) = (unsafe { view.GetResource() }) else { return false };
    if resource.as_raw() as usize == SHADOW_MAP.load(Relaxed) {
        return true;
    }
    let Ok(texture) = resource.cast::<ID3D11Texture2D>() else { return false };
    let mut desc = D3D11_TEXTURE2D_DESC::default();
    unsafe { texture.GetDesc(&mut desc) };
    let yes = desc.BindFlags & D3D11_BIND_DEPTH_STENCIL.0 as u32 != 0 && desc.Width == desc.Height;
    if yes {
        SHADOW_MAP.store(resource.as_raw() as usize, Relaxed);
        log(&format!("rt: shadow map {}x{} (format {}) recognised", desc.Width, desc.Height, desc.Format.0));
    }
    yes
}

/// The window's tallies, for the harness and the log.
#[derive(Default)]
struct Tally {
    swapped: u32,
    /// Those of the swapped that are characters' draws.
    skinned: u32,
    at_t2: u32,
    vanilla: u32,
    passes: u32,
    submit: Duration,
}

/// The state between two HBAO+ commands: the renderer's Present count at
/// the last, which opens the window; the Present count, view and projection
/// the mask was last written for, and the receivers' shadow matrix for them,
/// once a swap has worked it out; the shadow matrix of the draw the mask was
/// written for, and whether the characters read it; the main pass's colour
/// target and its size; and the tallies.
#[derive(Default)]
struct Window {
    opened: Option<u32>,
    camera: Option<(u32, [u32; 32])>,
    matrix: Option<[f32; 16]>,
    shadow: [f32; 16],
    characters: bool,
    target: Option<(usize, (u32, u32))>,
    tally: Tally,
    /// When the periodic log line was last written; `None` until the
    /// first, and again once a mode is switched.
    logged: Option<Instant>,
}

/// A draw's shadow input as the game bound it, put back after the draw.
struct Swapped {
    vs: (Option<ID3D11Buffer>, u32, u32),
    ps: (Option<ID3D11Buffer>, u32, u32),
    views: [Option<(u32, ID3D11ShaderResourceView)>; 2],
}

/// The mask, a D3D11 texture the game's shaders read, written through its
/// Vulkan image.
struct Mask {
    mask: Image,
    srv: ID3D11ShaderResourceView,
    width: u32,
    height: u32,
    /// The game's target the mask covers.
    target: (u32, u32),
}

impl Mask {
    /// Whether the mask is the one a target of `target` pixels takes.
    fn covers(&self, target: (u32, u32)) -> bool {
        self.target == target && (self.width, self.height) == mask_size(target.0, target.1)
    }
}

/// What the mask pass and the swaps need, made once.
struct Masker {
    device: ash::Device,
    /// The dynamic constant buffers bound in place of the game's cb0s.
    vs: ID3D11Buffer,
    ps: ID3D11Buffer,
    mask: Option<Mask>,
    layout: vk::PipelineLayout,
    encode: vk::Pipeline,
    /// Two submissions' worth, used in turn, so the second pass between two
    /// HBAO+ commands does not wait for the first.
    slots: [Slot; 2],
    next: usize,
    /// Each slot's timestamps (start and the encode's end), their valid
    /// bits, the milliseconds per tick, and the GPU time and count of the
    /// passes since the last log line.
    stamps: vk::QueryPool,
    stamp_mask: u64,
    tick_ms: f64,
    gpu_ms: f64,
    timed: u32,
    since: Instant,
}

/// One mask submission's objects.
struct Slot {
    set: vk::DescriptorSet,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    in_flight: bool,
}

// The swap state belongs to the main thread, which replays the commands. It
// is never dropped: at exit the D3D11 objects may outlive DXVK's device.
thread_local! {
    static WINDOW: RefCell<Window> = RefCell::new(Window::default());
    static PENDING: ManuallyDrop<RefCell<Option<Swapped>>> = const { ManuallyDrop::new(RefCell::new(None)) };
    static MASKER: ManuallyDrop<RefCell<Option<Masker>>> = const { ManuallyDrop::new(RefCell::new(None)) };
}

impl Masker {
    // shortcut: objects made before a failing step are not freed, a one-off leak when the shadows cannot start.
    fn new(d: &ash::Device, vk_: &Interop, device: &ID3D11Device) -> Res<Self> {
        let cb = || -> Res<ID3D11Buffer> {
            let desc = D3D11_BUFFER_DESC {
                ByteWidth: CB_SIZE as u32,
                Usage: D3D11_USAGE_DYNAMIC,
                BindFlags: D3D11_BIND_CONSTANT_BUFFER.0 as u32,
                CPUAccessFlags: D3D11_CPU_ACCESS_WRITE.0 as u32,
                ..Default::default()
            };
            let mut buffer = None;
            unsafe { device.CreateBuffer(&desc, None, Some(&mut buffer)) }.map_err(|e| format!("CreateBuffer: {e}"))?;
            buffer.ok_or_else(|| "CreateBuffer gave no buffer".into())
        };
        let (vs, ps) = (cb()?, cb()?);
        let instance = vk_.load_instance();
        let stage = vk::ShaderStageFlags::COMPUTE;
        // Binding 1 the mask, 8 the point lights' mask.
        use vk::DescriptorType as T;
        let binding = |binding| vk::DescriptorSetLayoutBinding::default().binding(binding).descriptor_type(T::STORAGE_IMAGE).descriptor_count(1).stage_flags(stage);
        let bindings = [binding(1), binding(8)];
        let set_layout = unsafe { d.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings), None) }
            .map_err(err("shadow descriptor set layout"))?;
        let pool_sizes = [vk::DescriptorPoolSize { ty: T::STORAGE_IMAGE, descriptor_count: 4 }];
        let pool = unsafe { d.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(2).pool_sizes(&pool_sizes), None) }
            .map_err(err("shadow descriptor pool"))?;
        let sets = unsafe { d.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&[set_layout; 2])) }
            .map_err(err("shadow descriptor set"))?;
        let push = [vk::PushConstantRange { stage_flags: stage, offset: 0, size: size_of::<[u32; 2]>() as u32 }];
        let layout = unsafe {
            d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&[set_layout]).push_constant_ranges(&push), None)
        }
        .map_err(err("shadow pipeline layout"))?;
        let encode = compute_pipeline(d, layout, ENCODE_SHADER, None, "shadow pipeline")?;
        let command_pool = unsafe {
            d.create_command_pool(
                &vk::CommandPoolCreateInfo::default().queue_family_index(vk_.queue_family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )
        }
        .map_err(err("shadow command pool"))?;
        let cmds = unsafe { d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(command_pool).command_buffer_count(2)) }
            .map_err(err("shadow command buffer"))?;
        let slot = |i: usize| -> Res<Slot> {
            let fence = unsafe { d.create_fence(&vk::FenceCreateInfo::default(), None) }.map_err(err("shadow fence"))?;
            Ok(Slot { set: sets[i], cmd: cmds[i], fence, in_flight: false })
        };
        let slots = [slot(0)?, slot(1)?];
        let stamps = unsafe { d.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(2 * STAMPS), None) }
            .map_err(err("shadow timestamps"))?;
        let tick_ms = f64::from(unsafe { instance.get_physical_device_properties(vk_.physical_device) }.limits.timestamp_period) / 1e6;
        let families = unsafe { instance.get_physical_device_queue_family_properties(vk_.physical_device) };
        let stamp_bits = families.get(vk_.queue_family as usize).map_or(0, |f| f.timestamp_valid_bits);
        Ok(Masker {
            device: d.clone(),
            vs,
            ps,
            mask: None,
            layout,
            encode,
            slots,
            next: 0,
            stamps,
            stamp_mask: u64::MAX.checked_shr(64u32.saturating_sub(stamp_bits)).unwrap_or(0),
            tick_ms,
            gpu_ms: 0.0,
            timed: 0,
            since: Instant::now(),
        })
    }

    /// Frees the mask's view and lets go of its texture and the constant
    /// buffers; the GPU must be done with every mask pass.
    // shortcut: the pipeline, pool, layout and fences are not freed, a one-off leak after an error.
    unsafe fn release(self) {
        if let Some(mask) = &self.mask {
            unsafe { self.device.destroy_image_view(mask.mask.view, None) };
        }
    }

    /// Waits for slot `i`'s submission, if any, and adds up its GPU time,
    /// logged once a summary period.
    fn settle(&mut self, i: usize) -> Res<()> {
        let (d, slot) = (&self.device, &mut self.slots[i]);
        if slot.in_flight {
            wait(d, slot.fence, "shadow wait")?;
            unsafe { d.reset_fences(&[slot.fence]) }.map_err(err("shadow reset fence"))?;
            slot.in_flight = false;
            let mut ticks = [0u64; STAMPS as usize];
            if unsafe { d.get_query_pool_results(self.stamps, STAMPS * i as u32, &mut ticks, vk::QueryResultFlags::TYPE_64) }.is_ok() {
                // Only the valid bits count, so a wrap of the counter between the stamps does not show.
                self.gpu_ms += (ticks[1].wrapping_sub(ticks[0]) & self.stamp_mask) as f64 * self.tick_ms;
                self.timed += 1;
            }
            if self.timed > 0 && self.since.elapsed() >= SUMMARY_PERIOD {
                let total = self.gpu_ms / f64::from(self.timed);
                log(&format!("rt shadow gpu: encode {total:.3} ms per mask pass ({} passes)", self.timed));
                #[cfg(feature = "autotest")]
                LAST_SHADOW_GPU_US.store((total * 1000.0) as u32, Relaxed);
                (self.gpu_ms, self.timed, self.since) = (0.0, 0, Instant::now());
            }
        }
        Ok(())
    }

    /// The mask for a target of `target` pixels, made again when the size
    /// changes.
    fn ensure_mask(&mut self, device: &ID3D11Device, target: (u32, u32)) -> Res<&Mask> {
        if self.mask.as_ref().is_some_and(|m| m.covers(target)) {
            return Ok(self.mask.as_ref().unwrap());
        }
        // DXVK does not see the mask passes, so they must be done before the
        // mask goes.
        self.settle(0)?;
        self.settle(1)?;
        if let Some(old) = self.mask.take() {
            unsafe { self.device.destroy_image_view(old.mask.view, None) };
        }
        let d = &self.device;
        let (width, height) = mask_size(target.0, target.1);
        let mask = Image::new(d, device, width, height, DXGI_FORMAT_R8_UNORM, vk::Format::R8_UNORM)?;
        let mut srv = None;
        let made = unsafe { device.CreateShaderResourceView(&mask.texture, None, Some(&mut srv)) }.map_err(|e| format!("CreateShaderResourceView: {e}"));
        // An `Image` does not free its Vulkan view when dropped.
        let srv = made.and_then(|()| srv.ok_or_else(|| "CreateShaderResourceView gave no view".to_string())).inspect_err(|_| unsafe { d.destroy_image_view(mask.view, None) })?;
        log(&format!("rt: shadow mask {width}x{height} for a {}x{} target", target.0, target.1));
        Ok(self.mask.insert(Mask { mask, srv, width, height, target }))
    }

    /// Encodes the mask from the point lights' mask `sun`, its view and
    /// surface, in a submission of its own, after DXVK's work so far and
    /// before the draws after it. Returns the CPU time of the wait for the
    /// slot, the flush and the submit.
    fn pass(&mut self, vk_: &Interop, sun: (vk::ImageView, super::super::Lent)) -> Res<Duration> {
        let started = Instant::now();
        let i = self.next;
        self.next ^= 1;
        self.settle(i)?;
        let d = &self.device;
        let (set, cmd, fence) = (self.slots[i].set, self.slots[i].cmd, self.slots[i].fence);
        let mask = self.mask.as_ref().ok_or_else(|| "no mask".to_string())?;
        let storage = |view| [vk::DescriptorImageInfo { sampler: vk::Sampler::null(), image_view: view, image_layout: vk::ImageLayout::GENERAL }];
        let (written, read) = (storage(mask.mask.view), storage(sun.0));
        use vk::DescriptorType as T;
        let write = |binding, info| vk::WriteDescriptorSet::default().dst_set(set).dst_binding(binding).descriptor_type(T::STORAGE_IMAGE).image_info(info);
        let writes = [write(1, &written), write(8, &read)];
        let barrier = |src, dst| gpu::barrier(d, cmd, src, dst);
        let (all, compute) = (vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::COMPUTE_SHADER);
        let lent = [mask.mask.surface.lent(), sun.1];
        unsafe {
            d.update_descriptor_sets(&writes, &[]);
            d.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty()).map_err(err("reset"))?;
            d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))
                .map_err(err("begin"))?;
            let first = STAMPS * i as u32;
            d.cmd_reset_query_pool(cmd, self.stamps, first, STAMPS);
            // After the draws that read the last mask.
            barrier(all, compute);
            Interop::relayout(d, cmd, &lent, false);
            d.cmd_write_timestamp(cmd, vk::PipelineStageFlags::BOTTOM_OF_PIPE, self.stamps, first);
            d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, self.layout, 0, &[set], &[]);
            d.cmd_push_constants(cmd, self.layout, vk::ShaderStageFlags::COMPUTE, 0, bytes_of(&[mask.target.0, mask.target.1]));
            // One column of a pixel row's texel rows per invocation, over
            // the target's columns and two on each side of it, one more
            // than the receivers' taps reach, from the multiple of 8 at or
            // before the first: up to 7 columns more. With four texel rows
            // per pixel row, over the target's pixel rows alone, from the
            // multiple of 8 at or before the first.
            let tall = if mask.height == 4 * padded(mask.target.1) { mask.target.1 + 7 } else { mask.height };
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.encode);
            d.cmd_dispatch(cmd, (mask.target.0 + 12).div_ceil(8), tall.div_ceil(8), 1);
            d.cmd_write_timestamp(cmd, vk::PipelineStageFlags::BOTTOM_OF_PIPE, self.stamps, first + 1);
            Interop::relayout(d, cmd, &lent, true);
            barrier(compute, all);
            d.end_command_buffer(cmd).map_err(err("end"))?;
        }
        let (submitted, _) = vk_.submit_after_dxvk(d, cmd, fence, &lent);
        submitted.map_err(err("shadow submit"))?;
        self.slots[i].in_flight = true;
        Ok(started.elapsed())
    }
}

/// Writes `bytes` into the dynamic constant buffer `buffer`, then lets
/// `patch` change the copy.
unsafe fn upload(context: &ID3D11DeviceContext1, buffer: &ID3D11Buffer, bytes: &[u8], patch: impl FnOnce(&mut [u8])) -> Res<()> {
    let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
    unsafe { context.Map(buffer, 0, D3D11_MAP_WRITE_DISCARD, 0, Some(&mut mapped)) }.map_err(|e| format!("Map: {e}"))?;
    let dest = unsafe { std::slice::from_raw_parts_mut(mapped.pData as *mut u8, CB_SIZE) };
    dest[..bytes.len()].copy_from_slice(bytes);
    patch(dest);
    unsafe { context.Unmap(buffer, 0) };
    Ok(())
}

/// Swaps a receiver's shadow input for its mask before the game's draw: its
/// vertex shader cb0 with the shadow matrix replaced by the mask's screen
/// mapping, its pixel shader cb0 with filter mode 1, and the mask in place
/// of the shadow map. A static receiver's draw writes the masks first when
/// its camera is not the one they were written for.
unsafe fn before_draw(r: usize, payload: usize) -> Res<()> {
    unsafe {
        let Some(skinned) = receiver(r, bound_shader(r)).filter(|_| instance_stream(r).is_none()) else { return Ok(()) };
        let raw = read::<usize>(r + 0x1cd8) as *mut c_void;
        let Some(context) = ID3D11DeviceContext1::from_raw_borrowed(&raw) else { return Ok(()) };
        // Only the main pass binds two targets, the scene colour and normals.
        let mut targets = [None, None];
        context.OMGetRenderTargets(Some(&mut targets), None);
        let [Some(colour), Some(_)] = &targets else { return Ok(()) };
        let vanilla = || {
            WINDOW.with(|w| w.borrow_mut().tally.vanilla += 1);
            Ok(())
        };
        let (mut vs, mut vs_first, mut vs_num) = (None, 0u32, 0u32);
        context.VSGetConstantBuffers1(0, 1, Some(&mut vs), Some(&mut vs_first), Some(&mut vs_num));
        let (mut ps, mut ps_first, mut ps_num) = (None, 0u32, 0u32);
        context.PSGetConstantBuffers1(0, 1, Some(&mut ps), Some(&mut ps_first), Some(&mut ps_num));
        let copies = lock(&COPIES);
        let (Some(vs_copy), Some(ps_copy)) =
            (vs.as_ref().and_then(|b| copies.get(VS, b, vs_first)), ps.as_ref().and_then(|b| copies.get(PS, b, ps_first)))
        else {
            return vanilla();
        };
        let m: [f32; 64] = std::array::from_fn(|i| f32::from_le_bytes(vs_copy[i * 4..i * 4 + 4].try_into().unwrap()));
        let filter = f32::from_le_bytes(ps_copy[FILTER_MODE..FILTER_MODE + 4].try_into().unwrap());
        if !known_filter(filter) {
            if filter == -1.0 && !CASTERS_OFF.swap(true, Relaxed) {
                log("rt: the game's shadow casters are off, so no sun shadows are traced");
            }
            return vanilla();
        }
        // Only draws the traced scene holds whole: static ones by mesh and
        // world matrix, so no instanced foliage, two-sided, see-through or
        // cut-out draws, the leaves included, whose surface the eye's ray
        // does not find; skinned ones once the point lights' pass has traced the
        // shadow pass's draws ([`ensure_written`]).
        let key: MeshKey = (read::<usize>(payload + 0x18), read::<usize>(payload + 0x10), read::<u32>(payload));
        let world: [u32; 16] = std::array::from_fn(|i| m[i].to_bits());
        let held = skinned && characters()
            || !skinned
                && TRACER.with(|t| {
                    let t = t.try_borrow();
                    t.ok().and_then(|t| t.as_ref().map(|t| t.meshes.contains_key(&key) && t.kept.get(&(key, world)).is_some_and(|kept| kept.0.leaf.is_none())))
                }) == Some(true);
        if !held {
            return vanilla();
        }
        // The shadow map is at t1, or t2 after a material's second texture.
        let mut views = [None, None];
        context.PSGetShaderResources(1, Some(&mut views));
        let [t1, t2] = views;
        let views = [(1, t1), (2, t2)].map(|(slot, v)| v.filter(is_shadow_map).map(|v| (slot, v)));
        if views.iter().flatten().next().is_none() {
            return vanilla();
        }

        let written = ensure_written(colour, &m, key, read::<u32>(r + PRESENTS), skinned);
        #[cfg(feature = "autotest")]
        if skinned && let Ok(read_mask) = written {
            test_match(key, &m, read_mask);
        }
        match written {
            Ok(true) => {}
            Ok(false) => return vanilla(),
            Err(e) => {
                log_error(&format!("rt: shadows off: {e}"));
                off();
                // Its passes in flight write the mask and trace the scene.
                // While one cannot be waited for the masker stays, so each
                // free of the tracer's that settles them first fails too.
                let done = MASKER.with(|m| m.borrow_mut().take_if(|masker| (0..2).all(|i| masker.settle(i).is_ok())));
                if let Some(done) = done {
                    done.release();
                }
                return Ok(());
            }
        }
        swap(context, &m, vs_copy, ps_copy, Swapped { vs: (vs, vs_first, vs_num), ps: (ps, ps_first, ps_num), views }, skinned)
    }
}

/// For the test harness: counts a skinned receiver draw of `key` with vertex
/// cb0 `m` into [`TEST_MATCH`] by whether it reads the mask, and if not,
/// why; logs one whose mesh was traced with a world matrix less than 0.1
/// from its own in every element, or whose mask was not for it, while
/// [`TEST_LOG_MATCH`] asks.
#[cfg(feature = "autotest")]
fn test_match(key: MeshKey, m: &[f32; 64], read_mask: bool) {
    let (characters, writer) = WINDOW.with(|w| {
        let w = w.borrow();
        (w.characters, w.shadow)
    });
    let nearest = super::point::nearest(key, &m[..16]);
    let near = nearest.as_ref().filter(|n| n.0 < 0.1);
    let kind = match (near, read_mask) {
        (_, true) => 1,
        _ if !characters || !lifted(&writer, &m[48..64]) => 4,
        (Some(_), false) => 2,
        (None, false) => 3,
    };
    TEST_MATCH[kind].fetch_add(1, Relaxed);
    TEST_MATCH[5].fetch_add(1, Relaxed);
    if kind == 4 && TEST_LOG_MATCH.try_update(Relaxed, Relaxed, |n| n.checked_sub(1)).is_ok() {
        let others = (0..16).filter(|&i| i != 14 && writer[i].to_bits() != m[48 + i].to_bits()).count();
        log(&format!(
            "autotest: skinned receiver {:x}/{} at {:?}, mask not for it: characters {characters}, shadow depth translation {} under the writer's, {others} other elements differ",
            key.0 & 0xffffff,
            key.2 / 3,
            &m[12..15],
            writer[14] - m[62]
        ));
    }
    let Some(near) = near.filter(|_| kind == 2) else { return };
    TEST_MATCH[6].fetch_max(near.0.to_bits(), Relaxed);
    if TEST_LOG_MATCH.try_update(Relaxed, Relaxed, |n| n.checked_sub(1)).is_err() {
        return;
    }
    log(&format!(
        "autotest: skinned receiver {:x}/{} at {:?} traced with a world matrix {} apart at {:?}",
        key.0 & 0xffffff,
        key.2 / 3,
        &m[12..15],
        near.0,
        near.1
    ));
}

/// Whether `own` is the shadow matrix `writer` with its depth translation
/// `CHARACTER_LIFT` lower, as the game draws a character without a shadow
/// offset of its own.
fn lifted(writer: &[f32], own: &[f32]) -> bool {
    (0..16).all(|i| if i == 14 { (writer[i] - own[i] - CHARACTER_LIFT).abs() <= LIFT_TOLERANCE } else { writer[i].to_bits() == own[i].to_bits() })
}

/// Whether a mask holds the shadows for the camera of a receiver's draw to
/// `colour`, by the draw's vertex cb0 `m` and mesh `key` at a Present count
/// of `presents`. A static receiver's draw encodes the mask first, from the
/// point lights' mask of its frame and camera, when it was not encoded for
/// them: the late passes of one frame and the main pass of the next share
/// the camera while it stands still, but not the characters' poses. A
/// `skinned` one's never does, and the mask holds its shadows only if the
/// characters the point lights' pass traced hold the draw's mesh with its
/// world matrix, and the draw's shadow matrix is the writer's, lifted as
/// that pass's samples read the map.
unsafe fn ensure_written(
    colour: &ID3D11RenderTargetView,
    m: &[f32; 64],
    key: MeshKey,
    presents: u32,
    skinned: bool,
) -> Res<bool> {
    let camera: [u32; 32] = std::array::from_fn(|i| m[16 + i].to_bits());
    MASKER.with(|slot| {
        let mut slot = slot.borrow_mut();
        WINDOW.with(|w| unsafe {
            let w = &mut *w.borrow_mut();
            let Some(target) = open_target(w.opened, presents, &mut w.target, colour)? else { return Ok(false) };
            if w.camera == Some((presents, camera))
                && let Some(masker) = slot.as_ref()
                && masker.mask.as_ref().is_some_and(|mask| mask.covers(target))
            {
                return Ok(!skinned || w.characters && lifted(&w.shadow, &m[48..64]) && super::point::holds(key, &m[..16]));
            }
            if skinned {
                return Ok(false);
            }
            if !mask_fits(target.0, target.1) {
                if !TOO_LARGE.swap(true, Relaxed) {
                    log_warn(&format!("rt: a {}x{} target needs a shadow mask over D3D11's largest texture; its shadows stay the game's", target.0, target.1));
                }
                return Ok(false);
            }
            // Once the frame's HBAO+ command has run, at most two passes
            // until the next: the main pass's camera, and the late
            // passes' of the frame before.
            if w.tally.passes >= 2 {
                return Ok(false);
            }
            // The point lights' mask of this frame holds the sun, as their
            // pass traces it first.
            let Some(sun) = super::point::sun_mask(presents, &camera, target) else { return Ok(false) };
            let Some(made) = TRACER.with(|t| t.try_borrow().ok().and_then(|t| t.as_ref().map(|t| slot.is_none().then(|| t.device.clone())))) else {
                return Ok(false);
            };
            let vk_ = INTEROP.get().ok_or_else(|| "no DXVK interop".to_string())?;
            let device = colour.GetDevice().map_err(|e| format!("GetDevice: {e}"))?;
            if let Some(d) = made {
                *slot = Some(Masker::new(&d, vk_, &device)?);
            }
            let masker = slot.as_mut().unwrap();
            masker.ensure_mask(&device, target)?;
            let submit = masker.pass(vk_, sun)?;
            // The characters read it where the point lights' pass traced them.
            w.characters = characters() && super::point::posed();
            w.tally.submit += submit;
            w.tally.passes += 1;
            (w.camera, w.matrix) = (Some((presents, camera)), None);
            w.shadow.copy_from_slice(&m[48..64]);
            Ok(true)
        })
    })
}

/// The size of the main pass's colour target `colour`, cached in `cache` by
/// the view, while the Present count `presents` is that of the last HBAO+
/// command, `opened`, or of the frame after: past that a frame drew without
/// one, and the scene and the masks are of an older frame.
pub(super) fn open_target(opened: Option<u32>, presents: u32, cache: &mut Option<(usize, (u32, u32))>, colour: &ID3D11RenderTargetView) -> Res<Option<(u32, u32)>> {
    if !opened.is_some_and(|at| presents.wrapping_sub(at) <= 1) {
        return Ok(None);
    }
    if let Some((view, size)) = *cache
        && view == colour.as_raw() as usize
    {
        return Ok(Some(size));
    }
    let texture: ID3D11Texture2D = unsafe { colour.GetResource() }.map_err(|e| format!("GetResource: {e}"))?.cast().map_err(|e| format!("cast: {e}"))?;
    let mut desc = D3D11_TEXTURE2D_DESC::default();
    unsafe { texture.GetDesc(&mut desc) };
    Ok(Some(cache.insert((colour.as_raw() as usize, (desc.Width, desc.Height))).1))
}

/// Binds a mask in place of a receiver's shadow input, which is `game`:
/// copies of its cb0s, `vs_copy` (read as `m`) with the mask's screen mapping
/// as the shadow matrix and `ps_copy` with filter mode 1, and the mask at the
/// shadow map's slots; `skinned` tells a character's draw, which reads the
/// same mask.
unsafe fn swap(context: &ID3D11DeviceContext1, m: &[f32; 64], vs_copy: &[u8], ps_copy: &[u8], game: Swapped, skinned: bool) -> Res<()> {
    MASKER.with(|slot| unsafe {
        let slot = slot.borrow();
        let masker = slot.as_ref().unwrap();
        let mask = masker.mask.as_ref().unwrap();
        // The same for every receiver of the camera the mask was written for.
        let s = WINDOW.with(|w| *w.borrow_mut().matrix.get_or_insert_with(|| mask_matrix(&m[16..32], &m[32..48], mask.target, (mask.width, mask.height))));
        upload(context, &masker.vs, vs_copy, |cb| {
            for (i, x) in s.iter().enumerate() {
                cb[SHADOW_MATRIX + i * 4..SHADOW_MATRIX + i * 4 + 4].copy_from_slice(&x.to_le_bytes());
            }
        })?;
        upload(context, &masker.ps, ps_copy, |cb| cb[FILTER_MODE..FILTER_MODE + 4].copy_from_slice(&1.0f32.to_le_bytes()))?;
        context.VSSetConstantBuffers(0, Some(&[Some(masker.vs.clone())]));
        context.PSSetConstantBuffers(0, Some(&[Some(masker.ps.clone())]));
        for (slot, _) in game.views.iter().flatten() {
            context.PSSetShaderResources(*slot, Some(&[Some(mask.srv.clone())]));
        }
        WINDOW.with(|w| {
            let tally = &mut w.borrow_mut().tally;
            tally.swapped += 1;
            tally.skinned += u32::from(skinned);
            tally.at_t2 += u32::from(game.views.iter().flatten().any(|(slot, _)| *slot == 2));
        });
        PENDING.with(|p| *p.borrow_mut() = Some(game));
        Ok(())
    })
}

/// Puts back what [`before_draw`] swapped.
unsafe fn after_draw(r: usize) {
    let Some(swapped) = PENDING.with(|p| p.borrow_mut().take()) else { return };
    unsafe {
        let raw = read::<usize>(r + 0x1cd8) as *mut c_void;
        let Some(context) = ID3D11DeviceContext1::from_raw_borrowed(&raw) else { return };
        let (vs, vs_first, vs_num) = swapped.vs;
        context.VSSetConstantBuffers1(0, 1, Some(&vs), Some(&vs_first), Some(&vs_num));
        let (ps, ps_first, ps_num) = swapped.ps;
        context.PSSetConstantBuffers1(0, 1, Some(&ps), Some(&ps_first), Some(&ps_num));
        for (slot, view) in swapped.views.into_iter().flatten() {
            context.PSSetShaderResources(slot, Some(&[Some(view)]));
        }
    }
}

/// In builds with developer keys, Numpad 2 switches the traced shadows, once
/// both draw hooks are in; whether it did.
#[cfg(feature = "dev-keys")]
fn poll_key() -> bool {
    use windows::Win32::UI::Input::KeyboardAndMouse::VK_NUMPAD2;

    use crate::fixes::window::DevKey;

    static KEY: DevKey = DevKey::new(VK_NUMPAD2);
    let switched = KEY.pressed() && INSTALLED.load(Relaxed);
    if switched {
        let on = !TRACED.fetch_xor(true, Relaxed);
        log(&format!("rt: ray-traced sun shadows (Numpad 2) {}", if on { "on" } else { "off" }));
    }
    switched
}

/// Called at the HBAO+ command of `renderer`, once the main pass is drawn:
/// polls the developer key, publishes the tallies and lets the next frame
/// write its mask.
pub fn after_main_pass(renderer: usize) {
    #[cfg(feature = "dev-keys")]
    let switched = poll_key();
    #[cfg(not(feature = "dev-keys"))]
    let switched = false;
    WINDOW.with(|w| {
        let w = &mut *w.borrow_mut();
        let tally = std::mem::take(&mut w.tally);
        #[cfg(feature = "autotest")]
        {
            LAST_SHADOW_SUBSTITUTED.store(tally.swapped, Relaxed);
            LAST_SHADOW_AT_T2.store(tally.at_t2, Relaxed);
            LAST_SHADOW_VANILLA.store(tally.vanilla, Relaxed);
            LAST_SHADOW_PASSES.store(tally.passes, Relaxed);
            LAST_SHADOW_SUBMIT_US.store(tally.submit.as_micros() as u32, Relaxed);
            let size = MASKER.with(|m| m.borrow().as_ref().and_then(|m| m.mask.as_ref().map(|m| m.width << 16 | m.height)));
            LAST_SHADOW_MASK.store(size.unwrap_or(0), Relaxed);
            TEST_MATCH[0].fetch_add(1, Relaxed);
        }
        if switched {
            w.logged = None;
        } else if on() && w.logged.is_none_or(|t| t.elapsed() >= SUMMARY_PERIOD) {
            w.logged = Some(Instant::now());
            log(&format!(
                "rt: shadows: {} draws swapped ({} at t2, {} skinned), {} receivers vanilla, {} mask passes, submit {} us",
                tally.swapped,
                tally.at_t2,
                tally.skinned,
                tally.vanilla,
                tally.passes,
                tally.submit.as_micros()
            ));
        }
        w.opened = Some(unsafe { read::<u32>(renderer + PRESENTS) });
        // The camera stays: the late passes read the mask the main pass encoded for their frame.
        w.target = None;
    });
}

/// Hooks the game's draw command around its draw call, where the shadow input
/// of the static receivers and of the characters is swapped for a mask and
/// put back.
///
/// # How it was found
///
/// `Cmd00_DrawIndexed` (0x1400173a0) runs each recorded draw with `RBX` the
/// renderer and `RSI` the payload (index count +0, index buffer +0x10, vertex
/// buffer +0x18), under the renderer's context lock (`R+0x1e98`, taken at
/// 0x140017400 and released at 0x1400175bd). Both of its draw calls, instanced
/// (0x140017549) and plain (0x140017563), pass through its instance-stream
/// test at 0x140017511 before and join at 0x1400175b4 after. The commands are
/// recorded on the main thread and replayed on it by `CmdCue_Execute`
/// (0x14001dd70) before the next frame is recorded, so the constant copies
/// taken at record time are still the frame's at replay. The Present function
/// (0x14002f060) records the Present command, type 0x26, whose recording
/// closes the command list and replays the rest of the frame (`CmdCue_Close`
/// 0x14002e770, from `Gfx_SetRenderState` 0x14002d430). Only then does it add
/// 1 to the renderer's Present count `R+0x644fc` (0x14002f2f1), so every
/// command of a frame, replayed then or earlier in the frame, sees one count,
/// and the next frame's one more. At record time the bound vertex program slot
/// is `R+0x1ee8` (`Mesh_RecordDraw` sets it at 0x14001cf3a, before it uploads
/// the vertex constants), whose shader index is `*(R+0x1f58 + slot*0x20)`; at
/// replay the bound vertex shader is `R+0x1ec8` (`Cmd05_BindShaderStage`
/// 0x140017ea0). `Gfx_RecordSetCB` records stage 5 for the vertex and 6 for
/// the pixel shader (`CmdCue_Execute` case 4: `VSSetConstantBuffers1`,
/// `PSSetConstantBuffers1`). `Mesh_BuildDrawConstants` (0x1403040b0) writes
/// the pixel shader cb0: the shadow colour at +0x20 and at +0x2c the shadow
/// filter mode, `PcSettings_GetShadowFilterParam` (0, 1.0 or 10.0) or -1.0
/// with the casters off, in a buffer of 6 to 10 registers plus two per light
/// (0x14030511e); the 0x20- and 0x50-byte buffers of a few materials
/// (0x1403042e7, 0x1403057e6) hold material constants there instead. It binds
/// the shadow map, the shadow pass's square depth texture, as the pixel shader
/// texture after the material's: t1, or t2 for materials with a second texture
/// (0x140305396, through the record-side bind cache, so one binding serves
/// consecutive receivers). The static families' vertex shaders (`04`, `19`,
/// `21`, `23`, `32`, `115`, `170`, plain or `u`) hold four matrices in cb0,
/// world, view, projection and the shadow matrix, and pass the world position
/// times the shadow matrix to the pixel shader; the `r` variants hold three.
/// `Camera_FitShadowCamera` (0x1401ffaa0) builds that matrix, one for the
/// whole scene (its only call, at 0x14027c1e5, asks for one, `EBP` 1 from
/// 0x14027bfe0): the light's view (`Mtx44_LookAt`), a turn about the light's
/// axis, a warp, a projection and the UV's scale and offset. The warp's column
/// for w holds 0.05 over the camera's field of view in units of 25 degrees, at
/// least 1 (0x1401ffaa0's `0.05 / max(fov / 0.43633, 1)`), on the axis across
/// the light's view, and the projection's holds the far distance of the shadow
/// range in place of 1, so the matrix is projective: w is that distance, about
/// 300 on a field map, scaled along that axis. Every model pixel shader
/// divides that coordinate by its w, fades it out within 0.05 of the UV edges,
/// and counts a gathered texel as occluding when `z - 0.0005 >= texel`; in
/// mode 1 it gathers five times, at the centre and at the four diagonal
/// offsets of one over the texture's width on both axes (the shader DXBC:
/// `ge`, `gather4`, `resinfo` of the width `.x`, then `div` and
/// `mov r.xz, -r.yyyy`, in all 15 that read the map); with any other value v
/// it gathers 16 times on a golden-angle spiral of radius 0.000033 v sqrt(i +
/// 0.5) 0.75, turned by 2 pi times the interleaved gradient noise of the pixel
/// position, and averages; the faded share counts toward the shadow (the same
/// DXBC: a 16-step `loop` of `sincos` and `gather4`, the noise by `frc`).
///
/// The shadow pass records its draws through the same `Mesh_RecordDraw` and
/// replays them through `Cmd00_DrawIndexed`, earlier in the frame than the
/// main pass; `Shader_SelectSlotVariant` (0x1401c08d0) swaps each draw's
/// program slot for a shadow one, a skinned draw's for `shdb_vv` or
/// `shdbu_vv`. Such a draw binds the main pass's vertex and index buffers,
/// its 88-byte vertex, the world matrix at the start of cb0 and the bone
/// palette as cb1. At mp1131 (leader at 108.76, -1350.5), every skinned
/// draw of the main pass, 65 to 67, had a shadow-pass draw of the same mesh
/// and world matrix, bit for bit, in each frame of a stepped swing, skill
/// or crossing (a harness count per frame). At mp1116 (904.12, -1366.69)
/// 21 of 65 had none, all of them distant monsters the shadow pass does not
/// draw, and none had a shadow-pass draw of its mesh within 0.1 of its
/// world matrix.
///
/// # Why it works
///
/// While a shadow mode is on, the record hook on `Gfx_RecordSetCB` copies
/// each receiver's vertex cb0 and every pixel cb0 as the game writes them.
/// Before a receiver's draw in the main pass (two targets bound) that the
/// traced scene holds by mesh and world matrix, so no instanced,
/// two-sided, see-through or cut-out draw, and whose shadow map is bound and
/// whose casters are on, the hook binds copies of both cb0s: the vertex one
/// with the shadow matrix replaced by view times projection times a mapping
/// of clip space to the mask's UV at a depth of one half, the pixel one with
/// filter mode 1; and the mask in place of the shadow map. The game's shader
/// then reads each point's mask texels around its own screen position: 0
/// counts as occluding, 1 does not. After the draw the hook binds back what
/// the game had bound, so its state caches still hold. The mask is written
/// by a Vulkan submission of its own before the first such draw for each
/// frame and camera, after DXVK's work up to it, at most twice between two
/// HBAO+ commands, so not while the game draws menus. The swap and the mask
/// pass run only in the frame of the last HBAO+ command or the frame after, by
/// the Present count it saw: a frame without that command, such as the
/// first after a menu or a loading screen, would trace a scene of an older
/// frame or reuse its mask, so its receivers keep the game's shadow map.
///
/// The mask's visibility is the sun's slot of the point lights' mask of
/// the same frame and camera ([`super::point`]): that pass traces the sun as
/// a light 10 km off, with the scene's leaves by their alpha and the
/// frame's characters, spreads its penumbra by the blockers' distance, and
/// takes the shadow map's share of the casters the scene lacks. Where that
/// mask is not of the receiver's frame and camera, the receiver keeps the
/// game's shadow map.
///
/// A leaf at the map's occluder depth counts as that occluder only where its
/// alpha is solid, or solid over enough of the map's filter round it. In Pangaia (mp6112) at (-28.9,
/// 1045.7, 47.6) the scene lacks part of the cliff behind the camera, which
/// the map holds. Along its rim hangs a sheet of turf, 82 triangles of the
/// shader `00r` with a clear border metres wide, 60 to 75 m up the sun's
/// rays. The rays' records show them pass the border at alpha 0 with every
/// tap of the map occluded: a border taken whole for the occluder drops the
/// map's share there and draws the border on the shaded ground as strips of
/// sun, which move with what the camera has seen of the cliff.
///
/// A leaf the game draws with its back faces culled blocks the sun ray only
/// where the ray meets its back, the face turned from the sun being its
/// front then. The shadow pass draws the map's nodes with each material's
/// own cull mode, in the sun's view: `Pass_ShadowMap` (0x1402988a0) calls
/// `Map_DrawModels` (0x140284830), whose `Node_Draw` (0x14037d060) calls
/// pass no cull mode (-1), so `Mesh_ApplyMaterialRenderState` (0x14002d020)
/// sets render state 6, the cull mode, to none only for a material whose
/// param 4 (+0x10) is 2 or 3. A one-sided surface whose back is to the sun
/// is therefore not in the shadow map, and casts nothing in the game.
/// The jungle map mp2301 hangs such a surface over all of it: its `tenjyou`
/// node, 24 packs of the grass shader `45` with a leaf texture, one-sided,
/// front down, 27 to 46 m up, a ceiling seen from below. With it hidden
/// (node flag 0x20) the game's map does not change at Adol (60, 60), yaw
/// 120 (0.6 % of the pixels differ by more than 24 of 255, the level of two
/// shots of the same state), while a trace that takes its triangles from
/// both sides shades the dappled grass there nearly whole (4.6 % differ
/// from the map; 1.2 % with the facing test). The leaf's record tells the
/// shader which leaves are one-sided, and the leaves' instances carry the
/// facing flip the solid ones do, so the front the ray query reports is the
/// one the game's rasterizer draws. Every other leaf there, grass, bushes
/// and canopies, is drawn two-sided and blocks through both faces.
/// The mask has a texel per pixel across and, where it then fits in D3D11's
/// largest texture, four texel rows per pixel row, padded so every pixel's
/// centre falls on a texel corner within the band the shaders' edge fade
/// leaves whole. Mode 1 gathers at the centre and one texel along each
/// diagonal, with one over the mask's width as the offset on both axes, so
/// on a mask about as tall as wide the diagonal gathers land a texel row or
/// less above and below the centre: a pixel's 20 taps cover 4x4 texels, all
/// in its own four rows, weighted 1 1 1 1 in the outer two rows and 1 2 2 1
/// in the middle two. The encode pass reads the sun's visibility from the
/// point lights' mask, bilinear between the four pixels round each texel
/// column, and writes each pixel row's four rows on their own: the
/// visibility as a level, the lit taps out of 20. A column whose level is
/// also that of the column on each side of it writes its level's pair of
/// lit-row sets, one for each column parity, whose taps add up to the level.
/// A pixel reads an outer and an inner column of each parity, so where the
/// level holds across its four columns it reads exactly that level. No pair
/// adds up to 1 or 19, which go to the level next to them: penumbrae are
/// ramps of 19 levels with no pattern at the scale of a few pixels. Each set
/// of a pair misses its column's own share of the taps, the two in opposite
/// senses, so among columns of differing levels a pixel would read an error
/// whose sign goes with the parity of its column and row, at every edge of
/// a shadow, and one pixel of camera motion would turn it over at every
/// point of the scene. So a column whose neighbour's level differs writes
/// one set whatever its parity, the set whose taps as an outer and as an
/// inner column are nearest its shares, and the error a pixel reads there
/// stays with the edge. On a sunlit grass slope under trees (mp1131), in a
/// frozen pan of half a pixel a frame, the shadow's change at its edges
/// between frames a pixel apart is 3.2 levels (25 % of edge pixels over 4)
/// against 4.5 (37 %) with the pairs in every column, and 3.0 against 2.9 in
/// a pan of two pixels a frame, which keeps every point's parity; a still
/// view differs from the one with the pairs in every column by more than 8
/// levels at 0.08 % of its pixels. Without the pairs anywhere the first pan's
/// change is 2.9, but a penumbra tens of pixels wide (under a sun of 1
/// degree's radius) then shows as bands of the nine levels one set gives.
/// With one row per pixel row, for a target over six times as wide as tall
/// or over 3686 pixels tall, a pixel's centre lies between two texel rows and the
/// diagonal gathers the mask's height over its width of a row above and
/// below it. On a mask over twice as wide as tall that is under half a row:
/// the taps cover 4x2 texels weighted 2 3 3 2 across and shared with the
/// next pixel row. On a narrower one, such as the 8534x4800 of a 7680x4320
/// target, they cover 4x4 texels over four pixel rows, weighted 1 1 1 1 in
/// the outer two rows and 1 2 2 1 in the middle two, so the rows of each
/// parity still weigh 2 3 3 2 across together and a shadow's edge is
/// averaged over two more pixel rows. The encode writes the soft visibility
/// there as a 4x2 ordered dither, whose ranks put each pair of consecutive
/// levels two columns apart, so those weights bring it back within 0.09
/// where it is even over the texels. Screen-locked and without history, the
/// mask leaves no trail.
///
/// The sun's direction comes from the shadow matrix itself, so it matches the
/// shadow map: the direction along which both of its UV coordinates hold,
/// turned against the one its depth grows along, as the shaders count a point
/// deeper in the map as farther from the sun. The matrix's w holds along it
/// too, as the warp scales w across the light's view, so the cross product
/// of the columns for u and v before the divide is that direction for this
/// projective matrix as well. Everything else keeps the real shadow map.
///
/// A character's draw, one of a skinned vertex shader, reads the same mask,
/// and never starts the pass itself. The skinned
/// families (`00`, `15`, `17`, `35`, `110` with `b`, `ub` or `v`) hold the
/// shadow matrix where the static ones do, with its depth translation
/// lowered by `CHARACTER_LIFT` where the game lifts it. A draw whose matrix
/// is not the pass's lowered by that much keeps the game's map: one whose
/// character an event gave a shadow offset of its own, or one the game
/// draws without the lift, as at the Baja Tower moat. The point lights'
/// pass traces the characters as the frame draws them, from the shadow
/// pass's skinned draws of the frame, kept by the Present count they saw. A
/// mask is read only by draws of the frame it was traced for: while the
/// camera stands still, the late passes of one frame and the main pass of
/// the next draw with the same one, and the main pass traces anew rather
/// than read the late passes' poses. A character's draw reads the mask only
/// where the characters that pass traced hold its mesh with its world
/// matrix, bit for bit, and keeps the game's map otherwise.
pub(super) fn install(module: &ModuleInfo) {
    const BEFORE_SIG: &str = "48 83 BB F0 48 06 00 00    74 ??    83 BB F8 48 06 00 00    76 ??    44 8B 83 FC 48 06 00    45 85 C0    7E ??";
    const AFTER_SIG: &str = "33 D2    48 8D 8B 98 1E 00 00    E8 ?? ?? ?? ??    48 8B 6C 24 70";
    let sig = |tag, signature| SignatureHook { tag, signature, offset: 0 };
    let (Some(before), Some(after)) = (find(module, &sig("rt (shadow swap)", BEFORE_SIG)), find(module, &sig("rt (shadow restore)", AFTER_SIG)))
    else {
        return;
    };
    let swap = hook_at(module, "rt (shadow swap)", before, |ctx| {
        if copying() {
            REPLAYED.store(true, Relaxed);
        }
        // First, while the game's cb0s are bound: the swap below binds copies.
        if super::point::on()
            && let Err(e) = unsafe { super::point::before_draw(ctx.rbx as usize, ctx.rsi as usize) }
        {
            super::point::fail(&e);
        }
        if on() && let Err(e) = unsafe { before_draw(ctx.rbx as usize, ctx.rsi as usize) } {
            log_error(&format!("rt: shadows off: {e}"));
            off();
        }
    });
    let restore = hook_at(module, "rt (shadow restore)", after, |ctx| unsafe {
        after_draw(ctx.rbx as usize);
        super::point::after_draw(ctx.rbx as usize);
    });
    INSTALLED.store(swap && restore, Relaxed);
}
