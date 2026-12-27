//! Capture of the game's model draws: the vertex constants as the game
//! records them, the draws as it replays them and the group objects'
//! instance records, sorted by vertex shader into what the scene holds.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
#[cfg(feature = "autotest")]
use std::sync::atomic::AtomicU32;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU16, Ordering::Relaxed};
use std::sync::{Arc, LazyLock, Mutex};

use grapnel::Context;
use windows::Win32::Graphics::Direct3D11::{
    D3D11_BLEND_DESC, D3D11_CULL_NONE, D3D11_DEPTH_STENCIL_DESC, D3D11_DEPTH_WRITE_MASK_ZERO, D3D11_RASTERIZER_DESC, D3D11_SAMPLER_DESC,
    D3D11_SHADER_RESOURCE_VIEW_DESC, D3D11_TEXTURE_ADDRESS_MIRROR, D3D11_TEXTURE_ADDRESS_WRAP, ID3D11Buffer, ID3D11DeviceContext1,
    ID3D11ShaderResourceView, ID3D11Texture2D,
};
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_B8G8R8X8_UNORM, DXGI_FORMAT_B8G8R8X8_UNORM_SRGB};
use windows::core::Interface;

use super::math::vanishing;
use super::tracer::MAX_INSTANCES;
use super::{DRAWS, SCENE, SCENE_VIEW, TRACER, cutout, groups_traced, hits_shaded, shadow, skin, tracing, water};
use crate::fixes::grass_shadows;
use crate::utils::{lock, log, log_warn, read};

/// Vertex shader families, the digits that start their file names, whose
/// vertices only the world matrix moves: no bones, no instance stream.
pub(super) const STATIC_FAMILIES: [&[u8]; 8] = [b"04", b"19", b"21", b"23", b"32", b"40", b"115", b"170"];
/// The static families whose cut-out draws are traced as leaves, by the
/// shaders named with the family's digits alone or with an `r`, which leaves
/// out the shadow matrix: the `u` variants move the texture coordinates by a
/// constant the rays do not have.
const LEAFY_FAMILIES: [&[u8]; 3] = [b"04", b"19", b"23"];
/// The family of the grass shaders, which place each vertex by an instance
/// stream and then the world matrix, and are in the scene only as leaves.
const FOLIAGE_FAMILY: &[u8] = b"45";
/// An instance stream's record: three float4 columns of a 4x3 placement,
/// then the instance's alpha.
const GROUP_RECORD: usize = 0x34;
const _: () = assert!(GROUP_RECORD == 13 * size_of::<f32>(), "group_worlds reads a record as 13 floats");
/// The vertex these families draw with: the colour's alpha at byte 43 and the
/// texture coordinates, two floats, at byte 48.
pub(super) const LEAFY_STRIDE: u32 = 88;
/// Vertex shader families whose vertices bones move, by the palette in cb1.
pub(super) const SKINNED_FAMILIES: [&[u8]; 5] = [b"00", b"15", b"17", b"35", b"110"];
/// The pixel shader families of the map's lit surfaces, by the digits that
/// start their file names: the plain one, then the three-material ones.
pub(super) const PS_FAMILIES: [&[u8]; 9] = [b"00", b"23", b"120", b"125", b"130", b"135", b"140", b"145", b"150"];
/// Those of them that blend a second colour texture over the first.
const LAYERED: [&[u8]; 4] = [b"23", b"125", b"135", b"145"];
/// Those of them with the sun's highlight, by the blue of their normal maps.
const GLEAMING: [&[u8]; 4] = [b"23", b"140", b"145", b"150"];
/// The vertex shader families whose surfaces a ray's hit is shaded as: those
/// that draw with the pixel shaders of [`PS_FAMILIES`].
const TINTED: [&[u8]; 3] = [b"04", b"23", b"45"];
/// Bits of [`Material::family`] over the family: the game draws the surface
/// without its shadow map's term; `uColor[1]` moves its texture coordinates;
/// its pixel shader is the family's `r` variant.
pub(super) const UNSHADOWED: u8 = 0x10;
pub(super) const SCROLLS: u8 = 0x20;
pub(super) const R_PS: u8 = 0x40;
/// What [`traits`] gives for a vertex shader besides [`SCROLLS`]: it is an
/// `r` variant, of family 04, of the grass's family.
const R_VS: u8 = 1;
const LIGHT_VS: u8 = 2;
const GRASS_VS: u8 = 4;

/// The world, view and projection matrices a model vertex shader's cb0
/// starts with.
type Matrices = [f32; 48];
/// `uColor[0..1]` of a model vertex shader's cb0 ([`tint_at`]).
type Tail = [f32; 8];
/// What is copied of a cb0: the tail only while rays' hits are shaded, for
/// the vertex shaders of [`TINTED`].
type Constants = (Matrices, Option<Tail>);

/// A mesh, by its vertex and index buffers and index count.
pub(super) type MeshKey = (usize, usize, u32);

/// An instance, by its mesh and world matrix: the same mesh placed twice is
/// two instances, and a mesh that moves is a new one where it moved to.
pub(super) type Instance = (MeshKey, [u32; 16]);

/// cb0 as recorded for each vertex shader constant binding, by (buffer,
/// first constant), since the last replayed draw: the first record after a
/// draw empties it. `CmdCue_Close` (0x14002e770, `ys8.exe+0x2e770`) replays
/// the whole command list it closes and moves the constant ring on to its
/// next buffer (`Gfx_RotateCB` 0x140027680) before it does, so no draw
/// replayed later binds a constant recorded before that draw. The ring
/// hands the same (buffer, first constant) out again every 16 buffers of
/// 4096 offsets; a copy left under a key would pass for the matrices of a
/// later draw whose own cb0 was not copied.
static CONSTANTS: LazyLock<Mutex<HashMap<(usize, u32), Constants>>> = LazyLock::new(Default::default);
/// Set by each replayed draw, so the next record starts a new list's copies.
static REPLAYED: AtomicBool = AtomicBool::new(false);
/// Whether `CONSTANTS` was emptied since tracing went off. Nothing is copied
/// while it is off, so copies left from before would pass for the cb0 of the
/// draws replayed right after a dev key or harness switch turns it back on.
static EMPTIED: AtomicBool = AtomicBool::new(false);

/// The instance records the game last wrote into each instance stream's
/// vertex buffer since the last camera cut, by the buffer.
pub(super) static GROUPS: LazyLock<Mutex<HashMap<usize, Vec<u8>>>> = LazyLock::new(Default::default);

/// The meshes the shadow pass draws of a map it takes only the authored
/// casters of, which alone stop the sun's rays there; None where it takes
/// every map node, and every mesh stops them.
///
/// # How it was found
///
/// The shadow pass draws the map through `Map_DrawModels` (0x140284830),
/// which passes `Node_Draw` (0x14037d060) a mask of the node flags at +0x148
/// to draw by: all ones where `PcSettings_IsShadowCasters2OnUnlistedMap`
/// (0x1401b4b60) says so, else 0x40000000, the authored casts-shadow bit:
///
/// ```text
/// 1402848ba  CALL  0x1401b4b60
/// 1402848bf  TEST  AL,AL                   <- hook
/// 1402848c1  MOV   ECX,0x40000000
/// 1402848c6  CMOVZ EBX,ECX                 ; EBX was -1
/// ```
///
/// The function is false with Shadow Casters under 2, and on the maps of a
/// list it holds, whose roofs and cliffs would shade what the map shows
/// sunlit.
///
/// # Why it works
///
/// Only the shadow pass takes that branch, and its draws are recorded after
/// it and replayed before the scene is built, so the set is whole by then.
/// The pass culls nothing, so it holds the casters out of view too, and by
/// its mesh a caster is known at every placement it is kept at.
pub(super) static CASTERS: Mutex<Option<HashSet<MeshKey>>> = Mutex::new(None);

/// Empties [`CASTERS`] for the frame's shadow pass, by the game's answer in
/// AL to whether every map node casts.
pub(super) fn begin_casters(ctx: &mut Context) {
    *lock(&CASTERS) = (ctx.rax as u8 == 0 && (super::point::on() || super::hits_shaded())).then(HashSet::new);
}

/// A model draw, holding its buffers so the game cannot free them before the
/// view reads them.
#[derive(Clone)]
pub(super) struct Draw {
    pub(super) vb: ID3D11Buffer,
    pub(super) ib: ID3D11Buffer,
    pub(super) indices: u32,
    pub(super) stride: u32,
    pub(super) matrices: Matrices,
    /// The colour texture whose alpha the pixel shader cuts the surface by,
    /// and the alpha below which its texels count as see-through.
    pub(super) texture: Option<(ID3D11Texture2D, f32)>,
    /// Whether the draw may be traced as a leaf if its texture is a cut-out,
    /// and its texture's alpha once it is.
    pub(super) leafy: bool,
    pub(super) leaf: Option<cutout::Leaf>,
    /// Its texture's counter in the frame that measures it: the draw is in
    /// the scene unless the GPU finds it is not the leaf, or the solid mesh,
    /// it is placed as.
    pub(super) measuring: Option<u32>,
    /// Whether the draw is in the scene only as a leaf: a two-sided one, or
    /// one of the grass shaders.
    pub(super) leaf_only: bool,
    /// Whether the draw is one of the grass shaders: a leaf whatever its
    /// texture, placed by its world matrix whichever view it was recorded
    /// with.
    pub(super) foliage: bool,
    /// A group object's draw: the world matrix of each of its instances. It
    /// is in the scene only for the frame that drew it.
    pub(super) group: Option<Vec<[f32; 16]>>,
    /// A skinned draw's bone palette.
    pub(super) bones: Option<Arc<[[f32; 4]]>>,
    /// Whether the draw's rasterizer state takes counter-clockwise triangles
    /// as front faces.
    pub(super) front_ccw: bool,
    /// Whether the draw's rasterizer state culls no face.
    pub(super) two_sided: bool,
    /// The second colour texture its pixel shader blends over the first and
    /// the two's normal maps, how the colours repeat ([`layers`]), and the
    /// colour table entries of the first and these.
    pub(super) layers: [Option<ID3D11Texture2D>; 3],
    pub(super) modes: u8,
    pub(super) colours: [Option<cutout::Colour>; 4],
    /// What a ray's hit on it is shaded by ([`material`]); None for a draw
    /// no hit is shaded as.
    pub(super) material: Option<Material>,
    /// For the test harness: its pixel shader's index in the shader table.
    #[cfg(feature = "autotest")]
    pub(super) ps: i32,
}

impl Draw {
    pub(super) fn key(&self) -> MeshKey {
        (self.vb.as_raw() as usize, self.ib.as_raw() as usize, self.indices)
    }

    pub(super) fn instance(&self) -> Instance {
        let world = self.group.as_ref().map_or(&self.matrices[..16], |group| &group[0][..]);
        (self.key(), std::array::from_fn(|i| world[i].to_bits()))
    }
}

/// Per entry of the game's shader table: 0 not seen yet, else its kind.
static SHADERS: [AtomicU8; 0x240] = [const { AtomicU8::new(0) }; 0x240];

/// Copies the matrices a vertex shader's cb0 starts with while the game
/// records them: by the time the draw runs, that constant buffer is unmapped.
pub(super) unsafe fn record_constants(ctx: &mut Context, mapped: usize, next: usize) {
    unsafe { shadow::record(ctx, mapped, next) };
    if !tracing() {
        if !EMPTIED.swap(true, Relaxed) {
            lock(&CONSTANTS).clear();
        }
        return;
    }
    #[cfg(feature = "autotest")]
    unsafe { mats::upload(ctx, mapped, next) };
    if ctx.rdx as u32 != 5 || ctx.r8 as u32 != 0 {
        return;
    }
    unsafe {
        let size = read::<u32>(ctx.rsp as usize + 0x28);
        if (size as usize) < size_of::<Matrices>() {
            return;
        }
        let base = read::<usize>(mapped);
        if base == 0 {
            return;
        }
        let first = ctx.r9 as u32;
        let matrices = read_mapped::<Matrices>(base + first as usize * 16);
        #[cfg(feature = "autotest")]
        check_mapped_read(&matrices, base + first as usize * 16);
        #[cfg(feature = "autotest")]
        let started = std::time::Instant::now();
        let tail = if hits_shaded() { tint_at(ctx.rcx as usize) } else { None };
        let tail = tail.filter(|at| size as usize >= at + size_of::<Tail>()).map(|at| read_mapped::<Tail>(base + first as usize * 16 + at));
        #[cfg(feature = "autotest")]
        mats::tail(tail.is_some(), started);
        let mut constants = lock(&CONSTANTS);
        if REPLAYED.swap(false, Relaxed) {
            constants.clear();
        }
        EMPTIED.store(false, Relaxed);
        constants.insert((read::<usize>(next), first), (matrices, tail));
    }
}

/// Reads a `T` from memory DXVK maps for the CPU to write, such as the game's
/// constant ring, with streaming loads where `at` and `T` allow.
///
/// # How it was found
///
/// `record_constants` copies 192 bytes of cb0 from the ring `Gfx_AllocCB`
/// (0x140023140) hands out from `g_CurCBMapped` (0x14069f128), at offsets
/// rounded to 256 bytes, about 250 times a frame. Timed in the harness, the
/// plain copy took 3.8 us each, 0.93 ms a frame; with streaming loads, 0.6 us.
///
/// # Why it works
///
/// DXVK maps a dynamic constant buffer in write-combined memory, which the CPU
/// does not cache: every ordinary 16-byte load is its own trip to memory.
/// `MOVNTDQA` fetches the whole 64-byte line once into a streaming buffer and
/// serves the next loads of it from there; on cached memory it is an ordinary
/// load. The fence first drains the game's own pending writes and any line a
/// streaming buffer still holds from an earlier read, so the copy sees what
/// the game just wrote.
unsafe fn read_mapped<T: Copy>(at: usize) -> T {
    if !at.is_multiple_of(16) || !size_of::<T>().is_multiple_of(16) || !std::arch::is_x86_feature_detected!("sse4.1") {
        return unsafe { read::<T>(at) };
    }
    let mut out = std::mem::MaybeUninit::<T>::uninit();
    unsafe {
        stream_copy(at as *const u8, out.as_mut_ptr().cast(), size_of::<T>());
        out.assume_init()
    }
}

/// Copies `to.len()` bytes of the game's constant ring at `from` into `to`,
/// with streaming loads when both are multiples of 16, as [`read_mapped`].
pub(super) unsafe fn copy_mapped(from: usize, to: &mut [u8]) {
    if from.is_multiple_of(16) && to.len().is_multiple_of(16) && std::arch::is_x86_feature_detected!("sse4.1") {
        unsafe { stream_copy(from as *const u8, to.as_mut_ptr(), to.len()) }
    } else {
        to.copy_from_slice(unsafe { std::slice::from_raw_parts(from as *const u8, to.len()) });
    }
}

/// Copies `size` bytes, a multiple of 16, from 16-aligned `from` with
/// streaming loads.
#[target_feature(enable = "sse4.1")]
unsafe fn stream_copy(from: *const u8, to: *mut u8, size: usize) {
    use std::arch::x86_64::{__m128i, _mm_mfence, _mm_storeu_si128, _mm_stream_load_si128};
    _mm_mfence();
    for i in (0..size).step_by(16) {
        unsafe { _mm_storeu_si128(to.add(i).cast(), _mm_stream_load_si128(from.add(i).cast::<__m128i>())) };
    }
}

/// For the test harness: compares the first 100 000 streaming reads with plain
/// ones of the same bytes and logs how many differed.
#[cfg(feature = "autotest")]
fn check_mapped_read(streamed: &Matrices, at: usize) {
    static CHECKED: AtomicU32 = AtomicU32::new(0);
    static DIFFERED: AtomicU32 = AtomicU32::new(0);
    let checked = CHECKED.fetch_add(1, Relaxed);
    if checked >= 100_000 {
        return;
    }
    let plain = unsafe { read::<Matrices>(at) };
    if plain.map(f32::to_bits) != streamed.map(f32::to_bits) {
        DIFFERED.fetch_add(1, Relaxed);
    }
    if checked == 99_999 {
        log(&format!("rt: streaming constant reads checked: {} of 100000 differed from plain reads", DIFFERED.load(Relaxed)));
    }
}

/// Kinds of vertex shader: a model that only its world matrix places, one
/// the scene skips, a skinned model, one that draws water, a static model of
/// the [`LEAFY_FAMILIES`], the two grass shaders the scene takes: `45_vv`
/// and `45r_vv`, which casts no shadow when a group object draws with it,
/// the shadow pass's skinned ones, `shdb_vv` and `shdbu_vv`, and its others.
const STATIC: u8 = 1;
const SKIPPED: u8 = 2;
const SKINNED: u8 = 3;
const WATER: u8 = 4;
const LEAFY: u8 = 5;
const FOLIAGE: u8 = 6;
const FOLIAGE_UNLIT: u8 = 7;
const CASTER: u8 = 8;
const STATIC_CASTER: u8 = 9;

/// The kind of the bound vertex shader. Logs each shader the first time it is
/// seen.
unsafe fn shader_kind(r: usize) -> u8 {
    let index = unsafe { bound_shader(r) };
    let Some(seen) = usize::try_from(index).ok().and_then(|i| SHADERS.get(i)) else { return SKIPPED };
    let kind = seen.load(Relaxed);
    if kind != 0 {
        return kind;
    }
    let name = unsafe { shader_name(r, index as usize) };
    let digits = &name[..name.iter().take_while(|c| c.is_ascii_digit()).count()];
    let variant = &name[digits.len()..];
    let kind = if name.starts_with(b"shdb") {
        CASTER
    } else if name.starts_with(b"shd") {
        STATIC_CASTER
    } else if digits == FOLIAGE_FAMILY {
        if variant.starts_with(b"_") {
            FOLIAGE
        } else if variant.starts_with(b"r_") {
            FOLIAGE_UNLIT
        } else {
            SKIPPED
        }
    } else if LEAFY_FAMILIES.contains(&digits) && (variant.starts_with(b"_") || variant.starts_with(b"r_")) {
        LEAFY
    } else if STATIC_FAMILIES.contains(&digits) {
        STATIC
    } else if SKINNED_FAMILIES.contains(&digits) {
        SKINNED
    } else if water::FAMILIES.contains(&digits) {
        WATER
    } else {
        SKIPPED
    };
    seen.store(kind, Relaxed);
    let end = name.iter().position(|&c| c == 0).unwrap_or(name.len());
    let label = match kind {
        STATIC => "traced",
        SKINNED => "skinned",
        WATER => "water",
        LEAFY => "traced, its cut-outs as leaves",
        FOLIAGE => "traced as leaves, group objects too",
        FOLIAGE_UNLIT => "traced as leaves",
        CASTER => "skinned, as the shadow pass draws it",
        STATIC_CASTER => "static, as the shadow pass draws it",
        _ => "skipped",
    };
    log(&format!("rt: vertex shader {} {label}", String::from_utf8_lossy(&name[..end])));
    kind
}

/// Whether the bound vertex shader is one of the grass shaders.
pub(super) unsafe fn foliage(r: usize) -> bool {
    matches!(unsafe { shader_kind(r) }, FOLIAGE | FOLIAGE_UNLIT)
}

/// Whether the bound vertex shader is a skinned model's.
pub(super) unsafe fn skinned(r: usize) -> bool {
    unsafe { shader_kind(r) == SKINNED }
}

/// The bound vertex shader's index in the game's shader table.
pub(super) unsafe fn bound_shader(r: usize) -> i32 {
    unsafe { read::<i32>(r + 0x1ec8) }
}

/// The file name of the vertex shader at `index` of the game's shader table.
pub(super) unsafe fn shader_name(r: usize, index: usize) -> [u8; 0x20] {
    unsafe { read::<[u8; 0x20]>(read::<usize>(read::<usize>(r + 0x4098)) + index * 0x48) }
}

/// What the file name of the shader at `index` of the shader table says of
/// how a hit on its draws is shaded, read once per shader. For a pixel
/// shader the family, as 1 plus its place in [`PS_FAMILIES`], in bits 0 to
/// 3, with [`UNSHADOWED`] and [`R_PS`] for the family's `r` variant, which
/// samples no shadow map; None for a family not in [`PS_FAMILIES`]. For a
/// vertex shader, [`R_VS`], [`LIGHT_VS`], [`GRASS_VS`] and [`SCROLLS`],
/// None for a family not in [`TINTED`].
///
/// # How it was found
///
/// `Cmd05_BindShaderStage` (0x140017ea0) keeps the index of the pixel shader
/// it last bound at `R+0x1ed8`, as it keeps the vertex shader's at
/// `R+0x1ec8`, and both index the one shader table [`shader_name`] reads. A
/// pixel shader's file name is its family's digits, the variant's letters
/// and `_p`: `00_p`, `23r_p`.
unsafe fn traits(r: usize, index: i32) -> Option<u8> {
    /// 0 not seen yet, 0x100 None, else 0x200 and the traits.
    static SEEN: [AtomicU16; 0x240] = [const { AtomicU16::new(0) }; 0x240];
    let seen = usize::try_from(index).ok().and_then(|i| SEEN.get(i))?;
    let mut traits = seen.load(Relaxed);
    if traits == 0 {
        let name = unsafe { shader_name(r, index as usize) };
        let digits = &name[..name.iter().take_while(|c| c.is_ascii_digit()).count()];
        let end = name.iter().position(|&c| c == b'_').unwrap_or(digits.len());
        let variant = |letter: u8| name[digits.len()..end].contains(&letter);
        let found = if name[end..].starts_with(b"_p") {
            PS_FAMILIES.iter().position(|f| *f == digits).map(|family| (family as u8 + 1) | if variant(b'r') { UNSHADOWED | R_PS } else { 0 })
        } else {
            let bit = |set: bool, bit: u8| if set { bit } else { 0 };
            TINTED.contains(&digits).then(|| bit(variant(b'r'), R_VS) | bit(variant(b'u'), SCROLLS) | bit(digits == b"04", LIGHT_VS) | bit(digits == FOLIAGE_FAMILY, GRASS_VS))
        };
        traits = found.map_or(0x100, |found| 0x200 | u16::from(found));
        seen.store(traits, Relaxed);
    }
    (traits & 0x200 != 0).then_some(traits as u8)
}

/// Where the cb0 of the vertex shader the draw being recorded binds holds
/// `uColor[0..1]`, in bytes: after the three matrices of an `r` variant's
/// cb0, or the four of another's. None for a shader of no family in
/// [`TINTED`]. The draw's program slot is at `R+0x1ee8`, and each slot's
/// vertex shader index at `R+0x1f58`, 0x20 bytes a slot.
unsafe fn tint_at(r: usize) -> Option<usize> {
    let program = usize::try_from(unsafe { read::<i32>(r + 0x1ee8) }).ok()?;
    let vs = unsafe { traits(r, read::<i32>(r + 0x1f58 + program * 0x20)) }?;
    Some(if vs & R_VS != 0 { 0xc0 } else { 0x100 })
}

/// The instance stream the replayed draw reads, as its vertex buffer and
/// instance count; None for a draw without one.
pub(super) unsafe fn instance_stream(r: usize) -> Option<(usize, usize)> {
    let (buffer, stride, count) = unsafe { (read::<usize>(r + 0x648f0), read::<u32>(r + 0x648f8), read::<i32>(r + 0x648fc)) };
    (buffer != 0 && stride != 0 && count >= 1).then_some((buffer, count as usize))
}

/// The texture at pixel shader slot 0, the colour texture whose alpha the
/// model pixel shaders test and blend by, and the alpha below which its
/// texels count as see-through: one half for a draw that blends, which
/// mostly shows what is behind such texels, and the low alpha-test
/// reference, 15/255, for one that does not, which discards them. None when
/// the texture's format has no alpha.
///
/// # How it was found
///
/// Every model pixel shader samples its colour texture at slot 0 and discards
/// the pixel when that alpha times the vertex alpha is below `altest`, the
/// first float of its cb0 (DXBC of the `usershd` pixel shaders: `mad` of
/// `t0.w` and `v.w` minus `cb0[0].x`, `lt`, `discard_nz`). `altest` is never
/// zero for models: `Mesh_ApplyMaterialRenderState` (0x14002d020) turns the
/// alpha test on for every material, `Gfx_SetRenderState(R, 2, 1, ref)`, with
/// a reference of 15 or 240 of 255 (`R+0x644c0` / `R+0x644c4`, set in
/// `C3DBase_InitDrawThread` 0x140023350) by the material's param 3, and
/// `Mesh_BuildDrawConstants` (0x1403040b0) writes it as `ref / 255`. So the
/// shader and its constants cannot tell a cut-out card from a solid wall; only
/// the texture's alpha can. The same material code picks alpha blending
/// (`SRC_ALPHA`, `INV_SRC_ALPHA`) unless the material is marked opaque and
/// none of its textures has alpha (`Mesh_BindMaterialTextures` 0x14002fac0
/// through `TexMgr_WaitSlotHasAlpha` 0x1403729a0), in which case blending is
/// off and alpha only tests against the low reference.
pub(super) unsafe fn colour_texture(context: &ID3D11DeviceContext1) -> Option<(ID3D11Texture2D, f32)> {
    unsafe {
        let mut blend = None;
        context.OMGetBlendState(Some(&mut blend), None, None);
        let blends = blend.is_some_and(|b| {
            let mut desc = D3D11_BLEND_DESC::default();
            b.GetDesc(&mut desc);
            desc.RenderTarget[0].BlendEnable.as_bool()
        });
        let reference = if blends { 0.5 } else { 15.0 / 255.0 };
        let mut views = [None];
        context.PSGetShaderResources(0, Some(&mut views));
        let [Some(view)] = views else { return None };
        let mut desc = D3D11_SHADER_RESOURCE_VIEW_DESC::default();
        view.GetDesc(&mut desc);
        if [DXGI_FORMAT_B8G8R8X8_UNORM, DXGI_FORMAT_B8G8R8X8_UNORM_SRGB].contains(&desc.Format) {
            return None;
        }
        Some((view.GetResource().ok()?.cast().ok()?, reference))
    }
}

/// The second colour texture the bound pixel shader blends over the first,
/// then, where hits are shaded and it has a highlight, the first's normal map
/// and the second's, each None where it has none; and how the two colour
/// textures repeat: two bits per axis, the first's U then V in bits 0 to 3
/// and the second's in bits 4 to 7, each 0 to repeat, 1 to mirror, 2 to
/// clamp.
///
/// # How it was found
///
/// The resource bindings of the game's `usershd` pixel shaders (RDEF of each
/// one's DXBC) show a second colour texture, `tex2`, only in the families of
/// [`LAYERED`], at register 3, or 2 in their `r` variants: the game numbers
/// the textures past the first with a running count, and an `r` variant binds
/// no shadow map before it. Each texture has its sampler at its own register
/// number. `Gfx_BindMaterialTexture` (0x140307fa0) binds the material's own
/// sampler there, whose U and V modes `Material_GetSamplerState`
/// (0x1403c4130) takes from the material: clamp, mirror, else wrap.
///
/// # Why it works
///
/// The shader mixes `tex2` in by its alpha times the second vertex colour's,
/// so its colour and alpha, read at the second texture coordinates, are all
/// a hit needs of it. The normal maps, at the register after the shadow
/// map's and at the one after `tex2`'s, hold in their blue the share of the
/// highlight each point keeps, blended as the colours are (`23_p`: `mad r1.y,
/// r3.w, r1.y, r3.z`); no other texture feeds the colour.
pub(super) unsafe fn layers(r: usize, context: &ID3D11DeviceContext1) -> ([Option<ID3D11Texture2D>; 3], u8) {
    let modes = |slot: u32| {
        let mut samplers = [None];
        unsafe { context.PSGetSamplers(slot, Some(&mut samplers)) };
        let [Some(sampler)] = samplers else { return 0 };
        let mut desc = D3D11_SAMPLER_DESC::default();
        unsafe { sampler.GetDesc(&mut desc) };
        let mode = |address| match address {
            D3D11_TEXTURE_ADDRESS_WRAP => 0u8,
            D3D11_TEXTURE_ADDRESS_MIRROR => 1,
            _ => 2,
        };
        mode(desc.AddressU) | mode(desc.AddressV) << 2
    };
    let Some(pixel) = (unsafe { traits(r, read::<i32>(r + 0x1ed8)) }) else { return ([None, None, None], modes(0)) };
    let family = PS_FAMILIES[usize::from(pixel & 15) - 1];
    let (layered, gleaming) = (LAYERED.contains(&family), hits_shaded() && GLEAMING.contains(&family));
    if !layered && !gleaming {
        return ([None, None, None], modes(0));
    }
    let normal = 2 - u32::from(pixel & R_PS != 0);
    let mut views = [None, None, None];
    unsafe { context.PSGetShaderResources(normal, Some(&mut views)) };
    let [first, second, over] = views;
    let texture =
        |view: Option<ID3D11ShaderResourceView>, bound: bool| view.filter(|_| bound).and_then(|view| unsafe { view.GetResource() }.ok()?.cast().ok());
    (
        [texture(second, layered), texture(first, gleaming), texture(over, layered && gleaming)],
        modes(0) | if layered { modes(normal + 1) << 4 } else { 0 },
    )
}

/// What shades a draw's surface where a ray hits it.
#[derive(Clone, Copy)]
pub(super) struct Material {
    /// `uColor[0]` of the vertex shader's cb0, which the first vertex colour
    /// is multiplied by.
    pub(super) tint: [f32; 4],
    /// `uColor[1]`: added to the second vertex colour, or, with [`SCROLLS`],
    /// to the first texture coordinates (x, y) and the second (z, w).
    pub(super) add: [f32; 4],
    /// `shadowcolor` and `lightColor` of the pixel shader's cb0: what a
    /// shaded surface's colour is multiplied by, and a lit one's.
    pub(super) shade: [f32; 3],
    pub(super) light: [f32; 3],
    /// The exponent of the falloff from the lit side to the shaded one.
    pub(super) k: f32,
    /// `rimcolor` of a three-material pixel shader's cb0: the colour of the
    /// light a surface catches where it turns from the eye, and the
    /// exponent of how far it turns. No colour for the plain shader.
    pub(super) rim: [f32; 4],
    /// `specColor` of a three-material pixel shader's cb0, the colour of the
    /// sun's highlight and its exponent, and the share of it a shadow
    /// leaves. No colour for the plain shader.
    pub(super) spec: [f32; 4],
    pub(super) spec_kept: f32,
    /// The pixel shader's family as [`traits`] numbers it, in bits 0 to
    /// 3, and [`UNSHADOWED`], [`SCROLLS`] and [`R_PS`].
    pub(super) family: u8,
}

/// Why a static draw has no [`Material`]: its vertex shader is of no family
/// in [`TINTED`], its pixel shader of none in [`PS_FAMILIES`], its vertex
/// cb0's tail was not copied, or its pixel cb0 was not.
#[derive(Clone, Copy)]
pub(super) enum Unshaded {
    Vertex,
    Pixel,
    Tail,
    Constants,
}

/// What the frame's hits are shaded by besides their surfaces' materials,
/// from the main pass's draws that have one.
pub(super) struct FrameSource {
    /// The view matrix the draws it is from were recorded with.
    pub(super) view: [f32; 16],
    /// The direction to the light: of a three-material pixel shader's cb0,
    /// in `view`'s space, and of a plain `04` vertex shader's, in the
    /// world's.
    pub(super) lightvec: [Option<[f32; 3]>; 2],
    /// `fogparam[0..1]`, `fogden[0..1]` and `fogcolor[0..1]` of a vertex
    /// shader's cb0.
    pub(super) fog: Option<[f32; 24]>,
    /// The fog volumes after them, at most 64, in the world: `param`, `color`
    /// and `pos` each.
    pub(super) volumes: Vec<[f32; 12]>,
    /// The pixel cb0's point lights, at most 64, in `view`'s space:
    /// position, radius, colour, falloff exponent.
    pub(super) lights: Vec<[f32; 8]>,
}

thread_local! {
    /// The source of the draws captured since the tracer last took it.
    pub(super) static FRAME: RefCell<Option<FrameSource>> = const { RefCell::new(None) };
}

/// `N` floats at byte `at` of a constant buffer's copy; None past its end.
fn floats<const N: usize>(bytes: &[u8], at: usize) -> Option<[f32; N]> {
    let bytes = bytes.get(at..at + 4 * N)?;
    Some(std::array::from_fn(|i| f32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap())))
}

/// The material of the draw being replayed, whose vertex cb0's tail is
/// `tail` and whose view matrix is `view`, and the frame's source from it.
///
/// # How it was found
///
/// The constant tables (RDEF) of the game's `usershd` shaders. Every model
/// vertex shader's cb0 starts with `uMatrix[4]` and holds `uColor[2]` at
/// +0x100, but for the `r` variants, with `uMatrix[3]` and `uColor[2]` at
/// +0xc0. `uColor[0]` multiplies the vertex's first colour (`04r_vv`: `mul
/// o3, v2, cb0[12]`); `uColor[1]` is added to its second (`23r_vv`: `add r3,
/// v5, cb0[13]`), or in the `u` variants to its texture coordinates
/// (`23ur_vv`: `add o2.xy, v6.xyxx, cb0[13].xyxx`). In the plain and `u`
/// shaders of families 04 and 23, `lightvec` is at +0x120 and the height
/// fog's `fogparam[2]`, `fogden[2]` and `fogcolor[2]` from +0x130; `04_vv`
/// takes the dot product of the world-space normal and `lightvec` (`dp3
/// r0.x, r3, cb0[18]`) for the falloff it hands the plain pixel shader. After
/// the height fog come the fog volumes: `numFogLight`, a float, at +0x190 and
/// `foginfo[64]` from +0x1a0, 48 bytes each: `param`, `color` and `pos`.
/// `23_vv` loops over them (`ftoi r1.w, cb0[25].x`), `param.y` the radius
/// round `pos` in the world (`add r8.xyz, r0.xyzx, -cb0[r5.w + 28].xyzx`,
/// `div_sat r6.w, r6.w, cb0[r5.w + 26].y`), `param.z` the exponent of the
/// distance's share, `param.w` how the volume counts, and it blends the
/// fog's colour to `color.rgb` by `color.w` (`mul r6.w, r6.w, cb0[r5.w +
/// 27].w`).
///
/// Every pixel shader of [`PS_FAMILIES`], `r` variants included, has
/// `shadowcolor` at cb0 +0x20 and `lightColor` at +0x40, and reads only the
/// latter's rgb. `shadowcolor.w` below zero turns the shadow map's term off
/// (`00_p`), and the `r` variants sample no shadow map. The three-material
/// ones have `lightvec` at +0x70, in view space, with the falloff's
/// exponent in its w (`23_p`: `sat(1 - N.L) ^ cb0[7].w`); the plain one
/// squares. They have `rimcolor` at +0x60 and add `(lightColor + P -
/// lightColor * P) * rimcolor.rgb * sat(1 - N.V) ^ rimcolor.w`, P the
/// point lights' sum and V the direction to the eye, to the shaded colour
/// (`23_p` instructions 89-94 and 261-266). They have `specColor` at +0x50
/// and `param` at +0x80: in [`GLEAMING`] the sun's highlight is `lightColor *
/// specColor.rgb` (`mul r3.xyz, cb0[4].xyzx, cb0[5].xyzx`) times `sat(N.H) ^
/// specColor.w` (`mul r1.z, r1.z, cb0[5].w`) and the normal map's blue, and
/// where `param.x` is under 1 the shade scales it toward that (`lt r2.w,
/// cb0[8].x, l(1.0)`, `mad r1.x, r1.x, r3.x, l(1.0)`, r3.x `param.x - 1`).
/// The light count is the float at +0x1c and the lights follow from +0xa0 in
/// the three-material shaders and +0x70 in the plain one, 32 bytes each.
/// `Mesh_BuildDrawConstants` (0x1403040b0) writes all of them per
/// draw, `shadowcolor` and `lightColor` from the draw's material: one map
/// holds several values of each.
///
/// # Why it works
///
/// With the surface's colour and its normal maps' blue, these are the
/// constants of the game's formula for a lit map surface: `C = lerp(A, A *
/// shadowcolor, d)` with `A = texture * COLOR0 * uColor[0] * lightColor` and
/// `d` the larger of the falloff and the shadow, plus the rim's light and
/// the sun's highlight, then the fog. The fog, its volumes and the light's
/// direction are the same on every draw of a frame, so one draw gives them:
/// the first of the newest view, as the draws captured before the main
/// pass's are the late passes of the frame before.
unsafe fn material(r: usize, context: &ID3D11DeviceContext1, tail: Option<&Tail>, view: &[f32]) -> Result<Material, Unshaded> {
    let vertex = unsafe { traits(r, bound_shader(r)) }.ok_or(Unshaded::Vertex)?;
    let pixel = unsafe { traits(r, read::<i32>(r + 0x1ed8)) }.ok_or(Unshaded::Pixel)?;
    let tail = tail.ok_or(Unshaded::Tail)?;
    let (plain, basic) = (vertex & R_VS == 0, pixel & 15 == 1);
    let renew = FRAME.with(|f| f.borrow().as_ref().is_none_or(|s| s.view[..] != *view));
    let (material, lightvec, lights) = shadow::bound_copy(context, true, |ps| {
        let [shade, light] = [floats::<4>(ps, 0x20)?, floats::<4>(ps, 0x40)?];
        let lightvec = if basic { None } else { Some(floats::<4>(ps, 0x70)?) };
        let material = Material {
            tint: tail[..4].try_into().unwrap(),
            add: tail[4..].try_into().unwrap(),
            shade: [shade[0], shade[1], shade[2]],
            light: [light[0], light[1], light[2]],
            k: lightvec.map_or(2.0, |l| l[3]),
            rim: if basic { [0.0, 0.0, 0.0, 1.0] } else { floats::<4>(ps, 0x60)? },
            spec: if basic { [0.0; 4] } else { floats::<4>(ps, 0x50)? },
            spec_kept: if basic { 1.0 } else { floats::<1>(ps, 0x80)?[0] },
            family: pixel | (vertex & SCROLLS) | if shade[3] < 0.0 { UNSHADOWED } else { 0 },
        };
        let lights = if renew {
            let count = (floats::<1>(ps, 0x1c)?[0] as usize).min(64);
            (0..count).map_while(|i| floats::<8>(ps, if basic { 0x70 } else { 0xa0 } + i * 32)).collect()
        } else {
            Vec::new()
        };
        Some((material, lightvec.map(|l| [l[0], l[1], l[2]]), lights))
    })
    .flatten()
    .ok_or(Unshaded::Constants)?;
    FRAME.with(|f| {
        let mut f = f.borrow_mut();
        if renew {
            *f = Some(FrameSource { view: view.try_into().unwrap(), lightvec: [None; 2], fog: None, volumes: Vec::new(), lights });
        }
        let Some(source) = f.as_mut() else { return };
        source.lightvec[0] = source.lightvec[0].or(lightvec);
        let world = vertex & LIGHT_VS != 0 && source.lightvec[1].is_none();
        if plain && vertex & GRASS_VS == 0 && (source.fog.is_none() || world) {
            shadow::bound_copy(context, false, |vs| {
                if source.fog.is_none() {
                    source.fog = floats(vs, 0x130);
                    let count = floats::<1>(vs, 0x190).map_or(0, |n| (n[0] as usize).min(64));
                    source.volumes = (0..count).map_while(|i| floats(vs, 0x1a0 + i * 48)).collect();
                }
                if world {
                    source.lightvec[1] = floats(vs, 0x120);
                }
            });
        }
    });
    Ok(material)
}

/// For the test harness: the nanoseconds [`layers`] has taken so far.
#[cfg(feature = "autotest")]
pub(super) static LAYER_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Notes a draw's mesh and matrices if it is a model the view shows.
pub(super) unsafe fn capture(r: usize, entry: usize) {
    REPLAYED.store(true, Relaxed);
    unsafe {
        let p = read::<usize>(entry + 8);
        let [indices, primitive, stride, offset] = read::<[u32; 4]>(p);
        let (ib, vb) = (read::<usize>(p + 0x10), read::<usize>(p + 0x18));
        let stream = instance_stream(r);
        let instanced = stream.is_some();
        if primitive & 0xff != 0 || offset != 0 || indices < 3 || stride < 12 || vb == 0 || ib == 0 {
            return;
        }
        let kind = shader_kind(r);
        if water::in_backdrop() {
            let name = (kind == STATIC).then(|| shader_name(r, bound_shader(r) as usize));
            water::before_backdrop_draw(name.as_ref().map(|n| &n[..]));
        }
        if kind == CASTER {
            if super::point::on() {
                caster(r, vb, ib, indices, stride);
            }
            return;
        }
        if kind == STATIC_CASTER {
            if let Some(casters) = lock(&CASTERS).as_mut() {
                casters.insert((vb, ib, indices));
            }
            if super::point::on() {
                rigid_caster(r, (vb, ib, indices));
            }
            return;
        }
        let is_water = kind == WATER && water::reflecting();
        let skinned = kind == SKINNED;
        // The grass shaders always draw with a stream: a map node with the
        // one-instance identity stream, a group object with its own.
        let foliage = kind == FOLIAGE || kind == FOLIAGE_UNLIT;
        let identity = grass_shadows::identity_buffer();
        let grouped = stream.is_some_and(|(buffer, _)| buffer != identity);
        if instanced != foliage || foliage && (identity == 0 || stride != LEAFY_STRIDE || grouped && (kind != FOLIAGE || !groups_traced())) {
            return;
        }
        let leafy = (kind == LEAFY || foliage) && stride == LEAFY_STRIDE;
        if kind != STATIC && kind != LEAFY && !foliage && !skinned && !is_water {
            return;
        }
        // Static surfaces whose texture coordinates scroll, the "u" variants
        // of a family: the backdrop's of three families may be its sea, kept
        // apart from the scene for the water pass; the map's that write no
        // depth, as its sea's planes do, go to the water pass too, which
        // mirrors in those that continue its water.
        let name = (kind == STATIC && water::reflecting() && (water::in_backdrop() || water::wants_sea()))
            .then(|| shader_name(r, bound_shader(r) as usize));
        let scrolls = name.is_some_and(|n| n.iter().find(|c| !c.is_ascii_digit()) == Some(&b'u'));
        let far = water::in_backdrop() && name.is_some_and(|n| water::SEA_SHADERS.iter().any(|sea| n.starts_with(sea)));
        let mut sea = false;
        let raw = read::<usize>(r + 0x1cd8) as *mut c_void;
        let Some(context) = ID3D11DeviceContext1::from_raw_borrowed(&raw) else { return };
        let mut views = [None, None];
        context.OMGetRenderTargets(Some(&mut views), None);
        // Only the main pass binds two targets, the scene colour and normals;
        // the backdrop, drawn before it, binds the colour alone.
        let [Some(colour), normals] = &views else { return };
        if normals.is_none() && !far {
            return;
        }
        // See-through surfaces write no depth, and block no light; water
        // goes to a scene of its own whatever its depth and cull state.
        let mut state = None;
        context.OMGetDepthStencilState(Some(&mut state), None);
        if let Some(state) = state {
            let mut desc = D3D11_DEPTH_STENCIL_DESC::default();
            state.GetDesc(&mut desc);
            if desc.DepthWriteMask == D3D11_DEPTH_WRITE_MASK_ZERO && !is_water {
                sea = scrolls && !water::in_backdrop();
                if !sea {
                    return;
                }
            }
        }
        // Two-sided draws, such as leaf cards, are cut out by their textures:
        // those of the leafy shaders are in the scene only as leaves, the rest
        // not at all. Skinned ones are a character's cloth and some of its
        // skin (4 of a party of three's 31 draws), solid like the rest of it;
        // left out, the scene would not hold those parts.
        let (mut front_ccw, mut two_sided) = (false, false);
        let mut leaf_only = foliage;
        if let Ok(raster) = context.RSGetState() {
            let mut desc = D3D11_RASTERIZER_DESC::default();
            raster.GetDesc(&mut desc);
            two_sided = desc.CullMode == D3D11_CULL_NONE;
            if two_sided && !is_water && !skinned && !sea {
                if !leafy {
                    return;
                }
                leaf_only = true;
            }
            front_ccw = desc.FrontCounterClockwise.as_bool();
        }
        if !far && (SCENE_VIEW.get() != colour.as_raw() as usize || SCENE.with(|s| s.borrow().is_none())) {
            SCENE_VIEW.set(colour.as_raw() as usize);
            let target = colour.GetResource().ok().and_then(|r| r.cast().ok());
            SCENE.with(|s| *s.borrow_mut() = target);
        }
        let bones = if skinned {
            let Some(bones) = bones(context, stride) else {
                skin::skip();
                return;
            };
            Some(bones)
        } else {
            None
        };
        let Some((matrices, tail)) = matrices(context) else { return };
        let group = match stream.filter(|_| grouped) {
            Some((buffer, count)) => {
                let Some(group) = group_worlds(buffer, count, &matrices[..16]) else { return };
                Some(group)
            }
            None => None,
        };
        let (vb, ib) = (vb as *mut c_void, ib as *mut c_void);
        let (Some(vb), Some(ib)) = (ID3D11Buffer::from_raw_borrowed(&vb), ID3D11Buffer::from_raw_borrowed(&ib)) else { return };
        // A skinned draw's texture alpha is not measured: every one blends, and
        // a share over the whole texture says nothing of the texels it uses.
        let texture = if skinned || is_water || far || sea { None } else { colour_texture(context) };
        #[cfg(feature = "autotest")]
        let started = std::time::Instant::now();
        let (layers, modes) = if texture.is_some() && (leafy || hits_shaded()) { layers(r, context) } else { ([None, None, None], 0) };
        #[cfg(feature = "autotest")]
        LAYER_NS.fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
        #[cfg(feature = "autotest")]
        let started = std::time::Instant::now();
        let material = (!(skinned || is_water || far || sea) && hits_shaded()).then(|| material(r, context, tail.as_ref(), &matrices[16..32]));
        #[cfg(feature = "autotest")]
        mats::material(started);
        let draw = Draw {
            vb: vb.clone(),
            ib: ib.clone(),
            indices,
            stride,
            matrices,
            texture,
            leafy,
            leaf: None,
            measuring: None,
            leaf_only,
            foliage,
            group,
            bones,
            front_ccw,
            two_sided,
            layers,
            modes,
            colours: [None; 4],
            material: material.and_then(Result::ok),
            #[cfg(feature = "autotest")]
            ps: read::<i32>(r + 0x1ed8),
        };
        #[cfg(feature = "autotest")]
        if !(skinned || is_water || far || sea) {
            mats::draw(r, context, &draw, material);
        }
        if far {
            return water::push_far(draw, context, colour);
        }
        if is_water || sea {
            return water::push(draw, context, colour, sea);
        }
        DRAWS.with(|d| {
            let mut draws = d.borrow_mut();
            // Without HBAO passes (menus) nothing takes the draws.
            if draws.len() >= MAX_INSTANCES as usize {
                draws.clear();
            }
            draws.push(draw);
        });
    }
}

/// The bone palette bound as cb1 of a skinned draw of `stride`-byte
/// vertices; None when the vertex is not the one skinning reads, or the
/// palette was not copied.
unsafe fn bones(context: &ID3D11DeviceContext1, stride: u32) -> Option<Arc<[[f32; 4]]>> {
    if stride != skin::STRIDE {
        static LOGGED: AtomicBool = AtomicBool::new(false);
        if !LOGGED.swap(true, Relaxed) {
            log_warn(&format!("rt: a skinned draw with a {stride}-byte vertex is skipped"));
        }
        return None;
    }
    let (mut buffer, mut first) = (None, 0u32);
    unsafe { context.VSGetConstantBuffers1(1, 1, Some(&mut buffer), Some(&mut first), None) };
    buffer.and_then(|b| skin::palette(b.as_raw() as usize, first))
}

/// The matrices the bound cb0 starts with and the tail after them, as
/// recorded; None when they were not copied or the world matrix flattens
/// the mesh.
unsafe fn matrices(context: &ID3D11DeviceContext1) -> Option<Constants> {
    let (mut buffer, mut first) = (None, 0u32);
    unsafe { context.VSGetConstantBuffers1(0, 1, Some(&mut buffer), Some(&mut first), None) };
    let constants = lock(&CONSTANTS).get(&(buffer?.as_raw() as usize, first)).copied()?;
    (!vanishing(&constants.0[..16])).then_some(constants)
}

/// Hands a skinned draw of the shadow pass to the point lights' pass, which
/// traces the characters for the point lights and the sun at the pose the
/// frame draws them in from these draws. The pass binds no colour target, so
/// [`capture`] would drop it.
unsafe fn caster(r: usize, vb: usize, ib: usize, indices: u32, stride: u32) {
    unsafe {
        let raw = read::<usize>(r + 0x1cd8) as *mut c_void;
        let Some(context) = ID3D11DeviceContext1::from_raw_borrowed(&raw) else { return };
        let (Some(bones), Some((matrices, _))) = (bones(context, stride), matrices(context)) else { return };
        let (vb, ib) = (vb as *mut c_void, ib as *mut c_void);
        let (Some(vb), Some(ib)) = (ID3D11Buffer::from_raw_borrowed(&vb), ID3D11Buffer::from_raw_borrowed(&ib)) else { return };
        let draw = Draw {
            vb: vb.clone(),
            ib: ib.clone(),
            indices,
            stride,
            matrices,
            texture: None,
            leafy: false,
            leaf: None,
            measuring: None,
            leaf_only: false,
            foliage: false,
            group: None,
            bones: Some(bones),
            front_ccw: false,
            two_sided: true,
            layers: [None, None, None],
            modes: 0,
            colours: [None; 4],
            material: None,
            #[cfg(feature = "autotest")]
            ps: -1,
        };
        super::point::cast(r, draw);
    }
}

/// Hands the pose of a shadow pass's draw of `mesh`, a rigid one that has
/// moved, to the point lights' pass, which traces it there.
unsafe fn rigid_caster(r: usize, mesh: MeshKey) {
    if !TRACER.with(|t| t.try_borrow().is_ok_and(|t| t.as_ref().is_some_and(|t| t.movers.contains_key(&mesh)))) {
        return;
    }
    let raw = unsafe { read::<usize>(r + 0x1cd8) } as *mut c_void;
    let Some(context) = (unsafe { ID3D11DeviceContext1::from_raw_borrowed(&raw) }) else { return };
    if let Some((matrices, _)) = unsafe { matrices(context) } {
        super::point::cast_rigid(r, (mesh, std::array::from_fn(|i| matrices[i].to_bits())));
    }
}

/// Copies the instance records the game writes into an instance stream's
/// buffer, `GpuBuffer_UpdateHolder`'s arguments in `ctx`: RDX the holder,
/// whose first field is the buffer and whose int at +8 must be positive for
/// the game to write, R8 the records and R9 their size.
pub(super) unsafe fn record_group(ctx: &Context) {
    let holder = ctx.rdx as usize;
    let (buffer, size) = (unsafe { read::<usize>(holder) }, ctx.r9 as u32 as usize);
    if buffer == 0 || unsafe { read::<i32>(holder + 8) } <= 0 || size == 0 || !size.is_multiple_of(GROUP_RECORD) {
        return;
    }
    let records = unsafe { std::slice::from_raw_parts(ctx.r8 as *const u8, size) };
    let mut groups = lock(&GROUPS);
    let kept = groups.entry(buffer).or_default();
    kept.clear();
    kept.extend_from_slice(records);
}

/// The world matrices of the first `count` instances in the stream buffer
/// `stream`, each its record's placement times the draw's `world`; without
/// those whose alpha, which fades an instance out with distance, is under a
/// half. None if the buffer's records were not seen or none is left.
fn group_worlds(stream: usize, count: usize, world: &[f32]) -> Option<Vec<[f32; 16]>> {
    let groups = lock(&GROUPS);
    let records = groups.get(&stream)?.get(..count * GROUP_RECORD)?;
    let worlds: Vec<[f32; 16]> = records
        .chunks_exact(GROUP_RECORD)
        .filter_map(|record| {
            let f: [f32; 13] = std::array::from_fn(|i| f32::from_le_bytes(record[i * 4..i * 4 + 4].try_into().unwrap()));
            // Row i of the placement is component i of the three columns.
            let placed: [f32; 16] = std::array::from_fn(|i| if i % 4 == 3 { if i == 15 { 1.0 } else { 0.0 } } else { f[i % 4 * 4 + i / 4] });
            (f[12] >= 0.5).then(|| std::array::from_fn(|i| (0..4).map(|k| placed[i / 4 * 4 + k] * world[k * 4 + i % 4]).sum()))
        })
        .collect();
    (!worlds.is_empty()).then_some(worlds)
}

/// For the harness's `mats`: while armed, per static draw the scene takes,
/// by its vertex and pixel shaders' names, the size of the vertex shader's
/// cb0 upload, its `uColor[0..1]`, the pixel shader cb0's `shadowcolor` and
/// `lightColor` (+0x20, +0x40) and the float at +0x7c (the 3MAT shaders'
/// terminator exponent, `lightvec.w`), and the formats bound
/// at pixel shader slots 0 to 3; the distinct colour textures (slot 0, and
/// the second layer's slot of the 3MAT "M" shaders); the vertex buffers and
/// meshes; and the last draw's projection. `uColor` follows the matrices in
/// the vertex cb0: four of them, so +0x100, in the plain shaders, three, so
/// +0xc0, in the `r` ones (RDEF of 04_vv and 04r_vv: `uMatrix[4]` against
/// `uMatrix[3]`). Then what hit shading made of them: per name the draws
/// with a [`Material`] and those without by [`Unshaded`], the distinct
/// materials, the values the record cannot hold, the distinct fog blocks of
/// the plain 04 and 23 vertex shaders, the tails copied, the time the
/// materials and tails took a frame, and the shading block.
#[cfg(feature = "autotest")]
pub(crate) mod mats {
    use std::collections::{HashMap, HashSet};
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};
    use std::time::Instant;

    use grapnel::Context;
    use windows::Win32::Graphics::Direct3D11::{D3D11_BUFFER_DESC, D3D11_SHADER_RESOURCE_VIEW_DESC, ID3D11DeviceContext1};
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_B8G8R8X8_UNORM, DXGI_FORMAT_B8G8R8X8_UNORM_SRGB};
    use windows::core::Interface;

    use super::{Draw, Material, MeshKey, Unshaded, bound_shader, copy_mapped, floats, shader_name, shadow};
    use crate::utils::{log, read};

    pub(crate) static ARMED: AtomicBool = AtomicBool::new(false);
    /// Per cb0 upload (stage, buffer, first constant): its size and up to
    /// 0x80 bytes, from +0xc0 of a vertex shader's, from +0x20 of a pixel
    /// shader's (a BASIC one with no light ends at +0x70), zero past the end.
    type Uploads = HashMap<(u32, usize, u32), (u32, Option<[u32; 32]>)>;
    static UPLOADS: Mutex<Option<Uploads>> = Mutex::new(None);
    pub(crate) static MATS: Mutex<Option<Mats>> = Mutex::new(None);
    /// While armed: the nanoseconds the materials and the tails took, the
    /// tails copied, the frames traced, and the tracer's last shading block.
    static NS: AtomicU64 = AtomicU64::new(0);
    static TAILS: AtomicU32 = AtomicU32::new(0);
    pub(in super::super) static FRAMES: AtomicU32 = AtomicU32::new(0);
    pub(in super::super) static BLOCK: Mutex<String> = Mutex::new(String::new());

    pub(super) fn tail(copied: bool, started: Instant) {
        if ARMED.load(Relaxed) {
            NS.fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
            TAILS.fetch_add(u32::from(copied), Relaxed);
        }
    }

    pub(super) fn material(started: Instant) {
        if ARMED.load(Relaxed) {
            NS.fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
        }
    }

    #[derive(Default)]
    pub(crate) struct Mats {
        sizes: HashMap<(String, u32), u32>,
        colours: HashMap<(String, [u32; 8]), u32>,
        lights: HashMap<(String, [u32; 8]), u32>,
        exponents: HashMap<(String, u32), u32>,
        /// The pixel cb0's +0x50 to +0x70 and +0x80 to +0x90.
        terms: HashMap<(String, [u32; 12]), u32>,
        formats: HashMap<(String, usize, i32), u32>,
        /// Per colour texture: bit 0 bound at slot 0, bit 1 as the second layer.
        textures: HashMap<usize, u8>,
        buffers: HashMap<usize, (u32, u32)>,
        meshes: HashSet<MeshKey>,
        projection: [f32; 16],
        /// Per name: the draws with a material, then without by `Unshaded`.
        shaded: HashMap<String, [u32; 5]>,
        /// Tint, add, shade, light and exponent, as bits, and the family byte.
        materials: HashMap<(String, [u32; 15], u8), u32>,
        /// Components of tint times light the record clips, of the tint
        /// outside 0 to 1 by over a thousandth, and exponents outside 0 to 64.
        clipped: [u32; 3],
        fogs: HashSet<[u32; 24]>,
    }

    pub(super) unsafe fn upload(ctx: &Context, mapped: usize, next: usize) {
        let (stage, slot) = (ctx.rdx as u32, ctx.r8 as u32);
        if !ARMED.load(Relaxed) || slot != 0 || !(5..=6).contains(&stage) {
            return;
        }
        unsafe {
            let base = read::<usize>(mapped);
            if base == 0 {
                return;
            }
            let (size, first) = (read::<u32>(ctx.rsp as usize + 0x28), ctx.r9 as u32);
            let from = if stage == 5 { 0xc0 } else { 0x20 };
            let length = (size as usize).saturating_sub(from).min(0x80);
            let bytes = (length > 0).then(|| {
                let mut bytes = [0u8; 0x80];
                copy_mapped(base + first as usize * 16 + from, &mut bytes[..length]);
                std::array::from_fn(|i| u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap()))
            });
            super::lock(&UPLOADS).get_or_insert_default().insert((stage, read::<usize>(next), first), (size, bytes));
        }
    }

    pub(super) unsafe fn draw(r: usize, context: &ID3D11DeviceContext1, draw: &Draw, material: Option<Result<Material, Unshaded>>) {
        if !ARMED.load(Relaxed) {
            return;
        }
        unsafe {
            let name = |index: i32| {
                let n = shader_name(r, index as usize);
                String::from_utf8_lossy(&n[..n.iter().position(|&b| b == 0).unwrap_or(n.len())]).trim_end_matches(".shd").to_owned()
            };
            let (vs, ps) = (name(bound_shader(r)), name(draw.ps));
            let family = format!("{vs}/{ps}");
            let (mut buffer, mut first) = (None, 0u32);
            context.VSGetConstantBuffers1(0, 1, Some(&mut buffer), Some(&mut first), None);
            let upload = buffer.and_then(|b| super::lock(&UPLOADS).as_ref()?.get(&(5, b.as_raw() as usize, first)).copied());
            let (mut buffer, mut first) = (None, 0u32);
            context.PSGetConstantBuffers1(0, 1, Some(&mut buffer), Some(&mut first), None);
            let pixel = buffer.and_then(|b| super::lock(&UPLOADS).as_ref()?.get(&(6, b.as_raw() as usize, first))?.1);
            let mut views = [None, None, None, None];
            context.PSGetShaderResources(0, Some(&mut views));
            let mut desc = D3D11_BUFFER_DESC::default();
            draw.vb.GetDesc(&mut desc);
            let mut mats = super::lock(&MATS);
            let m = mats.get_or_insert_default();
            let (size, bytes) = upload.unwrap_or((0, None));
            *m.sizes.entry((family.clone(), size)).or_default() += 1;
            if let Some(b) = bytes.filter(|_| size >= 0x120) {
                let at = if vs.trim_end_matches("_vv").ends_with('r') { 0 } else { 16 };
                *m.colours.entry((family.clone(), b[at..at + 8].try_into().unwrap())).or_default() += 1;
            }
            if let Some(b) = pixel {
                *m.lights.entry((family.clone(), std::array::from_fn(|i| b[i / 4 * 8 + i % 4]))).or_default() += 1;
                *m.exponents.entry((family.clone(), b[23])).or_default() += 1;
                *m.terms.entry((family.clone(), std::array::from_fn(|i| b[if i < 8 { 12 + i } else { 16 + i }]))).or_default() += 1;
            }
            let layer = match ps.as_str() {
                "23_p" | "125_p" | "135_p" | "145_p" => Some(3),
                "23r_p" | "125r_p" | "135r_p" | "145r_p" => Some(2),
                _ => None,
            };
            for (slot, view) in views.iter().enumerate() {
                let format = view.as_ref().map_or(-1, |v| {
                    let mut desc = D3D11_SHADER_RESOURCE_VIEW_DESC::default();
                    v.GetDesc(&mut desc);
                    desc.Format.0
                });
                *m.formats.entry((family.clone(), slot, format)).or_default() += 1;
                let colour = ![-1, DXGI_FORMAT_B8G8R8X8_UNORM.0, DXGI_FORMAT_B8G8R8X8_UNORM_SRGB.0].contains(&format);
                let role = if slot == 0 { 1 } else if Some(slot) == layer { 2 } else { 0 };
                if let (Some(resource), true, true) = (view.as_ref().and_then(|v| v.GetResource().ok()), colour, role != 0) {
                    *m.textures.entry(resource.as_raw() as usize).or_default() |= role;
                }
            }
            let shaded = m.shaded.entry(family.clone()).or_default();
            match material {
                Some(Ok(k)) => {
                    shaded[0] += 1;
                    let values: Vec<u32> = k.tint.iter().chain(&k.add).chain(&k.shade).chain(&k.light).chain([&k.k]).map(|x| x.to_bits()).collect();
                    *m.materials.entry((family.clone(), values.try_into().unwrap(), k.family)).or_default() += 1;
                    m.clipped[0] += (0..3).filter(|&i| !(0.0..=255.0 / 128.0).contains(&(k.tint[i] * k.light[i]))).count() as u32;
                    m.clipped[1] += k.tint.iter().filter(|x| !(-0.001..=1.001).contains(*x)).count() as u32;
                    m.clipped[2] += u32::from(!(k.k > 0.0 && k.k <= 64.0));
                }
                Some(Err(why)) => shaded[1 + why as usize] += 1,
                None => {}
            }
            if vs.starts_with("04") || vs.starts_with("23") {
                let plain = !vs.trim_end_matches("_vv").contains('r');
                if let Some(Some(fog)) = shadow::bound_copy(context, false, |vs| floats::<24>(vs, 0x130)).filter(|_| plain) {
                    m.fogs.insert(fog.map(f32::to_bits));
                }
            }
            m.buffers.insert(draw.vb.as_raw() as usize, (desc.ByteWidth, draw.stride));
            m.meshes.insert(draw.key());
            m.projection.copy_from_slice(&draw.matrices[32..48]);
        }
    }

    /// Logs what `m` holds: per name its draws by upload size, its distinct
    /// tints, pixel cb0 lights and the constants after them with the
    /// commonest, its slots' formats; the
    /// distinct colour textures; then the vertex bytes kept whole per mesh
    /// (as the leaves keep theirs), per buffer, and at 28 bytes a vertex, and
    /// the projection's depth terms.
    pub(crate) fn log_all(m: &Mats) {
        let mut names: Vec<&String> = m.sizes.keys().map(|k| &k.0).collect();
        names.sort();
        names.dedup();
        let f = |c: &[u32]| c.iter().map(|&b| format!("{:.3}", f32::from_bits(b))).collect::<Vec<_>>().join(" ");
        for name in names {
            let mut sizes: Vec<_> = m.sizes.iter().filter(|(k, _)| &k.0 == name).map(|(k, n)| (k.1, *n)).collect();
            sizes.sort();
            let mut colours: Vec<_> = m.colours.iter().filter(|(k, _)| &k.0 == name).map(|(k, n)| (*n, k.1)).collect();
            colours.sort_by_key(|c| std::cmp::Reverse(c.0));
            let top: Vec<String> = colours.iter().take(4).map(|(n, c)| format!("{n}x [{}]", f(c))).collect();
            let mut lights: Vec<_> = m.lights.iter().filter(|(k, _)| &k.0 == name).map(|(k, n)| (*n, k.1)).collect();
            lights.sort_by_key(|c| std::cmp::Reverse(c.0));
            let lit: Vec<String> = lights.iter().take(4).map(|(n, c)| format!("{n}x [{}]", f(c))).collect();
            let mut exponents: Vec<_> = m.exponents.iter().filter(|(k, _)| &k.0 == name).map(|(k, n)| (*n, f(&[k.1]))).collect();
            exponents.sort_by_key(|c| std::cmp::Reverse(c.0));
            exponents.truncate(6);
            let mut terms: Vec<_> = m.terms.iter().filter(|(k, _)| &k.0 == name).map(|(k, n)| (*n, k.1)).collect();
            terms.sort_by_key(|c| std::cmp::Reverse(c.0));
            let termed: Vec<String> = terms.iter().take(8).map(|(n, c)| format!("{n}x [{}]", f(c))).collect();
            let mut formats: Vec<_> = m.formats.iter().filter(|(k, _)| &k.0 == name).map(|(k, n)| (k.1, k.2, *n)).collect();
            formats.sort();
            log(&format!("autotest: mats {name}: sizes {sizes:?}; {} tints: {}; slot formats {formats:?}", colours.len(), top.join(", ")));
            log(&format!("autotest: mats {name}: {} lights (shadowcolor, lightColor): {}; +0x7c {exponents:?}", lights.len(), lit.join(", ")));
            log(&format!("autotest: mats {name}: {} pixel cb0 +0x50, +0x60, +0x80: {}", terms.len(), termed.join(", ")));
            let [with, vertex, pixel, tail, constants] = m.shaded.get(name).copied().unwrap_or_default();
            let mut materials: Vec<_> = m.materials.iter().filter(|(k, _)| &k.0 == name).map(|(k, n)| (*n, k.1, k.2)).collect();
            materials.sort_by_key(|c| std::cmp::Reverse(c.0));
            let top: Vec<String> = materials
                .iter()
                .take(4)
                .map(|(n, v, byte)| format!("{n}x tint [{}] add [{}] shade [{}] light [{}] k {} byte {byte:#04x}", f(&v[..4]), f(&v[4..8]), f(&v[8..11]), f(&v[11..14]), f(&v[14..])))
                .collect();
            log(&format!(
                "autotest: mats {name}: {with} of {} draws shaded (not: vertex family {vertex}, pixel family {pixel}, no tail {tail}, no pixel constants {constants}); {} materials: {}",
                sizes.iter().map(|s| s.1).sum::<u32>(),
                materials.len(),
                top.join(", ")
            ));
        }
        let [ns, frames] = [NS.swap(0, Relaxed), u64::from(FRAMES.swap(0, Relaxed))];
        log(&format!(
            "autotest: mats hit shading: {} tails copied, materials and tails {:.1} us a frame over {frames} frames; clipped: {} tint x light, {} tint, {} exponents; {} fog blocks; {}",
            TAILS.swap(0, Relaxed),
            ns as f64 / 1000.0 / frames.max(1) as f64,
            m.clipped[0],
            m.clipped[1],
            m.clipped[2],
            m.fogs.len(),
            super::lock(&BLOCK)
        ));
        let role = |bit: u8| m.textures.values().filter(|&&r| r & bit != 0).count();
        log(&format!("autotest: mats colour textures {}: {} at slot 0, {} as the second layer", m.textures.len(), role(1), role(2)));
        let mib = |bytes: u64| bytes as f64 / f64::from(1 << 20);
        let indices: u64 = m.meshes.iter().map(|k| u64::from(k.2) * 4).sum();
        let per_mesh: u64 = m.meshes.iter().map(|k| m.buffers.get(&k.0).map_or(0, |b| u64::from(b.0).next_multiple_of(4))).sum::<u64>() + indices;
        let whole: u64 = m.buffers.values().map(|b| u64::from(b.0)).sum();
        let compact: u64 = m.buffers.values().map(|b| u64::from(b.0) / u64::from(b.1.max(1)) * 28).sum();
        let p = &m.projection;
        log(&format!(
            "autotest: mats {} meshes, {} vertex buffers: kept per mesh {:.1} MiB, per buffer {:.1} MiB + indices {:.1} MiB, at 28 B a vertex {:.1} MiB; projection [10] {} [11] {} [14] {} [15] {}",
            m.meshes.len(),
            m.buffers.len(),
            mib(per_mesh),
            mib(whole),
            mib(indices),
            mib(compact),
            p[10],
            p[11],
            p[14],
            p[15]
        ));
    }
}
