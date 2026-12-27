//! Skinned meshes, such as characters, in the traced scene: the bone
//! palettes the game uploads for them are copied as it records them, and
//! each frame a compute shader skins every captured skinned draw from its
//! palette into one bottom-level acceleration structure, which is updated in
//! place while the same meshes are drawn. The scene skins the main pass's
//! draws; the point lights' pass skins the shadow pass's in each of its two
//! slots, each with a [`Skins`] of its own.
//!
//! # How it was found
//!
//! `Material_SetShaderConstants` (0x140308e50, the model draw's vertex
//! constant hook, called from `Mesh_RecordDraw` 0x14001d010) records cb0 with
//! `Gfx_RecordSetCB` and then, for a mesh with bones, uploads its palette
//! with `Gfx_UploadCB(R, 5, 1, palette, (bones + 1) * 64)` (0x14002b800,
//! `(R, stage, slot, source, size)`): one row-vector affine 4x4 matrix per
//! bone, from plain heap memory. `Gfx_UploadCB` keeps the stage in `R13D`,
//! the slot in `R15D`, the source in `R14` and the size in `EDI`, loads the
//! ring buffer `g_CurCB` (an `ID3D11Buffer*`) into `RBP` and the first
//! constant (write offset / 16, 0 without constant-buffer offsetting) into
//! `EBX`, and copies the palette into the mapped ring with `memcpy`; right
//! after that call (+0x175, ys8.exe+0x2b975) it records command 4 with
//! `{RBP, slot, count, stage, EBX}`. `Cmd04_SetCB` (0x140018f00) binds that
//! payload with `VSSetConstantBuffers1(slot, 1, buffer, first, count)`, so
//! at the draw the context's cb1 is exactly `(RBP, EBX)` of the upload. The
//! only other uploads to stage 5 slot 1 come from `Mesh_UploadVSConstants`
//! (0x140010170), the engine default that hook replaces. The ring is 16
//! buffers of 1 MB (0x140012560), mapped with `WRITE_DISCARD` in turn by
//! `Gfx_RotateCB`, so a (buffer, first constant) pair comes back only after
//! about 16 MB of constants, several frames.
//!
//! The skinned vertex shaders (families 00, 15, 17, 35 and 110, the `b`, `ub`
//! and `v` variants, the only ones with the shader list's bone flag set)
//! share their skinning code (DXBC of `15b_vv`): the four weights are
//! divided by their sum, the indices shifted left by two, and the position
//! is the weighted sum of `x * cb1[i] + y * cb1[i + 1] + z * cb1[i + 2] +
//! cb1[i + 3]` over the four bones, which cb0's world and view matrices then
//! place. Every skinned main-pass draw in RenderDoc captures has an 88-byte
//! vertex: position (floats) at 0, weights (four unorm bytes) at 80 and bone
//! indices (four bytes) at 84, in a 32-bit triangle list. The shadow pass
//! draws the same meshes with `shdb_vv` or `shdbu_vv`, which
//! `Shader_SelectSlotVariant` (0x1401c08d0) puts in their program slot, from
//! the same buffers, world matrix and palette.
//!
//! # Why it works
//!
//! The palette is copied from its heap source at the moment the game copies
//! it into the ring, before the ring is unmapped, and kept under the same
//! (buffer, first constant) key the draw binds as cb1, as cb0's matrices are
//! kept. A key the ring hands out again is overwritten by the next draw's
//! copy, so a draw finds its own palette as long as every upload is copied.
//! Uploads are not copied while the tracing is off, so then every copy is
//! dropped: a draw recorded in that time finds no
//! palette, never another draw's older one under its key. Copies more than
//! eight frames old are dropped too, so the map stays small. The frames are
//! counted where the scene is traced, so the copies do not age while the
//! game draws skinned models without that; then the ring's every offset
//! would add a copy, so the map is emptied each time it holds
//! [`MAX_PALETTES`], which eight frames of the most draws skinned stay
//! under. A draw whose palette is missing, as on the first frame traced, is
//! skipped.
//!
//! The skinning is the vertex shader's, run in a compute shader on copies of
//! the draw's vertex and index buffers, so DXVK's own buffers are only ever
//! copied from; it writes view-space positions, through the draw's world
//! matrix and the traced scene's view matrix, so one instance with an identity
//! transform places them all where the game drew them in that scene (the
//! point pass's draws are a frame newer than that view). The bottom level
//! holds only the frame's skinned draws, one geometry each, so a character
//! that moves or leaves the view is never kept in an old pose, and two
//! characters sharing a mesh are two geometries. The instance's custom index
//! carries [`super::tracer::SKINNED_INDEX`], which tells its hits, and
//! its own mask bit, [`super::tracer::SKINNED_MASK`], so a ray can pass it
//! by, and with it the rigid meshes that move ([`super::tracer::Tracer::moved`]).
//! The copies of the game's buffers are held until the frame that reads them is done.
//!
//! Each geometry has a group, the character it is part of, in a table the
//! point pass's rays ([`super::point`]), the sun's among them, read by the
//! geometry's index, so a ray from a body can pass that body's own meshes:
//! the draws that share a world matrix, bit for bit, are one group. The
//! frame's own commands write the table, after the passes that trace the
//! last bottom level and before the build.
//!
//! While a layout holds the same skinned draws as the last, in the same
//! order, with the same meshes at the same places in the input buffer, the
//! bottom level is updated in place from the new positions instead of built
//! anew, and the rest meshes are not copied again. In the harness a fresh
//! build took 0.5 ms of GPU time a frame, the update 0.12 ms, and rays traced
//! the updated one as fast. The copies the last build made are still where
//! the jobs read them, as the list has not changed since; the last frame's
//! draws held the game's buffers until this frame's draws took them over, so
//! no mesh key can name a freed and reused buffer. The rest vertices are taken
//! to stay as they are while a buffer is drawn: every skinned vertex buffer
//! seen has usage `DEFAULT` with no CPU access, so the CPU cannot map it, and a
//! rewrite through the device context would go unseen for at most
//! [`REBUILD_FRAMES`] frames. An update refits the boxes to the new positions
//! but keeps the tree's shape, which suits the poses less as they drift from
//! the last build, so it is built anew every [`REBUILD_FRAMES`] frames, and
//! whenever the list or a buffer changes.
//!
//! shortcut: the positions are in the frame's view space, so a camera move
//! moves every vertex and the updated boxes loosen faster than the poses
//! alone would make them; skinning into a fixed reference frame and placing
//! the instance with the view would remove that, if traces get slower between
//! rebuilds.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::Relaxed};
use std::sync::{Arc, LazyLock, Mutex};

use ash::vk;
use grapnel::Context;
use windows::Win32::Graphics::Direct3D11::D3D11_BUFFER_DESC;

use super::super::gpu::{Buffer, Plain, Res, bytes, bytes_of, compute_pipeline, err};
use super::capture::{Draw, MeshKey};
use super::math::multiply;
use super::tracer::{SKINNED_INDEX, SKINNED_MASK, SUN_SHIFT, vulkan_buffer};
use super::tracing;
use crate::utils::{ModuleInfo, SignatureHook, find, hook_at, lock, log};

const SKIN_SHADER: &[u8] = include_bytes!("../shaders/skin.spv");

/// The skinned vertex size every skinned draw has, with weights at 80 and
/// bone indices at 84.
pub(super) const STRIDE: u32 = 88;

/// The most skinned draws and vertices one frame skins; the rest are
/// skipped.
const MAX_DRAWS: usize = 1024;
const MAX_VERTICES: u32 = 2 << 20;

/// The most frames the skinned bottom level is updated in place before it is
/// built anew.
const REBUILD_FRAMES: u32 = 60;

/// The palettes' largest size: 256 bones, the vertex shaders' `uBone[256]`.
const MAX_PALETTE: u32 = 256 * 64;

/// Frames a palette copy stays for.
const PALETTE_FRAMES: u32 = 8;

/// The most palette copies kept: as many as the draws skinned in the frames
/// they stay for.
const MAX_PALETTES: usize = PALETTE_FRAMES as usize * MAX_DRAWS;

/// The frame count, which stamps each palette copy.
static GENERATION: AtomicU32 = AtomicU32::new(0);

/// A bone palette: rows of four floats, four per bone.
type Palette = Arc<[[f32; 4]]>;
type Palettes = HashMap<(usize, u32), (u32, Palette)>;
/// Each bone palette uploaded, by (ring buffer, first constant), with the
/// generation it was copied in.
static PALETTES: LazyLock<Mutex<Palettes>> = LazyLock::new(Default::default);

/// Palettes copied since the last frame, and their size range in
/// bytes.
static RECORDED: AtomicU32 = AtomicU32::new(0);
static LARGEST: AtomicU32 = AtomicU32::new(0);
static SMALLEST: AtomicU32 = AtomicU32::new(u32::MAX);
/// Skinned draws left out since the last frame: no palette, another
/// vertex size, or past the caps.
static SKIPPED: AtomicU32 = AtomicU32::new(0);

/// For the test harness: the last frame's palettes copied and the largest
/// one's size in bytes.
#[cfg(feature = "autotest")]
pub static LAST_PALETTES: AtomicU32 = AtomicU32::new(0);
#[cfg(feature = "autotest")]
pub static LAST_PALETTE_BYTES: AtomicU32 = AtomicU32::new(0);
/// For the test harness: the last traced frame's skinned draws and their
/// vertices, and the skinned draws skipped.
#[cfg(feature = "autotest")]
pub static LAST_SKINNED: AtomicU32 = AtomicU32::new(0);
#[cfg(feature = "autotest")]
pub static LAST_SKIN_VERTICES: AtomicU32 = AtomicU32::new(0);
#[cfg(feature = "autotest")]
pub static LAST_SKIN_SKIPPED: AtomicU32 = AtomicU32::new(0);
/// For the test harness: how many of the next bottom levels laid out log
/// their skinned draws, each with its group, triangle count and world
/// matrix's translation.
#[cfg(feature = "autotest")]
pub static TEST_LOG_GROUPS: AtomicU32 = AtomicU32::new(0);
/// For the test harness, per bottom level (the main pass's, the shadow
/// pass's): the frames it was updated in place, built anew with no last
/// layout, with the same draws in another order, with other draws, for the
/// periodic rebuild, for a grown buffer, and the frames with no skinned draw.
#[cfg(feature = "autotest")]
pub static TEST_BUILDS: [[AtomicU32; 7]; 2] = [const { [const { AtomicU32::new(0) }; 7] }; 2];
/// For the test harness: how many of the next shadow-pass layouts that
/// differ from their slot's last log both, each draw as mesh, triangles and
/// world translation.
#[cfg(feature = "autotest")]
pub static TEST_LOG_CHANGES: AtomicU32 = AtomicU32::new(0);

/// Counts a skinned draw left out.
pub(super) fn skip() {
    SKIPPED.fetch_add(1, Relaxed);
}

/// The palette uploaded under cb1's (buffer, first constant), if copied.
pub(super) fn palette(buffer: usize, first: u32) -> Option<Palette> {
    lock(&PALETTES).get(&(buffer, first)).map(|(_, palette)| palette.clone())
}

/// Copies a bone palette as `Gfx_UploadCB` copies it into the ring.
unsafe fn record(ctx: &Context) {
    if !tracing() || ctx.r13 as u32 != 5 || ctx.r15 as u32 != 1 {
        return;
    }
    let size = ctx.rdi as u32;
    if !(64..=MAX_PALETTE).contains(&size) || !size.is_multiple_of(64) {
        return;
    }
    let mut rows = Arc::<[[f32; 4]]>::new_uninit_slice(size as usize / 16);
    // Just made, so not shared.
    let Some(fresh) = Arc::get_mut(&mut rows) else { return };
    unsafe { std::ptr::copy_nonoverlapping(ctx.r14 as *const u8, fresh.as_mut_ptr().cast::<u8>(), size as usize) };
    let rows = unsafe { rows.assume_init() };
    let generation = GENERATION.load(Relaxed);
    let mut palettes = lock(&PALETTES);
    if palettes.len() >= MAX_PALETTES {
        palettes.clear();
    }
    palettes.insert((ctx.rbp as usize, ctx.rbx as u32), (generation, rows));
    drop(palettes);
    RECORDED.fetch_add(1, Relaxed);
    LARGEST.fetch_max(size, Relaxed);
    SMALLEST.fetch_min(size, Relaxed);
}

/// Starts a frame: counts the palettes copied since the last, and drops the
/// copies too old to be drawn, or all of them while none are copied.
pub(super) fn next_frame() {
    let (count, largest, smallest) = (RECORDED.swap(0, Relaxed), LARGEST.swap(0, Relaxed), SMALLEST.swap(u32::MAX, Relaxed));
    let skipped = SKIPPED.swap(0, Relaxed);
    #[cfg(feature = "autotest")]
    {
        LAST_PALETTES.store(count, Relaxed);
        LAST_PALETTE_BYTES.store(largest, Relaxed);
        LAST_SKIN_SKIPPED.store(skipped, Relaxed);
    }
    let generation = GENERATION.fetch_add(1, Relaxed).wrapping_add(1);
    let copying = tracing();
    lock(&PALETTES).retain(|_, (made, _)| copying && generation.wrapping_sub(*made) < PALETTE_FRAMES);
    static LOGGED: AtomicBool = AtomicBool::new(false);
    if cfg!(feature = "dev-keys") && count > 0 && (!LOGGED.swap(true, Relaxed) || generation.is_multiple_of(1800)) {
        log(&format!("rt: bone palettes {count}/frame, {smallest}..{largest} B, {skipped} skinned draws skipped"));
    }
}

/// Hooks `Gfx_UploadCB` right after it copies constants into the ring.
pub(super) fn hook(module: &ModuleInfo) {
    // MOVSXD R8,EDI; MOV RDX,R14; SHR EBX,4; CALL memcpy; then the hooked
    // MOVSXD RDX,[R12+0x644d8].
    const UPLOAD_CB_SIG: &str = "4C 63 C7    49 8B D6    C1 EB 04    E8 ?? ?? ?? ??    49 63 94 24 D8 44 06 00";
    let tag = "rt (bone palettes)";
    let Some(at) = find(module, &SignatureHook { tag, signature: UPLOAD_CB_SIG, offset: 0xe }) else { return };
    hook_at(module, tag, at, |ctx| unsafe { record(ctx) });
}

/// The skinning shader's push constants.
#[repr(C)]
#[derive(Clone, Copy)]
struct Params {
    to_view: [f32; 16],
    rest: vk::DeviceAddress,
    bones: vk::DeviceAddress,
    positions: vk::DeviceAddress,
    stride_words: u32,
    vertices: u32,
    matrices: u32,
    /// Fills the block up to `bounds`, so no byte pushed is padding.
    unused: u32,
    /// The box the positions written widen, 0 for none.
    bounds: vk::DeviceAddress,
}

// skin.comp's block: a mat4, three uvec2 addresses, four uints and a uvec2
// address; and no more than the push constants every GPU has.
const _: () = {
    use std::mem::offset_of;
    assert!(offset_of!(Params, rest) == 64 && offset_of!(Params, bones) == 72 && offset_of!(Params, positions) == 80);
    assert!(offset_of!(Params, stride_words) == 88 && offset_of!(Params, vertices) == 92 && offset_of!(Params, matrices) == 96);
    assert!(offset_of!(Params, bounds) == 104 && size_of::<Params>() == 112 && size_of::<Params>() <= 128);
};

// SAFETY: the fields fill its 112 bytes, as asserted above.
unsafe impl Plain for Params {}

/// One skinned draw of the frame: its shader constants, the address of its
/// indices and their count.
struct Job {
    params: Params,
    index: vk::DeviceAddress,
    indices: u32,
}

/// A buffer that only grows, and its size.
pub(super) struct Grown {
    pub(super) buffer: Buffer,
    size: u64,
}

/// Makes `slot` at least `size` bytes, with room to grow; the GPU must be
/// done with the old buffer. Whether it made a new one.
pub(super) fn grow(d: &ash::Device, memory: &vk::PhysicalDeviceMemoryProperties, slot: &mut Option<Grown>, size: u64, usage: vk::BufferUsageFlags, host: bool) -> Res<bool> {
    if slot.as_ref().is_some_and(|g| g.size >= size) {
        return Ok(false);
    }
    if let Some(old) = slot.take() {
        unsafe { old.buffer.destroy(d) };
    }
    let size = (size + size / 2).max(1 << 20);
    *slot = Some(Grown { buffer: Buffer::new(d, memory, size, usage, host)?, size });
    Ok(true)
}

/// The skinned meshes' pipeline, buffers and bottom level, reused each frame.
pub(super) struct Skins {
    /// Which pass's draws it skins, for the log.
    what: &'static str,
    pipeline: vk::Pipeline,
    layout: vk::PipelineLayout,
    /// The rest vertices and indices, copied from DXVK's buffers.
    input: Option<Grown>,
    /// The palettes, written by the host.
    palettes: Option<Grown>,
    /// The skinned view-space positions the bottom level is built from.
    positions: Option<Grown>,
    scratch: Option<Grown>,
    storage: Option<Grown>,
    /// Each geometry's group, a u32 per job, as the commands write it, and
    /// the buffer the rays read it from.
    groups: Vec<u32>,
    table: Option<Grown>,
    bottom: vk::AccelerationStructureKHR,
    address: vk::DeviceAddress,
    /// The copies into `input`: source buffer and region.
    copies: Vec<(vk::Buffer, vk::BufferCopy)>,
    jobs: Vec<Job>,
    /// The frame's skinned draws, holding the buffers the copies read.
    held: Vec<Draw>,
    /// The last frame's laid-out draws: mesh, rest vertices' and indices'
    /// offsets in `input`, and vertex count.
    last: Vec<(MeshKey, u64, u64, u32)>,
    /// The laid-out draws' places in `held`.
    placed: Vec<usize>,
    /// Whether this frame updates the bottom level in place, and the updates
    /// since it was last built.
    update: bool,
    updates: u32,
    /// The box the next frame's skinning widens to hold every position it
    /// writes: the address of two corners of four words each, 0 for none.
    pub(super) bounds: vk::DeviceAddress,
    /// For the test harness: the last layout's draws as mesh, triangles and
    /// world translation.
    #[cfg(feature = "autotest")]
    last_where: Vec<(MeshKey, u32, [f32; 3])>,
}

impl Skins {
    pub(super) fn new(d: &ash::Device, what: &'static str) -> Res<Self> {
        let stage = vk::ShaderStageFlags::COMPUTE;
        let push = [vk::PushConstantRange { stage_flags: stage, offset: 0, size: size_of::<Params>() as u32 }];
        let layout = unsafe { d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&push), None) }
            .map_err(err("skin pipeline layout"))?;
        let pipeline = compute_pipeline(d, layout, SKIN_SHADER, None, "skin pipeline")?;
        Ok(Skins {
            what,
            pipeline,
            layout,
            input: None,
            palettes: None,
            positions: None,
            scratch: None,
            storage: None,
            groups: Vec::new(),
            table: None,
            bottom: vk::AccelerationStructureKHR::null(),
            address: 0,
            copies: Vec::new(),
            jobs: Vec::new(),
            held: Vec::new(),
            last: Vec::new(),
            placed: Vec::new(),
            update: false,
            updates: 0,
            bounds: 0,
            #[cfg(feature = "autotest")]
            last_where: Vec::new(),
        })
    }

    /// Frees the buffers and the bottom level; the GPU must be done with
    /// them.
    pub(super) unsafe fn destroy(self, d: &ash::Device, accel: &ash::khr::acceleration_structure::Device) {
        unsafe { accel.destroy_acceleration_structure(self.bottom, None) };
        for grown in [self.input, self.palettes, self.positions, self.scratch, self.storage, self.table].into_iter().flatten() {
            unsafe { grown.buffer.destroy(d) };
        }
    }

    /// Whether the bottom level holds a draw of `mesh` with the world matrix
    /// `world`, bit for bit.
    pub(super) fn holds(&self, mesh: MeshKey, world: &[f32]) -> bool {
        self.placed.iter().map(|&at| &self.held[at]).any(|draw| draw.key() == mesh && draw.matrices[..16].iter().zip(world).all(|(a, b)| a.to_bits() == b.to_bits()))
    }

    /// For the test harness: the draws and vertices the last frame laid out.
    #[cfg(feature = "autotest")]
    pub(super) fn laid_out(&self) -> (u32, u32) {
        (self.last.len() as u32, self.last.iter().map(|l| l.3).sum())
    }

    /// For the test harness: of the laid-out draws of `mesh`, the one whose
    /// world matrix is nearest `world`: the largest difference of an
    /// element, and its world translation.
    #[cfg(feature = "autotest")]
    pub(super) fn nearest(&self, mesh: MeshKey, world: &[f32]) -> Option<(f32, [f32; 3])> {
        self.placed
            .iter()
            .map(|&at| &self.held[at])
            .filter(|draw| draw.key() == mesh)
            .map(|draw| (draw.matrices[..16].iter().zip(world).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max), [draw.matrices[12], draw.matrices[13], draw.matrices[14]]))
            .min_by(|a, b| a.0.total_cmp(&b.0))
    }

    /// For the test harness: counts this frame's layout, against the last,
    /// `old`, by why it was or was not updated in place, and logs a
    /// shadow-pass layout that changed, while asked to.
    #[cfg(feature = "autotest")]
    fn tally(&mut self, old: &[(MeshKey, u64, u64, u32)], regrown: bool) {
        let now: Vec<(MeshKey, u32, [f32; 3])> =
            self.placed.iter().map(|&at| &self.held[at]).map(|d| (d.key(), d.indices / 3, [d.matrices[12], d.matrices[13], d.matrices[14]])).collect();
        let sorted = |l: &[(MeshKey, u64, u64, u32)]| {
            let mut keys: Vec<(MeshKey, u32)> = l.iter().map(|l| (l.0, l.3)).collect();
            keys.sort_unstable();
            keys
        };
        let changed = old != self.last.as_slice();
        let cause = if now.is_empty() {
            6
        } else if self.update {
            0
        } else if old.is_empty() {
            1
        } else if changed && sorted(old) == sorted(&self.last) {
            2
        } else if changed {
            3
        } else if regrown {
            5
        } else {
            4
        };
        let pass = usize::from(self.what != "main pass");
        TEST_BUILDS[pass][cause].fetch_add(1, Relaxed);
        if pass == 1 && (2..=3).contains(&cause) && TEST_LOG_CHANGES.try_update(Relaxed, Relaxed, |n| n.checked_sub(1)).is_ok() {
            let list = |l: &[(MeshKey, u32, [f32; 3])]| {
                l.iter().map(|(k, tris, t)| format!("{:x}/{tris}@{:.2},{:.2},{:.2}", k.0 & 0xffffff, t[0], t[1], t[2])).collect::<Vec<_>>().join(" ")
            };
            log(&format!("autotest: shadow pass layout {} -> {} draws ({}): was [{}] now [{}]", old.len(), now.len(), if cause == 2 { "order" } else { "draws" }, list(&self.last_where), list(&now)));
        }
        self.last_where = now;
    }

    /// The device address of the geometries' groups; 0 while the bottom
    /// level holds no draw.
    pub(super) fn groups(&self) -> vk::DeviceAddress {
        self.table.as_ref().filter(|_| !self.last.is_empty()).map_or(0, |table| table.buffer.address)
    }

    /// Lets go of the last frame's draws, once it is done.
    pub(super) fn release(&mut self) {
        self.held.clear();
        self.last.clear();
        self.placed.clear();
    }

    /// Leaves the skinned meshes out of this frame, the GPU having refused a
    /// buffer with `e`: nothing is recorded, and the next frame lays its
    /// draws out and builds anew.
    fn starved(&mut self, e: &str) -> Option<vk::DeviceAddress> {
        super::tracer::log_starved(e);
        self.jobs.clear();
        self.copies.clear();
        self.last.clear();
        self.placed.clear();
        None
    }

    /// One triangle geometry per job, from its skinned positions.
    fn geometries(&self) -> Vec<vk::AccelerationStructureGeometryKHR<'static>> {
        self.jobs
            .iter()
            .map(|job| {
                let triangles = vk::AccelerationStructureGeometryTrianglesDataKHR::default()
                    .vertex_format(vk::Format::R32G32B32_SFLOAT)
                    .vertex_data(vk::DeviceOrHostAddressConstKHR { device_address: job.params.positions })
                    .vertex_stride(12)
                    .max_vertex(job.params.vertices - 1)
                    .index_type(vk::IndexType::UINT32)
                    .index_data(vk::DeviceOrHostAddressConstKHR { device_address: job.index });
                vk::AccelerationStructureGeometryKHR::default()
                    .geometry_type(vk::GeometryTypeKHR::TRIANGLES)
                    .geometry(vk::AccelerationStructureGeometryDataKHR { triangles })
                    .flags(vk::GeometryFlagsKHR::OPAQUE)
            })
            .collect()
    }

    /// Lays out the frame's skinned `draws`, seen with `view`, in the
    /// buffers, writes their palettes, and makes room for their bottom
    /// level: its address, or None without skinned draws or without the
    /// memory for them. The GPU must be done with the last frame; `settle`
    /// waits for the other work that traces the bottom level, before it is
    /// made anew.
    pub(super) fn prepare(
        &mut self,
        d: &ash::Device,
        accel: &ash::khr::acceleration_structure::Device,
        memory: &vk::PhysicalDeviceMemoryProperties,
        draws: Vec<Draw>,
        view: &[f32; 16],
        settle: &dyn Fn() -> Res<()>,
    ) -> Res<Option<vk::DeviceAddress>> {
        self.copies.clear();
        self.jobs.clear();
        self.groups.clear();
        self.held = draws;
        // Where each draw's rest mesh, palette and positions go: a mesh drawn
        // twice is copied once.
        let mut rest: HashMap<MeshKey, (u64, u64, u32)> = HashMap::new();
        let mut layout = Vec::new();
        let (mut input_size, mut palette_size, mut position_size, mut vertex_total) = (0u64, 0u64, 0u64, 0u32);
        for (i, draw) in self.held.iter().enumerate() {
            let Some(bones) = &draw.bones else { continue };
            let key = draw.key();
            let (vb_at, ib_at, vertices) = match rest.get(&key) {
                Some(&at) => at,
                None => {
                    let (Some((vb, vb_offset)), Some((ib, ib_offset))) = (unsafe { vulkan_buffer(&draw.vb) }, unsafe { vulkan_buffer(&draw.ib) }) else {
                        skip();
                        continue;
                    };
                    let mut desc = D3D11_BUFFER_DESC::default();
                    unsafe { draw.vb.GetDesc(&mut desc) };
                    #[cfg(feature = "autotest")]
                    log_usage(&desc);
                    let vertices = desc.ByteWidth / draw.stride;
                    // A copy of no bytes is invalid.
                    if vertices == 0 || draw.indices < 3 {
                        skip();
                        continue;
                    }
                    // Before its copies are queued: no job would read them.
                    if layout.len() == MAX_DRAWS || vertex_total + vertices > MAX_VERTICES {
                        skip();
                        continue;
                    }
                    let vb_size = u64::from(vertices * draw.stride);
                    let vb_at = input_size;
                    let ib_at = (vb_at + vb_size).next_multiple_of(256);
                    input_size = (ib_at + u64::from(draw.indices) * 4).next_multiple_of(256);
                    self.copies.push((vb, vk::BufferCopy { src_offset: vb_offset, dst_offset: vb_at, size: vb_size }));
                    self.copies.push((ib, vk::BufferCopy { src_offset: ib_offset, dst_offset: ib_at, size: u64::from(draw.indices) * 4 }));
                    rest.insert(key, (vb_at, ib_at, vertices));
                    (vb_at, ib_at, vertices)
                }
            };
            if layout.len() == MAX_DRAWS || vertex_total + vertices > MAX_VERTICES {
                skip();
                continue;
            }
            layout.push((i, vb_at, ib_at, vertices, palette_size, position_size));
            palette_size += (bones.len() * 16) as u64;
            position_size = (position_size + u64::from(vertices) * 12).next_multiple_of(16);
            vertex_total += vertices;
        }
        let laid_out: Vec<_> = layout.iter().map(|&(at, vb_at, ib_at, vertices, ..)| (self.held[at].key(), vb_at, ib_at, vertices)).collect();
        let same = laid_out == self.last && self.updates < REBUILD_FRAMES;
        #[cfg(feature = "autotest")]
        let old = std::mem::take(&mut self.last);
        self.last = laid_out;
        self.placed = layout.iter().map(|&(at, ..)| at).collect();
        if layout.is_empty() {
            #[cfg(feature = "autotest")]
            self.tally(&old, false);
            return Ok(None);
        }
        type U = vk::BufferUsageFlags;
        let built_from = U::STORAGE_BUFFER | U::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR;
        // A refused buffer leaves the skinned meshes out of the frame, as a
        // refused static mesh stays out of the scene; the next frame asks again.
        let grown: Res<bool> = [
            (&mut self.input, input_size, built_from | U::TRANSFER_DST, false),
            (&mut self.palettes, palette_size, U::STORAGE_BUFFER, true),
            (&mut self.positions, position_size, built_from, false),
            (&mut self.table, (MAX_DRAWS * 4) as u64, U::STORAGE_BUFFER | U::TRANSFER_DST, false),
        ]
        .into_iter()
        .try_fold(false, |any, (slot, size, usage, host)| Ok(any | grow(d, memory, slot, size, usage, host)?));
        let mut regrown = match grown {
            Ok(regrown) => regrown,
            Err(e) => return Ok(self.starved(&e)),
        };
        let (Some(input), Some(palettes), Some(positions)) = (&self.input, &self.palettes, &self.positions) else {
            return Err("skin buffers missing".into());
        };
        let wide_view = view.map(f64::from);
        let mut worlds: HashMap<[u32; 16], u32> = HashMap::new();
        #[cfg(feature = "autotest")]
        let logged = TEST_LOG_GROUPS.try_update(Relaxed, Relaxed, |n| n.checked_sub(1)).is_ok();
        for (at, vb_at, ib_at, vertices, palette_at, positions_at) in layout {
            let draw = &self.held[at];
            let next = worlds.len() as u32;
            self.groups.push(*worlds.entry(std::array::from_fn(|i| draw.matrices[i].to_bits())).or_insert(next));
            #[cfg(feature = "autotest")]
            if logged {
                log(&format!(
                    "rt: {} skinned draw {}: group {}, {} triangles, {} bones, world at {:?}, x axis {:?}",
                    self.what,
                    self.groups.len() - 1,
                    self.groups[self.groups.len() - 1],
                    draw.indices / 3,
                    draw.bones.as_deref().map_or(0, |b| b.len() / 4),
                    &draw.matrices[12..15],
                    &draw.matrices[..3]
                ));
            }
            let bones = draw.bones.as_deref().unwrap_or_default();
            unsafe { std::ptr::copy_nonoverlapping(bones.as_ptr(), (palettes.buffer.mapped + palette_at as usize) as *mut [f32; 4], bones.len()) };
            let world: [f64; 16] = std::array::from_fn(|i| f64::from(draw.matrices[i]));
            self.jobs.push(Job {
                params: Params {
                    to_view: multiply(&world, &wide_view).map(|x| x as f32),
                    rest: input.buffer.address + vb_at,
                    bones: palettes.buffer.address + palette_at,
                    positions: positions.buffer.address + positions_at,
                    stride_words: STRIDE / 4,
                    vertices,
                    matrices: (bones.len() / 4) as u32,
                    unused: 0,
                    bounds: self.bounds,
                },
                index: input.buffer.address + ib_at,
                indices: draw.indices,
            });
        }

        let geometries = self.geometries();
        let info = build_info(&geometries);
        let counts: Vec<u32> = self.jobs.iter().map(|job| job.indices / 3).collect();
        let mut sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
        unsafe { accel.get_acceleration_structure_build_sizes(vk::AccelerationStructureBuildTypeKHR::DEVICE, &info, &counts, &mut sizes) };
        if let Err(e) = grow(d, memory, &mut self.scratch, sizes.build_scratch_size.max(sizes.update_scratch_size) + 256, U::STORAGE_BUFFER, false) {
            return Ok(self.starved(&e));
        }
        if self.storage.as_ref().is_none_or(|g| g.size < sizes.acceleration_structure_size) {
            regrown = true;
            if self.bottom != vk::AccelerationStructureKHR::null() {
                settle()?;
                unsafe { accel.destroy_acceleration_structure(self.bottom, None) };
                self.bottom = vk::AccelerationStructureKHR::null();
            }
            if let Err(e) = grow(d, memory, &mut self.storage, sizes.acceleration_structure_size, U::ACCELERATION_STRUCTURE_STORAGE_KHR, false) {
                return Ok(self.starved(&e));
            }
            let Some(storage) = &self.storage else { return Err("skin bottom level storage missing".into()) };
            self.bottom = unsafe {
                accel.create_acceleration_structure(
                    &vk::AccelerationStructureCreateInfoKHR::default()
                        .buffer(storage.buffer.buffer)
                        .size(storage.size)
                        .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL),
                    None,
                )
            }
            .map_err(err("create skinned bottom level"))?;
            self.address = unsafe {
                accel.get_acceleration_structure_device_address(&vk::AccelerationStructureDeviceAddressInfoKHR::default().acceleration_structure(self.bottom))
            };
            log(&format!("rt: {} skinned bottom level of {} KB for {} draws, {vertex_total} vertices", self.what, storage.size >> 10, self.jobs.len()));
        }
        self.update = same && !regrown;
        self.updates = if self.update { self.updates + 1 } else { 0 };
        if self.update {
            self.copies.clear();
        }
        #[cfg(feature = "autotest")]
        self.tally(&old, regrown);
        Ok(Some(self.address))
    }

    /// Records the frame's skinning and bottom-level build into `cmd`, with
    /// `barrier` between the steps.
    pub(super) fn record(
        &self,
        d: &ash::Device,
        accel: &ash::khr::acceleration_structure::Device,
        cmd: vk::CommandBuffer,
        barrier: &dyn Fn(vk::PipelineStageFlags, vk::PipelineStageFlags),
    ) {
        let (Some(input), Some(scratch), false) = (&self.input, &self.scratch, self.jobs.is_empty()) else { return };
        type Stage = vk::PipelineStageFlags;
        let build = Stage::ACCELERATION_STRUCTURE_BUILD_KHR;
        barrier(Stage::ALL_COMMANDS, Stage::TRANSFER);
        for (source, region) in &self.copies {
            unsafe { d.cmd_copy_buffer(cmd, *source, input.buffer.buffer, std::slice::from_ref(region)) };
        }
        if let Some(table) = &self.table {
            unsafe { d.cmd_update_buffer(cmd, table.buffer.buffer, 0, bytes(&self.groups)) };
        }
        barrier(Stage::TRANSFER, Stage::COMPUTE_SHADER | build);
        unsafe { d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipeline) };
        for job in &self.jobs {
            let params = bytes_of(&job.params);
            unsafe {
                d.cmd_push_constants(cmd, self.layout, vk::ShaderStageFlags::COMPUTE, 0, params);
                d.cmd_dispatch(cmd, job.params.vertices.div_ceil(64), 1, 1);
            }
        }
        barrier(Stage::COMPUTE_SHADER, build);
        let geometries = self.geometries();
        let mut info = build_info(&geometries)
            .dst_acceleration_structure(self.bottom)
            .scratch_data(vk::DeviceOrHostAddressKHR { device_address: scratch.buffer.address.next_multiple_of(256) });
        if self.update {
            info = info.mode(vk::BuildAccelerationStructureModeKHR::UPDATE).src_acceleration_structure(self.bottom);
        }
        let ranges: Vec<_> = self.jobs.iter().map(|job| vk::AccelerationStructureBuildRangeInfoKHR::default().primitive_count(job.indices / 3)).collect();
        unsafe { accel.cmd_build_acceleration_structures(cmd, &[info], &[&ranges]) };
        barrier(build, build);
    }
}

/// The top-level instance of a skinned bottom level at `address`: already
/// in view space, so placed as it is, with the skinned instances' custom
/// index and mask bits; two-sided, as some skinned meshes, such as cloth,
/// show both faces.
pub(super) fn instance(address: vk::DeviceAddress) -> vk::AccelerationStructureInstanceKHR {
    vk::AccelerationStructureInstanceKHR {
        transform: vk::TransformMatrixKHR { matrix: [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0] },
        instance_custom_index_and_mask: vk::Packed24_8::new(SKINNED_INDEX, SKINNED_MASK | SKINNED_MASK << SUN_SHIFT),
        instance_shader_binding_table_record_offset_and_flags: vk::Packed24_8::new(0, vk::GeometryInstanceFlagsKHR::TRIANGLE_FACING_CULL_DISABLE.as_raw() as u8),
        acceleration_structure_reference: vk::AccelerationStructureReferenceKHR { device_handle: address },
    }
}

/// The build of a bottom level that follows its vertices: built anew, fast
/// to trace, its hit triangles' positions readable by the rays that hit it,
/// updatable in place.
pub(super) fn build_info<'a>(geometries: &'a [vk::AccelerationStructureGeometryKHR<'static>]) -> vk::AccelerationStructureBuildGeometryInfoKHR<'a> {
    type F = vk::BuildAccelerationStructureFlagsKHR;
    vk::AccelerationStructureBuildGeometryInfoKHR::default()
        .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL)
        .flags(F::PREFER_FAST_TRACE | F::ALLOW_DATA_ACCESS | F::ALLOW_UPDATE)
        .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
        .geometries(geometries)
}

/// For the test harness: logs each new usage and CPU access a skinned vertex
/// buffer has, which says whether its rest vertices can change.
#[cfg(feature = "autotest")]
fn log_usage(desc: &D3D11_BUFFER_DESC) {
    static SEEN: Mutex<Vec<(i32, u32)>> = Mutex::new(Vec::new());
    let kind = (desc.Usage.0, desc.CPUAccessFlags);
    let mut seen = lock(&SEEN);
    if !seen.contains(&kind) {
        seen.push(kind);
        log(&format!("rt: skinned vertex buffer usage {} CPU access {:#x}", kind.0, kind.1));
    }
}
