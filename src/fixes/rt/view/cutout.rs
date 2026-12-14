//! Which draws' colour textures cut their surfaces away: grass clumps,
//! flower patches, leaf cards and other cards whose texture is mostly
//! see-through. The traced scene leaves such a draw out, or holds it as a
//! leaf, whose triangles block a ray only where the texture's alpha, kept
//! here in a table the rays read, is solid.
//!
//! A draw is left out when more than a twentieth of its colour texture's
//! texels are see-through, below half alpha if the draw blends and below the
//! alpha-test reference if it does not
//! ([`super::capture::colour_texture`]), and it is not a leaf: its alpha cuts
//! the quads the scene would hold whole, which would darken the ground around
//! them. Each such texture is measured once on the GPU, a count over one of
//! its small mip levels, and carries the result as D3D11 private data, which
//! dies with it; until then its draws are left out.
//!
//! A cut-out draw of the `04`, `19` and `23` shaders and their `r` variants
//! (not their `u` variants, which move the texture coordinates by a constant)
//! with the 88-byte vertex, two-sided or not, joins the scene as a leaf
//! instead, as do the grass shaders' draws, `45` and `45r`, whatever their
//! texture's measure says: an instance with its own mask bit, 0x04, and
//! `FORCE_NO_OPAQUE`, so a ray whose mask holds the bit gets each of its
//! triangles as a candidate, and its shader decides by the texture's alpha
//! there whether the triangle blocks it. The sun's rays ([`super::shadow`]),
//! the reflections' ([`super::water`]) and the debug view's do; the
//! occlusion's rays, its eye's ray included, have mask 0x03 and pass the
//! leaves, as leaves that occlude darken the ground round every plant (0.3 to
//! 0.6 ms more at 7680x2160 besides).
//!
//! A ray's shader never reads the game's textures or buffers. The alpha of a
//! leaf's texture is copied once, from its first mip level no larger than 512,
//! into an entry of a 64 MB table in device memory, one byte per texel; the
//! texture's private data names the entry and the entry's generation, so a
//! texture whose entry went to another finds the generation changed and takes
//! a new one, and a kept leaf whose entry went waits for its next draw. A new
//! texture takes the entry no leaf of the last two scenes used, least recently
//! used first; with none free, its draws are left out. The leaf's vertices and
//! indices are copied once from DXVK's buffers into blocks of device memory,
//! freed with the mesh. Each scene's leaf instances carry as custom index
//! their place in a table of records, each the addresses of the vertices, the
//! indices and the alpha entry and the alpha's size, which the frame's command
//! buffer writes, when it differs from the last, before it builds the top
//! level: the passes submitted before it trace the last top level with the
//! last records, and those after it the new ones.

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::Relaxed};

use ash::vk;
use windows::Win32::Graphics::Direct3D11::{D3D11_TEXTURE2D_DESC, ID3D11Texture2D};
use windows::core::{GUID, Interface};

use super::super::gpu::{Buffer, Res, err};
use super::capture::Draw;
use super::tracer::Surface;
use crate::utils::{log, log_warn};

const CUTOUT_SHADER: &[u8] = include_bytes!("../shaders/cutout.spv");
const ALPHA_SHADER: &[u8] = include_bytes!("../shaders/alpha.spv");

/// The private data each measured texture carries. It goes with the
/// texture, so a texture freed and another made at its address starts
/// unmeasured.
const MEASURED: GUID = GUID::from_u128(0x6c1f4e7a_29b3_4d0e_9a51_c8d27f30b6e4);

/// A measured texture's state: [`SOLID`], [`CUT_OUT`], or [`REPORTED`] for a
/// cut-out texture whose draws left out are logged; and for a cut-out one the
/// alpha table entry that holds its alpha, with the entry's generation when
/// it was written. The entry is still the texture's while the generations
/// match.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Mark {
    state: u16,
    entry: u16,
    generation: u32,
}
// Stored whole as the texture's private data, so it has no padding.
const _: () = assert!(size_of::<Mark>() == 8);
/// A grass shader's texture, given an entry without a measure.
const UNMEASURED: u16 = 0;
const SOLID: u16 = 1;
const CUT_OUT: u16 = 2;
const REPORTED: u16 = 3;
/// In place of an entry: none yet, and never one, as the texture's alpha
/// cannot be read.
const NO_ENTRY: u16 = u16::MAX;
const NEVER: u16 = u16::MAX - 1;

/// The most textures measured in one frame; the rest wait for the next.
const MAX_MEASURED: u32 = 256;

/// The share of a texture's texels below its reference alpha past which its
/// draws are left out.
const CUT_SHARE: f32 = 0.05;

/// The mip level measured is the first no wider or taller than this; on a
/// larger level (a texture with too few mips) the count samples a grid this
/// size spread over it, as `cutout.comp` does.
const MEASURED_SIZE: u32 = 128;

/// The alpha table: [`ENTRIES`] entries of one byte per texel of a grid of
/// at most [`ALPHA_SIZE`] a side, four texels to a 32-bit word, each row
/// starting a new word.
const ALPHA_SIZE: u32 = 512;
const ENTRIES: usize = 256;
const ENTRY_BYTES: u64 = (ALPHA_SIZE * ALPHA_SIZE) as u64;
// `alpha.comp` writes each row as whole words, which fill an entry only if
// its side is a multiple of four; a leaf keeps its grid's size in 16 bits.
const _: () = assert!(ALPHA_SIZE.is_multiple_of(4) && ALPHA_SIZE <= u16::MAX as u32);

/// A draw traced as a leaf: its texture's alpha table entry, the entry's
/// generation when the draw was sorted, and the width and height of the grid
/// stored there.
#[derive(Clone, Copy)]
pub(super) struct Leaf {
    entry: u16,
    generation: u32,
    pub(super) size: [u16; 2],
}

/// A leaf solid all over: one of the grass shaders' draws whose texture has
/// no alpha.
const SOLID_LEAF: Leaf = Leaf { entry: NO_ENTRY, generation: 0, size: [0; 2] };

/// An alpha table entry: the generation of the texture it holds, 0 for
/// none yet, and the last frame a leaf used it.
#[derive(Clone, Copy, Default)]
struct Entry {
    generation: u32,
    last_used: u32,
}

/// The generations given so far, by every table this process has made: each
/// is given once, so a mark a texture carries from an earlier table matches
/// no entry of a later one.
static GENERATION: AtomicU32 = AtomicU32::new(0);

/// A texture being measured, with its counter's texel total and the view
/// the count reads.
struct Measuring {
    texture: ID3D11Texture2D,
    texels: u32,
    view: vk::ImageView,
}

/// A texture whose alpha this frame copies into `entry`, as a grid of `size`.
struct Copying {
    texture: ID3D11Texture2D,
    view: vk::ImageView,
    layout: vk::ImageLayout,
    entry: u16,
    size: [u16; 2],
}

pub(super) struct Cutouts {
    /// The count's and the alpha copy's.
    pipelines: [vk::Pipeline; 2],
    layout: vk::PipelineLayout,
    set_layout: vk::DescriptorSetLayout,
    pool: vk::DescriptorPool,
    /// One counter per texture measured this frame, host-visible.
    counts: Buffer,
    /// Textures seen unmeasured this frame, to measure in its command buffer,
    /// with the alpha below which a texel counts as see-through.
    queued: Vec<(ID3D11Texture2D, f32)>,
    /// Textures in the frame on the GPU, whose counts are read once it is done.
    measuring: Vec<Measuring>,
    /// The alpha table, in device memory, made when the first texture takes
    /// an entry, so a session that traces no leaf never holds its 64 MB; the
    /// GPU's memory types, to make it with; the frame the GPU last refused
    /// it, as it is asked once a frame; and the table's entries.
    alphas: Option<Buffer>,
    memory: vk::PhysicalDeviceMemoryProperties,
    refused: u32,
    entries: [Entry; ENTRIES],
    /// The frames classified so far, from 1, so every entry starts unused for
    /// two frames.
    frame: u32,
    /// Textures given an entry this frame, whose alpha its command buffer
    /// copies, and those of the frame on the GPU, held until it is done.
    copying: Vec<Copying>,
    copied: Vec<(ID3D11Texture2D, vk::ImageView)>,
    /// Draws left out of the last frame's scene as cut out.
    pub(super) left_out: u32,
}

/// The first of a texture's `levels` mip levels no wider or taller than
/// `limit`, or its last.
fn fitting_level(width: u32, height: u32, levels: u32, limit: u32) -> u32 {
    let levels = levels.max(1);
    (0..levels).find(|l| width.max(height) >> l <= limit).unwrap_or(levels - 1)
}

/// The width or height of the grid sampled on mip `level` of a texture
/// `size` across: the level's own, or `limit` on a larger level.
fn grid(size: u32, level: u32, limit: u32) -> u32 {
    (size >> level).clamp(1, limit)
}

fn measured(texture: &ID3D11Texture2D) -> Option<Mark> {
    let (mut mark, mut size) = (Mark::default(), size_of::<Mark>() as u32);
    unsafe { texture.GetPrivateData(&MEASURED, &mut size, Some((&raw mut mark).cast::<c_void>())) }.ok()?;
    Some(mark)
}

fn set_mark(texture: &ID3D11Texture2D, mark: Mark) {
    // A texture left unmarked is only measured again.
    let _ = unsafe { texture.SetPrivateData(&MEASURED, size_of::<Mark>() as u32, Some((&raw const mark).cast::<c_void>())) };
}

/// A view of the first level of `texture` no larger than `limit`, the layout
/// it is read in, and the width and height of the grid, of at most `limit`,
/// that is sampled on it.
fn level_view(d: &ash::Device, texture: &ID3D11Texture2D, limit: u32) -> Res<(vk::ImageView, vk::ImageLayout, u32, u32)> {
    let surface = unsafe { Surface::of(texture) }?;
    // A texture's default layout, which every image of DXVK's is in when the
    // frame's commands run: the hand-over has DXVK restore them all.
    if ![vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL, vk::ImageLayout::GENERAL].contains(&surface.layout) {
        return Err(format!("image layout {}", surface.layout.as_raw()));
    }
    let mut desc = D3D11_TEXTURE2D_DESC::default();
    unsafe { texture.GetDesc(&mut desc) };
    let level = fitting_level(desc.Width, desc.Height, desc.MipLevels, limit);
    let range = vk::ImageSubresourceRange::default().aspect_mask(vk::ImageAspectFlags::COLOR).base_mip_level(level).level_count(1).layer_count(1);
    let view = unsafe {
        d.create_image_view(
            &vk::ImageViewCreateInfo::default().image(surface.image).view_type(vk::ImageViewType::TYPE_2D).format(surface.format).subresource_range(range),
            None,
        )
    }
    .map_err(err("image view"))?;
    Ok((view, surface.layout, grid(desc.Width, level, limit), grid(desc.Height, level, limit)))
}

impl Cutouts {
    pub(super) fn new(d: &ash::Device, memory: &vk::PhysicalDeviceMemoryProperties) -> Res<Self> {
        let stage = vk::ShaderStageFlags::COMPUTE;
        let bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(stage),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(stage),
        ];
        let set_layout = unsafe { d.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings), None) }
            .map_err(err("cut-out descriptor set layout"))?;
        // A set per texture measured and per alpha copied in one frame. Each
        // set takes both bindings' descriptors from the pool, written or not.
        let sets = MAX_MEASURED + ENTRIES as u32;
        let pool_sizes = [
            vk::DescriptorPoolSize { ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER, descriptor_count: sets },
            vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_BUFFER, descriptor_count: sets },
        ];
        let pool = unsafe { d.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(sets).pool_sizes(&pool_sizes), None) }
            .map_err(err("cut-out descriptor pool"))?;
        let push = [vk::PushConstantRange { stage_flags: stage, offset: 0, size: 16 }];
        let layout = unsafe {
            d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&[set_layout]).push_constant_ranges(&push), None)
        }
        .map_err(err("cut-out pipeline layout"))?;
        let pipeline = |spv: &[u8]| -> Res<vk::Pipeline> {
            let code = ash::util::read_spv(&mut std::io::Cursor::new(spv)).map_err(|e| format!("shader: {e}"))?;
            let module = unsafe { d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None) }.map_err(err("shader module"))?;
            let shader = vk::PipelineShaderStageCreateInfo::default().stage(stage).module(module).name(c"main");
            let pipeline = unsafe {
                d.create_compute_pipelines(vk::PipelineCache::null(), &[vk::ComputePipelineCreateInfo::default().stage(shader).layout(layout)], None)
            };
            unsafe { d.destroy_shader_module(module, None) };
            Ok(pipeline.map_err(|(_, e)| format!("cut-out pipeline: {e:?}"))?[0])
        };
        let pipelines = [pipeline(CUTOUT_SHADER)?, pipeline(ALPHA_SHADER)?];
        let counts = Buffer::new(d, memory, u64::from(MAX_MEASURED) * 4, vk::BufferUsageFlags::STORAGE_BUFFER, true)?;
        Ok(Cutouts {
            pipelines,
            layout,
            set_layout,
            pool,
            counts,
            queued: Vec::new(),
            measuring: Vec::new(),
            alphas: None,
            memory: *memory,
            refused: 0,
            entries: [Entry::default(); ENTRIES],
            frame: 1,
            copying: Vec::new(),
            copied: Vec::new(),
            left_out: 0,
        })
    }

    /// Sorts `draws` by their colour textures. One of the grass shaders'
    /// draws is a leaf by its texture's alpha, measured or not: the measure
    /// counts a small mip level, where thin leaves blur into alpha above the
    /// reference. Of the rest, a draw with a solid texture stays, unless it
    /// is in the scene only as a leaf; one with a cut-out texture becomes a
    /// leaf if it may and the alpha table has room, else it is left out; one
    /// whose texture is not measured yet is left out, and the texture queued.
    /// The first frame a cut-out texture leaves draws out, this logs how many
    /// and their index total, which shows a texture shared with large solid
    /// geometry.
    pub(super) fn classify(&mut self, d: &ash::Device, draws: &mut Vec<Draw>) {
        self.left_out = 0;
        self.frame += 1;
        // Cut-out textures not reported yet, with their draws and indices.
        let mut first: Vec<(ID3D11Texture2D, Mark, u32, u32)> = Vec::new();
        let leaves = super::leaves_traced();
        draws.retain_mut(|draw| {
            let Some((texture, reference)) = &draw.texture else {
                if draw.foliage {
                    draw.leaf = Some(SOLID_LEAF);
                }
                return draw.foliage || !draw.leaf_only;
            };
            if draw.foliage {
                draw.leaf = self.leaf(d, texture, measured(texture).unwrap_or(Mark { state: UNMEASURED, entry: NO_ENTRY, generation: 0 }));
                self.left_out += u32::from(draw.leaf.is_none());
                return draw.leaf.is_some();
            }
            let Some(mark) = measured(texture).filter(|mark| mark.state != UNMEASURED) else {
                if self.queued.len() < MAX_MEASURED as usize && !self.queued.iter().any(|(t, _)| t.as_raw() == texture.as_raw()) {
                    self.queued.push((texture.clone(), *reference));
                }
                return false;
            };
            if mark.state == SOLID {
                return !draw.leaf_only;
            }
            if draw.leafy {
                // No pass that is on traces leaves: it is left out, unreported.
                if !leaves {
                    self.left_out += 1;
                    return false;
                }
                draw.leaf = self.leaf(d, texture, mark);
                if draw.leaf.is_some() {
                    return true;
                }
            }
            if mark.state == CUT_OUT {
                match first.iter_mut().find(|f| f.0.as_raw() == texture.as_raw()) {
                    Some(f) => (f.2, f.3) = (f.2 + 1, f.3 + draw.indices),
                    None => first.push((texture.clone(), mark, 1, draw.indices)),
                }
            }
            self.left_out += 1;
            false
        });
        for (texture, old, count, indices) in first {
            let mut desc = D3D11_TEXTURE2D_DESC::default();
            unsafe { texture.GetDesc(&mut desc) };
            log(&format!("rt: cut-out texture {}x{} (format {}) leaves out {count} draws, {indices} indices", desc.Width, desc.Height, desc.Format.0));
            // A leaf of the same texture, sorted after its first draw left out, may have given it an entry.
            set_mark(&texture, Mark { state: REPORTED, ..measured(&texture).unwrap_or(old) });
        }
    }

    /// The alpha table entry of a cut-out `texture` marked `old`, for a leaf
    /// drawn this frame. A texture without one takes the entry no leaf has
    /// used for longest, the last frame's scene and this one's apart, and
    /// its alpha is queued to be copied there; the entry's new generation
    /// tells the texture that held it that it is gone.
    fn leaf(&mut self, d: &ash::Device, texture: &ID3D11Texture2D, old: Mark) -> Option<Leaf> {
        if old.entry == NEVER {
            return None;
        }
        let mut desc = D3D11_TEXTURE2D_DESC::default();
        unsafe { texture.GetDesc(&mut desc) };
        let level = fitting_level(desc.Width, desc.Height, desc.MipLevels, ALPHA_SIZE);
        let size = [desc.Width, desc.Height].map(|n| grid(n, level, ALPHA_SIZE) as u16);
        let held = self.entries.get(old.entry as usize).is_some_and(|e| e.generation == old.generation);
        let (entry, generation) = if held {
            (old.entry, old.generation)
        } else {
            if self.alphas.is_none() && self.refused != self.frame {
                match Buffer::new(d, &self.memory, ENTRIES as u64 * ENTRY_BYTES, vk::BufferUsageFlags::STORAGE_BUFFER, false) {
                    Ok(alphas) => self.alphas = Some(alphas),
                    Err(e) => {
                        self.refused = self.frame;
                        static LOGGED: AtomicBool = AtomicBool::new(false);
                        if !LOGGED.swap(true, Relaxed) {
                            log_warn(&format!("rt: no memory for the alpha table ({e}); cut-out textures' draws are left out until there is"));
                        }
                    }
                }
            }
            self.alphas.as_ref()?;
            let free = (0..ENTRIES).filter(|&i| self.entries[i].last_used + 1 < self.frame).min_by_key(|&i| self.entries[i].last_used);
            let Some(free) = free else {
                static LOGGED: AtomicBool = AtomicBool::new(false);
                if !LOGGED.swap(true, Relaxed) {
                    log(&format!("rt: the alpha table's {ENTRIES} entries are all in use; further cut-out textures' draws are left out"));
                }
                return None;
            };
            let (view, layout) = match level_view(d, texture, ALPHA_SIZE) {
                Ok((view, layout, ..)) => (view, layout),
                Err(e) => {
                    log(&format!("rt: a cut-out texture's alpha cannot be read, its draws are left out: {e}"));
                    set_mark(texture, Mark { entry: NEVER, ..old });
                    return None;
                }
            };
            let generation = GENERATION.fetch_add(1, Relaxed) + 1;
            self.entries[free].generation = generation;
            let entry = free as u16;
            set_mark(texture, Mark { entry, generation, ..old });
            self.copying.push(Copying { texture: texture.clone(), view, layout, entry, size });
            #[cfg(feature = "autotest")]
            log(&format!(
                "rt: cut-out texture {}x{} (format {}) is traced by its alpha at {}x{}, entry {free} (generation {generation})",
                desc.Width, desc.Height, desc.Format.0, size[0], size[1]
            ));
            (entry, generation)
        };
        self.entries[entry as usize].last_used = self.frame;
        Some(Leaf { entry, generation, size })
    }

    /// The device address of `leaf`'s alpha, for an instance of this frame's
    /// scene, which keeps its entry from other textures; None if the entry
    /// went to another texture while the leaf's draw was out of the scene.
    pub(super) fn alpha(&mut self, leaf: &Leaf) -> Option<vk::DeviceAddress> {
        // Zero tells the shaders the leaf is solid all over.
        if leaf.entry == NO_ENTRY {
            return Some(0);
        }
        let entry = &mut self.entries[leaf.entry as usize];
        if entry.generation != leaf.generation {
            return None;
        }
        entry.last_used = self.frame;
        Some(self.alphas.as_ref()?.address + u64::from(leaf.entry) * ENTRY_BYTES)
    }

    /// Records into `cmd` a count of each queued texture's see-through
    /// texels, and the copies of the queued alphas into their entries;
    /// textures that cannot be measured are taken as solid.
    pub(super) fn record(&mut self, d: &ash::Device, cmd: vk::CommandBuffer, sampler: vk::Sampler) -> Res<()> {
        if self.queued.is_empty() && self.copying.is_empty() {
            return Ok(());
        }
        let (pool, set_layout, pipeline_layout) = (self.pool, self.set_layout, self.layout);
        let bind = |view: vk::ImageView, layout: vk::ImageLayout, counts: Option<vk::Buffer>, push: &[u8]| -> Res<()> {
            let set = unsafe { d.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&[set_layout])) }
                .map_err(err("cut-out descriptor set"))?[0];
            let image = [vk::DescriptorImageInfo { sampler, image_view: view, image_layout: layout }];
            let buffer = [vk::DescriptorBufferInfo { buffer: counts.unwrap_or_default(), offset: 0, range: vk::WHOLE_SIZE }];
            let mut writes =
                vec![vk::WriteDescriptorSet::default().dst_set(set).dst_binding(0).descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER).image_info(&image)];
            if counts.is_some() {
                writes.push(vk::WriteDescriptorSet::default().dst_set(set).dst_binding(1).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&buffer));
            }
            unsafe {
                d.update_descriptor_sets(&writes, &[]);
                d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, pipeline_layout, 0, &[set], &[]);
                d.cmd_push_constants(cmd, pipeline_layout, vk::ShaderStageFlags::COMPUTE, 0, push);
            }
            Ok(())
        };
        unsafe { std::ptr::write_bytes(self.counts.mapped as *mut u32, 0, self.queued.len()) };
        unsafe { d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipelines[0]) };
        for (texture, reference) in std::mem::take(&mut self.queued) {
            let (view, layout, width, height) = match level_view(d, &texture, MEASURED_SIZE) {
                Ok(v) => v,
                Err(e) => {
                    static LOGGED: AtomicBool = AtomicBool::new(false);
                    if !LOGGED.swap(true, Relaxed) {
                        log(&format!("rt: a colour texture cannot be measured, taken as solid: {e}"));
                    }
                    // A grass shader's draw may have given it an entry, or found its alpha unreadable.
                    let old = measured(&texture).unwrap_or(Mark { state: SOLID, entry: NO_ENTRY, generation: 0 });
                    set_mark(&texture, Mark { state: SOLID, ..old });
                    continue;
                }
            };
            let slot = self.measuring.len() as u32;
            bind(view, layout, Some(self.counts.buffer), &[slot.to_ne_bytes(), reference.to_ne_bytes()].concat())?;
            unsafe { d.cmd_dispatch(cmd, width.div_ceil(8), height.div_ceil(8), 1) };
            self.measuring.push(Measuring { texture, texels: width * height, view });
        }
        // An entry is given, and its copy queued, only once the table is made.
        if let (false, Some(table)) = (self.copying.is_empty(), self.alphas.as_ref().map(|alphas| alphas.address)) {
            // After the passes that trace the last scene, which read the table.
            let after = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_WRITE)];
            let (all, compute) = (vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::COMPUTE_SHADER);
            unsafe {
                d.cmd_pipeline_barrier(cmd, all, compute, vk::DependencyFlags::empty(), &after, &[], &[]);
                d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipelines[1]);
            }
            for c in std::mem::take(&mut self.copying) {
                let address = table + u64::from(c.entry) * ENTRY_BYTES;
                let [width, height] = c.size.map(u32::from);
                bind(c.view, c.layout, None, &[&address.to_ne_bytes()[..], &width.to_ne_bytes(), &height.to_ne_bytes()].concat())?;
                unsafe { d.cmd_dispatch(cmd, width.div_ceil(4).div_ceil(8), height.div_ceil(8), 1) };
                self.copied.push((c.texture, c.view));
            }
        }
        // The host reads the counts, and the passes submitted after this
        // command buffer the table.
        let written = [vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags::HOST_READ | vk::AccessFlags::SHADER_READ)];
        let readers = vk::PipelineStageFlags::HOST | vk::PipelineStageFlags::COMPUTE_SHADER;
        unsafe { d.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::COMPUTE_SHADER, readers, vk::DependencyFlags::empty(), &written, &[], &[]) };
        Ok(())
    }

    /// Frees the counters, the alpha table and the views of the textures
    /// being measured and copied; the GPU must be done with them.
    pub(super) unsafe fn release(self, d: &ash::Device) {
        let views = self.measuring.iter().map(|m| m.view).chain(self.copying.iter().map(|c| c.view)).chain(self.copied.iter().map(|c| c.1));
        for view in views {
            unsafe { d.destroy_image_view(view, None) };
        }
        unsafe {
            self.counts.destroy(d);
            if let Some(alphas) = self.alphas {
                alphas.destroy(d);
            }
        }
    }

    /// Marks the textures measured in the frame the GPU just finished, and
    /// frees what measuring them and copying its alphas took.
    pub(super) fn read(&mut self, d: &ash::Device) {
        if self.measuring.is_empty() && self.copied.is_empty() {
            return;
        }
        let counts = unsafe { std::slice::from_raw_parts(self.counts.mapped as *const u32, self.measuring.len()) };
        for (m, &cut) in self.measuring.drain(..).zip(counts) {
            let share = cut as f32 / m.texels as f32;
            let state = if share > CUT_SHARE { CUT_OUT } else { SOLID };
            // A grass shader's draw may have given it an entry since.
            let old = measured(&m.texture).unwrap_or(Mark { state, entry: NO_ENTRY, generation: 0 });
            set_mark(&m.texture, Mark { state, ..old });
            if state == CUT_OUT {
                let mut desc = D3D11_TEXTURE2D_DESC::default();
                unsafe { m.texture.GetDesc(&mut desc) };
                log(&format!("rt: texture {}x{} (format {}) is {:.0}% see-through, a cut-out", desc.Width, desc.Height, desc.Format.0, share * 100.0));
            }
            unsafe { d.destroy_image_view(m.view, None) };
        }
        for (_, view) in self.copied.drain(..) {
            unsafe { d.destroy_image_view(view, None) };
        }
        let _ = unsafe { d.reset_descriptor_pool(self.pool, vk::DescriptorPoolResetFlags::empty()) };
    }
}

#[cfg(test)]
mod tests {
    use super::{ALPHA_SIZE, MEASURED_SIZE, fitting_level};

    #[test]
    fn level_fits_or_is_the_last() {
        assert_eq!(fitting_level(1024, 512, 11, MEASURED_SIZE), 3);
        assert_eq!(fitting_level(128, 128, 8, MEASURED_SIZE), 0);
        assert_eq!(fitting_level(64, 2048, 12, MEASURED_SIZE), 4);
        assert_eq!(fitting_level(2048, 1024, 12, ALPHA_SIZE), 2);
        // Too few levels to shrink that far: the smallest there is.
        assert_eq!(fitting_level(1024, 1024, 2, MEASURED_SIZE), 1);
        // A count of 0 is read as one level.
        assert_eq!(fitting_level(256, 256, 0, MEASURED_SIZE), 0);
    }
}
