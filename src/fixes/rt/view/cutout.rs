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
//! the quads the scene would hold whole, which would shade the ground around
//! them. Each such texture is measured once on the GPU, a count over one of
//! its small mip levels, and carries the result as D3D11 private data, which
//! dies with it. The host reads the count a frame later, so in the frame that
//! counts, a two-sided draw is placed as the leaf (below) a cut-out texture
//! makes it, any other as the solid mesh a solid one does, and the GPU,
//! between the count and the top level's build, clears the instance mask of
//! those the count finds otherwise (`reject.comp`), so no ray meets them: a
//! sword's shadow, or a tree's, is there from the first scene that holds it,
//! and no card casts its whole quad. A one-sided card is out of the scene for
//! that frame. Such a draw is not kept past its frame. Until the host
//! knows, the next frame's draws are taken as surfaces the scene holds as
//! they were placed; one the GPU took out, a one-sided card among some
//! hundred meshes, then reads the shadows of what lies behind it for that
//! frame.
//!
//! A cut-out draw of the `04`, `19` and `23` shaders and their `r` variants
//! (not their `u` variants, which move the texture coordinates by a constant)
//! with the 88-byte vertex, two-sided or not, joins the scene as a leaf
//! instead, as do the grass shaders' draws, `45` and `45r`, whatever their
//! texture's measure says: an instance with its own mask bit, 0x04, and
//! `FORCE_NO_OPAQUE`, so a ray whose mask holds the bit gets each of its
//! triangles as a candidate, and its shader decides by the texture's alpha
//! there whether the triangle blocks it. The point pass's rays
//! ([`super::point`]), the sun's among them, the reflections'
//! ([`super::water`]) and the debug view's do.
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
//! freed with the mesh. Each static or leaf instance of a scene carries as
//! custom index its place in a table of records, each the addresses of the
//! vertices, the indices and the alpha entry, the alpha's size and what shades
//! a hit on it, which the frame's command buffer writes, when it differs from
//! the last, before it builds the top level: the passes submitted before it
//! trace the last top level with the last records, and those after it the new
//! ones.
//!
//! While a pass colours its rays' hits ([`super::hits_shaded`]), the colour
//! of each texture such a hit can show is copied the same way into a second
//! table, of 64 MiB: the first texture of every draw with the 88-byte
//! vertex, the second layer's of the shaders that blend one in, and the normal
//! maps of those with a highlight ([`super::capture::layers`]), each once, from
//! its first mip level no larger than 128, into an entry of 128 x 128 words of
//! red, green, blue and alpha. A texture carries its entry under a second
//! private-data key, so a leaf's texture holds an alpha entry and a colour
//! entry at once; an entry goes, as the alpha's do, to the next texture once no
//! draw of the last two scenes used it. A texture the game renders into gets
//! none, as its copy would go stale. At most 128 are copied a frame; the rest
//! ask again at their next draw, and until then their records name no entry.

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::Relaxed};

use ash::vk;
use windows::Win32::Graphics::Direct3D11::{D3D11_BIND_RENDER_TARGET, D3D11_TEXTURE2D_DESC, ID3D11Texture2D};
use windows::core::{GUID, Interface};

use super::super::gpu::{Buffer, Res, barrier, compute_pipeline, err, image_view};
use super::capture::{Draw, LEAFY_STRIDE};
use super::hits_shaded;
use super::tracer::Surface;
use crate::utils::{log, log_warn};

const CUTOUT_SHADER: &[u8] = include_bytes!("../shaders/cutout.spv");
const ALPHA_SHADER: &[u8] = include_bytes!("../shaders/alpha.spv");
const COLOUR_SHADER: &[u8] = include_bytes!("../shaders/colour.spv");
const REJECT_SHADER: &[u8] = include_bytes!("../shaders/reject.spv");

/// The private data each measured texture carries. It goes with the
/// texture, so a texture freed and another made at its address starts
/// unmeasured.
const MEASURED: GUID = GUID::from_u128(0x6c1f4e7a_29b3_4d0e_9a51_c8d27f30b6e4);

/// The private data of each texture with an entry of the colour table: a
/// [`Mark`] whose state is unused.
const COLOURED: GUID = GUID::from_u128(0x3e9a51d4_70c2_4b6f_8d13_5fa9e2c7b041);

/// A measured texture's state: [`SOLID`], [`CUT_OUT`], or [`REPORTED`] for a
/// cut-out texture whose draws left out were seen once (and logged, in a
/// build with developer keys); and for a cut-out one the alpha table entry
/// that holds its alpha, with the entry's generation when it was written.
/// The entry is still the texture's while the generations match.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Mark {
    state: u16,
    entry: u16,
    generation: u32,
}
// Stored whole as the texture's private data, so it has no padding.
const _: () = assert!(size_of::<Mark>() == 8);
/// A texture given an entry before its measure, or without one.
const UNMEASURED: u16 = 0;
const SOLID: u16 = 1;
const CUT_OUT: u16 = 2;
const REPORTED: u16 = 3;
/// In place of an entry: none yet, and never one, as the texture's alpha
/// cannot be read.
const NO_ENTRY: u16 = u16::MAX;
const NEVER: u16 = u16::MAX - 1;
/// For a texture without a mark.
const UNSEEN: Mark = Mark { state: UNMEASURED, entry: NO_ENTRY, generation: 0 };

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

/// The colour table: [`COLOUR_ENTRIES`] entries of a grid [`COLOUR_SIZE`] a
/// side, a 32-bit word per point; and the most textures copied into it in
/// one frame.
pub(super) const COLOUR_SIZE: u32 = 128;
const COLOUR_ENTRIES: usize = 1024;
const COLOUR_BYTES: u64 = (COLOUR_SIZE * COLOUR_SIZE * 4) as u64;
const MAX_COLOUR_COPIES: usize = 128;
/// In a record, in place of a colour table entry: none.
pub(super) const NO_COLOUR: u16 = u16::MAX;
// `colour.comp` runs in whole groups of 8 x 8 points.
const _: () = assert!(COLOUR_ENTRIES < NO_COLOUR as usize && COLOUR_SIZE.is_multiple_of(8));

/// A draw's colour texture in the colour table: its entry, and the entry's
/// generation when the draw was sorted.
#[derive(Clone, Copy)]
pub(super) struct Colour {
    entry: u16,
    generation: u32,
}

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

/// A table's entry: the generation of the texture it holds, 0 for none yet,
/// and the last frame a draw used it.
#[derive(Clone, Copy, Default)]
struct Entry {
    generation: u32,
    last_used: u32,
}

/// A table of textures' copies in device memory, `entry_bytes` an entry. The
/// buffer is made when the first texture takes an entry, so a session that
/// reads none never holds its memory.
struct Table {
    /// What the log calls it, and what it says a texture without an entry loses.
    name: &'static str,
    lost: &'static str,
    entry_bytes: u64,
    buffer: Option<Buffer>,
    /// The frame the GPU last refused the buffer, as it is asked once a frame.
    refused: u32,
    entries: Vec<Entry>,
    /// Whether the refusal, and the table found full, were logged.
    logged: [bool; 2],
}

impl Table {
    fn new(name: &'static str, lost: &'static str, entries: usize, entry_bytes: u64) -> Self {
        Table { name, lost, entry_bytes, buffer: None, refused: 0, entries: vec![Entry::default(); entries], logged: [false; 2] }
    }

    /// Whether `entry` still holds the texture it took at `generation`, which
    /// then used it at `frame`.
    fn hold(&mut self, entry: u16, generation: u32, frame: u32) -> bool {
        let held = self.entries.get_mut(entry as usize).filter(|e| e.generation == generation);
        held.map(|e| e.last_used = frame).is_some()
    }

    /// The entry for a new texture at `frame`: the one unused for longest,
    /// the last frame's scene and this one's apart. None without the buffer
    /// or with every entry in use.
    fn free(&mut self, d: &ash::Device, memory: &vk::PhysicalDeviceMemoryProperties, frame: u32) -> Option<usize> {
        if self.buffer.is_none() && self.refused != frame {
            match Buffer::new(d, memory, self.entries.len() as u64 * self.entry_bytes, vk::BufferUsageFlags::STORAGE_BUFFER, false) {
                Ok(buffer) => self.buffer = Some(buffer),
                Err(e) => {
                    self.refused = frame;
                    if !std::mem::replace(&mut self.logged[0], true) {
                        log_warn(&format!("rt: no memory for the {} table ({e}); {} until there is", self.name, self.lost));
                    }
                }
            }
        }
        self.buffer.as_ref()?;
        let free = (0..self.entries.len()).filter(|&i| self.entries[i].last_used + 1 < frame).min_by_key(|&i| self.entries[i].last_used);
        if free.is_none() && !std::mem::replace(&mut self.logged[1], true) {
            log_warn(&format!("rt: the {} table's {} entries are all in use; further {}", self.name, self.entries.len(), self.lost));
        }
        free
    }

    /// Gives `entry` to a new texture, which uses it at `frame`: its new
    /// generation, which tells the texture that held it that it is gone.
    fn give(&mut self, entry: usize, frame: u32) -> u32 {
        let generation = GENERATION.fetch_add(1, Relaxed) + 1;
        self.entries[entry] = Entry { generation, last_used: frame };
        generation
    }

    /// The device address of `entry`; None before the buffer is made.
    fn address(&self, entry: u16) -> Option<vk::DeviceAddress> {
        Some(self.buffer.as_ref()?.address + u64::from(entry) * self.entry_bytes)
    }
}

/// The generations given so far, by every table this process has made: each
/// is given once, so a mark a texture carries from an earlier table matches
/// no entry of a later one.
static GENERATION: AtomicU32 = AtomicU32::new(0);

/// A texture being measured: the alpha below which a texel counts as
/// see-through, the view and layout the count reads and its grid. Its
/// counter is its place in the frame's list.
struct Measuring {
    texture: ID3D11Texture2D,
    reference: f32,
    view: vk::ImageView,
    layout: vk::ImageLayout,
    size: [u32; 2],
}

impl Measuring {
    /// The most see-through texels a solid texture has.
    fn limit(&self) -> u32 {
        ((self.size[0] * self.size[1]) as f32 * CUT_SHARE) as u32
    }
}

/// A texture whose alpha, or colour, this frame copies into `entry` of its
/// table, as a grid of `size`.
struct Copying {
    texture: ID3D11Texture2D,
    view: vk::ImageView,
    layout: vk::ImageLayout,
    entry: u16,
    size: [u16; 2],
}

pub(super) struct Cutouts {
    /// The count's, the alpha copy's, the colour copy's and the rejection's.
    pipelines: [vk::Pipeline; 4],
    layout: vk::PipelineLayout,
    set_layout: vk::DescriptorSetLayout,
    pool: vk::DescriptorPool,
    /// One counter per texture measured this frame, host-visible.
    counts: Buffer,
    /// Textures seen unmeasured this frame, to measure in its command buffer.
    queued: Vec<Measuring>,
    /// Textures in the frame on the GPU, whose counts are read once it is done.
    measuring: Vec<Measuring>,
    /// The alpha table, 64 MB once a leaf is traced, and the GPU's memory
    /// types, to make it with.
    alphas: Table,
    memory: vk::PhysicalDeviceMemoryProperties,
    /// The colour table, 64 MiB once a hit is coloured, and the textures
    /// given an entry this frame, whose colour its command buffer copies.
    colours: Table,
    colour_copies: Vec<Copying>,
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

/// The mark `texture` carries under `key`.
fn marked(texture: &ID3D11Texture2D, key: &GUID) -> Option<Mark> {
    let (mut mark, mut size) = (Mark::default(), size_of::<Mark>() as u32);
    unsafe { texture.GetPrivateData(key, &mut size, Some((&raw mut mark).cast::<c_void>())) }.ok()?;
    Some(mark)
}

fn put_mark(texture: &ID3D11Texture2D, key: &GUID, mark: Mark) {
    // A texture left unmarked is only measured, or copied, again.
    let _ = unsafe { texture.SetPrivateData(key, size_of::<Mark>() as u32, Some((&raw const mark).cast::<c_void>())) };
}

fn measured(texture: &ID3D11Texture2D) -> Option<Mark> {
    marked(texture, &MEASURED)
}

fn set_mark(texture: &ID3D11Texture2D, mark: Mark) {
    put_mark(texture, &MEASURED, mark);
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
    let view = image_view(d, surface.image, surface.format, vk::ImageAspectFlags::COLOR, level, "image view")?;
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
        let sets = MAX_MEASURED + (ENTRIES + MAX_COLOUR_COPIES) as u32;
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
        let pipeline = |spv| compute_pipeline(d, layout, spv, None, "cut-out pipeline");
        let pipelines = [pipeline(CUTOUT_SHADER)?, pipeline(ALPHA_SHADER)?, pipeline(COLOUR_SHADER)?, pipeline(REJECT_SHADER)?];
        let counts = Buffer::new(d, memory, u64::from(MAX_MEASURED) * 4, vk::BufferUsageFlags::STORAGE_BUFFER, true)?;
        Ok(Cutouts {
            pipelines,
            layout,
            set_layout,
            pool,
            counts,
            queued: Vec::new(),
            measuring: Vec::new(),
            alphas: Table::new("alpha", "cut-out textures' draws are left out", ENTRIES, ENTRY_BYTES),
            memory: *memory,
            colours: Table::new("colour", "textures give the rays' hits no colour", COLOUR_ENTRIES, COLOUR_BYTES),
            colour_copies: Vec::new(),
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
    /// whose texture is not measured yet queues it, and stays for the GPU to
    /// judge ([`Draw::measuring`]), as a leaf if it can only be one.
    /// The first frame a cut-out texture leaves draws out, this logs how many
    /// and their index total, which shows a texture shared with large solid
    /// geometry.
    pub(super) fn classify(&mut self, d: &ash::Device, draws: &mut Vec<Draw>) {
        self.left_out = 0;
        self.frame += 1;
        // Cut-out textures not reported yet, with their draws and indices.
        let mut first: Vec<(ID3D11Texture2D, Mark, u32, u32)> = Vec::new();
        draws.retain_mut(|draw| {
            let Some((texture, reference)) = &draw.texture else {
                if draw.foliage {
                    draw.leaf = Some(SOLID_LEAF);
                }
                return draw.foliage || !draw.leaf_only;
            };
            if draw.foliage {
                draw.leaf = self.leaf(d, texture, measured(texture).unwrap_or(UNSEEN));
                self.left_out += u32::from(draw.leaf.is_none());
                return draw.leaf.is_some();
            }
            let Some(mark) = measured(texture).filter(|mark| mark.state != UNMEASURED) else {
                let queued = self.queued.iter().position(|m| m.texture.as_raw() == texture.as_raw());
                if queued.is_none() && self.queued.len() == MAX_MEASURED as usize {
                    return false;
                }
                if queued.is_none() && !self.queue(d, texture, *reference) {
                    return !draw.leaf_only;
                }
                draw.measuring = Some(queued.unwrap_or(self.queued.len() - 1) as u32);
                if draw.leaf_only {
                    draw.leaf = self.leaf(d, texture, measured(texture).unwrap_or(UNSEEN));
                }
                return !draw.leaf_only || draw.leaf.is_some();
            };
            if mark.state == SOLID {
                return !draw.leaf_only;
            }
            if draw.leafy {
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
            if cfg!(feature = "dev-keys") {
                let mut desc = D3D11_TEXTURE2D_DESC::default();
                unsafe { texture.GetDesc(&mut desc) };
                log(&format!("rt: cut-out texture {}x{} (format {}) leaves out {count} draws, {indices} indices", desc.Width, desc.Height, desc.Format.0));
            }
            // A leaf of the same texture, sorted after its first draw left out, may have given it an entry.
            set_mark(&texture, Mark { state: REPORTED, ..measured(&texture).unwrap_or(old) });
        }
    }

    /// Queues `texture` to be measured in this frame's command buffer; false
    /// for one that cannot be, which is taken as solid.
    fn queue(&mut self, d: &ash::Device, texture: &ID3D11Texture2D, reference: f32) -> bool {
        match level_view(d, texture, MEASURED_SIZE) {
            Ok((view, layout, width, height)) => {
                self.queued.push(Measuring { texture: texture.clone(), reference, view, layout, size: [width, height] });
                true
            }
            Err(e) => {
                static LOGGED: AtomicBool = AtomicBool::new(false);
                if !LOGGED.swap(true, Relaxed) {
                    log_warn(&format!("rt: a colour texture cannot be measured, taken as solid: {e}"));
                }
                // A grass shader's draw may have given it an entry, or found its alpha unreadable.
                let old = measured(texture).unwrap_or(Mark { state: SOLID, entry: NO_ENTRY, generation: 0 });
                set_mark(texture, Mark { state: SOLID, ..old });
                false
            }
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
        let (entry, generation) = if self.alphas.hold(old.entry, old.generation, self.frame) {
            (old.entry, old.generation)
        } else {
            let free = self.alphas.free(d, &self.memory, self.frame)?;
            let (view, layout) = match level_view(d, texture, ALPHA_SIZE) {
                Ok((view, layout, ..)) => (view, layout),
                Err(e) => {
                    log_warn(&format!("rt: a cut-out texture's alpha cannot be read, its draws are left out: {e}"));
                    set_mark(texture, Mark { entry: NEVER, ..old });
                    return None;
                }
            };
            let generation = self.alphas.give(free, self.frame);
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
        self.alphas.hold(leaf.entry, leaf.generation, self.frame).then(|| self.alphas.address(leaf.entry))?
    }

    /// Gives the colour textures and the normal maps of each of this frame's
    /// `draws` with the 88-byte vertex their entries of the colour table,
    /// while a pass colours its rays' hits. Called after [`Self::classify`],
    /// which starts the frame.
    pub(super) fn colours(&mut self, d: &ash::Device, draws: &mut [Draw]) {
        if !hits_shaded() {
            return;
        }
        for draw in draws.iter_mut().filter(|draw| draw.stride == LEAFY_STRIDE) {
            let first = draw.texture.as_ref().map(|(texture, _)| texture);
            let [second, normal, over] = draw.layers.each_ref().map(Option::as_ref);
            draw.colours = [first, second, normal, over].map(|texture| self.colour(d, texture?));
        }
    }

    /// The colour table entry of `texture`, for a draw of this frame. A
    /// texture without one takes the entry no draw has used for longest, as
    /// [`Self::leaf`] has it, unless this frame's copies are all taken; one
    /// the game renders into, or that cannot be read, never gets one.
    fn colour(&mut self, d: &ash::Device, texture: &ID3D11Texture2D) -> Option<Colour> {
        let old = marked(texture, &COLOURED).unwrap_or(Mark { state: 0, entry: NO_ENTRY, generation: 0 });
        if old.entry == NEVER {
            return None;
        }
        if self.colours.hold(old.entry, old.generation, self.frame) {
            return Some(Colour { entry: old.entry, generation: old.generation });
        }
        if self.colour_copies.len() >= MAX_COLOUR_COPIES {
            return None;
        }
        let mut desc = D3D11_TEXTURE2D_DESC::default();
        unsafe { texture.GetDesc(&mut desc) };
        if desc.BindFlags & D3D11_BIND_RENDER_TARGET.0 as u32 != 0 {
            put_mark(texture, &COLOURED, Mark { entry: NEVER, ..old });
            return None;
        }
        let free = self.colours.free(d, &self.memory, self.frame)?;
        let (view, layout) = match level_view(d, texture, COLOUR_SIZE) {
            Ok((view, layout, ..)) => (view, layout),
            Err(e) => {
                static LOGGED: AtomicBool = AtomicBool::new(false);
                if !LOGGED.swap(true, Relaxed) {
                    log_warn(&format!("rt: a texture's colour cannot be read, it gives the rays' hits none: {e}"));
                }
                put_mark(texture, &COLOURED, Mark { entry: NEVER, ..old });
                return None;
            }
        };
        let (entry, generation) = (free as u16, self.colours.give(free, self.frame));
        put_mark(texture, &COLOURED, Mark { entry, generation, ..old });
        self.colour_copies.push(Copying { texture: texture.clone(), view, layout, entry, size: [COLOUR_SIZE as u16; 2] });
        Some(Colour { entry, generation })
    }

    /// `colour`'s entry, for a record of this frame's scene, whose instance
    /// keeps the entry from other textures; [`NO_COLOUR`] for no texture, or
    /// one whose entry went to another while its draw was out of the scene.
    pub(super) fn colour_entry(&mut self, colour: &Option<Colour>) -> u16 {
        colour.filter(|c| self.colours.hold(c.entry, c.generation, self.frame)).map_or(NO_COLOUR, |c| c.entry)
    }

    /// For the test harness: the colour table's entries used by the last two
    /// frames, and the copies this frame queued.
    #[cfg(feature = "autotest")]
    pub(super) fn colour_counts(&self) -> [u32; 2] {
        let used = self.colours.entries.iter().filter(|e| e.generation != 0 && e.last_used + 1 >= self.frame).count();
        [used as u32, self.colour_copies.len() as u32]
    }

    /// The colour table's device address, 0 before it is made.
    pub(super) fn colour_table(&self) -> vk::DeviceAddress {
        self.colours.address(0).unwrap_or(0)
    }


    /// Records into `cmd` a count of each queued texture's see-through
    /// texels, the rejection of each of `unmeasured`, the address of an
    /// instance, its texture's counter and whether it is a leaf, that the
    /// count finds to be the other kind, and the copies of the queued alphas
    /// and colours into their entries.
    pub(super) fn record(&mut self, d: &ash::Device, cmd: vk::CommandBuffer, sampler: vk::Sampler, unmeasured: &[(vk::DeviceAddress, u32, bool)]) -> Res<()> {
        if self.queued.is_empty() && self.copying.is_empty() && self.colour_copies.is_empty() {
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
        self.measuring = std::mem::take(&mut self.queued);
        for (slot, m) in self.measuring.iter().enumerate() {
            bind(m.view, m.layout, Some(self.counts.buffer), &[(slot as u32).to_ne_bytes(), m.reference.to_ne_bytes()].concat())?;
            unsafe { d.cmd_dispatch(cmd, m.size[0].div_ceil(8), m.size[1].div_ceil(8), 1) };
        }
        if !unmeasured.is_empty() {
            // The counters stay bound from the last count. The top level's
            // build waits for these writes with all others.
            barrier(d, cmd, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::COMPUTE_SHADER);
            unsafe { d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipelines[3]) };
            for &(instance, slot, leaf) in unmeasured {
                let limit = self.measuring[slot as usize].limit() | u32::from(leaf) << 31;
                let push = [&instance.to_ne_bytes()[..], &slot.to_ne_bytes(), &limit.to_ne_bytes()].concat();
                unsafe {
                    d.cmd_push_constants(cmd, pipeline_layout, vk::ShaderStageFlags::COMPUTE, 0, &push);
                    d.cmd_dispatch(cmd, 1, 1, 1);
                }
            }
        }
        if !self.copying.is_empty() || !self.colour_copies.is_empty() {
            // After the passes that trace the last scene, which read the tables.
            let after = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_WRITE)];
            let (all, compute) = (vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::COMPUTE_SHADER);
            unsafe { d.cmd_pipeline_barrier(cmd, all, compute, vk::DependencyFlags::empty(), &after, &[], &[]) };
            // The alphas, four points to a word and so to an invocation, then the colours, one.
            let copies = [(1, std::mem::take(&mut self.copying), &self.alphas, 4), (2, std::mem::take(&mut self.colour_copies), &self.colours, 1)];
            for (pipeline, copies, table, points) in copies {
                unsafe { d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipelines[pipeline]) };
                for c in copies {
                    let [width, height] = c.size.map(u32::from);
                    // An entry is given, and its copy queued, only once the table is made.
                    if let Some(address) = table.address(c.entry) {
                        bind(c.view, c.layout, None, &[&address.to_ne_bytes()[..], &width.to_ne_bytes(), &height.to_ne_bytes()].concat())?;
                        unsafe { d.cmd_dispatch(cmd, width.div_ceil(points).div_ceil(8), height.div_ceil(8), 1) };
                    }
                    self.copied.push((c.texture, c.view));
                }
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

    /// Frees the counters, the tables and the views of the textures being
    /// measured and copied; the GPU must be done with them.
    pub(super) unsafe fn release(self, d: &ash::Device) {
        let copying = self.copying.iter().chain(&self.colour_copies).map(|c| c.view);
        let views = self.measuring.iter().chain(&self.queued).map(|m| m.view).chain(copying).chain(self.copied.iter().map(|c| c.1));
        for view in views {
            unsafe { d.destroy_image_view(view, None) };
        }
        unsafe {
            self.counts.destroy(d);
            for table in [self.alphas.buffer, self.colours.buffer].into_iter().flatten() {
                table.destroy(d);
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
            let state = if cut > m.limit() { CUT_OUT } else { SOLID };
            // A grass shader's draw may have given it an entry since.
            let old = measured(&m.texture).unwrap_or(Mark { state, entry: NO_ENTRY, generation: 0 });
            set_mark(&m.texture, Mark { state, ..old });
            if cfg!(feature = "dev-keys") && state == CUT_OUT {
                let mut desc = D3D11_TEXTURE2D_DESC::default();
                unsafe { m.texture.GetDesc(&mut desc) };
                let share = cut as f32 / (m.size[0] * m.size[1]) as f32;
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
