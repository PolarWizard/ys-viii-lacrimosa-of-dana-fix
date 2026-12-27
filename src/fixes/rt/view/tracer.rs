//! The traced scene on the GPU: the meshes' bottom levels, the top level
//! built each frame from the kept instances, and the debug view's pass over
//! it.

use std::collections::{HashMap, HashSet};
use std::collections::hash_map::Entry;
use std::ffi::c_void;
use std::mem::offset_of;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
#[cfg(feature = "autotest")]
use std::sync::{LazyLock, Mutex};
use std::time::{Duration, Instant};

use ash::vk;
use range_alloc::RangeAllocator;
use windows::Win32::Graphics::Direct3D11::{
    D3D11_BIND_SHADER_RESOURCE, D3D11_BIND_UNORDERED_ACCESS, D3D11_BUFFER_DESC, D3D11_TEXTURE2D_DESC, D3D11_USAGE_DEFAULT, ID3D11Buffer,
    ID3D11Device, ID3D11Texture2D,
};
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};
use windows::core::{HRESULT, IUnknown, IUnknown_Vtbl, Interface, interface};

use super::super::gpu::{self, Buffer, Plain, Res, TopLevel, bytes, bytes_of, compute_pipeline, err, image_view, wait};
use super::super::timing::{self, Timing};
use super::super::{Interop, Lent};
use super::capture::{self, CASTERS, Draw, FrameSource, GROUPS, Instance, LEAFY_STRIDE, Material, MeshKey};
use super::math::{flips_facing, instance_transform, invert, multiply, near, outside, wide};
#[cfg(feature = "autotest")]
use super::{LAST_GROUPED, LAST_INSTANCES, LAST_KEPT, LAST_LATE, LAST_LEAVES, LAST_POOL, TEST_NO_KEPT};
use super::{MAP_CHANGED, Pass, cutout, hits_shaded, lean, shadow, skin, water};
use crate::utils::{lock, log, log_error, log_warn, read};

const VIEW_SHADER: &[u8] = include_bytes!("../shaders/view.spv");

/// DXVK's Vulkan handles behind a D3D11 buffer and behind a D3D11 texture,
/// with their methods in vtable order.
#[interface("0493ad63-b9db-40d6-a5fa-33629de9d66b")]
unsafe trait IDXGIVkInteropBuffer: IUnknown {
    fn get_device(&self, device: *mut *mut c_void) -> HRESULT;
    fn get_vulkan_buffer_info(
        &self,
        address: *mut vk::DeviceAddress,
        buffer: *mut vk::Buffer,
        offset: *mut vk::DeviceSize,
        info: *mut vk::BufferCreateInfo<'static>,
    ) -> HRESULT;
}

#[interface("5546cf8c-77e7-4341-b05d-8d4d5000e77d")]
unsafe trait IDXGIVkInteropSurface: IUnknown {
    fn get_device(&self, device: *mut *mut c_void) -> HRESULT;
    fn get_vulkan_image_info(&self, image: *mut vk::Image, layout: *mut vk::ImageLayout, info: *mut vk::ImageCreateInfo<'static>) -> HRESULT;
}

/// The most instances one frame's scene holds, drawn and kept.
pub(super) const MAX_INSTANCES: u32 = 16384;

/// How long the camera may move, after the game last drew an instance, before
/// the instance leaves the scene: while the camera holds still nothing kept
/// is seen again, so a still camera ages nothing.
const KEEP_MOVING: Duration = Duration::from_secs(60);
/// A camera move between traced frames longer than this, in meters, empties
/// the kept instances, as the game has moved to another place.
const CUT_DISTANCE: f64 = 50.0;
/// A pause in the traced frames longer than this counts as a camera cut, but
/// keeps the instances: an open menu pauses them too and moves nothing, and
/// what is off screen is not drawn again until the camera turns to it. Longer
/// than the hitches of shader compiles and autosaves.
const CUT_GAP: Duration = Duration::from_secs(2);

/// The most group-object instances one frame's scene holds, the nearest the
/// eye: each costs the sun's rays and the top level's build.
const MAX_GROUPED: usize = 4096;
/// How many frames after it last moved a mesh is still a mover: more than lie
/// between two of the game's steps, in which nothing moves.
const MOVER_FRAMES: u32 = 120;
/// How far a mover may go in a frame, in metres, and still be told for the
/// same mesh when that is more than [`near`] allows: a sword in a dodge or a
/// skill at 30 FPS goes further than half its length.
const MOVER_STEP: f64 = 2.5;
/// The most movers one frame's scene marks as such, those nearest the eye;
/// the rest stay static.
pub(super) const MAX_MOVERS: usize = 64;
/// The scene's instance mask bits: the static meshes, the skinned meshes'
/// instance with the movers, and the leaves. A ray that tests leaves adds
/// their bit. A static mesh or leaf that stands where the frame before's
/// scene held none of its mesh has the last bit as well, for the point
/// lights' rays that were open there.
const STATIC_MASK: u8 = 0x01;
pub(super) const SKINNED_MASK: u8 = 0x02;
const LEAF_MASK: u8 = 0x04;
pub(super) const NEW_MASK: u8 = 0x08;
/// How far left an instance's bits are repeated while it stops the sun's rays.
pub(super) const SUN_SHIFT: u8 = 4;
/// The custom index bit of the skinned meshes' instance, by which a hit on it
/// is told; static meshes' indices stay far below it.
pub(super) const SKINNED_INDEX: u32 = 0x80_0000;
/// For the test harness: the instances dropped as undrawn in view, and the
/// frame that dropped each.
#[cfg(feature = "autotest")]
static TEST_HIDDEN: LazyLock<Mutex<HashMap<Instance, u32>>> = LazyLock::new(Default::default);

/// How many references a COM object has: `Release` returns the count left
/// after the `AddRef` before it.
unsafe fn references(object: &ID3D11Buffer) -> u32 {
    let (this, unknown) = (object.as_raw(), <&IUnknown>::from(object).vtable());
    unsafe {
        (unknown.AddRef)(this);
        (unknown.Release)(this)
    }
}

/// DXVK's Vulkan buffer and offset behind a D3D11 buffer.
pub(super) unsafe fn vulkan_buffer(buffer: &ID3D11Buffer) -> Option<(vk::Buffer, u64)> {
    let interop = buffer.cast::<IDXGIVkInteropBuffer>().ok()?;
    let (mut address, mut handle, mut offset, mut info) = (0, vk::Buffer::null(), 0, vk::BufferCreateInfo::default());
    let got = unsafe { interop.get_vulkan_buffer_info(&mut address, &mut handle, &mut offset, &mut info) };
    got.is_ok().then_some((handle, offset))
}

/// Waits for the water's and the point lights' passes, which trace the top
/// level built last and so the bottom levels it holds, and the shadow
/// mask's, which read the point lights' mask.
pub(super) fn settle_tracing(d: &ash::Device) -> Res<()> {
    water::settle(d)?;
    super::point::settle_all()?;
    shadow::settle_all()
}

pub(super) struct Mesh {
    /// Its water instances' custom index, and the test harness's name for
    /// it: how many meshes the cache held when this one entered it, so two
    /// meshes can share one once others were evicted. Below
    /// [`SKINNED_INDEX`], the bit that tells the skinned
    /// instance's hits.
    pub(super) index: u32,
    structure: vk::AccelerationStructureKHR,
    /// The block its bottom level is in, and the bytes of it the bottom
    /// level takes.
    block: usize,
    range: Range<u64>,
    pub(super) address: vk::DeviceAddress,
    /// The least and greatest corners of its vertices, once read back.
    pub(super) bounds: Option<[f32; 6]>,
    /// Its vertex and index buffers, held so their addresses, the cache's
    /// key, cannot pass to new buffers while the mesh is cached.
    pub(super) buffers: [ID3D11Buffer; 2],
    /// Its vertices and indices, kept in device memory once it is drawn
    /// as a leaf or while a pass reads the surface at its rays' hits: the
    /// block of [`Tracer::leaf_blocks`] and the range of it that hold the
    /// copy, and their device addresses.
    pub(super) copy: Option<(usize, Range<u64>, vk::DeviceAddress, vk::DeviceAddress)>,
}

/// What a ray reads at a static or leaf instance, whose custom index is its
/// record's place in the scene's records. `Leaf` in `leaf.glsl` holds the
/// same layout.
#[repr(C)]
#[derive(Clone, Copy, PartialEq)]
pub(super) struct Record {
    /// The device addresses of the mesh's kept vertices and indices; 0
    /// where the mesh has no copy.
    pub(super) vertices: vk::DeviceAddress,
    indices: vk::DeviceAddress,
    /// A leaf's texture's alpha, and the alpha grid's width and height;
    /// 0 for a static mesh.
    alpha: vk::DeviceAddress,
    size: [u16; 2],
    /// Whether the game culls the draw's back faces.
    one_sided: u32,
    /// The surface's colour textures, the first and the second layer's, as
    /// places in a table of them; 0xffff is none.
    colours: [u16; 2],
    /// The draw's tint times its light's colour, three bytes of
    /// [`TINT_ONE`] to 1, and its alpha, a byte of 0 to 1.
    tint: u32,
    /// Bytes 0 to 2: the colour its shadows keep, 0 to 1 each. Byte 3:
    /// what shades it, 0 for nothing.
    shade: u32,
    /// Bits 0 to 15: the exponent of the light's falloff across the
    /// surface, times 256. Bits 16 to 23: how the colour textures repeat.
    /// Bits 24 to 31: how bright its highlight is, a byte of 0 to 1.
    bits: u32,
    /// What the draw adds to the vertices' second colour or to their
    /// texture coordinates.
    add: [f32; 4],
    /// Bytes 0 to 2: the colour of the light the surface's rim catches, 0
    /// to 1 each. Byte 3: the exponent of its highlight.
    rim: u32,
    /// Bits 0 to 5: the exponent of how far the rim's light reaches in,
    /// times 4. Bits 6 to 9: the share of the highlight a shadow leaves,
    /// times 15. Then the normal maps' places in the table of the colour
    /// textures, eleven bits each; [`NO_GLEAM`] is none.
    gloss: u32,
}

// SAFETY: the fields fill its 72 bytes.
unsafe impl Plain for Record {}

impl Record {
    /// The record of a static mesh with its kept `vertices` and `indices`,
    /// 0 for none: no textures, a tint of 1 and a white shadow colour,
    /// nothing that shades it, the exponent 2, nothing added, no rim light.
    fn solid(vertices: vk::DeviceAddress, indices: vk::DeviceAddress, one_sided: bool) -> Self {
        Self {
            vertices,
            indices,
            alpha: 0,
            size: [0; 2],
            one_sided: u32::from(one_sided),
            colours: [0xffff; 2],
            tint: 0xff00_0000 | (TINT_ONE * 0x01_0101),
            shade: 0x00ff_ffff,
            bits: 0x200,
            add: [0.0; 4],
            rim: 0,
            gloss: 4 | NO_GLEAM << 10 | NO_GLEAM << 21,
        }
    }

    /// The record of a leaf whose texture's alpha is the grid at `alpha`,
    /// of `size` points.
    fn leaf(vertices: vk::DeviceAddress, indices: vk::DeviceAddress, one_sided: bool, alpha: vk::DeviceAddress, size: [u16; 2]) -> Self {
        Self { alpha, size, ..Self::solid(vertices, indices, one_sided) }
    }

    /// Sets what shades the surface, from its draw's material: the tint
    /// with the light's colour in it, which the game's formula only ever
    /// multiplies it by, and which lies above 1 on some maps.
    fn shade_by(&mut self, m: &Material) {
        let part = |x: f32, most: f32, one: f32| (x.clamp(0.0, most) * one).round() as u32;
        let tint = |i: usize| part(m.tint[i] * m.light[i], 255.0 / TINT_ONE as f32, TINT_ONE as f32) << (8 * i);
        let shade_of = |c: &[f32]| (0..3).map(|i| part(c[i], 1.0, 255.0) << (8 * i)).sum::<u32>();
        self.tint = part(m.tint[3], 1.0, 255.0) << 24 | tint(0) | tint(1) | tint(2);
        self.shade = u32::from(m.family) << 24 | shade_of(&m.shade);
        let bright = 0.299 * m.spec[0] + 0.587 * m.spec[1] + 0.114 * m.spec[2];
        self.bits = self.bits & 0xff_0000 | part(m.k, 255.0, 256.0) | part(bright, 1.0, 255.0) << 24;
        self.add = m.add;
        self.rim = shade_of(&m.rim) | part(m.spec[3], 255.0, 1.0) << 24;
        self.gloss = self.gloss & !0x3ff | part(m.rim[3], 15.75, 4.0) | part(m.spec_kept, 1.0, 15.0) << 6;
    }
}

/// The byte that holds a tint of 1 in a record.
const TINT_ONE: u32 = 128;
/// In a record's `gloss`, in place of an entry: no normal map.
const NO_GLEAM: u32 = 0x7ff;

/// The number after the first `key` in a shader's source, hexadecimal after
/// `0x` and else decimal, so a constant both sides hold is compared when
/// the crate is built.
pub(super) const fn glsl_uint(source: &str, key: &str) -> u32 {
    let (source, key) = (source.as_bytes(), key.as_bytes());
    let mut at = 0;
    'find: while at + key.len() <= source.len() {
        let mut i = 0;
        while i < key.len() {
            if source[at + i] != key[i] {
                at += 1;
                continue 'find;
            }
            i += 1;
        }
        at += key.len();
        let hex = at + 1 < source.len() && source[at] == b'0' && source[at + 1] == b'x';
        if hex {
            at += 2;
        }
        let mut value = 0;
        while at < source.len() {
            let digit = match source[at] {
                c @ b'0'..=b'9' => c - b'0',
                c @ b'a'..=b'f' if hex => c - b'a' + 10,
                _ => break,
            };
            value = value * if hex { 16 } else { 10 } + digit as u32;
            at += 1;
        }
        return value;
    }
    panic!("the shader's source does not hold the constant");
}

// The shaders read these by fixed offsets: `leaf.glsl`'s `Leaf`; the debug
// view's push constants; and the 64-byte instances the instance buffers are
// sized by. They hold the instance masks and the skinned index bit under
// their own names.
const _: () = {
    assert!(size_of::<Record>() == 72 && offset_of!(Record, alpha) == 16 && offset_of!(Record, size) == 24 && offset_of!(Record, one_sided) == 28);
    assert!(offset_of!(Record, colours) == 32 && offset_of!(Record, tint) == 36 && offset_of!(Record, shade) == 40);
    assert!(offset_of!(Record, bits) == 44 && offset_of!(Record, add) == 48 && offset_of!(Record, rim) == 64 && offset_of!(Record, gloss) == 68);
    assert!(offset_of!(Params, records) == 64 && offset_of!(Params, shading) == 72 && offset_of!(Params, show) == 80 && size_of::<Params>() == 84);
    assert!(offset_of!(Shading, fog) == 32 && offset_of!(Shading, height) == 128 && offset_of!(Shading, colours) == 144);
    assert!(offset_of!(Shading, light_count) == 152 && offset_of!(Shading, lights) == 160);
    assert!(offset_of!(Shading, to_shadow) == 2208 && offset_of!(Shading, has_map) == 2272 && offset_of!(Shading, volumes) == 2288 && size_of::<Shading>() == 5360);
    let leaf = include_str!("../shaders/leaf.glsl");
    assert!(glsl_uint(leaf, "TINT_ONE = ") == TINT_ONE && glsl_uint(leaf, "NO_GLEAM = ") == NO_GLEAM);
    assert!(glsl_uint(leaf, "FAMILY_SHIFT = ") == 24 && glsl_uint(leaf, "FAMILY_MASK = ") == 15);
    assert!(glsl_uint(leaf, "UNSHADOWED = ") == (capture::UNSHADOWED as u32) << 24 && glsl_uint(leaf, "SCROLLS = ") == (capture::SCROLLS as u32) << 24);
    assert!(capture::PS_FAMILIES.len() <= 15 && glsl_uint(leaf, "FAMILY_BASIC = ") == 1 && capture::PS_FAMILIES[0][0] == b'0');
    let colour = include_str!("../shaders/colour.glsl");
    assert!(glsl_uint(colour, "COLOUR_SIZE = ") == cutout::COLOUR_SIZE && glsl_uint(colour, "NO_COLOUR = ") == cutout::NO_COLOUR as u32);
    assert!(size_of::<vk::AccelerationStructureInstanceKHR>() == 64);
    let common = include_str!("../shaders/common.glsl");
    assert!(glsl_uint(common, "STATIC_INSTANCES = ") == STATIC_MASK as u32 && glsl_uint(common, "SKINNED_INSTANCES = ") == SKINNED_MASK as u32);
    assert!(glsl_uint(common, "LEAF_INSTANCES = ") == LEAF_MASK as u32 && glsl_uint(common, "SKINNED_INDEX = ") == SKINNED_INDEX);
    assert!(glsl_uint(common, "SUN_SHIFT = ") == SUN_SHIFT as u32);
};

/// A mesh seen for the first time this frame, on its way into the cache.
struct Fresh {
    key: MeshKey,
    buffers: [ID3D11Buffer; 2],
    stride: u32,
    copies: [(vk::Buffer, vk::BufferCopy); 2],
    vertices: u64,
    structure: vk::AccelerationStructureKHR,
    block: usize,
    range: Range<u64>,
    address: vk::DeviceAddress,
    scratch_at: u64,
}

impl Fresh {
    /// Its triangles, in the build input at the device address `input`.
    fn geometry(&self, input: vk::DeviceAddress) -> vk::AccelerationStructureGeometryKHR<'static> {
        let triangles = vk::AccelerationStructureGeometryTrianglesDataKHR::default()
            .vertex_format(vk::Format::R32G32B32_SFLOAT)
            .vertex_data(vk::DeviceOrHostAddressConstKHR { device_address: input + self.copies[0].1.dst_offset })
            .vertex_stride(u64::from(self.stride))
            .max_vertex(self.vertices.saturating_sub(1) as u32)
            .index_type(vk::IndexType::UINT32)
            .index_data(vk::DeviceOrHostAddressConstKHR { device_address: input + self.copies[1].1.dst_offset });
        vk::AccelerationStructureGeometryKHR::default()
            .geometry_type(vk::GeometryTypeKHR::TRIANGLES)
            .geometry(vk::AccelerationStructureGeometryDataKHR { triangles })
            .flags(vk::GeometryFlagsKHR::OPAQUE)
    }
}

/// The build of a mesh's bottom level from `geometry`.
fn bottom_level<'a>(geometry: &'a vk::AccelerationStructureGeometryKHR<'a>) -> vk::AccelerationStructureBuildGeometryInfoKHR<'a> {
    vk::AccelerationStructureBuildGeometryInfoKHR::default()
        .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL)
        .flags(vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE | vk::BuildAccelerationStructureFlagsKHR::ALLOW_DATA_ACCESS)
        .geometries(std::slice::from_ref(geometry))
}

/// DXVK's Vulkan image behind a D3D11 texture, through its
/// `IDXGIVkInteropSurface`, released when dropped.
pub(super) struct Surface {
    this: IDXGIVkInteropSurface,
    pub(super) image: vk::Image,
    pub(super) layout: vk::ImageLayout,
    pub(super) usage: vk::ImageUsageFlags,
    pub(super) format: vk::Format,
}

impl Surface {
    pub(super) unsafe fn of(texture: &ID3D11Texture2D) -> Res<Self> {
        let this = texture.cast::<IDXGIVkInteropSurface>().map_err(|e| format!("no DXVK surface: {e}"))?;
        let mut surface = Surface {
            this,
            image: vk::Image::null(),
            layout: vk::ImageLayout::UNDEFINED,
            usage: vk::ImageUsageFlags::empty(),
            format: vk::Format::UNDEFINED,
        };
        let mut info = vk::ImageCreateInfo::default();
        unsafe { surface.this.get_vulkan_image_info(&mut surface.image, &mut surface.layout, &mut info) }
            .ok()
            .map_err(|e| format!("GetVulkanImageInfo: {e}"))?;
        surface.usage = info.usage;
        surface.format = info.format;
        Ok(surface)
    }

    /// The image as a pass of ours borrows it from DXVK.
    pub(super) fn lent(&self) -> Lent {
        Lent { surface: self.this.as_raw() as usize, image: self.image, aspects: self.aspects(), layout: self.layout }
    }

    /// The layout a pass of ours samples the image in, and the image as the
    /// pass borrows it, if that takes a layout change. A layout of DXVK's
    /// that shaders read is kept: moving the game's shadow map to GENERAL and
    /// back takes an AMD integrated GPU 8 ms. An image left out of the borrowed
    /// ones is in its layout all the same, as the settling of any other
    /// restores all of DXVK's; the pass's own barriers, whose reach is the
    /// whole queue, order its reads after the writes submitted before them and
    /// before the later ones.
    pub(super) fn sampled(&self) -> (vk::ImageLayout, Option<Lent>) {
        use vk::ImageLayout as L;
        if [L::DEPTH_STENCIL_READ_ONLY_OPTIMAL, L::SHADER_READ_ONLY_OPTIMAL, L::GENERAL].contains(&self.layout) {
            (self.layout, None)
        } else {
            (L::GENERAL, Some(self.lent()))
        }
    }

    /// The image's aspects, for layout changes.
    pub(super) fn aspects(&self) -> vk::ImageAspectFlags {
        use vk::Format as F;
        match self.format {
            F::D16_UNORM | F::X8_D24_UNORM_PACK32 | F::D32_SFLOAT => vk::ImageAspectFlags::DEPTH,
            F::D16_UNORM_S8_UINT | F::D24_UNORM_S8_UINT | F::D32_SFLOAT_S8_UINT => vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL,
            _ => vk::ImageAspectFlags::COLOR,
        }
    }
}

/// A D3D11 texture the compute shaders use through DXVK's Vulkan image.
pub(super) struct Image {
    pub(super) texture: ID3D11Texture2D,
    pub(super) surface: Surface,
    pub(super) view: vk::ImageView,
}

impl Image {
    /// A new texture of `width` x `height` that shaders write through its
    /// Vulkan image, viewed as `vk_format`.
    pub(super) fn new(d: &ash::Device, device: &ID3D11Device, width: u32, height: u32, format: DXGI_FORMAT, vk_format: vk::Format) -> Res<Self> {
        let desc = D3D11_TEXTURE2D_DESC {
            Width: width,
            Height: height,
            MipLevels: 1,
            ArraySize: 1,
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Usage: D3D11_USAGE_DEFAULT,
            BindFlags: (D3D11_BIND_UNORDERED_ACCESS.0 | D3D11_BIND_SHADER_RESOURCE.0) as u32,
            ..Default::default()
        };
        let mut texture = None;
        unsafe { device.CreateTexture2D(&desc, None, Some(&mut texture)) }.map_err(|e| format!("CreateTexture2D: {e}"))?;
        let texture = texture.ok_or_else(|| "CreateTexture2D gave no texture".to_string())?;
        let surface = unsafe { Surface::of(&texture) }?;
        if !surface.usage.contains(vk::ImageUsageFlags::STORAGE) {
            return Err(format!("the {width}x{height} image made for the shaders cannot be written by one"));
        }
        let view = image_view(d, surface.image, vk_format, vk::ImageAspectFlags::COLOR, 0, "image view")?;
        Ok(Image { texture, surface, view })
    }
}

/// The traced image: the colour written over the target.
pub(super) struct Output {
    pub(super) colour: Image,
    pub(super) width: u32,
    pub(super) height: u32,
}

/// Bottom levels live in 64 MB blocks, and the kept vertices and indices, of
/// leaves and of the meshes whose hits are shaded, in 16 MB blocks, of one
/// buffer each. Each takes the smallest free range of a block that fits it,
/// and its range is free again once it is
/// destroyed, joined to any free neighbour. A mesh the game keeps across map
/// loads then holds only its own bytes, and a map's bottom levels reuse the
/// ranges of maps unloaded before it. Those of the map it replaces are
/// destroyed one traced frame after it is built, so at a map change a block
/// holds both. The last blocks are freed once nothing is left in them, so
/// the blocks a large map needed do not stay for the smaller ones after it.
pub(super) struct Block {
    pub(super) buffer: Buffer,
    pub(super) free: RangeAllocator<u64>,
}

/// A bottom level to destroy, with its block and range, and its mesh's leaf
/// block and range.
pub(super) type Dead = (vk::AccelerationStructureKHR, usize, Range<u64>, Option<(usize, Range<u64>)>);

/// Room for `size` bytes in `blocks`, whose buffers are made for `usage`
/// with at least `least` bytes, a new one only if `grow`: the block and the
/// range of it. Every range's length is a nonzero multiple of 256 and every
/// block starts at 0, so every offset is aligned as a bottom level's must be.
pub(super) fn room(
    blocks: &mut Vec<Block>,
    d: &ash::Device,
    memory: &vk::PhysicalDeviceMemoryProperties,
    size: u64,
    usage: vk::BufferUsageFlags,
    least: u64,
    grow: bool,
) -> Res<(usize, Range<u64>)> {
    let size = size.max(1).next_multiple_of(256);
    for (i, block) in blocks.iter_mut().enumerate() {
        if let Ok(range) = block.free.allocate_range(size) {
            return Ok((i, range));
        }
    }
    if !grow {
        return Err("no room in the blocks".into());
    }
    let block_size = size.max(least);
    let buffer = Buffer::new(d, memory, block_size, usage, false)?;
    let mut free = RangeAllocator::new(0..block_size);
    let range = free.allocate_range(size).expect("a new block holds its first range");
    blocks.push(Block { buffer, free });
    Ok((blocks.len() - 1, range))
}

/// Notes, once, that the GPU refused the memory for a new mesh or for the
/// copy of its vertices.
pub(super) fn log_starved(e: &str) {
    static LOGGED: AtomicBool = AtomicBool::new(false);
    if !LOGGED.swap(true, Relaxed) {
        log_warn(&format!("rt: no memory for a new mesh or its vertices ({e}); until there is, shadows and reflections may lack some"));
    }
}

pub(super) struct Tracer {
    pub(super) device: ash::Device,
    pub(super) accel: ash::khr::acceleration_structure::Device,
    pub(super) memory: vk::PhysicalDeviceMemoryProperties,
    pub(super) meshes: HashMap<MeshKey, Mesh>,
    /// The instances traced, with the frame each was last drawn in,
    /// [`Tracer::moving`] then and the frame it came in: the frame's draws
    /// and the ones drawn before that are not known to be gone, so meshes
    /// the game culls outside the view still block rays.
    pub(super) kept: HashMap<Instance, (Draw, u32, Duration, u32)>,
    /// The rigid meshes a frame drew close by the pose the frame before had
    /// them at, such as a sheathed or drawn weapon, with the last such frame,
    /// or the last whose shadow pass moved one.
    pub(super) movers: HashMap<MeshKey, u32>,
    /// The last traced frame's number.
    frame: u32,
    /// The movers' instances in the last traced scene, each with its mesh's
    /// bounds.
    movable: Vec<(Instance, vk::AccelerationStructureInstanceKHR, [f32; 6])>,
    /// Whether the last traced scene holds an instance with [`NEW_MASK`].
    pub(super) came: bool,
    /// The meshes built by the frame in flight, whose bounds are read from
    /// its build input once it is done: mesh, host address of the first
    /// vertex, stride and vertex count.
    pending: Vec<(MeshKey, usize, u32, u64)>,
    /// How many times evicted meshes' bottom levels were destroyed: a top
    /// level built before the last time may hold one of them.
    pub(super) buried: u32,
    /// The camera's view matrix at the last traced frame, and when.
    pub(super) camera: Option<([f32; 16], Instant)>,
    /// The last traced frame's projection, the main pass's.
    pub(super) projection: [f32; 16],
    /// How long the camera has moved over the traced frames.
    moving: Duration,
    /// How many camera cuts the traced frames have seen.
    pub(super) cuts: u32,
    /// How many of those moved the camera to another place or map, not a mere
    /// pause as an open menu is.
    pub(super) places: u32,
    blocks: Vec<Block>,
    /// The blocks of the meshes' kept vertices and indices.
    leaf_blocks: Vec<Block>,
    /// When the GPU last refused the memory for a mesh seen for the first
    /// time. Such a mesh is left out of the scene and built at a later
    /// draw; none is tried for a second after a refusal, as each try
    /// allocates the frame's whole build input first.
    starved: Option<Instant>,
    /// When it last refused a block for the kept vertices, tried again
    /// after a second too. It holds up no mesh.
    copies_starved: Option<Instant>,
    /// The scene's records, in device memory, what it holds, and per
    /// record its mesh's [`Mesh::index`].
    pub(super) records: Buffer,
    pub(super) recorded: Vec<Record>,
    pub(super) placed_meshes: Vec<u32>,
    /// The shading block, in device memory, what it holds, the source it is
    /// from, with the last fog a frame gave, and the camera cuts seen when
    /// that source was taken.
    shading: Buffer,
    shaded: Option<Shading>,
    source: Option<FrameSource>,
    fog_cuts: u32,
    /// The sun's shadow map the frame's receivers read and its shadow
    /// matrix, while the hits are shaded.
    pub(super) sun_map: Option<(ID3D11Texture2D, [f32; 16])>,
    /// The bottom levels of the meshes evicted, with their block and range
    /// and their leaf block and range, destroyed at the next traced frame,
    /// after its wait for the last one: work submitted before that frame's
    /// may still reach them.
    pub(super) dead: Vec<Dead>,
    /// Whether `dead` holds bottom levels evicted on an untraced frame. The
    /// top level, not built again then, still holds them, and the water's
    /// passes since may still trace it.
    pub(super) dead_untraced: bool,
    pub(super) tlas: TopLevel,
    instances: Buffer,
    set: vk::DescriptorSet,
    layout: vk::PipelineLayout,
    /// The debug view's, null in builds without developer keys.
    pipeline: vk::Pipeline,
    pub(super) sampler: vk::Sampler,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    in_flight: bool,
    temp: Vec<Buffer>,
    /// The frame's views of D3D11 images, which can be freed after it.
    views: Vec<vk::ImageView>,
    /// The game's textures the frame in flight reads and writes, let go
    /// once it is done. DXVK frees a texture's image once the game has
    /// released it and DXVK's own work with it is done, and does not see
    /// this work.
    held: Vec<ID3D11Texture2D>,
    pub(super) output: Option<Output>,
    pub(super) cutouts: cutout::Cutouts,
    pub(super) timing: Option<Timing>,
    pub(super) skins: skin::Skins,
    leans: lean::Leans,
    /// For the test harness: the light census pass (`lights.comp`), made when
    /// first asked for.
    #[cfg(feature = "autotest")]
    lights: Option<super::lights::Lights>,
    /// For the test harness: the hit shading's check, made when first asked for.
    #[cfg(feature = "autotest")]
    hitcheck: Option<super::hitcheck::HitCheck>,
}

/// The debug view's push constants, `Params` in `view.comp`.
#[repr(C)]
#[derive(Clone, Copy)]
struct Params {
    /// The projection's inverse, worked out in f64.
    unproject: [f32; 16],
    /// The device address of the scene's records.
    records: [u32; 2],
    /// The shading block's device address.
    shading: [u32; 2],
    /// What the view paints ([`super::hits_view`]).
    show: u32,
}

// SAFETY: 21 four-byte values in its 84 bytes, as asserted above.
unsafe impl Plain for Params {}

/// What the frame's passes need to colour their rays' hits, one block for
/// them all, `Shading` in `hit.glsl`: the game's light and fog, in the
/// scene's view space, the colour table's device address, 0 for none, and
/// the point lights and fog volumes. `lightvec` is the direction to the
/// light, whose colour each record's tint holds for its own draw, then 1
/// once a frame gave one.
#[repr(C)]
#[derive(Clone, Copy, PartialEq)]
struct Shading {
    lightvec: [f32; 4],
    sun: [f32; 4],
    fog: [[f32; 4]; 6],
    height: [f32; 4],
    colours: [u32; 2],
    light_count: u32,
    has_fog: u32,
    lights: [[f32; 4]; 128],
    /// The scene's space to the sun's shadow map's, and whether it is set
    /// for the frame's map.
    to_shadow: [f32; 16],
    has_map: u32,
    volume_count: u32,
    pad: [u32; 2],
    volumes: [[f32; 4]; 192],
}

// SAFETY: 1340 four-byte values in its 5360 bytes.
unsafe impl Plain for Shading {}

impl Shading {
    /// Sets all but the colour table from `source`, moved into the view
    /// space of `view`, the scene's, and from the shadow matrix `map` of the
    /// frame's shadow map, if it has one.
    ///
    /// The game's matrices are row-vector, so a point of the source's view
    /// space goes through that view's inverse and then `view`, and a point
    /// of the scene's has its world height in the third column of `view`'s
    /// inverse. The sun's direction is the one the point lights' pass
    /// traces its sun along: that shadow matrix's, else the one of the
    /// frame's first receiver.
    fn light(&mut self, source: &FrameSource, view: &[f32; 16], map: Option<&[f32; 16]>) {
        let scene = view.map(f64::from);
        let (Some(to_world), Some(from_source)) = (invert(&scene), invert(&source.view.map(f64::from))) else { return };
        let to_scene = multiply(&from_source, &scene);
        let moved = |p: &[f32], w: f64, m: &[f64; 16]| -> [f32; 3] {
            std::array::from_fn(|j| ((0..3).map(|i| f64::from(p[i]) * m[i * 4 + j]).sum::<f64>() + w * m[12 + j]) as f32)
        };
        let sun = map.copied().or_else(shadow::frame_shadow).and_then(|shadow| shadow::toward_sun(&shadow, view));
        let lightvecs = [source.lightvec[0].map(|l| moved(&l, 0.0, &to_scene)), source.lightvec[1].map(|l| moved(&l, 0.0, &scene))];
        // A zero vector is no direction: normalized, it is not a number.
        let toward = [lightvecs[0], lightvecs[1], sun.map(|s| s.0)].into_iter().flatten().find(|v| v.iter().map(|x| x * x).sum::<f32>() > 0.0);
        let [x, y, z] = toward.unwrap_or_default();
        // Without a direction to the light the block is not filled.
        self.lightvec = [x, y, z, f32::from(toward.is_some())];
        self.sun = sun.map_or([0.0; 4], |(d, tangent)| [d[0], d[1], d[2], tangent]);
        self.has_fog = u32::from(source.fog.is_some());
        if let Some(fog) = &source.fog {
            self.fog = std::array::from_fn(|i| std::array::from_fn(|j| fog[i * 4 + j]));
            self.volume_count = source.volumes.len() as u32;
            for (at, v) in self.volumes.as_chunks_mut::<3>().0.iter_mut().zip(&source.volumes) {
                let [x, y, z] = moved(&v[8..11], 1.0, &scene);
                *at = [[v[0], v[1], v[2], v[3]], [v[4], v[5], v[6], v[7]], [x, y, z, 0.0]];
            }
        }
        if let Some(shadow) = map {
            self.to_shadow = multiply(&to_world, &wide(shadow)).map(|x| x as f32);
            self.has_map = 1;
        }
        self.height = [2, 6, 10, 14].map(|i| to_world[i] as f32);
        self.light_count = source.lights.len() as u32;
        for (i, l) in source.lights.iter().enumerate() {
            let [x, y, z] = moved(l, 1.0, &to_scene);
            self.lights[2 * i] = [x, y, z, l[3]];
            self.lights[2 * i + 1] = [l[4], l[5], l[6], l[7]];
        }
        #[cfg(feature = "autotest")]
        if capture::mats::ARMED.load(Relaxed) {
            let angle = |a: Option<[f32; 3]>, b: Option<[f32; 3]>| {
                let dot = |a: [f32; 3], b: [f32; 3]| (0..3).map(|i| f64::from(a[i]) * f64::from(b[i])).sum::<f64>();
                a.zip(b).map(|(a, b)| (dot(a, b) / (dot(a, a) * dot(b, b)).sqrt()).clamp(-1.0, 1.0).acos().to_degrees())
            };
            let sun_at = sun.map(|s| s.0);
            let up = [self.height[0], self.height[1], self.height[2]];
            *lock(&capture::mats::BLOCK) = format!(
                "shading block: {} volumes {:?}, lightvec {:?} (pixel {:?}, vertex {:?}), sun {:?}, height {:?}, fog {} {:?}, {} lights, the first {:?} {:?}; degrees: pixel to vertex {:?}, pixel to sun {:?}, vertex to sun {:?}, sun to up {:?}, lightvec to up {:?}",
                self.volume_count,
                &self.volumes[..3 * self.volume_count as usize],
                self.lightvec,
                lightvecs[0],
                lightvecs[1],
                self.sun,
                self.height,
                self.has_fog,
                self.fog,
                self.light_count,
                self.lights[0],
                self.lights[1],
                angle(lightvecs[0], lightvecs[1]),
                angle(lightvecs[0], sun_at),
                angle(lightvecs[1], sun_at),
                angle(sun_at, Some(up)),
                angle(Some([x, y, z]), Some(up)),
            );
        }
    }
}

/// What a frame builds for the meshes it sees for the first time.
struct MeshBuild {
    /// The new meshes, in the order of their copies in `input`.
    fresh: Vec<Fresh>,
    /// The host-visible copy of their vertices and indices the builds read,
    /// and the builds' scratch: both None when nothing is built.
    input: Option<Buffer>,
    scratch: Option<Buffer>,
    /// The frame's [`Tracer::pending`].
    pending: Vec<(MeshKey, usize, u32, u64)>,
}

/// The camera a frame is traced with.
pub(super) struct Camera {
    /// The frame's number.
    pub(super) frame: u32,
    /// The view matrix most of the frame's draws were recorded with; None
    /// when there is no draw.
    pub(super) view: Option<[f32; 16]>,
    /// The main pass's projection.
    pub(super) projection: [f32; 16],
}

/// The images a frame reads and writes.
struct Targets {
    /// The scene colour.
    dest: Surface,
    /// For the light census, the depth; for the hit shading's check, the
    /// depth and the normals.
    #[cfg(feature = "autotest")]
    inputs: Vec<Surface>,
    /// The sun's shadow map, for a pass that shades its hits.
    map: Option<Surface>,
    /// The scene colour's size in pixels.
    width: u32,
    height: u32,
    /// The [`Output`]'s colour: its view and its image.
    view: vk::ImageView,
    out_image: vk::Image,
    /// Every image of DXVK's the frame's passes use.
    lent: Vec<Lent>,
}

/// The instances a frame wrote into the instance buffer: how many, the
/// records their custom indices count into, and each record's mesh's
/// [`Mesh::index`].
struct Placed {
    count: u32,
    records: Vec<Record>,
    meshes: Vec<u32>,
    /// The instances the GPU takes out if their textures' measure is not that
    /// of a leaf, or of a solid mesh, as they are placed: each one's address,
    /// its texture's counter and whether it is a leaf.
    unmeasured: Vec<(vk::DeviceAddress, u32, bool)>,
}

impl Tracer {
    // shortcut: objects made before a failing step are not freed, a one-off leak when the view cannot start.
    pub(super) fn new(vk_: &Interop) -> Res<Self> {
        let instance = vk_.load_instance();
        let device = unsafe { ash::Device::load(instance.fp_v1_0(), vk_.device) };
        let accel = ash::khr::acceleration_structure::Device::new(&instance, &device);
        let memory = unsafe { instance.get_physical_device_memory_properties(vk_.physical_device) };
        // The largest block of the passes that trace this scene.
        let limit = unsafe { instance.get_physical_device_properties(vk_.physical_device) }.limits.max_push_constants_size;
        if (limit as usize) < size_of::<water::Params>() {
            return Err(format!("the GPU takes only {limit} bytes of push constants"));
        }
        let d = &device;

        // The top level, sized once for the most instances. reject.comp
        // writes the instances too, so their buffer is also a storage buffer.
        let input = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR;
        let instances = Buffer::new(d, &memory, u64::from(MAX_INSTANCES) * 64, input, true)?;
        let tlas = TopLevel::new(d, &accel, &memory, MAX_INSTANCES, "create top level")?;

        // The debug view's pipeline: binding 0 the scene, 1 the image written,
        // 4 the sun's shadow map; for the light census and the hit shading's
        // check, 2 the depth, and for the check 3 the normals target.
        let stage = vk::ShaderStageFlags::COMPUTE;
        let sampled = |binding| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(binding)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(stage)
        };
        let bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR)
                .descriptor_count(1)
                .stage_flags(stage),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .descriptor_count(1)
                .stage_flags(stage),
            sampled(4),
            #[cfg(feature = "autotest")]
            sampled(2),
            #[cfg(feature = "autotest")]
            sampled(3),
        ];
        let set_layout = unsafe { d.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings), None) }
            .map_err(err("descriptor set layout"))?;
        let pool_sizes = [
            vk::DescriptorPoolSize { ty: vk::DescriptorType::ACCELERATION_STRUCTURE_KHR, descriptor_count: 1 },
            vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_IMAGE, descriptor_count: 1 },
            vk::DescriptorPoolSize { ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER, descriptor_count: 3 },
        ];
        let pool = unsafe { d.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(1).pool_sizes(&pool_sizes), None) }
            .map_err(err("descriptor pool"))?;
        let set = unsafe { d.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&[set_layout])) }
            .map_err(err("descriptor set"))?[0];
        let push_size = size_of::<Params>();
        #[cfg(feature = "autotest")]
        let push_size = push_size.max(size_of::<super::lights::Params>()).max(size_of::<super::hitcheck::Params>());
        let push = [vk::PushConstantRange { stage_flags: stage, offset: 0, size: push_size as u32 }];
        let layout = unsafe {
            d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&[set_layout]).push_constant_ranges(&push), None)
        }
        .map_err(err("pipeline layout"))?;
        // The debug view exists only in builds with developer keys.
        let pipeline = if cfg!(feature = "dev-keys") { compute_pipeline(d, layout, VIEW_SHADER, None, "compute pipeline")? } else { vk::Pipeline::null() };
        let sampler = unsafe { d.create_sampler(&vk::SamplerCreateInfo::default(), None) }.map_err(err("sampler"))?;

        let command_pool = unsafe {
            d.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(vk_.queue_family)
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )
        }
        .map_err(err("command pool"))?;
        let cmd = unsafe {
            d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(command_pool).command_buffer_count(1))
        }
        .map_err(err("command buffer"))?[0];
        let fence = unsafe { d.create_fence(&vk::FenceCreateInfo::default(), None) }.map_err(err("fence"))?;
        let cutouts = cutout::Cutouts::new(d, &memory)?;
        let record_usage = vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::STORAGE_BUFFER;
        let records = Buffer::new(d, &memory, u64::from(MAX_INSTANCES) * size_of::<Record>() as u64, record_usage, false)?;
        let shading = Buffer::new(d, &memory, size_of::<Shading>() as u64, record_usage, false)?;
        // The shaders read the block as one aligned to its vectors.
        if !shading.address.is_multiple_of(16) {
            log_warn("rt: the shading block's address is no multiple of 16; no pass colours its rays' hits");
        }
        let timing = Timing::new(&instance, d, vk_.physical_device, vk_.queue_family);
        let skins = skin::Skins::new(d, "main pass")?;
        Ok(Tracer {
            device,
            accel,
            memory,
            meshes: HashMap::new(),
            kept: HashMap::new(),
            movers: HashMap::new(),
            frame: 0,
            movable: Vec::new(),
            came: false,
            pending: Vec::new(),
            camera: None,
            projection: [0.0; 16],
            buried: 0,
            moving: Duration::ZERO,
            cuts: 0,
            places: 0,
            blocks: Vec::new(),
            leaf_blocks: Vec::new(),
            starved: None,
            copies_starved: None,
            records,
            recorded: Vec::new(),
            shading,
            shaded: None,
            source: None,
            fog_cuts: 0,
            sun_map: None,
            placed_meshes: Vec::new(),
            dead: Vec::new(),
            dead_untraced: false,
            tlas,
            instances,
            set,
            layout,
            pipeline,
            sampler,
            cmd,
            fence,
            in_flight: false,
            temp: Vec::new(),
            views: Vec::new(),
            held: Vec::new(),
            output: None,
            cutouts,
            timing,
            skins,
            leans: Default::default(),
            #[cfg(feature = "autotest")]
            lights: None,
            #[cfg(feature = "autotest")]
            hitcheck: None,
        })
    }

    /// Ends the tracer after an error. Once DXVK's queue is idle, nothing
    /// submitted uses its objects or the mask and water passes', which trace
    /// its scene, so what holds video memory or the game's buffers and
    /// textures is freed: the blocks, the scene, the alpha table, the traced
    /// images, and those passes' own.
    // shortcut: the pipelines, pools, layouts, samplers and fences are not freed, a one-off leak after an error.
    pub(super) fn shut(mut self, vk_: &Interop) {
        let d = self.device.clone();
        if let Err(e) = vk_.with_queue(|| unsafe { d.queue_wait_idle(vk_.queue) }) {
            // shortcut: leaks the tracer, Vulkan and D3D11 objects alike, as work it submitted may still use them; a one-off leak after an error.
            log_error(&format!("rt: the queue did not go idle ({e:?}); the traced scene stays allocated"));
            std::mem::forget(self);
            return;
        }
        drop(water::to_build());
        #[cfg(feature = "autotest")]
        LAST_POOL.iter().for_each(|stat| stat.store(0, Relaxed));
        unsafe {
            water::release(&d, &self.accel);
            shadow::release();
            super::point::release();
            for view in self.views.drain(..).chain(self.output.iter().map(|o| o.colour.view)) {
                d.destroy_image_view(view, None);
            }
            let structures = self.meshes.values().map(|mesh| mesh.structure).chain(self.dead.iter().map(|dead| dead.0));
            for structure in structures {
                self.accel.destroy_acceleration_structure(structure, None);
            }
            self.tlas.destroy(&d, &self.accel);
            let blocks = self.blocks.drain(..).chain(self.leaf_blocks.drain(..)).map(|block| block.buffer);
            for buffer in blocks.chain(self.temp.drain(..)).chain([self.records, self.shading, self.instances]) {
                buffer.destroy(&d);
            }
            self.cutouts.release(&d);
            self.skins.destroy(&d, &self.accel);
            self.leans.destroy(&d, &self.accel);
        }
    }

    /// Waits for the last frame's work, then takes its texture measures and
    /// frees its build inputs and views.
    pub(super) fn wait(&mut self) -> Res<()> {
        if self.in_flight {
            let waited = Instant::now();
            wait(&self.device, self.fence, "wait")?;
            let waited = waited.elapsed();
            unsafe { self.device.reset_fences(&[self.fence]) }.map_err(err("reset fence"))?;
            self.in_flight = false;
            self.cutouts.read(&self.device);
            #[cfg(feature = "autotest")]
            if let Some(lights) = &mut self.lights {
                lights.collect(&self.device);
            }
            #[cfg(feature = "autotest")]
            if let Some(hitcheck) = &mut self.hitcheck {
                hitcheck.collect(&self.device);
            }
            if let Some(timing) = &mut self.timing {
                timing.read(&self.device);
                timing.wait(waited);
            }
        }
        for (key, at, stride, vertices) in self.pending.drain(..) {
            let mut bounds = [f32::MAX, f32::MAX, f32::MAX, f32::MIN, f32::MIN, f32::MIN];
            for i in 0..vertices as usize {
                let p = unsafe { read::<[f32; 3]>(at + i * stride as usize) };
                for axis in 0..3 {
                    bounds[axis] = bounds[axis].min(p[axis]);
                    bounds[axis + 3] = bounds[axis + 3].max(p[axis]);
                }
            }
            #[cfg(feature = "autotest")]
            let leaf = self.kept.iter().any(|((k, _), (d, ..))| *k == key && d.leaf.is_some());
            if let Some(mesh) = self.meshes.get_mut(&key).filter(|_| vertices > 0) {
                mesh.bounds = Some(bounds);
                #[cfg(feature = "autotest")]
                if leaf {
                    log(&format!("rt: a mesh of {} triangles is traced as a leaf, its vertices within {bounds:?}", key.2 / 3));
                }
            }
        }
        for b in self.temp.drain(..) {
            unsafe { b.destroy(&self.device) };
        }
        for v in self.views.drain(..) {
            unsafe { self.device.destroy_image_view(v, None) };
        }
        self.held.clear();
        // The mask and water passes that are done let go of theirs too, as
        // a slot is otherwise settled only by its next pass.
        water::settle_done(&self.device, self.timing.as_mut());
        shadow::settle_done();
        super::point::settle_done();
        Ok(())
    }

    /// Destroys the bottom levels of the meshes evicted before this frame,
    /// once nothing may trace them, and frees their ranges and the last blocks
    /// they leave empty. Called after [`Tracer::wait`]: its fence covers all
    /// work submitted before the last traced frame's, so only evictions on
    /// untraced frames need the mask and water passes waited for too.
    fn bury(&mut self) -> Res<()> {
        if self.dead.is_empty() {
            return Ok(());
        }
        if std::mem::take(&mut self.dead_untraced) {
            settle_tracing(&self.device)?;
        }
        self.buried = self.buried.wrapping_add(1);
        for (structure, block, range, leaf) in self.dead.drain(..) {
            unsafe { self.accel.destroy_acceleration_structure(structure, None) };
            self.blocks[block].free.free_range(range);
            if let Some((block, range)) = leaf {
                self.leaf_blocks[block].free.free_range(range);
            }
        }
        // A block left with nothing in it is freed, from the last one down,
        // as the meshes name their blocks by index. What was in it is what
        // was just destroyed, or destroyed before.
        for blocks in [&mut self.blocks, &mut self.leaf_blocks] {
            while let Some(block) = blocks.pop_if(|block| block.free.is_empty()) {
                unsafe { block.buffer.destroy(&self.device) };
            }
        }
        Ok(())
    }

    /// The traced image for a target of `width` x `height`, made again
    /// when the size changes.
    fn ensure_output(&mut self, target: &ID3D11Texture2D, width: u32, height: u32) -> Res<&Output> {
        if self.output.as_ref().is_some_and(|o| (o.width, o.height) == (width, height)) {
            return Ok(self.output.as_ref().unwrap());
        }
        if self.output.is_some() {
            water::settle(&self.device)?;
        }
        if let Some(old) = self.output.take() {
            unsafe { self.device.destroy_image_view(old.colour.view, None) };
        }
        let device = unsafe { target.GetDevice() }.map_err(|e| format!("GetDevice: {e}"))?;
        let colour = Image::new(&self.device, &device, width, height, DXGI_FORMAT_R8G8B8A8_UNORM, vk::Format::R8G8B8A8_UNORM)?;
        log(&format!("rt: tracing {width}x{height} into the scene colour"));
        Ok(self.output.insert(Output { colour, width, height }))
    }

    /// Drops the cached meshes whose buffers the game has freed, and the kept
    /// instances of them: a buffer with no references beyond the cache's and
    /// the kept instances' is one the game has released.
    pub(super) fn evict_freed(&mut self) {
        let mut ours: HashMap<usize, u32> = HashMap::new();
        let held = self.kept.values().flat_map(|(draw, ..)| [&draw.vb, &draw.ib]).chain(self.meshes.values().flat_map(|m| &m.buffers));
        for buffer in held {
            *ours.entry(buffer.as_raw() as usize).or_default() += 1;
        }
        let dead = &mut self.dead;
        self.meshes.retain(|_, mesh| {
            let held = mesh.buffers.iter().all(|b| unsafe { references(b) } > ours[&(b.as_raw() as usize)]);
            if !held {
                dead.push((mesh.structure, mesh.block, mesh.range.clone(), mesh.copy.as_ref().map(|copy| (copy.0, copy.1.clone()))));
            }
            held
        });
        self.kept.retain(|_, (draw, ..)| self.meshes.contains_key(&draw.key()));
    }

    /// Merges the frame's `draws`, seen with `view` and `projection`, into the
    /// kept instances, and drops the kept ones the frame shows are gone: those
    /// with a part inside the view that the game did not draw, the old poses
    /// of a mesh the game drew close by this frame and not the one before,
    /// those it has not drawn for [`KEEP_MOVING`] of camera motion, those
    /// whose mesh is not cached, all of them after a jump of the camera or a
    /// map change, and past [`MAX_INSTANCES`] the least recently drawn. A group
    /// object's draw, and one whose texture the frame before measured, is
    /// dropped unless the frame drew it.
    fn keep(&mut self, frame: u32, draws: Vec<Draw>, view: &[f32; 16], projection: &[f32; 16]) {
        let position = |view: &[f32; 16]| invert(&wide(view)).map(|v| [v[12], v[13], v[14]]);
        self.frame = frame;
        let now = Instant::now();
        let last = self.camera.replace((*view, now));
        self.projection = *projection;
        let moved = match (position(view), last.and_then(|(old, _)| position(&old))) {
            (Some(c), Some(old)) => (0..3).map(|i| (c[i] - old[i]).powi(2)).sum::<f64>() > CUT_DISTANCE * CUT_DISTANCE,
            _ => true,
        };
        let cut = moved || last.is_some_and(|(_, then)| now - then > CUT_GAP);
        let new_map = MAP_CHANGED.swap(false, Relaxed);
        #[cfg(feature = "autotest")]
        if new_map {
            log(&format!("rt: map change: {} kept instances, camera cut {cut}", self.kept.len()));
            for (draw, ..) in self.kept.values().take(8) {
                let bounds = self.meshes.get(&draw.key()).and_then(|m| m.bounds);
                log(&format!("rt: kept at the map change: {} indices at {:?}, bounds {bounds:?}, skinned {}", draw.indices, &draw.matrices[12..15], draw.bones.is_some()));
            }
        }
        let cut = cut || new_map;
        #[cfg(feature = "autotest")]
        let mut hidden = lock(&TEST_HIDDEN);
        if moved || new_map {
            #[cfg(feature = "autotest")]
            hidden.clear();
            self.kept.clear();
            self.movers.clear();
            self.places = self.places.wrapping_add(1);
        }
        if cut {
            // A map change frees the group objects' buffers; the game writes
            // the records again before each draw.
            lock(&GROUPS).clear();
            self.cuts = self.cuts.wrapping_add(1);
        } else if let Some((old, then)) = last
            && old != *view
        {
            self.moving += now - then;
        }
        // Where the frame drew each mesh at a pose the frame before did not,
        // so a mesh that moves leaves no trail of its earlier poses. A pose
        // drawn in both frames is no move: a copy of the mesh that stays in
        // view would else take the copy beside it out of the scene once the
        // game culls that one.
        let mut drawn: Vec<(MeshKey, [f64; 3])> = Vec::with_capacity(draws.len());
        for draw in draws {
            let at = (draw.key(), std::array::from_fn(|i| f64::from(draw.matrices[12 + i])));
            let grouped = draw.group.is_some();
            #[cfg(feature = "autotest")]
            if let Some(at) = hidden.remove(&draw.instance()) {
                LAST_LATE[2].fetch_add(1, Relaxed);
                LAST_LATE[3].fetch_add(u32::from(frame.wrapping_sub(at) < 120), Relaxed);
            }
            let last = match self.kept.entry(draw.instance()) {
                Entry::Occupied(mut kept) => {
                    let (old, last, _, came) = kept.get();
                    // One the GPU judged may have been taken out, and is new now.
                    let (last, came) = (*last, if old.measuring.is_some() { frame } else { *came });
                    kept.insert((draw, frame, self.moving, came));
                    Some(last)
                }
                Entry::Vacant(kept) => {
                    kept.insert((draw, frame, self.moving, frame));
                    None
                }
            };
            if !grouped && last.is_none_or(|last| frame.wrapping_sub(last) > 1) {
                drawn.push(at);
            }
        }
        drawn.sort_unstable_by_key(|&(key, _)| key);
        let to_clip = multiply(&wide(view), &wide(projection));
        let meshes = &self.meshes;
        let movers = &mut self.movers;
        movers.retain(|_, last| frame.wrapping_sub(*last) < MOVER_FRAMES);
        let moving = self.moving;
        self.kept.retain(|_instance, (draw, last, moved, _)| {
            if *last == frame {
                return true;
            }
            if moving - *moved > KEEP_MOVING || draw.group.is_some() || draw.measuring.is_some() {
                return false;
            }
            match meshes.get(&draw.key()) {
                Some(Mesh { bounds: Some(bounds), .. }) => {
                    let world = wide(&draw.matrices[..16]);
                    let key = draw.key();
                    let poses = &drawn[drawn.partition_point(|&(drawn, _)| drawn < key)..];
                    let moved = poses.iter().take_while(|&&(drawn, _)| drawn == key).any(|(_, at)| near(bounds, &world, at));
                    if moved {
                        movers.insert(key, frame);
                    }
                    let out = outside(bounds, &multiply(&world, &to_clip));
                    #[cfg(feature = "autotest")]
                    if !moved && !out {
                        hidden.insert(*_instance, frame);
                    }
                    !moved && out
                }
                Some(_) => true,
                None => false,
            }
        });
        let excess = self.kept.len().saturating_sub(MAX_INSTANCES as usize);
        if excess > 0 {
            let mut oldest: Vec<_> =
                self.kept.iter().filter(|(_, (_, last, ..))| *last != frame).map(|(instance, (_, last, ..))| (frame.wrapping_sub(*last), *instance)).collect();
            oldest.sort_unstable_by_key(|&(age, _)| std::cmp::Reverse(age));
            for (_, instance) in oldest.into_iter().take(excess) {
                self.kept.remove(&instance);
            }
        }
    }

    /// Builds the frame's scene from `draws`, seen with `camera`, and the
    /// instances kept from earlier frames, and traces `work` into `target`.
    pub(super) fn frame(&mut self, vk_: &Interop, camera: &Camera, draws: Vec<Draw>, target: &ID3D11Texture2D, work: &Pass) -> Res<()> {
        self.wait()?;
        self.bury()?;
        // After the wait: the last frame's build copies read the buffers.
        self.evict_freed();
        let targets = self.targets(target, work)?;
        // Skinned draws are skinned and built anew each frame, and never kept.
        let (skinned, draws): (Vec<Draw>, Vec<Draw>) = draws.into_iter().partition(|d| d.bones.is_some());
        // The meshes seen for the first time are built, the water's too,
        // which the water pass places, never this scene.
        let water_draws = water::to_build();
        let [starved, copies_starved] = [self.starved, self.copies_starved].map(|at| at.is_some_and(|at| at.elapsed() < Duration::from_secs(1)));
        let staged = self.stage_meshes(&draws, &water_draws, starved);
        let leaf_copies = self.stage_copies(&draws, copies_starved);
        match &camera.view {
            Some(view) => self.keep(camera.frame, draws, view, &camera.projection),
            None => self.kept.clear(),
        }
        self.leans.prepare(&self.device, &self.accel, &self.memory, &self.meshes, &mut self.blocks, &mut self.dead);
        let placed = self.place(camera, skinned)?;
        self.bind(&targets)?;
        self.record(camera, work, &targets, &staged, &leaf_copies, &placed)?;

        // DXVK submits its pending work first, with every image in its
        // default layout, so ours runs after it on the same queue; its later
        // work runs after ours.
        let (submitted, synced) = vk_.submit_after_dxvk(&self.device, self.cmd, self.fence, &targets.lent);
        if let Some(timing) = &mut self.timing {
            timing.sync(synced);
        }
        submitted.map_err(err("submit"))?;
        self.in_flight = true;
        if cfg!(feature = "dev-keys") && !staged.fresh.is_empty() {
            log(&format!("rt: built {} meshes ({} in the scene), {} instances", staged.fresh.len(), self.meshes.len(), placed.count));
        }
        self.temp.extend(staged.input);
        self.temp.extend(staged.scratch);
        self.pending = staged.pending;
        self.recorded = placed.records;
        self.placed_meshes = placed.meshes;
        Ok(())
    }

    /// The movers' instances, each with its mesh's bounds, where the frame's
    /// shadow pass draws them. A pose in `now`, the pass's, that the scene does
    /// not hold is where one of its mesh moved to that the pass did not draw
    /// where the scene holds it, [`near`] it or within [`MOVER_STEP`]: the
    /// closest two go together first, each once. The others stay.
    ///
    /// # How it was found
    ///
    /// Running in the sun, Adol had one shadow and his sheathed sword two
    /// side by side, a frame's run apart. The sword is a rigid mesh of its
    /// own, placed by a world matrix, so the light mask traced it in the
    /// scene, which the last frame's HBAO+ command built, where the last frame
    /// drew it. The other shadow was the shadow map's, which holds the sword
    /// where this frame draws it: a ray that finds nothing in the scene there
    /// takes it for a caster the scene lacks. The body has one shadow, as its
    /// skinned meshes are traced at the pose this frame's shadow pass drew
    /// them in.
    ///
    /// # Why it works
    ///
    /// The shadow pass is replayed before the main pass, whose first receiver
    /// traces the mask, and draws a mesh with the same world matrix, bit for
    /// bit. The mask traces the movers here with the characters, and passes
    /// the scene's by the mask bit they share with its skinned instance, so
    /// the ray meets the sword where the map holds it.
    pub(super) fn moved(&mut self, now: &[Instance]) -> Vec<(vk::AccelerationStructureInstanceKHR, [f32; 6])> {
        let Some(view) = self.camera.map(|c| wide(&c.0)) else { return Vec::new() };
        let mut placed: Vec<_> = self.movable.iter().map(|&(_, instance, bounds)| (instance, bounds)).collect();
        let now: HashSet<&Instance> = now.iter().collect();
        let mut pairs: Vec<(f64, usize, &Instance)> = Vec::new();
        for (i, (held, _, bounds)) in self.movable.iter().enumerate().filter(|(_, (held, ..))| !now.contains(held)) {
            let from = held.1.map(|x| f64::from(f32::from_bits(x)));
            for &pose in now.iter().filter(|pose| pose.0 == held.0 && !self.kept.contains_key(**pose)) {
                let at = std::array::from_fn(|k| f64::from(f32::from_bits(pose.1[12 + k])));
                let squared = (0..3).map(|k| (from[12 + k] - at[k]).powi(2)).sum();
                if squared < MOVER_STEP * MOVER_STEP || near(bounds, &from, &at) {
                    pairs.push((squared, i, pose));
                }
            }
        }
        pairs.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        let (mut given, mut taken) = (HashSet::new(), HashSet::new());
        for (_, i, pose) in pairs {
            if given.contains(&i) || !taken.insert(pose) {
                continue;
            }
            given.insert(i);
            self.movers.insert(pose.0, self.frame);
            let world = pose.1.map(|x| f64::from(f32::from_bits(x)));
            placed[i].0.transform = instance_transform(&multiply(&world, &view).map(|x| x as f32));
        }
        placed
    }

    /// The shading block's device address once a frame has filled it, else
    /// 0, with which no pass colours its rays' hits.
    pub(super) fn shading(&self) -> vk::DeviceAddress {
        let filled = self.shaded.is_some_and(|s| s.lightvec[3] == 1.0) && self.shading.address.is_multiple_of(16);
        if filled { self.shading.address } else { 0 }
    }

    /// Checks `target` and the images `work` reads, holds them until the
    /// frame is done, and makes the traced images for them.
    fn targets(&mut self, target: &ID3D11Texture2D, work: &Pass) -> Res<Targets> {
        let mut desc = D3D11_TEXTURE2D_DESC::default();
        unsafe { target.GetDesc(&mut desc) };
        if desc.SampleDesc.Count != 1 {
            return Err(format!("the target has {} samples; ray tracing needs one", desc.SampleDesc.Count));
        }
        let dest = unsafe { Surface::of(target) }?;
        if !dest.usage.contains(vk::ImageUsageFlags::TRANSFER_DST) {
            return Err("the target's image cannot be copied into".into());
        }
        self.held.push(target.clone());
        let (width, height) = (desc.Width, desc.Height);
        self.sun_map = if hits_shaded() { super::point::sun_map() } else { None };
        // Only the debug view and the harness's check read it here.
        #[cfg(feature = "autotest")]
        let mapped = matches!(work, Pass::View | Pass::HitCheck { .. });
        #[cfg(not(feature = "autotest"))]
        let mapped = matches!(work, Pass::View);
        let map = self.sun_map.as_ref().filter(|_| mapped).map(|(map, _)| unsafe { Surface::of(map) }).transpose()?;
        self.held.extend(self.sun_map.iter().map(|(map, _)| map.clone()));
        let o = self.ensure_output(target, width, height)?;
        if !o.colour.surface.usage.contains(vk::ImageUsageFlags::TRANSFER_SRC) {
            return Err("the traced image cannot be copied from".into());
        }
        let (view, out_image) = (o.colour.view, o.colour.surface.image);
        // The images of DXVK's that the passes use, the target also when
        // no pass writes it.
        let mut lent = vec![o.colour.surface.lent(), dest.lent()];
        lent.extend(map.iter().map(Surface::lent));
        #[cfg(feature = "autotest")]
        let inputs = {
            let read = match work {
                Pass::Lights { depth } => vec![depth],
                Pass::HitCheck { depth, normals } => vec![depth, normals],
                Pass::View | Pass::Scene => Vec::new(),
            };
            self.held.extend(read.iter().map(|&texture| texture.clone()));
            read.into_iter().map(|texture| unsafe { Surface::of(texture) }).collect::<Res<Vec<_>>>()?
        };
        #[cfg(feature = "autotest")]
        lent.extend(inputs.iter().map(Surface::lent));
        Ok(Targets {
            dest,
            #[cfg(feature = "autotest")]
            inputs,
            map,
            width,
            height,
            view,
            out_image,
            lent,
        })
    }

    /// Makes a bottom level, and the copy its build reads, for each mesh of
    /// `draws` and `water_draws` the cache does not hold, and caches them;
    /// none while `starved`. A mesh the GPU has no memory for is left for a
    /// later draw.
    fn stage_meshes(&mut self, draws: &[Draw], water_draws: &[Draw], starved: bool) -> MeshBuild {
        let (d, accel) = (self.device.clone(), self.accel.clone());
        // Meshes seen for the first time: DXVK's vertex and index buffers are
        // copied into one host-visible input buffer, built from it, and the
        // copy is freed once built, after the host reads the vertices' bounds.
        let mut fresh: Vec<Fresh> = Vec::new();
        let mut input_size = 0u64;
        for draw in draws.iter().chain(water_draws).filter(|_| !starved) {
            let key = draw.key();
            if self.meshes.contains_key(&key) || fresh.iter().any(|f| f.key == key) {
                continue;
            }
            let (Some((vb, vb_offset)), Some((ib, ib_offset))) = (unsafe { vulkan_buffer(&draw.vb) }, unsafe { vulkan_buffer(&draw.ib) }) else {
                continue;
            };
            let mut buffer_desc = D3D11_BUFFER_DESC::default();
            unsafe { draw.vb.GetDesc(&mut buffer_desc) };
            let vb_size = u64::from(buffer_desc.ByteWidth);
            // A copy of no bytes is invalid, and so is a build that reads vertex 0 of none.
            if vb_size < u64::from(draw.stride) {
                continue;
            }
            let ib_size = u64::from(draw.indices) * 4;
            let vb_at = input_size;
            let ib_at = (vb_at + vb_size).next_multiple_of(256);
            input_size = (ib_at + ib_size).next_multiple_of(256);
            fresh.push(Fresh {
                key,
                buffers: [draw.vb.clone(), draw.ib.clone()],
                stride: draw.stride,
                copies: [
                    (vb, vk::BufferCopy { src_offset: vb_offset, dst_offset: vb_at, size: vb_size }),
                    (ib, vk::BufferCopy { src_offset: ib_offset, dst_offset: ib_at, size: ib_size }),
                ],
                vertices: vb_size / u64::from(draw.stride),
                structure: vk::AccelerationStructureKHR::null(),
                block: 0,
                range: 0..0,
                address: 0,
                scratch_at: 0,
            });
        }
        let transfer_input = vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR;
        // A refused allocation leaves the meshes it was for unbuilt, not the
        // scene untraced: none of them is cached, so their next draws find
        // them new again.
        let mut input = if fresh.is_empty() { None } else { Buffer::new(&d, &self.memory, input_size, transfer_input, true).map_err(|e| log_starved(&e)).ok() };
        if input.is_none() && !fresh.is_empty() {
            self.starved = Some(Instant::now());
            fresh.clear();
        }
        let input_address = input.as_ref().map_or(0, |b| b.address);
        let input_mapped = input.as_ref().map_or(0, |b| b.mapped);
        let mut pending: Vec<_> =
            fresh.iter().map(|f| (f.key, input_mapped + f.copies[0].1.dst_offset as usize, f.stride, f.vertices)).collect();
        let mut built = 0;
        let mut scratch_size = 0u64;
        for f in &mut fresh {
            let geometry = f.geometry(input_address);
            let info = bottom_level(&geometry);
            let mut sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
            unsafe { accel.get_acceleration_structure_build_sizes(vk::AccelerationStructureBuildTypeKHR::DEVICE, &info, &[f.key.2 / 3], &mut sizes) };
            let storage = vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR;
            let (block, range) = match room(&mut self.blocks, &d, &self.memory, sizes.acceleration_structure_size, storage, 64 << 20, true) {
                Ok(room) => room,
                Err(e) => {
                    log_starved(&e);
                    break;
                }
            };
            let buffer = self.blocks[block].buffer.buffer;
            let offset = range.start;
            let created = unsafe {
                accel.create_acceleration_structure(
                    &vk::AccelerationStructureCreateInfoKHR::default()
                        .buffer(buffer)
                        .offset(offset)
                        .size(sizes.acceleration_structure_size)
                        .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL),
                    None,
                )
            };
            // The call fails only for want of memory, as a refused block does.
            f.structure = match created {
                Ok(structure) => structure,
                Err(e) => {
                    self.blocks[block].free.free_range(range);
                    log_starved(&err("create bottom level")(e));
                    break;
                }
            };
            (f.block, f.range) = (block, range);
            f.address = unsafe {
                accel.get_acceleration_structure_device_address(
                    &vk::AccelerationStructureDeviceAddressInfoKHR::default().acceleration_structure(f.structure),
                )
            };
            f.scratch_at = scratch_size;
            scratch_size = (scratch_size + sizes.build_scratch_size).next_multiple_of(256);
            built += 1;
        }
        // The meshes from the one a block was refused for wait.
        if built < fresh.len() {
            self.starved = Some(Instant::now());
            fresh.truncate(built);
            pending.truncate(built);
        }
        let scratch = if fresh.is_empty() {
            None
        } else {
            Buffer::new(&d, &self.memory, scratch_size + 256, vk::BufferUsageFlags::STORAGE_BUFFER, false).map_err(|e| log_starved(&e)).ok()
        };
        // Without the scratch none is built: their bottom levels go.
        if scratch.is_none() && !fresh.is_empty() {
            self.starved = Some(Instant::now());
            for f in fresh.drain(..) {
                unsafe { accel.destroy_acceleration_structure(f.structure, None) };
                self.blocks[f.block].free.free_range(f.range);
            }
            pending.clear();
        }
        // Nothing reads the input then; it is freed with the last frame's.
        if fresh.is_empty() {
            self.temp.extend(input.take());
        }
        for f in &fresh {
            let index = self.meshes.len() as u32;
            self.meshes.insert(f.key, Mesh { index, structure: f.structure, block: f.block, range: f.range.clone(), address: f.address, bounds: None, buffers: f.buffers.clone(), copy: None });
        }
        MeshBuild { fresh, input, scratch, pending }
    }

    /// Gives each mesh of `draws` first drawn as a leaf, or with the
    /// 88-byte vertex while a pass reads the surface at its rays' hits, its
    /// place in the leaf blocks, and returns the copies that fill it: from,
    /// to and the bytes.
    fn stage_copies(&mut self, draws: &[Draw], starved: bool) -> Vec<(vk::Buffer, vk::Buffer, vk::BufferCopy)> {
        let d = self.device.clone();
        // Its vertices and indices are copied from DXVK's buffers into
        // device memory, where they stay for the rays to read the texture
        // coordinates of the triangles they cross. A static mesh with
        // another vertex gets none: where its fields lie is not known.
        // shortcut: the whole 88-byte vertices, three cache lines per triangle read; copy the coordinates and alpha alone if the trace's time needs it.
        let mut leaf_copies: Vec<(vk::Buffer, vk::Buffer, vk::BufferCopy)> = Vec::new();
        let shaded = hits_shaded();
        // After a refused block the frame asks for no other: the rest take what room is left.
        let mut grow = true;
        for draw in draws.iter().filter(|d| (d.leaf.is_some() || shaded && d.stride == LEAFY_STRIDE) && !starved) {
            let Some(mesh) = self.meshes.get_mut(&draw.key()).filter(|m| m.copy.is_none()) else { continue };
            let (Some((vb, vb_offset)), Some((ib, ib_offset))) = (unsafe { vulkan_buffer(&draw.vb) }, unsafe { vulkan_buffer(&draw.ib) }) else {
                continue;
            };
            let mut buffer_desc = D3D11_BUFFER_DESC::default();
            unsafe { draw.vb.GetDesc(&mut buffer_desc) };
            let vb_size = u64::from(buffer_desc.ByteWidth);
            let ib_at = vb_size.next_multiple_of(4);
            let ib_size = u64::from(draw.indices) * 4;
            let usage = vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR;
            // Without its copy a leaf is left out, and tried again at a later draw.
            let Ok((block, range)) = room(&mut self.leaf_blocks, &d, &self.memory, ib_at + ib_size, usage, 16 << 20, grow).map_err(|e| log_starved(&e)) else {
                self.copies_starved = Some(Instant::now());
                grow = false;
                continue;
            };
            let (to, offset) = (&self.leaf_blocks[block].buffer, range.start);
            leaf_copies.push((vb, to.buffer, vk::BufferCopy { src_offset: vb_offset, dst_offset: offset, size: vb_size }));
            leaf_copies.push((ib, to.buffer, vk::BufferCopy { src_offset: ib_offset, dst_offset: offset + ib_at, size: ib_size }));
            mesh.copy = Some((block, range, to.address + offset, to.address + offset + ib_at));
        }
        leaf_copies
    }

    /// Writes the frame's instances into the instance buffer: the skinned
    /// meshes' one, built from `skinned`, and one per kept draw.
    fn place(&mut self, camera: &Camera, skinned: Vec<Draw>) -> Res<Placed> {
        let (d, accel) = (self.device.clone(), self.accel.clone());
        // One instance per kept draw, placed in view space by its world matrix
        // and the frame's view matrix, where the GPU drew it. The game's
        // matrices are row-vector (translation in row 3); Vulkan's 3x4 acts on
        // column vectors, so it is the transpose without its last row.
        // Vulkan judges a triangle's facing in its mesh's own space, so an
        // instance whose matrix mirrors, as the game's view matrix does (its
        // world is right-handed, its view space left-handed), has its facing
        // flipped back to the game's, and flipped once more where the draw
        // takes counter-clockwise triangles as front faces: a ray that culls
        // back faces then passes the faces the game's rasterizer culls. The
        // game's cull setter 0x14002c8f0 culls back faces with clockwise
        // fronts (mode 0) or counter-clockwise ones (mode 2, which the draw
        // queue's flush 0x14037e720 sets for models of render type 2), or
        // culls nothing (mode 1). Two-sided draws are left out when captured,
        // but for leaves; a leaf's instances, like the skinned one, cull no
        // face, and keep the facing for the sun's rays, which pass the
        // front of a one-sided leaf.
        let out = self.instances.mapped as *mut vk::AccelerationStructureInstanceKHR;
        let mut count = 0u32;
        // The skinned meshes, already in view space; without a view there are no
        // draws.
        // The mask and water passes queued since the last traced frame may
        // still trace the bottom level.
        let prepared = self.skins.prepare(&d, &accel, &self.memory, skinned, &camera.view.unwrap_or_default(), &|| settle_tracing(&d))?;
        #[cfg(feature = "autotest")]
        {
            let (draws, vertices) = self.skins.laid_out();
            skin::LAST_SKINNED.store(draws, Relaxed);
            skin::LAST_SKIN_VERTICES.store(vertices, Relaxed);
        }
        if let Some(address) = prepared {
            unsafe { out.write(skin::instance(address)) };
            count = 1;
        }
        #[cfg(feature = "autotest")]
        let mut kept = 0u32;
        let wide_view = camera.view.map(|v| v.map(f64::from)).unwrap_or_default();
        self.came = false;
        let mut records: Vec<Record> = Vec::new();
        let mut meshes: Vec<u32> = Vec::new();
        let mut unmeasured = Vec::new();
        #[cfg(feature = "autotest")]
        let (mut leaf_records, mut uncoloured) = (0u32, 0u32);
        let casters = lock(&CASTERS);
        // The group objects' instances, with their squared distance from the eye.
        let mut grouped: Vec<(f64, vk::AccelerationStructureInstanceKHR)> = Vec::new();
        // The shadow map takes the group objects whatever the caster mask.
        let casts = |draw: &Draw| draw.group.is_some() || casters.as_ref().is_none_or(|casters| casters.contains(&draw.key()));
        let moves = |draw: &Draw| self.movers.contains_key(&draw.key()) && draw.group.is_none() && draw.leaf.is_none() && draw.measuring.is_none() && casts(draw);
        let away = |held: &Instance| {
            let at = super::point::transform(std::array::from_fn(|k| f64::from(f32::from_bits(held.1[12 + k]))), &wide_view);
            at.iter().map(|x| x * x).sum::<f64>()
        };
        let mut moving: Vec<(f64, &Instance)> = self.kept.iter().filter(|(_, (draw, ..))| moves(draw)).map(|(held, _)| (away(held), held)).collect();
        if moving.len() > MAX_MOVERS {
            moving.select_nth_unstable_by(MAX_MOVERS, |a, b| a.0.total_cmp(&b.0));
            moving.truncate(MAX_MOVERS);
        }
        let moving: HashSet<&Instance> = moving.into_iter().map(|(_, held)| held).collect();
        let mut movable = Vec::new();
        for (held, (draw, last, _, came)) in &self.kept {
            #[cfg(not(feature = "autotest"))]
            let _ = last;
            let Some(mesh) = self.meshes.get(&draw.key()) else { continue };
            if count == MAX_INSTANCES || records.len() == MAX_INSTANCES as usize {
                break;
            }
            // A leaf's triangles are candidates the ray's shader tests by
            // the texture's alpha; rays that test nothing leave its mask bit out.
            let facing = vk::GeometryInstanceFlagsKHR::TRIANGLE_FACING_CULL_DISABLE;
            let (index, mask, flags) = match (&draw.leaf, mesh.copy.clone()) {
                // Without a copy it still blocks rays: its record names no vertices.
                (None, copy) => {
                    let (vertices, indices) = copy.map_or((0, 0), |c| (c.2, c.3));
                    records.push(Record::solid(vertices, indices, !draw.two_sided));
                    (records.len() as u32 - 1, STATIC_MASK, vk::GeometryInstanceFlagsKHR::empty())
                }
                (Some(leaf), Some((_, _, vertices, indices))) => {
                    // Its alpha entry went to another texture: it waits for its next draw.
                    let Some(alpha) = self.cutouts.alpha(leaf) else { continue };
                    records.push(Record::leaf(vertices, indices, !draw.two_sided, alpha, leaf.size));
                    #[cfg(feature = "autotest")]
                    {
                        leaf_records += 1;
                    }
                    (records.len() as u32 - 1, LEAF_MASK, facing | vk::GeometryInstanceFlagsKHR::FORCE_NO_OPAQUE)
                }
                // Its vertices could not be copied.
                (Some(_), None) => continue,
            };
            // A leaning mesh moves, so the lights' rays never take it for the one before.
            let leaning = self.leans.of(&draw.key());
            let mover = mesh.bounds.filter(|_| moving.contains(held));
            let new = mover.is_none() && (*came == camera.frame || leaning.is_some());
            self.came |= new;
            let mask = if mover.is_some() { SKINNED_MASK } else if new { mask | NEW_MASK } else { mask };
            let record = &mut records[index as usize];
            let [first, second, normal, over] = draw.colours.map(|colour| self.cutouts.colour_entry(&colour));
            record.colours = [first, second];
            record.gloss = record.gloss & 0x3ff | u32::from(normal).min(NO_GLEAM) << 10 | u32::from(over).min(NO_GLEAM) << 21;
            record.bits |= u32::from(draw.modes) << 16;
            if let Some(material) = &draw.material {
                record.shade_by(material);
            }
            #[cfg(feature = "autotest")]
            {
                uncoloured += u32::from(record.colours[0] == cutout::NO_COLOUR);
            }
            meshes.push(mesh.index);
            #[cfg(feature = "autotest")]
            if *last != camera.frame {
                if TEST_NO_KEPT.load(Relaxed) {
                    continue;
                }
                kept += 1;
            }
            let mask = if casts(draw) { mask | mask << SUN_SHIFT } else { mask };
            // A group object's instances share its record.
            let single = [std::array::from_fn(|i| draw.matrices[i])];
            for world in draw.group.as_deref().unwrap_or(&single) {
                let w = multiply(&world.map(f64::from), &wide_view);
                let t = w.map(|x| x as f32);
                let flags = if flips_facing(&t, draw.front_ccw) { flags | vk::GeometryInstanceFlagsKHR::TRIANGLE_FLIP_FACING } else { flags };
                let instance = vk::AccelerationStructureInstanceKHR {
                    transform: instance_transform(&t),
                    instance_custom_index_and_mask: vk::Packed24_8::new(index, mask),
                    instance_shader_binding_table_record_offset_and_flags: vk::Packed24_8::new(0, flags.as_raw() as u8),
                    acceleration_structure_reference: vk::AccelerationStructureReferenceKHR { device_handle: leaning.unwrap_or(mesh.address) },
                };
                if draw.group.is_some() {
                    grouped.push((w[12] * w[12] + w[13] * w[13] + w[14] * w[14], instance));
                } else {
                    unsafe { out.add(count as usize).write(instance) };
                    movable.extend(mover.map(|bounds| (*held, instance, bounds)));
                    unmeasured.extend(draw.measuring.map(|slot| (self.instances.address + u64::from(count) * 64, slot, draw.leaf.is_some())));
                    count += 1;
                }
            }
        }
        // The group objects' instances take the room the others leave, up to
        // MAX_GROUPED, nearest the eye first, so the cut is the same each
        // frame and drops the farthest.
        let room = ((MAX_INSTANCES - count) as usize).min(MAX_GROUPED);
        if grouped.len() > room {
            grouped.select_nth_unstable_by(room, |a, b| a.0.total_cmp(&b.0));
            grouped.truncate(room);
            static LOGGED: AtomicBool = AtomicBool::new(false);
            if !LOGGED.swap(true, Relaxed) {
                log_warn(&format!("rt: the frame's group objects have more than {room} instances; the farthest are left out"));
            }
        }
        #[cfg(feature = "autotest")]
        LAST_GROUPED.store(grouped.len() as u32, Relaxed);
        for (_, instance) in grouped {
            unsafe { out.add(count as usize).write(instance) };
            count += 1;
        }

        #[cfg(feature = "autotest")]
        {
            LAST_INSTANCES.store(count, Relaxed);
            LAST_KEPT.store(kept, Relaxed);
            let pool = [
                self.meshes.len() as u64,
                self.meshes.values().map(|m| m.range.end - m.range.start).sum(),
                self.blocks.len() as u64,
                self.blocks.iter().map(|b| b.free.initial_range().end).sum(),
                self.blocks.iter().map(|b| b.free.initial_range().end - b.free.total_available()).sum(),
                self.dead.len() as u64,
                self.leaf_blocks.iter().map(|b| b.free.initial_range().end).sum(),
                self.leaf_blocks.iter().map(|b| b.free.initial_range().end - b.free.total_available()).sum(),
            ];
            for (stat, value) in LAST_POOL.iter().zip(pool) {
                stat.store(value, Relaxed);
            }
            LAST_LEAVES.store(leaf_records, Relaxed);
            super::LAST_COLOURS[2].store(uncoloured, Relaxed);
        }
        self.movable = movable;
        Ok(Placed { count, records, meshes, unmeasured })
    }

    /// Points the descriptor set at the scene, the image written and the
    /// sun's shadow map.
    fn bind(&mut self, targets: &Targets) -> Res<()> {
        let tlases = [self.tlas.structure];
        let mut scene = vk::WriteDescriptorSetAccelerationStructureKHR::default().acceleration_structures(&tlases);
        let general = vk::ImageLayout::GENERAL;
        let image = [vk::DescriptorImageInfo { sampler: vk::Sampler::null(), image_view: targets.view, image_layout: general }];
        // Without the map no shader reads it, and a valid image stands in.
        let map_view = match &targets.map {
            Some(map) => {
                let view = image_view(&self.device, map.image, map.format, vk::ImageAspectFlags::DEPTH, 0, "shadow map view")?;
                self.views.push(view);
                view
            }
            None => targets.view,
        };
        let map_info = [vk::DescriptorImageInfo { sampler: self.sampler, image_view: map_view, image_layout: general }];
        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(self.set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR)
                .descriptor_count(1)
                .push_next(&mut scene),
            vk::WriteDescriptorSet::default().dst_set(self.set).dst_binding(1).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&image),
            vk::WriteDescriptorSet::default().dst_set(self.set).dst_binding(4).descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER).image_info(&map_info),
        ];
        unsafe { self.device.update_descriptor_sets(&writes, &[]) };
        Ok(())
    }

    /// Records the frame's commands: the new meshes' copies and builds, the
    /// meshes' kept copies and the records, the top level's build over `placed`, and
    /// `work`'s pass into the target.
    fn record(
        &mut self,
        camera: &Camera,
        work: &Pass,
        targets: &Targets,
        staged: &MeshBuild,
        leaf_copies: &[(vk::Buffer, vk::Buffer, vk::BufferCopy)],
        placed: &Placed,
    ) -> Res<()> {
        let (d, accel) = (self.device.clone(), self.accel.clone());
        let Targets { dest, lent, width, height, .. } = targets;
        let (width, height) = (*width, *height);
        let (fresh, records, count) = (&staged.fresh, &placed.records, placed.count);
        let general = vk::ImageLayout::GENERAL;
        // Record: copy, build the new bottom levels, build the top level, trace.
        let cmd = self.cmd;
        type Stage = vk::PipelineStageFlags;
        let barrier = |src, dst| gpu::barrier(&d, cmd, src, dst);
        let build = Stage::ACCELERATION_STRUCTURE_BUILD_KHR;
        let stamp = |query| {
            if let Some(timing) = &self.timing {
                timing.stamp(&d, cmd, query);
            }
        };
        unsafe {
            d.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty()).map_err(err("reset"))?;
            d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))
                .map_err(err("begin"))?;
        }
        if let Some(timing) = &self.timing {
            timing.begin_frame(&d, cmd);
        }
        // The images of DXVK's that the passes below use, the target also
        // when no pass writes it, are in GENERAL from here to the frame's
        // last barrier.
        Interop::relayout(&d, cmd, lent, false);
        self.cutouts.record(&d, cmd, self.sampler, &placed.unmeasured)?;
        stamp(timing::MEASURE);
        if let Some(input) = &staged.input {
            barrier(Stage::ALL_COMMANDS, Stage::TRANSFER);
            for f in fresh {
                for (source, region) in &f.copies {
                    unsafe { d.cmd_copy_buffer(cmd, *source, input.buffer, std::slice::from_ref(region)) };
                }
            }
            // The host reads the vertices back once the frame is done.
            barrier(Stage::TRANSFER, build | Stage::HOST);
            let scratch_base = staged.scratch.as_ref().map_or(0, |b| b.address.next_multiple_of(256));
            let geometries: Vec<_> = fresh.iter().map(|f| f.geometry(input.address)).collect();
            let infos: Vec<_> = fresh
                .iter()
                .zip(&geometries)
                .map(|(f, geometry)| {
                    bottom_level(geometry)
                        .dst_acceleration_structure(f.structure)
                        .scratch_data(vk::DeviceOrHostAddressKHR { device_address: scratch_base + f.scratch_at })
                })
                .collect();
            let ranges: Vec<_> = fresh.iter().map(|f| [vk::AccelerationStructureBuildRangeInfoKHR::default().primitive_count(f.key.2 / 3)]).collect();
            let ranges: Vec<&[_]> = ranges.iter().map(|r| &r[..]).collect();
            unsafe { accel.cmd_build_acceleration_structures(cmd, &infos, &ranges) };
            barrier(build, build);
        }
        self.skins.record(&d, &accel, cmd, &barrier);
        stamp(timing::BLAS);
        // The kept vertices and the scene's records, after the passes
        // that trace the last scene and read the last records; the top
        // level's barriers let the passes after it read these.
        let rerecord = *records != self.recorded;
        let table = self.cutouts.colour_table();
        // Without a source, as in a frame with no map draw, the last one
        // stays, as its fog does where the new one has none; both are placed
        // in each frame's view. A camera cut may be a new map's first frame,
        // whose fog is not the last map's.
        let mut shading = self.shaded.unwrap_or(Shading {
            lightvec: [0.0; 4],
            sun: [0.0; 4],
            fog: [[0.0; 4]; 6],
            height: [0.0; 4],
            colours: [0; 2],
            light_count: 0,
            has_fog: 0,
            lights: [[0.0; 4]; 128],
            to_shadow: [0.0; 16],
            has_map: 0,
            volume_count: 0,
            pad: [0; 2],
            volumes: [[0.0; 4]; 192],
        });
        shading.colours = [table as u32, (table >> 32) as u32];
        shading.has_map = 0;
        #[cfg(feature = "autotest")]
        if capture::mats::ARMED.load(Relaxed) {
            capture::mats::FRAMES.fetch_add(1, Relaxed);
        }
        if let (Some(mut source), Some(_)) = (capture::FRAME.take(), &camera.view) {
            let cut = std::mem::replace(&mut self.fog_cuts, self.cuts) != self.cuts;
            if source.fog.is_none()
                && !cut
                && let Some(last) = self.source.take()
            {
                (source.fog, source.volumes) = (last.fog, last.volumes);
            }
            self.source = Some(source);
        }
        if let (Some(source), Some(view)) = (self.source.as_ref().filter(|_| hits_shaded()), &camera.view) {
            shading.light(source, view, self.sun_map.as_ref().map(|(_, shadow)| shadow));
        }
        let reshade = self.shaded != Some(shading);
        if !leaf_copies.is_empty() || rerecord || reshade {
            barrier(Stage::ALL_COMMANDS, Stage::TRANSFER);
            for (from, to, region) in leaf_copies {
                unsafe { d.cmd_copy_buffer(cmd, *from, *to, std::slice::from_ref(region)) };
            }
            if rerecord {
                // vkCmdUpdateBuffer takes at most 65536 bytes.
                for (i, chunk) in bytes(records).chunks(65536).enumerate() {
                    unsafe { d.cmd_update_buffer(cmd, self.records.buffer, i as u64 * 65536, chunk) };
                }
            }
            if reshade {
                unsafe { d.cmd_update_buffer(cmd, self.shading.buffer, 0, bytes_of(&shading)) };
                self.shaded = Some(shading);
            }
        }
        self.leans.record(&accel, cmd, &barrier);
        // After every trace of the last top level (light mask, reflections)
        // submitted before this build.
        barrier(Stage::ALL_COMMANDS, build);
        self.tlas.build(&accel, cmd, self.instances.address, count);
        barrier(Stage::ALL_COMMANDS, Stage::COMPUTE_SHADER);
        stamp(timing::TLAS);
        let unproject = invert(&camera.projection.map(f64::from)).unwrap_or_default().map(|x| x as f32);
        let whole = vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1);
        let corners = [vk::Offset3D::default(), vk::Offset3D { x: width as i32, y: height as i32, z: 1 }];
        let blit = vk::ImageBlit { src_subresource: whole, src_offsets: corners, dst_subresource: whole, dst_offsets: corners };
        #[cfg(feature = "autotest")]
        let copy_scene = || {
            barrier(Stage::ALL_COMMANDS, Stage::TRANSFER);
            unsafe { d.cmd_blit_image(cmd, dest.image, general, targets.out_image, general, &[blit], vk::Filter::NEAREST) };
            barrier(Stage::TRANSFER, Stage::COMPUTE_SHADER);
        };
        match work {
            Pass::View => {
                let halves = |address: u64| [address as u32, (address >> 32) as u32];
                let params = Params {
                    unproject,
                    records: halves(self.records.address),
                    shading: halves(if self.shading.address.is_multiple_of(16) { self.shading.address } else { 0 }),
                    show: super::hits_view(),
                };
                unsafe {
                    d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipeline);
                    d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, self.layout, 0, &[self.set], &[]);
                    d.cmd_push_constants(cmd, self.layout, vk::ShaderStageFlags::COMPUTE, 0, bytes_of(&params));
                    d.cmd_dispatch(cmd, width.div_ceil(8), height.div_ceil(8), 1);
                }
            }
            Pass::Scene => {}
            #[cfg(feature = "autotest")]
            Pass::Lights { .. } => {
                if self.lights.is_none() {
                    match super::lights::Lights::new(&d, &self.memory, self.layout) {
                        Ok(lights) => self.lights = Some(lights),
                        Err(e) => log_error(&format!("rt: lights pass: {e}")),
                    }
                }
                copy_scene();
                if let (Some(lights), [depth]) = (&mut self.lights, &targets.inputs[..]) {
                    lights.record(&d, cmd, (self.layout, self.set), (self.sampler, depth), unproject, self.records.address, (width, height))?;
                    barrier(Stage::COMPUTE_SHADER, Stage::COMPUTE_SHADER | Stage::HOST);
                }
            }
            #[cfg(feature = "autotest")]
            Pass::HitCheck { .. } => {
                if self.hitcheck.is_none() {
                    match super::hitcheck::HitCheck::new(&d, &self.memory, self.layout) {
                        Ok(hitcheck) => self.hitcheck = Some(hitcheck),
                        Err(e) => log_error(&format!("rt: hit check pass: {e}")),
                    }
                }
                let frame = super::hitcheck::Frame {
                    unproject,
                    records: self.records.address,
                    shading: self.shading(),
                    number: camera.frame,
                    sun: self.shaded.map_or([0.0; 4], |s| s.sun),
                    fog: super::AO_OPTION.load(Relaxed) != 2,
                };
                copy_scene();
                if let (Some(hitcheck), [depth, normals]) = (&mut self.hitcheck, &targets.inputs[..]) {
                    hitcheck.record(&d, cmd, (self.layout, self.set), (self.sampler, [depth, normals]), &frame, (width, height))?;
                    barrier(Stage::COMPUTE_SHADER, Stage::COMPUTE_SHADER | Stage::HOST);
                }
            }
        }
        // A blit, unlike a copy, converts to the target's format.
        if !matches!(work, Pass::Scene) {
            barrier(Stage::COMPUTE_SHADER, Stage::TRANSFER);
            unsafe { d.cmd_blit_image(cmd, targets.out_image, general, dest.image, general, &[blit], vk::Filter::NEAREST) };
        }
        Interop::relayout(&d, cmd, lent, true);
        barrier(Stage::TRANSFER, Stage::ALL_COMMANDS);
        stamp(timing::VIEW);
        unsafe { d.end_command_buffer(cmd) }.map_err(err("end"))?;
        Ok(())
    }
}
