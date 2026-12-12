//! Sun shadows on the traced scene's surfaces through the game's own pixel
//! shaders: for each static receiver the game draws, its shadow input is
//! swapped for a screen-space mask that Vulkan traces before the draw (Numpad
//! 2). Numpad 3 writes a test checkerboard instead.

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
    D3D11_BIND_CONSTANT_BUFFER, D3D11_BIND_DEPTH_STENCIL, D3D11_BIND_SHADER_RESOURCE, D3D11_BIND_UNORDERED_ACCESS, D3D11_BUFFER_DESC,
    D3D11_CPU_ACCESS_WRITE, D3D11_MAP_WRITE_DISCARD, D3D11_MAPPED_SUBRESOURCE, D3D11_TEXTURE2D_DESC, D3D11_USAGE_DEFAULT, D3D11_USAGE_DYNAMIC,
    ID3D11Buffer, ID3D11Device, ID3D11DeviceContext1, ID3D11ShaderResourceView, ID3D11Texture2D,
};
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R32_FLOAT, DXGI_SAMPLE_DESC};
use windows::Win32::UI::Input::KeyboardAndMouse::{GetAsyncKeyState, VK_NUMPAD2, VK_NUMPAD3};
use windows::core::Interface;

use super::super::gpu::{Res, err};
use super::super::{INTEROP, Interop};
use super::{MeshKey, STATIC_FAMILIES, Surface, TRACER, invert, lock, multiply};
use crate::fixes::window::game_in_front;
use crate::utils::{ModuleInfo, SignatureHook, find, hook_at, log, log_error, read};

const SHADOW_SHADER: &[u8] = include_bytes!("../shaders/shadow.spv");

/// Mask texels per pixel of the game's target, along each axis.
pub const MASK_SCALE: f32 = 0.5;

/// The share of the shadow-map UV range the game's pixel shaders fade out at
/// each edge: the mask covers the screen inside it.
const INSET: f64 = 0.05;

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
/// The smallest pixel shader cb0 that holds the filter mode: six registers
/// before the lights. The 0x20- and 0x50-byte layouts of other materials
/// hold something else at `FILTER_MODE`.
const PS_LEAST: usize = 0x60;

/// The checkerboard test, on Numpad 3, and the traced shadows, on Numpad 2;
/// the test wins when both are on.
static CHECKER: AtomicBool = AtomicBool::new(false);
static TRACED: AtomicBool = AtomicBool::new(false);
static KEYS_DOWN: [AtomicBool; 2] = [const { AtomicBool::new(false) }; 2];
/// Set once both draw hooks are in: without them the keys do nothing, as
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

/// Whether a shadow mode is on, so the draws are captured and the constants
/// copied.
pub fn on() -> bool {
    CHECKER.load(Relaxed) || TRACED.load(Relaxed)
}

/// Switches both shadow modes off, after an error.
pub fn off() {
    CHECKER.store(false, Relaxed);
    TRACED.store(false, Relaxed);
}

/// Constant buffer copies taken while the game records them, by (stage,
/// buffer, first constant): where in `bytes` and how many. One frame's worth,
/// cleared by the first record after a replay.
#[derive(Default)]
struct Copies {
    bytes: Vec<u8>,
    at: HashMap<(u32, usize, u32), (usize, usize)>,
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

/// Per entry of the game's shader table: 0 not seen yet, 1 a receiver, 2 not.
static RECEIVERS: [AtomicU8; 0x240] = [const { AtomicU8::new(0) }; 0x240];

/// The shadow map's texture, once recognised.
static SHADOW_MAP: AtomicUsize = AtomicUsize::new(0);

/// Whether a vertex shader, by its file name, is a static family's that
/// passes the world position through the shadow matrix at cb0 rows 12-15:
/// family digits, then `_` or `u_`. The `r` variants hold three matrices,
/// so row 12 is a colour there, and family 40 does not read the rows.
fn receives(name: &[u8]) -> bool {
    let digits = name.iter().take_while(|c| c.is_ascii_digit()).count();
    let (family, rest) = name.split_at(digits);
    family != b"40" && STATIC_FAMILIES.contains(&family) && (rest.starts_with(b"_") || rest.starts_with(b"u_"))
}

/// Whether entry `index` of renderer `r`'s shader table is a receiver's
/// vertex shader. Logs each receiver the first time it is seen.
unsafe fn receiver(r: usize, index: i32) -> bool {
    let Some(seen) = usize::try_from(index).ok().and_then(|i| RECEIVERS.get(i)) else { return false };
    match seen.load(Relaxed) {
        1 => return true,
        2 => return false,
        _ => {}
    }
    let name = unsafe { read::<[u8; 0x20]>(read::<usize>(read::<usize>(r + 0x4098)) + index as usize * 0x48) };
    let name = &name[..name.iter().position(|&c| c == 0).unwrap_or(name.len())];
    let yes = receives(name);
    seen.store(if yes { 1 } else { 2 }, Relaxed);
    if yes {
        log(&format!("rt: vertex shader {} receives the shadow mask", String::from_utf8_lossy(name)));
    }
    yes
}

/// Copies a receiver's vertex shader cb0 and every pixel shader cb0 that can
/// hold the filter mode while the game records them; `Gfx_RecordSetCB`'s arguments are in `ctx`.
pub(super) unsafe fn record(ctx: &Context, mapped: usize, next: usize) {
    let (stage, slot) = (ctx.rdx as u32, ctx.r8 as u32);
    if !on() || slot != 0 || (stage != VS && stage != PS) {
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
        if stage == VS && (program < 0 || !receiver(r, read::<i32>(r + 0x1f58 + program as usize * 0x20))) {
            return;
        }
        let base = read::<usize>(mapped);
        if base == 0 {
            return;
        }
        let first = ctx.r9 as u32;
        let source = std::slice::from_raw_parts((base + first as usize * 16) as *const u8, size);
        let mut copies = lock(&COPIES);
        if REPLAYED.swap(false, Relaxed) {
            copies.bytes.clear();
            copies.at.clear();
        }
        let at = copies.bytes.len();
        copies.bytes.extend_from_slice(source);
        copies.at.insert((stage, read::<usize>(next), first), (at, size));
    }
}

/// The matrix taking a world position, as a row vector, to the mask's UV and
/// a depth of one half, as the game's pixel shader reads its shadow
/// coordinate: clip space by `view` and `projection`, then
/// u = 0.05 + 0.45 (x/w + 1), v = 0.05 + 0.45 (1 - y/w), z/w = 0.5.
fn mask_matrix(view: &[f32], projection: &[f32]) -> [f32; 16] {
    let wide = |m: &[f32]| -> [f64; 16] { std::array::from_fn(|i| f64::from(m[i])) };
    let s = 0.5 - INSET;
    let inset = [s, 0., 0., 0., 0., -s, 0., 0., 0., 0., 0., 0., 0.5, 0.5, 0.5, 1.];
    multiply(&multiply(&wide(view), &wide(projection)), &inset).map(|x| x as f32)
}

/// The mask's size for a target of `width` x `height`.
fn mask_size(width: u32, height: u32) -> (u32, u32) {
    let size = |n: u32| (f64::from(n) * f64::from(MASK_SCALE) / (1.0 - 2.0 * INSET)).ceil() as u32;
    (size(width), size(height))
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

/// The traced mask's push constants for a draw's `view`, `projection` and
/// `shadow` matrices and a target of `target` pixels, with the scene built in
/// `scene_view`'s view space. Worked out in f64, as the world's points are far
/// from its origin.
fn trace_params(view: &[f32], projection: &[f32], shadow: &[f32], scene_view: &[f32; 16], target: (u32, u32)) -> Option<Params> {
    let wide = |m: &[f32]| -> [f64; 16] { std::array::from_fn(|i| f64::from(m[i])) };
    let (view, shadow, scene_view) = (wide(view), wide(shadow), wide(scene_view));
    let unproject = multiply(&invert(&multiply(&view, &wide(projection)))?, &scene_view);
    let to_shadow = multiply(&invert(&scene_view)?, &shadow);
    let camera = invert(&view)?;
    let eye: [f64; 3] = std::array::from_fn(|j| (0..3).map(|i| camera[12 + i] * scene_view[i * 4 + j]).sum::<f64>() + scene_view[12 + j]);
    let sun = sun_direction(&shadow)?;
    let light: [f64; 3] = std::array::from_fn(|j| (0..3).map(|i| sun[i] * scene_view[i * 4 + j]).sum());
    let length = light.iter().map(|x| x * x).sum::<f64>().sqrt();
    Some(Params {
        unproject: unproject.map(|x| x as f32),
        to_shadow: to_shadow.map(|x| x as f32),
        light: [light[0], light[1], light[2], 0.0].map(|x| (x / length) as f32),
        eye: [eye[0] as f32, eye[1] as f32, eye[2] as f32, 1.0],
        info: [1, target.0, target.1, 0],
    })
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
    at_t2: u32,
    vanilla: u32,
    passes: u32,
    submit: Duration,
}

/// The state between two HBAO+ commands: whether one has run, so the game
/// draws its 3D frame; the view and projection the mask was last written for;
/// and the tallies.
#[derive(Default)]
struct Window {
    open: bool,
    camera: Option<[u32; 32]>,
    tally: Tally,
    /// Windows since a mode was switched on, for the periodic log line.
    count: u32,
}

/// A draw's shadow input as the game bound it, put back after the draw.
struct Swapped {
    vs: (Option<ID3D11Buffer>, u32, u32),
    ps: (Option<ID3D11Buffer>, u32, u32),
    views: Vec<(u32, ID3D11ShaderResourceView)>,
}

/// The mask: a D3D11 texture the game's shaders read, written through its
/// Vulkan image.
struct Mask {
    _texture: ID3D11Texture2D,
    srv: ID3D11ShaderResourceView,
    surface: Surface,
    view: vk::ImageView,
    width: u32,
    height: u32,
    /// The game's target the mask covers.
    target: (u32, u32),
}

/// What the mask pass and the swaps need, made once.
struct Masker {
    device: ash::Device,
    /// The dynamic constant buffers bound in place of the game's cb0s.
    vs: ID3D11Buffer,
    ps: ID3D11Buffer,
    mask: Option<Mask>,
    sampler: vk::Sampler,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    /// Two submissions' worth, used in turn, so the second pass between two
    /// HBAO+ commands does not wait for the first.
    slots: [Slot; 2],
    next: usize,
}

/// One mask submission's objects.
struct Slot {
    set: vk::DescriptorSet,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    in_flight: bool,
    /// The shadow map's view for the pass in flight, freed once it is done.
    shadow_view: Option<vk::ImageView>,
}

// The swap state belongs to the render thread, which replays the commands.
// It is never dropped: at exit the D3D11 objects may outlive DXVK's device.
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
        let static_fn = ash::StaticFn { get_instance_proc_addr: super::super::vulkan::get_instance_proc_addr() };
        let instance = unsafe { ash::Instance::load(&static_fn, vk_.instance) };
        let limit = unsafe { instance.get_physical_device_properties(vk_.physical_device) }.limits.max_push_constants_size;
        if limit < size_of::<Params>() as u32 {
            return Err(format!("the GPU takes only {limit} bytes of push constants"));
        }
        let stage = vk::ShaderStageFlags::COMPUTE;
        // Binding 0 the scene, 1 the mask, 2 the shadow map.
        use vk::DescriptorType as T;
        let binding = |binding, ty| vk::DescriptorSetLayoutBinding::default().binding(binding).descriptor_type(ty).descriptor_count(1).stage_flags(stage);
        let bindings = [binding(0, T::ACCELERATION_STRUCTURE_KHR), binding(1, T::STORAGE_IMAGE), binding(2, T::COMBINED_IMAGE_SAMPLER)];
        let set_layout = unsafe { d.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings), None) }
            .map_err(err("shadow descriptor set layout"))?;
        let pool_sizes = [T::ACCELERATION_STRUCTURE_KHR, T::STORAGE_IMAGE, T::COMBINED_IMAGE_SAMPLER].map(|ty| vk::DescriptorPoolSize { ty, descriptor_count: 2 });
        let pool = unsafe { d.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(2).pool_sizes(&pool_sizes), None) }
            .map_err(err("shadow descriptor pool"))?;
        let sets = unsafe { d.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&[set_layout; 2])) }
            .map_err(err("shadow descriptor set"))?;
        let push = [vk::PushConstantRange { stage_flags: stage, offset: 0, size: size_of::<Params>() as u32 }];
        let layout = unsafe {
            d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&[set_layout]).push_constant_ranges(&push), None)
        }
        .map_err(err("shadow pipeline layout"))?;
        let code = ash::util::read_spv(&mut std::io::Cursor::new(SHADOW_SHADER)).map_err(|e| format!("shader: {e}"))?;
        let module = unsafe { d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None) }.map_err(err("shader module"))?;
        let shader = vk::PipelineShaderStageCreateInfo::default().stage(stage).module(module).name(c"main");
        let pipeline = unsafe {
            d.create_compute_pipelines(vk::PipelineCache::null(), &[vk::ComputePipelineCreateInfo::default().stage(shader).layout(layout)], None)
        };
        unsafe { d.destroy_shader_module(module, None) };
        let pipeline = pipeline.map_err(|(_, e)| format!("shadow pipeline: {e:?}"))?[0];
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
            Ok(Slot { set: sets[i], cmd: cmds[i], fence, in_flight: false, shadow_view: None })
        };
        let slots = [slot(0)?, slot(1)?];
        let sampler = unsafe { d.create_sampler(&vk::SamplerCreateInfo::default(), None) }.map_err(err("shadow sampler"))?;
        Ok(Masker { device: d.clone(), vs, ps, mask: None, sampler, layout, pipeline, slots, next: 0 })
    }

    /// Waits for slot `i`'s submission, if any, and frees its shadow map view.
    fn settle(&mut self, i: usize) -> Res<()> {
        let (d, slot) = (&self.device, &mut self.slots[i]);
        if slot.in_flight {
            unsafe { d.wait_for_fences(&[slot.fence], true, 2_000_000_000) }.map_err(err("shadow wait"))?;
            unsafe { d.reset_fences(&[slot.fence]) }.map_err(err("shadow reset fence"))?;
            slot.in_flight = false;
        }
        if let Some(view) = slot.shadow_view.take() {
            unsafe { d.destroy_image_view(view, None) };
        }
        Ok(())
    }

    /// The mask for a target of `target` pixels, made again when the size
    /// changes.
    fn ensure_mask(&mut self, device: &ID3D11Device, target: (u32, u32)) -> Res<&Mask> {
        if self.mask.as_ref().is_some_and(|m| m.target == target) {
            return Ok(self.mask.as_ref().unwrap());
        }
        // DXVK does not see the mask passes, so they must be done before the
        // mask goes.
        self.settle(0)?;
        self.settle(1)?;
        if let Some(old) = self.mask.take() {
            unsafe { self.device.destroy_image_view(old.view, None) };
        }
        let (width, height) = mask_size(target.0, target.1);
        let desc = D3D11_TEXTURE2D_DESC {
            Width: width,
            Height: height,
            MipLevels: 1,
            ArraySize: 1,
            Format: DXGI_FORMAT_R32_FLOAT,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Usage: D3D11_USAGE_DEFAULT,
            BindFlags: (D3D11_BIND_UNORDERED_ACCESS.0 | D3D11_BIND_SHADER_RESOURCE.0) as u32,
            ..Default::default()
        };
        let mut texture = None;
        unsafe { device.CreateTexture2D(&desc, None, Some(&mut texture)) }.map_err(|e| format!("CreateTexture2D: {e}"))?;
        let texture = texture.ok_or_else(|| "CreateTexture2D gave no texture".to_string())?;
        let mut srv = None;
        unsafe { device.CreateShaderResourceView(&texture, None, Some(&mut srv)) }.map_err(|e| format!("CreateShaderResourceView: {e}"))?;
        let srv = srv.ok_or_else(|| "CreateShaderResourceView gave no view".to_string())?;
        let surface = unsafe { Surface::of(&texture) }?;
        if !surface.usage.contains(vk::ImageUsageFlags::STORAGE) {
            return Err("the mask's image cannot be written by a shader".into());
        }
        let view = unsafe {
            self.device.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(surface.image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(vk::Format::R32_SFLOAT)
                    .subresource_range(vk::ImageSubresourceRange::default().aspect_mask(vk::ImageAspectFlags::COLOR).level_count(1).layer_count(1)),
                None,
            )
        }
        .map_err(err("mask view"))?;
        log(&format!("rt: shadow mask {width}x{height} for a {}x{} target", target.0, target.1));
        Ok(self.mask.insert(Mask { _texture: texture, srv, surface, view, width, height, target }))
    }

    /// Writes the mask by `params` in a submission of its own, after DXVK's
    /// work so far and before the draws after it, tracing `scene` and reading
    /// `shadow_map`. Returns the CPU time of the wait for the slot, the flush
    /// and the submit.
    fn pass(&mut self, vk_: &Interop, params: &Params, scene: vk::AccelerationStructureKHR, shadow_map: &ID3D11Texture2D) -> Res<Duration> {
        let started = Instant::now();
        let i = self.next;
        self.next ^= 1;
        self.settle(i)?;
        let d = &self.device;
        let (set, cmd, fence) = (self.slots[i].set, self.slots[i].cmd, self.slots[i].fence);
        let shadow = unsafe { Surface::of(shadow_map) }?;
        if !shadow.usage.contains(vk::ImageUsageFlags::SAMPLED) {
            return Err("the shadow map's image cannot be sampled".into());
        }
        // The depth aspect alone, as the game's shaders read it.
        let aspect = shadow.aspects() & !vk::ImageAspectFlags::STENCIL;
        let shadow_view = unsafe {
            d.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(shadow.image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(shadow.format)
                    .subresource_range(vk::ImageSubresourceRange::default().aspect_mask(aspect).level_count(1).layer_count(1)),
                None,
            )
        }
        .map_err(err("shadow map view"))?;
        self.slots[i].shadow_view = Some(shadow_view);
        let mask = self.mask.as_ref().ok_or_else(|| "no mask".to_string())?;
        let general = vk::ImageLayout::GENERAL;
        let tlases = [scene];
        let mut scene = vk::WriteDescriptorSetAccelerationStructureKHR::default().acceleration_structures(&tlases);
        let image = [vk::DescriptorImageInfo { sampler: vk::Sampler::null(), image_view: mask.view, image_layout: general }];
        let sampled = [vk::DescriptorImageInfo { sampler: self.sampler, image_view: shadow_view, image_layout: general }];
        use vk::DescriptorType as T;
        let writes = [
            vk::WriteDescriptorSet::default().dst_set(set).dst_binding(0).descriptor_type(T::ACCELERATION_STRUCTURE_KHR).descriptor_count(1).push_next(&mut scene),
            vk::WriteDescriptorSet::default().dst_set(set).dst_binding(1).descriptor_type(T::STORAGE_IMAGE).image_info(&image),
            vk::WriteDescriptorSet::default().dst_set(set).dst_binding(2).descriptor_type(T::COMBINED_IMAGE_SAMPLER).image_info(&sampled),
        ];
        let params = unsafe { std::slice::from_raw_parts(params as *const Params as *const u8, size_of::<Params>()) };
        let barrier = |src: vk::PipelineStageFlags, dst: vk::PipelineStageFlags| unsafe {
            d.cmd_pipeline_barrier(
                cmd,
                src,
                dst,
                vk::DependencyFlags::empty(),
                &[vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
                    .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)],
                &[],
                &[],
            )
        };
        let (all, compute) = (vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::COMPUTE_SHADER);
        unsafe {
            d.update_descriptor_sets(&writes, &[]);
            d.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty()).map_err(err("reset"))?;
            d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))
                .map_err(err("begin"))?;
            // After the draws that read the last mask.
            barrier(all, compute);
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipeline);
            d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, self.layout, 0, &[set], &[]);
            d.cmd_push_constants(cmd, self.layout, vk::ShaderStageFlags::COMPUTE, 0, params);
            d.cmd_dispatch(cmd, mask.width.div_ceil(8), mask.height.div_ceil(8), 1);
            barrier(compute, all);
            d.end_command_buffer(cmd).map_err(err("end"))?;
        }
        let colour = vk::ImageAspectFlags::COLOR;
        let layout = mask.surface.layout;
        if layout != general {
            vk_.transition(mask.surface.this, colour, layout, general);
        }
        vk_.transition(shadow.this, shadow.aspects(), shadow.layout, general);
        vk_.flush();
        let cmds = [cmd];
        let submitted = vk_.with_queue(|| unsafe { d.queue_submit(vk_.queue, &[vk::SubmitInfo::default().command_buffers(&cmds)], fence) });
        vk_.transition(shadow.this, shadow.aspects(), general, shadow.layout);
        if layout != general {
            vk_.transition(mask.surface.this, colour, general, layout);
        }
        submitted.map_err(err("shadow submit"))?;
        self.slots[i].in_flight = true;
        Ok(started.elapsed())
    }
}

/// The mask shader's push constants.
#[repr(C)]
#[derive(Default)]
struct Params {
    /// NDC and depth of the drawing camera to the scene's space.
    unproject: [f32; 16],
    /// The scene's space to the shadow map's UV and depth.
    to_shadow: [f32; 16],
    /// Toward the sun, and the eye, in the scene's space.
    light: [f32; 4],
    eye: [f32; 4],
    /// The mode (0 the checkerboard, 1 traced), and the target's width and
    /// height in pixels.
    info: [u32; 4],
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

/// Swaps a static receiver's shadow input for the mask before the game's
/// draw: its vertex shader cb0 with the shadow matrix replaced by the mask's
/// screen mapping, its pixel shader cb0 with filter mode 1, and the mask in
/// place of the shadow map. Writes the mask first when the draw's camera is
/// not the one it was written for.
unsafe fn before_draw(r: usize, payload: usize) -> Res<()> {
    unsafe {
        let instanced = read::<usize>(r + 0x648f0) != 0 && read::<u32>(r + 0x648f8) != 0 && read::<i32>(r + 0x648fc) >= 1;
        if instanced || !receiver(r, read::<i32>(r + 0x1ec8)) {
            return Ok(());
        }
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
        // PcSettings_GetShadowFilterParam's values; below zero the casters are off.
        let filter = f32::from_le_bytes(ps_copy[FILTER_MODE..FILTER_MODE + 4].try_into().unwrap());
        if ![0.0, 1.0, 10.0].contains(&filter) {
            return vanilla();
        }
        // Only draws the traced scene holds, by mesh and world matrix: no
        // characters, instanced foliage, two-sided, see-through or cut-out draws.
        let key: MeshKey = (read::<usize>(payload + 0x18), read::<usize>(payload + 0x10), read::<u32>(payload));
        let world: [u32; 16] = std::array::from_fn(|i| m[i].to_bits());
        let held = TRACER.with(|t| {
            t.try_borrow().is_ok_and(|t| t.as_ref().is_some_and(|t| t.meshes.contains_key(&key) && t.kept.contains_key(&(key, world))))
        });
        if !held {
            return vanilla();
        }
        // The shadow map is at t1, or t2 after a material's second texture.
        let mut views = [None, None];
        context.PSGetShaderResources(1, Some(&mut views));
        let views: Vec<(u32, ID3D11ShaderResourceView)> =
            (1..).zip(views).filter_map(|(slot, v)| v.filter(is_shadow_map).map(|v| (slot, v))).collect();
        if views.is_empty() {
            return vanilla();
        }

        let camera: [u32; 32] = std::array::from_fn(|i| m[16 + i].to_bits());
        let device = colour.GetDevice().map_err(|e| format!("GetDevice: {e}"))?;
        let written = MASKER.with(|slot| -> Res<bool> {
            let mut slot = slot.borrow_mut();
            let vk_ = INTEROP.get().ok_or_else(|| "no DXVK interop".to_string())?;
            // The scene the HBAO+ command built last, and the view space it is in.
            let Some((d, tlas, scene_view)) =
                TRACER.with(|t| t.try_borrow().ok().and_then(|t| t.as_ref().map(|t| (t.device.clone(), t.tlas, t.camera.map(|c| c.0)))))
            else {
                return Ok(false);
            };
            if slot.is_none() {
                *slot = Some(Masker::new(&d, vk_, &device)?);
            }
            let masker = slot.as_mut().unwrap();
            let target = {
                let texture: ID3D11Texture2D = colour.GetResource().map_err(|e| format!("GetResource: {e}"))?.cast().map_err(|e| format!("cast: {e}"))?;
                let mut desc = D3D11_TEXTURE2D_DESC::default();
                texture.GetDesc(&mut desc);
                (desc.Width, desc.Height)
            };
            WINDOW.with(|w| -> Res<bool> {
                let w = &mut *w.borrow_mut();
                if w.camera == Some(camera) && masker.mask.as_ref().is_some_and(|m| m.target == target) {
                    return Ok(true);
                }
                // Once the frame's HBAO+ command has run, at most two passes
                // until the next: the main pass's camera, and the late
                // passes' of the frame before.
                if !w.open || w.tally.passes >= 2 {
                    return Ok(false);
                }
                let params = if CHECKER.load(Relaxed) {
                    Params { info: [0, target.0, target.1, 0], ..Default::default() }
                } else {
                    let Some(params) = scene_view.and_then(|v| trace_params(&m[16..32], &m[32..48], &m[48..64], &v, target)) else { return Ok(false) };
                    params
                };
                let shadow_map: ID3D11Texture2D =
                    views[0].1.GetResource().map_err(|e| format!("GetResource: {e}"))?.cast().map_err(|e| format!("cast: {e}"))?;
                masker.ensure_mask(&device, target)?;
                w.tally.submit += masker.pass(vk_, &params, tlas, &shadow_map)?;
                w.tally.passes += 1;
                w.camera = Some(camera);
                Ok(true)
            })
        });
        match written {
            Ok(true) => {}
            Ok(false) => return vanilla(),
            Err(e) => {
                log_error(&format!("rt: shadows off: {e}"));
                off();
                // shortcut: leaks the masker, Vulkan and D3D11 objects alike, as a mask pass may still be writing the mask; a one-off leak after an error.
                MASKER.with(|m| std::mem::forget(m.borrow_mut().take()));
                return Ok(());
            }
        }

        MASKER.with(|slot| -> Res<()> {
            let slot = slot.borrow();
            let masker = slot.as_ref().unwrap();
            let mask = masker.mask.as_ref().unwrap();
            let s = mask_matrix(&m[16..32], &m[32..48]);
            upload(context, &masker.vs, vs_copy, |cb| {
                for (i, x) in s.iter().enumerate() {
                    cb[SHADOW_MATRIX + i * 4..SHADOW_MATRIX + i * 4 + 4].copy_from_slice(&x.to_le_bytes());
                }
            })?;
            upload(context, &masker.ps, ps_copy, |cb| cb[FILTER_MODE..FILTER_MODE + 4].copy_from_slice(&1.0f32.to_le_bytes()))?;
            context.VSSetConstantBuffers(0, Some(&[Some(masker.vs.clone())]));
            context.PSSetConstantBuffers(0, Some(&[Some(masker.ps.clone())]));
            for (slot, _) in &views {
                context.PSSetShaderResources(*slot, Some(&[Some(mask.srv.clone())]));
            }
            WINDOW.with(|w| {
                let tally = &mut w.borrow_mut().tally;
                tally.swapped += 1;
                tally.at_t2 += u32::from(views.iter().any(|(slot, _)| *slot == 2));
            });
            PENDING.with(|p| *p.borrow_mut() = Some(Swapped { vs: (vs, vs_first, vs_num), ps: (ps, ps_first, ps_num), views }));
            Ok(())
        })
    }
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
        for (slot, view) in swapped.views {
            context.PSSetShaderResources(slot, Some(&[Some(view)]));
        }
    }
}

/// Called at the HBAO+ command, once the main pass is drawn: switches the
/// shadow modes on their keys, publishes the tallies and lets the next frame
/// write its mask.
pub fn after_main_pass() {
    let keys = [(VK_NUMPAD3, &CHECKER, "shadow checkerboard test (Numpad 3)"), (VK_NUMPAD2, &TRACED, "ray-traced sun shadows (Numpad 2)")];
    let mut switched = false;
    for ((key, state, name), was_down) in keys.into_iter().zip(&KEYS_DOWN) {
        let down = unsafe { GetAsyncKeyState(i32::from(key.0)) } as u16 & 0x8000 != 0;
        #[cfg(feature = "autotest")]
        let down = down || crate::fixes::autotest::key_down(i32::from(key.0));
        if down && !was_down.load(Relaxed) && game_in_front() && INSTALLED.load(Relaxed) {
            let on = !state.fetch_xor(true, Relaxed);
            switched = true;
            log(&format!("rt: {name} {}", if on { "on" } else { "off" }));
        }
        was_down.store(down, Relaxed);
    }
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
        }
        w.count = if switched { 0 } else { w.count + 1 };
        if on() && w.count % 600 == 1 {
            log(&format!(
                "rt: shadows: {} draws swapped ({} at t2), {} receivers vanilla, {} mask passes, submit {} us",
                tally.swapped,
                tally.at_t2,
                tally.vanilla,
                tally.passes,
                tally.submit.as_micros()
            ));
        }
        w.open = true;
        w.camera = None;
    });
}

/// Hooks the game's draw command around its draw call, where the shadow input
/// of the static receivers is swapped for the mask and put back.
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
/// taken at record time are still the frame's at replay. At record time the
/// bound vertex program slot is `R+0x1ee8` (`Mesh_RecordDraw` sets it at
/// 0x14001cf3a, before it uploads the vertex constants), whose shader index is
/// `*(R+0x1f58 + slot*0x20)`; at replay the bound vertex shader is `R+0x1ec8`
/// (`Cmd05_BindShaderStage` 0x140017ea0). `Gfx_RecordSetCB` records stage 5
/// for the vertex and 6 for the pixel shader (`CmdCue_Execute` case 4:
/// `VSSetConstantBuffers1`, `PSSetConstantBuffers1`). `Mesh_BuildDrawConstants`
/// (0x1403040b0) writes the pixel shader cb0: the shadow colour at +0x20 and
/// at +0x2c the shadow filter mode, `PcSettings_GetShadowFilterParam`
/// (0, 1.0 or 10.0) or -1.0 with the casters off, in a buffer of 6 to 10
/// registers plus two per light (0x14030511e); the 0x20- and 0x50-byte
/// buffers of a few materials (0x1403042e7, 0x1403057e6) hold material
/// constants there instead. It binds the shadow map,
/// the shadow pass's square depth texture, as the pixel shader texture after
/// the material's: t1, or t2 for materials with a second texture
/// (0x140305396, through the record-side bind cache, so one binding serves
/// consecutive receivers). The static families' vertex shaders (`04`, `19`,
/// `21`, `23`, `32`, `115`, `170`, plain or `u`) hold four matrices in cb0,
/// world, view, projection and the shadow matrix, and pass the world position
/// times the shadow matrix to the pixel shader; the `r` variants hold three.
/// Every model pixel shader divides that coordinate by its w, fades it out
/// within 0.05 of the UV edges, and counts a gathered texel as occluding when
/// `z - 0.0005 >= texel`; in mode 1 it gathers five times, one texel apart
/// by the texture's width (the shader DXBC: `ge`, `gather4`, `resinfo`).
///
/// # Why it works
///
/// While a shadow mode is on, the record hook on `Gfx_RecordSetCB` copies
/// each receiver's vertex cb0 and every pixel cb0 as the game writes them.
/// Before a receiver's draw in the main pass (two targets bound) that the
/// traced scene holds by mesh and world matrix, so no character, instanced,
/// two-sided, see-through or cut-out draw, and whose shadow map is bound and
/// whose casters are on, the hook binds copies of both cb0s: the vertex one
/// with the shadow matrix replaced by view times projection times a mapping
/// of clip space to the mask's UV at a depth of one half, the pixel one with
/// filter mode 1; and the mask in place of the shadow map. The game's shader
/// then reads each point's mask texel at its own screen position: 0 counts as
/// occluding, 1 does not, and mode 1's five gathers soften the edges over
/// about one mask texel. After the draw the hook binds back what the game had
/// bound, so its state caches still hold. The mask is written by a Vulkan
/// submission of its own before the first such draw for each camera, after
/// DXVK's work up to it, at most twice between two HBAO+ commands, so not
/// while the game draws menus. Traced, each mask texel casts a ray from the
/// eye through its screen point into the scene the last HBAO+ command built,
/// which lies in that frame's view space, and from the surface it hits a ray
/// toward the sun; the texel is lit when that ray is open and the game's
/// shadow map, tested as its shaders test it, does not shadow the point, so
/// casters the scene does not hold keep their shadows. A facet within about
/// 6 degrees of edge-on to the sun, or turned from it, casts no ray and keeps
/// the shadow map's answer alone: the scene's meshes are low-poly and
/// smooth-shaded, and the game lights them by their vertex normals, which
/// near the shadow's terminator still face the sun where the facet does not,
/// so a facet test there would cut straight-edged dark wedges into sunlit
/// rock. The game's own N.L term darkens those points by the smooth normal.
/// The sun's direction comes from the shadow matrix itself, so it matches the
/// shadow map: the direction along which both of its UV coordinates hold,
/// turned against the one its depth grows along, as the shaders count a point
/// deeper in the map as farther from the sun. Everything else keeps the real
/// shadow map.
pub(super) fn install(module: &ModuleInfo) {
    const BEFORE_SIG: &str = "48 83 BB F0 48 06 00 00    74 36    83 BB F8 48 06 00 00    76 2D    44 8B 83 FC 48 06 00    45 85 C0    7E 21";
    const AFTER_SIG: &str = "33 D2    48 8D 8B 98 1E 00 00    E8 ?? ?? ?? ??    48 8B 6C 24 70";
    let sig = |tag, signature| SignatureHook { tag, signature, offset: 0 };
    let (Some(before), Some(after)) = (find(module, &sig("rt (shadow swap)", BEFORE_SIG)), find(module, &sig("rt (shadow restore)", AFTER_SIG)))
    else {
        return;
    };
    let swap = hook_at(module, "rt (shadow swap)", before, |ctx| {
        if on() {
            REPLAYED.store(true, Relaxed);
            if let Err(e) = unsafe { before_draw(ctx.rbx as usize, ctx.rsi as usize) } {
                log_error(&format!("rt: shadow swap failed: {e}"));
            }
        }
    });
    let restore = hook_at(module, "rt (shadow restore)", after, |ctx| unsafe { after_draw(ctx.rbx as usize) });
    INSTALLED.store(swap && restore, Relaxed);
}

#[cfg(test)]
mod tests {
    use super::{mask_matrix, mask_size, multiply, receives, sun_direction, trace_params};

    fn apply(m: &[f32; 16], p: [f32; 4]) -> [f32; 4] {
        std::array::from_fn(|j| (0..4).map(|i| p[i] * m[i * 4 + j]).sum())
    }

    #[test]
    fn clip_to_mask_uv() {
        let identity: Vec<f32> = (0..16).map(|i| if i % 5 == 0 { 1.0 } else { 0.0 }).collect();
        let m = mask_matrix(&identity, &identity);
        let uv = |p: [f32; 4]| {
            let [x, y, z, w] = apply(&m, p);
            [x / w, y / w, z / w]
        };
        let close = |a: [f32; 3], b: [f32; 3]| a.iter().zip(&b).all(|(a, b)| (a - b).abs() < 1e-6);
        assert!(close(uv([0., 0., 0.3, 1.]), [0.5, 0.5, 0.5]));
        // The top left of the screen, at w = 2: the inset's corner, v down.
        assert!(close(uv([-2., 2., 0.7, 2.]), [0.05, 0.05, 0.5]));
        assert!(close(uv([2., -2., 0.1, 2.]), [0.95, 0.95, 0.5]));
    }

    #[test]
    fn sun_from_shadow_matrix() {
        // A light looking along -toward from 100 m out, its view basis right,
        // up and forward as columns (row-vector), then an orthographic box
        // 40 m wide and 200 m deep, then the shadow map's UV with v down.
        let length = 14f64.sqrt();
        let toward = [1. / length, 2. / length, 3. / length];
        let forward = toward.map(|x| -x);
        let cross = |a: [f64; 3], b: [f64; 3]| [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
        let unit = |a: [f64; 3]| {
            let n = a.iter().map(|x| x * x).sum::<f64>().sqrt();
            a.map(|x| x / n)
        };
        let right = unit(cross([0., 1., 0.], forward));
        let up = cross(forward, right);
        let eye = toward.map(|x| x * 100.);
        let dot = |a: [f64; 3], b: [f64; 3]| a.iter().zip(&b).map(|(a, b)| a * b).sum::<f64>();
        let view = [
            right[0], up[0], forward[0], 0.,
            right[1], up[1], forward[1], 0.,
            right[2], up[2], forward[2], 0.,
            -dot(right, eye), -dot(up, eye), -dot(forward, eye), 1.,
        ];
        let ortho = [2. / 40., 0., 0., 0., 0., 2. / 40., 0., 0., 0., 0., 1. / 200., 0., 0., 0., 0., 1.];
        let close = |sun: [f64; 3]| (0..3).all(|i| (sun[i] - toward[i]).abs() < 1e-9);
        let uv = [0.5, 0., 0., 0., 0., -0.5, 0., 0., 0., 0., 1., 0., 0.5, 0.5, 0., 1.];
        let sun = sun_direction(&multiply(&multiply(&view, &ortho), &uv)).unwrap();
        assert!(close(sun), "{sun:?}");
        // Mirroring a UV axis does not change it.
        let flipped = [-0.5, 0., 0., 0., 0., -0.5, 0., 0., 0., 0., 1., 0., 0.5, 0.5, 0., 1.];
        let sun = sun_direction(&multiply(&multiply(&view, &ortho), &flipped)).unwrap();
        assert!(close(sun), "{sun:?}");
    }

    #[test]
    fn rays_from_the_drawing_camera() {
        // The scene built in a view 3 m left of the drawing camera's, both
        // looking down +z; D3D depth from 1 to 100.
        let q = 100.0 / 99.0;
        let projection = [1., 0., 0., 0., 0., 1., 0., 0., 0., 0., q, 1., 0., 0., -q, 0.];
        let view = [1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., -10., 0., 0., 1.];
        let scene_view = [1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., -7., 0., 0., 1.];
        // Light from straight above: u by x, v by z, depth down -y.
        let shadow = [0.01, 0., 0., 0., 0., 0., -0.01, 0., 0., 0.01, 0., 0., 0.5, 0.5, 0.5, 1.];
        let p = trace_params(&view, &projection, &shadow, &scene_view, (64, 32)).unwrap();
        assert_eq!(p.eye, [3., 0., 0., 1.]);
        assert_eq!(p.light, [0., 1., 0., 0.]);
        // The screen's centre, at any depth, lies straight ahead of the eye.
        let u = p.unproject;
        let ahead: [f32; 4] = std::array::from_fn(|j| 0.5 * u[8 + j] + u[12 + j]);
        let ahead = ahead.map(|x| x / ahead[3]);
        assert!((ahead[0] - 3.).abs() < 1e-4 && ahead[1].abs() < 1e-4 && ahead[2] > 1., "{ahead:?}");
    }

    #[test]
    fn mask_covers_the_inset() {
        assert_eq!(mask_size(7680, 2160), (4267, 1200));
    }

    #[test]
    fn receiver_names() {
        for name in [&b"04_vv.shd"[..], b"04u_vv.shd", b"170_vv.shd", b"115u_vv.shd"] {
            assert!(receives(name), "{}", String::from_utf8_lossy(name));
        }
        for name in [&b"04r_vv.shd"[..], b"04ur_vv.shd", b"40_vv.shd", b"40u_vv.shd", b"00b_vv.shd", b"_vv.shd", b"shdb_vv.shd"] {
            assert!(!receives(name), "{}", String::from_utf8_lossy(name));
        }
    }
}
