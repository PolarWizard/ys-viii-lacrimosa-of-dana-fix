//! Ray traces the triangles the game draws, from its own camera, into a
//! debug view toggled with Page Up.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::ffi::c_void;
use std::mem::ManuallyDrop;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering::Relaxed};
use std::sync::{LazyLock, Mutex, MutexGuard, PoisonError};

use ash::vk;
use grapnel::Context;
use windows::Win32::Graphics::Direct3D11::{
    D3D11_BIND_SHADER_RESOURCE, D3D11_BIND_UNORDERED_ACCESS, D3D11_BUFFER_DESC, D3D11_TEXTURE2D_DESC, D3D11_USAGE_DEFAULT,
    ID3D11Buffer, ID3D11DeviceContext1, ID3D11Texture2D,
};
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};
use windows::Win32::UI::Input::KeyboardAndMouse::{GetAsyncKeyState, VK_PRIOR};
use windows::core::{GUID, HRESULT, Interface};

use super::gpu::{Buffer, Res, err};
use super::{INTEROP, Interop};
use crate::fixes::window::game_in_front;
use crate::utils::{ModuleInfo, SignatureHook, find, hook_at, log, log_error, read, rip_target};

const SHADER: &[u8] = include_bytes!("shaders/view.spv");

/// `IDXGIVkInteropBuffer` and `IDXGIVkInteropSurface`: DXVK's Vulkan handles
/// behind a D3D11 buffer or texture.
const INTEROP_BUFFER: GUID = GUID::from_u128(0x0493ad63_b9db_40d6_a5fa_33629de9d66b);
const INTEROP_SURFACE: GUID = GUID::from_u128(0x5546cf8c_77e7_4341_b05d_8d4d5000e77d);

/// The most draws one frame's scene holds.
const MAX_INSTANCES: u32 = 16384;

/// Vertex shader families, the digits that start their file names, whose
/// vertices only the world matrix moves: no bones, no instance stream.
const STATIC_FAMILIES: [&[u8]; 8] = [b"04", b"19", b"21", b"23", b"32", b"40", b"115", b"170"];

static VIEW: AtomicBool = AtomicBool::new(false);
/// Whether the draw and constant hooks are in, so the view can run.
static CAPTURING: AtomicBool = AtomicBool::new(false);
static KEY_DOWN: AtomicBool = AtomicBool::new(false);

/// The world, view and projection matrices a model vertex shader's cb0
/// starts with.
type Matrices = [f32; 48];

/// cb0 as recorded for each vertex shader constant binding, by (buffer,
/// first constant).
static CONSTANTS: LazyLock<Mutex<HashMap<(usize, u32), Matrices>>> = LazyLock::new(Default::default);

/// A model draw, holding its buffers so the game cannot free them before the
/// view reads them.
struct Draw {
    vb: ID3D11Buffer,
    ib: ID3D11Buffer,
    indices: u32,
    stride: u32,
    matrices: Matrices,
}

impl Draw {
    fn key(&self) -> (usize, usize, u32) {
        (self.vb.as_raw() as usize, self.ib.as_raw() as usize, self.indices)
    }
}

/// Per entry of the game's shader table: 0 not seen yet, 1 shown, 2 skipped.
static SHADERS: [AtomicU8; 0x240] = [const { AtomicU8::new(0) }; 0x240];

// The draws, the scene target and the tracer belong to the render thread,
// which records and runs the commands. They are never dropped: at exit the
// D3D11 objects they hold may outlive DXVK's device.
thread_local! {
    /// The model draws since the last HBAO pass.
    static DRAWS: ManuallyDrop<RefCell<Vec<Draw>>> = const { ManuallyDrop::new(RefCell::new(Vec::new())) };
    /// The scene colour: render target 0 of the last captured draw that bound
    /// the main pass's two targets, and that target's view.
    static SCENE: ManuallyDrop<RefCell<Option<ID3D11Texture2D>>> = const { ManuallyDrop::new(RefCell::new(None)) };
    static SCENE_VIEW: Cell<usize> = const { Cell::new(0) };
    static TRACER: ManuallyDrop<RefCell<Option<Tracer>>> = const { ManuallyDrop::new(RefCell::new(None)) };
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The function at slot `index` of a COM object's vtable.
unsafe fn method<F: Copy>(this: *mut c_void, index: usize) -> F {
    unsafe { std::mem::transmute_copy(&*(*(this as *const *const usize)).add(index)) }
}

unsafe fn release(this: *mut c_void) {
    unsafe { method::<unsafe extern "system" fn(*mut c_void) -> u32>(this, 2)(this) };
}

fn poll_key() {
    let down = unsafe { GetAsyncKeyState(i32::from(VK_PRIOR.0)) } as u16 & 0x8000 != 0;
    if down && !KEY_DOWN.load(Relaxed) && game_in_front() {
        let on = !VIEW.fetch_xor(true, Relaxed);
        DRAWS.with(|d| d.borrow_mut().clear());
        log(&format!("rt: debug view {} (Page Up)", if on { "on" } else { "off" }));
    }
    KEY_DOWN.store(down, Relaxed);
}

/// Copies the matrices a vertex shader's cb0 starts with while the game
/// records them: by the time the draw runs, that constant buffer is unmapped.
unsafe fn record_constants(ctx: &mut Context, mapped: usize, next: usize) {
    if !VIEW.load(Relaxed) || ctx.rdx as u32 != 5 || ctx.r8 as u32 != 0 {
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
        let matrices = read::<Matrices>(base + first as usize * 16);
        lock(&CONSTANTS).insert((read::<usize>(next), first), matrices);
    }
}

/// Whether the bound vertex shader draws a model that only its world matrix
/// places. Logs each shader the first time it is seen.
unsafe fn static_mesh_shader(r: usize) -> bool {
    let index = unsafe { read::<i32>(r + 0x1ec8) };
    let Some(seen) = usize::try_from(index).ok().and_then(|i| SHADERS.get(i)) else { return false };
    match seen.load(Relaxed) {
        1 => return true,
        2 => return false,
        _ => {}
    }
    let name = unsafe { read::<[u8; 0x20]>(read::<usize>(read::<usize>(r + 0x4098)) + index as usize * 0x48) };
    let digits = name.iter().take_while(|c| c.is_ascii_digit()).count();
    let shown = STATIC_FAMILIES.contains(&&name[..digits]);
    seen.store(if shown { 1 } else { 2 }, Relaxed);
    let end = name.iter().position(|&c| c == 0).unwrap_or(name.len());
    log(&format!("rt: vertex shader {} {}", String::from_utf8_lossy(&name[..end]), if shown { "shown" } else { "skipped" }));
    shown
}

/// Notes a draw's mesh and matrices if it is a model the view shows.
unsafe fn capture(r: usize, entry: usize) {
    unsafe {
        let p = read::<usize>(entry + 8);
        let [indices, primitive, stride, offset] = read::<[u32; 4]>(p);
        let (ib, vb) = (read::<usize>(p + 0x10), read::<usize>(p + 0x18));
        let instanced = read::<usize>(r + 0x648f0) != 0 && read::<u32>(r + 0x648f8) != 0 && read::<i32>(r + 0x648fc) >= 1;
        if primitive & 0xff != 0 || offset != 0 || stride < 12 || vb == 0 || ib == 0 || instanced || !static_mesh_shader(r) {
            return;
        }
        let raw = read::<usize>(r + 0x1cd8) as *mut c_void;
        let Some(context) = ID3D11DeviceContext1::from_raw_borrowed(&raw) else { return };
        let mut views = [None, None];
        context.OMGetRenderTargets(Some(&mut views), None);
        // Only the main pass binds two targets, the scene colour and normals.
        let [Some(colour), Some(_)] = &views else { return };
        if SCENE_VIEW.get() != colour.as_raw() as usize || SCENE.with(|s| s.borrow().is_none()) {
            SCENE_VIEW.set(colour.as_raw() as usize);
            let target = colour.GetResource().ok().and_then(|r| r.cast().ok());
            SCENE.with(|s| *s.borrow_mut() = target);
        }
        let (mut buffer, mut first) = (None, 0u32);
        context.VSGetConstantBuffers1(0, 1, Some(&mut buffer), Some(&mut first), None);
        let Some(buffer) = buffer else { return };
        let Some(matrices) = lock(&CONSTANTS).get(&(buffer.as_raw() as usize, first)).copied() else { return };
        let (vb, ib) = (vb as *mut c_void, ib as *mut c_void);
        let (Some(vb), Some(ib)) = (ID3D11Buffer::from_raw_borrowed(&vb), ID3D11Buffer::from_raw_borrowed(&ib)) else { return };
        let draw = Draw { vb: vb.clone(), ib: ib.clone(), indices, stride, matrices };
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

/// Runs `pass`, the game's HBAO pass for command `entry`, then, with the view
/// on, ray traces the frame's model draws over the scene colour. The
/// profiler's detour of `Cmd14_HBAO` calls this around the original.
pub fn around_hbao(entry: usize, pass: impl FnOnce() -> usize) -> usize {
    if !CAPTURING.load(Relaxed) {
        return pass();
    }
    poll_key();
    let target = SCENE.with(|s| s.borrow_mut().take()).filter(|_| VIEW.load(Relaxed));
    let projection = target.as_ref().map(|_| unsafe { read::<[f32; 16]>(read::<usize>(entry + 8) + 0x18) });
    let result = pass();
    if let Some(target) = target {
        let draws = DRAWS.with(|d| std::mem::take(&mut *d.borrow_mut()));
        let projection = projection.unwrap();
        TRACER.with(|slot| {
            let mut slot = slot.borrow_mut();
            let traced = (|| {
                let interop = INTEROP.get().ok_or_else(|| "no DXVK interop".to_string())?;
                if slot.is_none() {
                    *slot = Some(Tracer::new(interop)?);
                }
                slot.as_mut().unwrap().frame(interop, &draws, &projection, &target)
            })();
            if let Err(e) = traced {
                log_error(&format!("rt: debug view off: {e}"));
                VIEW.store(false, Relaxed);
                // shortcut: drops the tracer without freeing its Vulkan objects, a one-off leak after an error.
                *slot = None;
            }
        });
    }
    result
}

/// DXVK's Vulkan buffer and offset behind a D3D11 buffer.
unsafe fn vulkan_buffer(buffer: &ID3D11Buffer) -> Option<(vk::Buffer, u64)> {
    let mut interop = std::ptr::null_mut();
    unsafe { buffer.query(&INTEROP_BUFFER, &mut interop) }.ok().ok()?;
    type Info = unsafe extern "system" fn(*mut c_void, *mut vk::DeviceAddress, *mut vk::Buffer, *mut vk::DeviceSize, *mut vk::BufferCreateInfo) -> HRESULT;
    let (mut address, mut handle, mut offset, mut info) = (0, vk::Buffer::null(), 0, vk::BufferCreateInfo::default());
    let got = unsafe { method::<Info>(interop, 4)(interop, &mut address, &mut handle, &mut offset, &mut info) };
    unsafe { release(interop) };
    got.is_ok().then_some((handle, offset))
}

/// Logs once how many draws were projected with `projection`.
fn log_projection_match(draws: &[Draw], projection: &[f32; 16]) {
    static LOGGED: AtomicBool = AtomicBool::new(false);
    if draws.is_empty() || LOGGED.swap(true, Relaxed) {
        return;
    }
    let same = draws.iter().filter(|d| d.matrices[32..] == projection[..]).count();
    log(&format!("rt: {same} of {} draws have the HBAO pass's projection", draws.len()));
}

/// `a * b` for 4x4 row-major matrices.
fn multiply(a: &[f32], b: &[f32]) -> [f32; 16] {
    std::array::from_fn(|i| (0..4).map(|k| a[i / 4 * 4 + k] * b[k * 4 + i % 4]).sum())
}

struct Mesh {
    index: u32,
    address: vk::DeviceAddress,
}

/// A mesh seen for the first time this frame, on its way into the cache.
struct Fresh {
    key: (usize, usize, u32),
    stride: u32,
    copies: [(vk::Buffer, vk::BufferCopy); 2],
    vertices: u64,
    structure: vk::AccelerationStructureKHR,
    address: vk::DeviceAddress,
    scratch_at: u64,
}

/// DXVK's Vulkan image behind a D3D11 texture, through its
/// `IDXGIVkInteropSurface`, released when dropped.
struct Surface {
    this: usize,
    image: vk::Image,
    layout: vk::ImageLayout,
    usage: vk::ImageUsageFlags,
}

impl Surface {
    unsafe fn of(texture: &ID3D11Texture2D) -> Res<Self> {
        let mut this = std::ptr::null_mut();
        unsafe { texture.query(&INTEROP_SURFACE, &mut this) }.ok().map_err(|e| format!("no DXVK surface: {e}"))?;
        type Info = unsafe extern "system" fn(*mut c_void, *mut vk::Image, *mut vk::ImageLayout, *mut vk::ImageCreateInfo) -> HRESULT;
        let mut surface = Surface { this: this as usize, image: vk::Image::null(), layout: vk::ImageLayout::UNDEFINED, usage: vk::ImageUsageFlags::empty() };
        let mut info = vk::ImageCreateInfo::default();
        unsafe { method::<Info>(this, 4)(this, &mut surface.image, &mut surface.layout, &mut info) }
            .ok()
            .map_err(|e| format!("GetVulkanImageInfo: {e}"))?;
        surface.usage = info.usage;
        Ok(surface)
    }
}

impl Drop for Surface {
    fn drop(&mut self) {
        unsafe { release(self.this as *mut c_void) };
    }
}

/// The debug view's image: a D3D11 texture the compute shader writes through
/// DXVK's Vulkan image.
struct Output {
    _texture: ID3D11Texture2D,
    surface: Surface,
    view: vk::ImageView,
    width: u32,
    height: u32,
}

/// Bottom levels live in 64 MB blocks of one buffer each.
struct Block {
    buffer: Buffer,
    size: u64,
    used: u64,
}

struct Tracer {
    device: ash::Device,
    accel: ash::khr::acceleration_structure::Device,
    memory: vk::PhysicalDeviceMemoryProperties,
    meshes: HashMap<(usize, usize, u32), Mesh>,
    blocks: Vec<Block>,
    tlas: vk::AccelerationStructureKHR,
    tlas_scratch: Buffer,
    instances: Buffer,
    set: vk::DescriptorSet,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    in_flight: bool,
    temp: Vec<Buffer>,
    output: Option<Output>,
}

fn instances_geometry(address: vk::DeviceAddress) -> vk::AccelerationStructureGeometryKHR<'static> {
    vk::AccelerationStructureGeometryKHR::default().geometry_type(vk::GeometryTypeKHR::INSTANCES).geometry(
        vk::AccelerationStructureGeometryDataKHR {
            instances: vk::AccelerationStructureGeometryInstancesDataKHR::default()
                .data(vk::DeviceOrHostAddressConstKHR { device_address: address }),
        },
    )
}

impl Tracer {
    // shortcut: objects made before a failing step are not freed, a one-off leak when the view cannot start.
    fn new(vk_: &Interop) -> Res<Self> {
        let static_fn = ash::StaticFn { get_instance_proc_addr: super::vulkan::get_instance_proc_addr() };
        let instance = unsafe { ash::Instance::load(&static_fn, vk_.instance) };
        let device = unsafe { ash::Device::load(instance.fp_v1_0(), vk_.device) };
        let accel = ash::khr::acceleration_structure::Device::new(&instance, &device);
        let memory = unsafe { instance.get_physical_device_memory_properties(vk_.physical_device) };
        let d = &device;

        // The top level, sized once for the most instances.
        let input = vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR;
        let instances = Buffer::new(d, &memory, u64::from(MAX_INSTANCES) * 64, input, true)?;
        let geometry = [instances_geometry(instances.address)];
        let info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
            .ty(vk::AccelerationStructureTypeKHR::TOP_LEVEL)
            .flags(vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE)
            .geometries(&geometry);
        let mut sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
        unsafe { accel.get_acceleration_structure_build_sizes(vk::AccelerationStructureBuildTypeKHR::DEVICE, &info, &[MAX_INSTANCES], &mut sizes) };
        let storage = vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR;
        let tlas_storage = Buffer::new(d, &memory, sizes.acceleration_structure_size, storage, false)?;
        let tlas_scratch = Buffer::new(d, &memory, sizes.build_scratch_size + 256, vk::BufferUsageFlags::STORAGE_BUFFER, false)?;
        let tlas = unsafe {
            accel.create_acceleration_structure(
                &vk::AccelerationStructureCreateInfoKHR::default()
                    .buffer(tlas_storage.buffer)
                    .size(sizes.acceleration_structure_size)
                    .ty(vk::AccelerationStructureTypeKHR::TOP_LEVEL),
                None,
            )
        }
        .map_err(err("create top level"))?;

        // The compute pipeline: binding 0 the scene, binding 1 the image.
        let stage = vk::ShaderStageFlags::COMPUTE;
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
        ];
        let set_layout = unsafe { d.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings), None) }
            .map_err(err("descriptor set layout"))?;
        let pool_sizes = [
            vk::DescriptorPoolSize { ty: vk::DescriptorType::ACCELERATION_STRUCTURE_KHR, descriptor_count: 1 },
            vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_IMAGE, descriptor_count: 1 },
        ];
        let pool = unsafe { d.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(1).pool_sizes(&pool_sizes), None) }
            .map_err(err("descriptor pool"))?;
        let set = unsafe { d.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&[set_layout])) }
            .map_err(err("descriptor set"))?[0];
        let push = [vk::PushConstantRange { stage_flags: stage, offset: 0, size: 128 }];
        let layout = unsafe {
            d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&[set_layout]).push_constant_ranges(&push), None)
        }
        .map_err(err("pipeline layout"))?;
        let code = ash::util::read_spv(&mut std::io::Cursor::new(SHADER)).map_err(|e| format!("shader: {e}"))?;
        let module = unsafe { d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None) }.map_err(err("shader module"))?;
        let shader = vk::PipelineShaderStageCreateInfo::default().stage(stage).module(module).name(c"main");
        let pipeline = unsafe {
            d.create_compute_pipelines(vk::PipelineCache::null(), &[vk::ComputePipelineCreateInfo::default().stage(shader).layout(layout)], None)
        }
        .map_err(|(_, e)| format!("compute pipeline: {e:?}"))?[0];
        unsafe { d.destroy_shader_module(module, None) };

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
        Ok(Tracer {
            device,
            accel,
            memory,
            meshes: HashMap::new(),
            blocks: Vec::new(),
            tlas,
            tlas_scratch,
            instances,
            set,
            layout,
            pipeline,
            cmd,
            fence,
            in_flight: false,
            temp: Vec::new(),
            output: None,
        })
    }

    /// Waits for the last frame's work, then frees its build inputs.
    fn wait(&mut self) -> Res<()> {
        if !self.in_flight {
            return Ok(());
        }
        unsafe { self.device.wait_for_fences(&[self.fence], true, 2_000_000_000) }.map_err(err("wait"))?;
        unsafe { self.device.reset_fences(&[self.fence]) }.map_err(err("reset fence"))?;
        for b in self.temp.drain(..) {
            unsafe { b.destroy(&self.device) };
        }
        self.in_flight = false;
        Ok(())
    }

    /// Room for a bottom level of `size` bytes: its buffer and offset.
    // shortcut: bottom levels are never freed, so memory grows with every mesh seen; evict unused meshes for the AO pass.
    fn storage(&mut self, size: u64) -> Res<(vk::Buffer, u64)> {
        let size = size.next_multiple_of(256);
        if let Some(block) = self.blocks.iter_mut().find(|b| b.size - b.used >= size) {
            block.used += size;
            return Ok((block.buffer.buffer, block.used - size));
        }
        let block_size = size.max(64 << 20);
        let usage = vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR;
        let buffer = Buffer::new(&self.device, &self.memory, block_size, usage, false)?;
        let handle = buffer.buffer;
        self.blocks.push(Block { buffer, size: block_size, used: size });
        Ok((handle, 0))
    }

    /// A texture of the scene's size for the view, made again when the size
    /// changes.
    fn ensure_output(&mut self, target: &ID3D11Texture2D, width: u32, height: u32) -> Res<&Output> {
        if self.output.as_ref().is_some_and(|o| (o.width, o.height) == (width, height)) {
            return Ok(self.output.as_ref().unwrap());
        }
        if let Some(old) = self.output.take() {
            unsafe { self.device.destroy_image_view(old.view, None) };
        }
        let device = unsafe { target.GetDevice() }.map_err(|e| format!("GetDevice: {e}"))?;
        let desc = D3D11_TEXTURE2D_DESC {
            Width: width,
            Height: height,
            MipLevels: 1,
            ArraySize: 1,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Usage: D3D11_USAGE_DEFAULT,
            BindFlags: (D3D11_BIND_UNORDERED_ACCESS.0 | D3D11_BIND_SHADER_RESOURCE.0) as u32,
            ..Default::default()
        };
        let mut texture = None;
        unsafe { device.CreateTexture2D(&desc, None, Some(&mut texture)) }.map_err(|e| format!("CreateTexture2D: {e}"))?;
        let texture = texture.ok_or_else(|| "CreateTexture2D gave no texture".to_string())?;
        let surface = unsafe { Surface::of(&texture) }?;
        let view = unsafe {
            self.device.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(surface.image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(vk::Format::R8G8B8A8_UNORM)
                    .subresource_range(vk::ImageSubresourceRange::default().aspect_mask(vk::ImageAspectFlags::COLOR).level_count(1).layer_count(1)),
                None,
            )
        }
        .map_err(err("image view"))?;
        log(&format!("rt: tracing {width}x{height} into the scene colour"));
        Ok(self.output.insert(Output { _texture: texture, surface, view, width, height }))
    }

    /// Builds the frame's scene from `draws` and traces it over `target`.
    fn frame(&mut self, vk_: &Interop, draws: &[Draw], projection: &[f32; 16], target: &ID3D11Texture2D) -> Res<()> {
        self.wait()?;
        log_projection_match(draws, projection);
        let mut desc = D3D11_TEXTURE2D_DESC::default();
        unsafe { target.GetDesc(&mut desc) };
        if desc.SampleDesc.Count != 1 {
            return Err(format!("the scene target has {} samples; the view needs one", desc.SampleDesc.Count));
        }
        let dest = unsafe { Surface::of(target) }?;
        if !dest.usage.contains(vk::ImageUsageFlags::TRANSFER_DST) {
            return Err("the scene target's image cannot be copied into".into());
        }
        let (width, height) = (desc.Width, desc.Height);
        let (view, surface, out_image, layout) = {
            let o = self.ensure_output(target, width, height)?;
            if !o.surface.usage.contains(vk::ImageUsageFlags::TRANSFER_SRC) {
                return Err("the view's image cannot be copied from".into());
            }
            (o.view, o.surface.this, o.surface.image, o.surface.layout)
        };
        let d = self.device.clone();
        let accel = self.accel.clone();

        // Meshes seen for the first time: DXVK's vertex and index buffers are
        // copied into one input buffer, built from it, and the copy is freed
        // once built.
        let mut fresh: Vec<Fresh> = Vec::new();
        let mut input_size = 0u64;
        for draw in draws {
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
            let ib_size = u64::from(draw.indices) * 4;
            let vb_at = input_size;
            let ib_at = (vb_at + vb_size).next_multiple_of(256);
            input_size = (ib_at + ib_size).next_multiple_of(256);
            fresh.push(Fresh {
                key,
                stride: draw.stride,
                copies: [
                    (vb, vk::BufferCopy { src_offset: vb_offset, dst_offset: vb_at, size: vb_size }),
                    (ib, vk::BufferCopy { src_offset: ib_offset, dst_offset: ib_at, size: ib_size }),
                ],
                vertices: vb_size / u64::from(draw.stride),
                structure: vk::AccelerationStructureKHR::null(),
                address: 0,
                scratch_at: 0,
            });
        }
        let transfer_input = vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR;
        let input = if fresh.is_empty() { None } else { Some(Buffer::new(&d, &self.memory, input_size, transfer_input, false)?) };
        let input_address = input.as_ref().map_or(0, |b| b.address);
        let geometries: Vec<_> = fresh
            .iter()
            .map(|f| {
                let triangles = vk::AccelerationStructureGeometryTrianglesDataKHR::default()
                    .vertex_format(vk::Format::R32G32B32_SFLOAT)
                    .vertex_data(vk::DeviceOrHostAddressConstKHR { device_address: input_address + f.copies[0].1.dst_offset })
                    .vertex_stride(u64::from(f.stride))
                    .max_vertex(f.vertices.saturating_sub(1) as u32)
                    .index_type(vk::IndexType::UINT32)
                    .index_data(vk::DeviceOrHostAddressConstKHR { device_address: input_address + f.copies[1].1.dst_offset });
                vk::AccelerationStructureGeometryKHR::default()
                    .geometry_type(vk::GeometryTypeKHR::TRIANGLES)
                    .geometry(vk::AccelerationStructureGeometryDataKHR { triangles })
                    .flags(vk::GeometryFlagsKHR::OPAQUE)
            })
            .collect();
        let mut infos = Vec::with_capacity(fresh.len());
        let mut scratch_size = 0u64;
        for (f, geometry) in fresh.iter_mut().zip(&geometries) {
            let info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
                .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL)
                .flags(vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE | vk::BuildAccelerationStructureFlagsKHR::ALLOW_DATA_ACCESS)
                .geometries(std::slice::from_ref(geometry));
            let mut sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
            unsafe { accel.get_acceleration_structure_build_sizes(vk::AccelerationStructureBuildTypeKHR::DEVICE, &info, &[f.key.2 / 3], &mut sizes) };
            let (buffer, offset) = self.storage(sizes.acceleration_structure_size)?;
            f.structure = unsafe {
                accel.create_acceleration_structure(
                    &vk::AccelerationStructureCreateInfoKHR::default()
                        .buffer(buffer)
                        .offset(offset)
                        .size(sizes.acceleration_structure_size)
                        .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL),
                    None,
                )
            }
            .map_err(err("create bottom level"))?;
            f.address = unsafe {
                accel.get_acceleration_structure_device_address(
                    &vk::AccelerationStructureDeviceAddressInfoKHR::default().acceleration_structure(f.structure),
                )
            };
            f.scratch_at = scratch_size;
            scratch_size = (scratch_size + sizes.build_scratch_size).next_multiple_of(256);
            infos.push(info);
        }
        let scratch = if fresh.is_empty() {
            None
        } else {
            Some(Buffer::new(&d, &self.memory, scratch_size + 256, vk::BufferUsageFlags::STORAGE_BUFFER, false)?)
        };
        let scratch_base = scratch.as_ref().map_or(0, |b| b.address.next_multiple_of(256));
        for (info, f) in infos.iter_mut().zip(&fresh) {
            info.dst_acceleration_structure = f.structure;
            info.scratch_data = vk::DeviceOrHostAddressKHR { device_address: scratch_base + f.scratch_at };
        }
        for f in &fresh {
            let index = self.meshes.len() as u32;
            self.meshes.insert(f.key, Mesh { index, address: f.address });
        }

        // One instance per draw, placed in view space by its own world and
        // view matrices, where the GPU drew it. The game's matrices are
        // row-vector (translation in row 3); Vulkan's 3x4 acts on column
        // vectors, so it is the transpose without its last row.
        let out = self.instances.mapped as *mut vk::AccelerationStructureInstanceKHR;
        let mut count = 0u32;
        for draw in draws {
            let Some(mesh) = self.meshes.get(&draw.key()) else { continue };
            if count == MAX_INSTANCES {
                break;
            }
            let w = multiply(&draw.matrices[..16], &draw.matrices[16..32]);
            let instance = vk::AccelerationStructureInstanceKHR {
                transform: vk::TransformMatrixKHR { matrix: [w[0], w[4], w[8], w[12], w[1], w[5], w[9], w[13], w[2], w[6], w[10], w[14]] },
                instance_custom_index_and_mask: vk::Packed24_8::new(mesh.index, 0xff),
                instance_shader_binding_table_record_offset_and_flags: vk::Packed24_8::new(
                    0,
                    vk::GeometryInstanceFlagsKHR::TRIANGLE_FACING_CULL_DISABLE.as_raw() as u8,
                ),
                acceleration_structure_reference: vk::AccelerationStructureReferenceKHR { device_handle: mesh.address },
            };
            unsafe { out.add(count as usize).write(instance) };
            count += 1;
        }

        let tlases = [self.tlas];
        let mut scene = vk::WriteDescriptorSetAccelerationStructureKHR::default().acceleration_structures(&tlases);
        let image = [vk::DescriptorImageInfo { sampler: vk::Sampler::null(), image_view: view, image_layout: vk::ImageLayout::GENERAL }];
        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(self.set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR)
                .descriptor_count(1)
                .push_next(&mut scene),
            vk::WriteDescriptorSet::default().dst_set(self.set).dst_binding(1).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&image),
        ];
        unsafe { d.update_descriptor_sets(&writes, &[]) };

        // Record: copy, build the new bottom levels, build the top level, trace.
        let cmd = self.cmd;
        type Stage = vk::PipelineStageFlags;
        let barrier = |src: Stage, dst: Stage| unsafe {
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
        let build = Stage::ACCELERATION_STRUCTURE_BUILD_KHR;
        unsafe {
            d.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty()).map_err(err("reset"))?;
            d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))
                .map_err(err("begin"))?;
        }
        if let Some(input) = &input {
            barrier(Stage::ALL_COMMANDS, Stage::TRANSFER);
            for f in &fresh {
                for (source, region) in &f.copies {
                    unsafe { d.cmd_copy_buffer(cmd, *source, input.buffer, std::slice::from_ref(region)) };
                }
            }
            barrier(Stage::TRANSFER, build);
            let ranges: Vec<_> = fresh.iter().map(|f| [vk::AccelerationStructureBuildRangeInfoKHR::default().primitive_count(f.key.2 / 3)]).collect();
            let ranges: Vec<&[_]> = ranges.iter().map(|r| &r[..]).collect();
            unsafe { accel.cmd_build_acceleration_structures(cmd, &infos, &ranges) };
            barrier(build, build);
        }
        let geometry = [instances_geometry(self.instances.address)];
        let tlas_build = vk::AccelerationStructureBuildGeometryInfoKHR::default()
            .ty(vk::AccelerationStructureTypeKHR::TOP_LEVEL)
            .flags(vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE)
            .geometries(&geometry)
            .dst_acceleration_structure(self.tlas)
            .scratch_data(vk::DeviceOrHostAddressKHR { device_address: self.tlas_scratch.address.next_multiple_of(256) });
        let range = [vk::AccelerationStructureBuildRangeInfoKHR::default().primitive_count(count)];
        unsafe { accel.cmd_build_acceleration_structures(cmd, &[tlas_build], &[&range]) };
        barrier(Stage::ALL_COMMANDS, Stage::COMPUTE_SHADER);
        // The shader takes a view and a projection; rays start at the eye.
        let identity: [f32; 16] = std::array::from_fn(|i| if i % 5 == 0 { 1.0 } else { 0.0 });
        let camera = [identity, *projection];
        let camera: &[u8] = unsafe { std::slice::from_raw_parts(camera.as_ptr() as *const u8, 128) };
        unsafe {
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipeline);
            d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, self.layout, 0, &[self.set], &[]);
            d.cmd_push_constants(cmd, self.layout, vk::ShaderStageFlags::COMPUTE, 0, camera);
            d.cmd_dispatch(cmd, width.div_ceil(8), height.div_ceil(8), 1);
        }
        // A blit, unlike a copy, converts to the scene's format (BGRX).
        barrier(Stage::COMPUTE_SHADER, Stage::TRANSFER);
        let whole = vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1);
        let corners = [vk::Offset3D::default(), vk::Offset3D { x: width as i32, y: height as i32, z: 1 }];
        let blit = vk::ImageBlit { src_subresource: whole, src_offsets: corners, dst_subresource: whole, dst_offsets: corners };
        let to_scene = vk::ImageLayout::TRANSFER_DST_OPTIMAL;
        unsafe { d.cmd_blit_image(cmd, out_image, vk::ImageLayout::GENERAL, dest.image, to_scene, &[blit], vk::Filter::NEAREST) };
        barrier(Stage::TRANSFER, Stage::ALL_COMMANDS);
        unsafe { d.end_command_buffer(cmd) }.map_err(err("end"))?;

        // DXVK submits its pending work (and the images' moves to the layouts
        // used here) first, so ours runs after it on the same queue; its later
        // work, the moves back included, runs after ours.
        let general = vk::ImageLayout::GENERAL;
        if layout != general {
            vk_.transition(surface, layout, general);
        }
        vk_.transition(dest.this, dest.layout, to_scene);
        vk_.flush();
        let cmds = [cmd];
        let submitted = vk_.with_queue(|| unsafe { d.queue_submit(vk_.queue, &[vk::SubmitInfo::default().command_buffers(&cmds)], self.fence) });
        vk_.transition(dest.this, to_scene, dest.layout);
        if layout != general {
            vk_.transition(surface, general, layout);
        }
        submitted.map_err(err("submit"))?;
        self.in_flight = true;
        self.temp.extend(input);
        self.temp.extend(scratch);
        if !fresh.is_empty() {
            log(&format!("rt: built {} meshes ({} in the scene), {count} instances", fresh.len(), self.meshes.len()));
        }
        Ok(())
    }
}

/// Captures the model draws of each frame and, while Page Up's debug view
/// is on, ray traces them from the game's camera in place of the scene.
///
/// # How it was found
///
/// Model draws are command type 0 of the game's command stream, run by
/// `Cmd00_DrawIndexed` (0x1400173a0, `RCX` the renderer, `[RDX+8]` the
/// payload: index count +0, primitive byte +4, vertex stride +8, vertex
/// offset +0xc, `ID3D11Buffer*` index buffer +0x10 and vertex buffer +0x18).
/// Indices are 32-bit triangle lists from index 0; positions are three floats
/// at the start of each vertex. The vertex shader's cb0 starts with the
/// world, view and projection matrices (row-vector, translation in row 3);
/// map meshes have an identity world matrix. The game writes cb0 into a
/// mapped ring buffer and records the binding with `Gfx_RecordSetCB`
/// (0x14001e8d0, `(R, stage, slot, firstConst, size)`), which reads the bound
/// buffer from `g_CBForNextRecord` (0x1406a0ad0); `Gfx_AllocCB` (0x140023140)
/// hands out `g_CurCBMapped` (0x14069f128) + offset. The ring is unmapped
/// before the commands run. The bound vertex shader is entry `R+0x1ec8` of
/// the shader table `**(R+0x4098)` (0x48 bytes per entry, file name first).
/// The instance stream (`R+0x648f0`) is set for instanced foliage. Command 14
/// (`Cmd14_HBAO`, 0x1400175e0) runs HBAO+ once the main pass is drawn; the
/// profiler already detours it, so the view runs from that detour through
/// [`around_hbao`]. Its payload holds the frame's projection at +0x18
/// (row-major), which it copies into HBAO+'s depth input; `Post_HbaoPlus`
/// (0x140282720) records it from the scene's +0x1e18, and gives HBAO+ an
/// identity world-to-view matrix (+0x58), as the normals are in view space. The main pass draws into an MRT whose target 0
/// is the scene colour (R8G8B8A8) and target 1 the normals; by the HBAO
/// command a linear-depth pass has bound other targets, and other passes
/// before it bind one target of other sizes, so the scene colour is target 0
/// of captured draws that bind two. All of it was checked against RenderDoc captures: the
/// matrices applied to the vertex buffers reproduce the vertex shaders' clip
/// positions. Within one frame the draws' cb0 copies hold more than one
/// view matrix, so no single one of them is the frame's camera.
///
/// # Why it works
///
/// The matrices are copied when the game records them, keyed by buffer and
/// first constant, and found again at draw time through the context's bound
/// cb0. Each mesh is built once into a bottom-level acceleration structure
/// from copies of DXVK's buffers, so DXVK's own buffers are never changed;
/// each frame's top level places one instance per draw in view space, by that
/// draw's own world and view matrices, so each mesh lies where it was drawn. Skinned, instanced,
/// shadow and 2D shaders are skipped. After HBAO+, a compute shader traces
/// one ray per pixel from the eye with HBAO+'s projection into a texture of the scene
/// colour's size, which a Vulkan blit then writes over the scene colour,
/// converting it to the scene's BGRX format, so the late
/// effects, post-processing and HUD still draw on top.
pub fn capture_scene(module: &ModuleInfo) -> bool {
    const RECORD_CB_SIG: &str = "48 89 5C 24 08    48 89 74 24 10    48 89 7C 24 18    41 56    48 83 EC 40    44 8B 54 24 70    \
         4C 8B D9    41 81 C2 FF 00 00 00    80 3D ?? ?? ?? ?? 00    74 0E    41 8B C2    25 00 FF FF FF    01 05 ?? ?? ?? ??    \
         48 63 89 D8 44 06 00    48 8B 05 ?? ?? ?? ??";
    const ALLOC_CB_SIG: &str = "48 89 5C 24 08    57    48 83 EC 40    80 3D ?? ?? ?? ?? 00    49 8B D8    8B FA    0F 85 ?? ?? ?? ??    \
         3B 15 ?? ?? ?? ??    77 2C    E8 ?? ?? ?? ??    48 8B 05 ?? ?? ?? ??    33 FF    48 89 05 ?? ?? ?? ??    89 3B    \
         48 8B 05 ?? ?? ?? ??";
    const DRAW_SIG: &str = "48 89 5C 24 18    48 89 74 24 20    57    48 83 EC 60    48 8B 72 08    48 8B D9    0F B6 4E 04    \
         85 C9    74 26    83 E9 01    74 1A    83 E9 03    74 0E";
    fn sig(tag: &'static str, signature: &'static str) -> SignatureHook {
        SignatureHook { tag, signature, offset: 0 }
    }
    let (Some(record), Some(alloc), Some(draw)) = (
        find(module, &sig("rt (constant record)", RECORD_CB_SIG)),
        find(module, &sig("rt (constant allocation)", ALLOC_CB_SIG)),
        find(module, &sig("rt (draw)", DRAW_SIG)),
    ) else {
        return false;
    };
    // MOV RAX,[g_CurCBMapped] at +0x3b; MOV RAX,[g_CBForNextRecord] at +0x42.
    let mapped = rip_target(alloc + 0x3b, 3, 7);
    let next = rip_target(record + 0x42, 3, 7);
    let hooked = hook_at(module, "rt (constant record)", record, move |ctx| unsafe { record_constants(ctx, mapped, next) })
        && hook_at(module, "rt (draw)", draw, |ctx| {
            if VIEW.load(Relaxed) {
                unsafe { capture(ctx.rcx as usize, ctx.rdx as usize) };
            }
        });
    CAPTURING.store(hooked, Relaxed);
    hooked
}

#[cfg(test)]
mod tests {
    use super::multiply;

    #[test]
    fn world_then_view() {
        // Row-vector: translate by (1, 2, 3), then rotate 90 degrees about z and translate by (10, 0, 0).
        let world = [1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., 1., 2., 3., 1.];
        let view = [0., 1., 0., 0., -1., 0., 0., 0., 0., 0., 1., 0., 10., 0., 0., 1.];
        let m = multiply(&world, &view);
        // The origin goes to (1, 2, 3), then to (-2 + 10, 1, 3).
        assert_eq!(&m[12..], &[8., 1., 3., 1.]);
        assert_eq!(&m[..12], &view[..12]);
    }
}
