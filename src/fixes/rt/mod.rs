//! Ray tracing on DXVK's Vulkan device, when the game runs on DXVK.

mod gpu;
mod selftest;
pub mod timing;
pub mod view;
mod vulkan;

#[cfg(feature = "autotest")]
pub use gpu::LIVE;
pub use view::around_hbao;

use std::ffi::c_void;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::time::{Duration, Instant};

use ash::vk::{self, Handle};
use windows::Win32::System::LibraryLoader::{GetModuleFileNameW, GetModuleHandleW};
use windows::Win32::System::SystemInformation::GetSystemDirectoryW;
use windows::core::{GUID, w};

use crate::utils::{ModuleInfo, log, log_error, log_warn};

/// `IDXGIVkInteropDevice`: DXVK's interface for running Vulkan work on the
/// device behind a D3D11 device.
const INTEROP_DEVICE: GUID = GUID::from_u128(0xe2ef5fa5_dc21_4af7_90c4_f67ef6a09323);

/// The methods of `IDXGIVkInteropDevice` after `IUnknown`, in vtable order.
#[repr(C)]
struct InteropVtbl {
    query_interface: usize,
    add_ref: usize,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
    get_vulkan_handles: unsafe extern "system" fn(*mut c_void, *mut vk::Instance, *mut vk::PhysicalDevice, *mut vk::Device),
    get_submission_queue: unsafe extern "system" fn(*mut c_void, *mut vk::Queue, *mut u32),
    transition_surface_layout: unsafe extern "system" fn(*mut c_void, *mut c_void, *const vk::ImageSubresourceRange, vk::ImageLayout, vk::ImageLayout),
    flush_rendering_commands: unsafe extern "system" fn(*mut c_void),
    lock_submission_queue: unsafe extern "system" fn(*mut c_void),
    release_submission_queue: unsafe extern "system" fn(*mut c_void),
}

/// DXVK's device as Vulkan handles, with its interop interface for queue
/// access.
pub struct Interop {
    this: usize,
    pub instance: vk::Instance,
    pub physical_device: vk::PhysicalDevice,
    pub device: vk::Device,
    pub queue: vk::Queue,
    pub queue_family: u32,
}

impl Interop {
    fn vtbl(&self) -> &InteropVtbl {
        unsafe { &**(self.this as *const *const InteropVtbl) }
    }

    /// Runs `f` with DXVK's submission queue to itself.
    pub fn with_queue<T>(&self, f: impl FnOnce() -> T) -> T {
        let this = self.this as *mut c_void;
        unsafe { (self.vtbl().lock_submission_queue)(this) };
        let result = f();
        unsafe { (self.vtbl().release_submission_queue)(this) };
        result
    }

    /// Submits DXVK's recorded D3D11 work, so Vulkan work submitted after it
    /// runs after it.
    pub fn flush(&self) {
        unsafe { (self.vtbl().flush_rendering_commands)(self.this as *mut c_void) };
    }

    /// Records, in DXVK's D3D11 work, a layout change of the image behind an
    /// `IDXGIVkInteropSurface`.
    fn transition(&self, surface: usize, aspect: vk::ImageAspectFlags, from: vk::ImageLayout, to: vk::ImageLayout) {
        let range = vk::ImageSubresourceRange::default().aspect_mask(aspect).level_count(1).layer_count(1);
        unsafe { (self.vtbl().transition_surface_layout)(self.this as *mut c_void, surface as *mut c_void, &range, from, to) };
    }

    /// Submits `cmd`, which uses `images` in GENERAL, after DXVK's work so
    /// far and before its later work: DXVK moves the images to GENERAL and
    /// submits its pending work, `cmd` follows it on the same queue, and
    /// DXVK's next work starts by moving the images back, whether or not the
    /// submit succeeded. Returns the submit's result and the CPU time of the
    /// flush and the submit.
    pub fn submit_after_dxvk(&self, d: &ash::Device, cmd: vk::CommandBuffer, fence: vk::Fence, images: &[Lent]) -> (ash::prelude::VkResult<()>, Duration) {
        let general = vk::ImageLayout::GENERAL;
        for image in images {
            self.transition(image.surface, image.aspects, image.layout, general);
        }
        let started = Instant::now();
        self.flush();
        let cmds = [cmd];
        let submitted = self.with_queue(|| unsafe { d.queue_submit(self.queue, &[vk::SubmitInfo::default().command_buffers(&cmds)], fence) });
        let took = started.elapsed();
        for image in images.iter().rev() {
            self.transition(image.surface, image.aspects, general, image.layout);
        }
        (submitted, took)
    }
}

/// One of DXVK's images that a pass of ours uses in GENERAL: its
/// `IDXGIVkInteropSurface`, the aspects its format has, and the layout DXVK
/// keeps it in.
#[derive(Clone, Copy)]
pub struct Lent {
    pub surface: usize,
    pub aspects: vk::ImageAspectFlags,
    pub layout: vk::ImageLayout,
}

static INTEROP: OnceLock<Interop> = OnceLock::new();

/// For the test harness: the process's use and budget of the GPU's
/// device-local heaps in bytes, as VK_EXT_memory_budget reports them; none
/// without the Vulkan device or when the budget reads 0.
#[cfg(feature = "autotest")]
pub fn vram() -> Option<(u64, u64)> {
    let interop = INTEROP.get()?;
    let static_fn = ash::StaticFn { get_instance_proc_addr: vulkan::get_instance_proc_addr() };
    let instance = unsafe { ash::Instance::load(&static_fn, interop.instance) };
    let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
    let mut properties = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);
    unsafe { instance.get_physical_device_memory_properties2(interop.physical_device, &mut properties) };
    let heaps = properties.memory_properties;
    let local = (0..heaps.memory_heap_count as usize).filter(|&i| heaps.memory_heaps[i].flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL));
    let (used, total) = local.fold((0, 0), |(used, total), i| (used + budget.heap_usage[i], total + budget.heap_budget[i]));
    (total > 0).then_some((used, total))
}

/// Whether the d3d11.dll in use is not the system's, so a wrapper such as
/// DXVK is in place.
fn d3d11_is_wrapped() -> bool {
    let Ok(d3d11) = (unsafe { GetModuleHandleW(w!("d3d11.dll")) }) else { return false };
    let mut path = [0u16; 520];
    let len = unsafe { GetModuleFileNameW(Some(d3d11), &mut path) } as usize;
    let mut system = [0u16; 260];
    let system_len = unsafe { GetSystemDirectoryW(Some(&mut system)) } as usize;
    let path = String::from_utf16_lossy(&path[..len]).to_lowercase();
    let system = String::from_utf16_lossy(&system[..system_len]).to_lowercase();
    !path.starts_with(&system)
}

/// Whether the config's `[ray_tracing]` traces anything; if not, DXVK's
/// device is created as DXVK asks.
static ENABLED: AtomicBool = AtomicBool::new(false);

/// Called from the config before the device-creation hook goes in: ray
/// tracing on DXVK's device, with those of the occlusion, the sun shadows
/// and the water reflections asked for on from the first frame they can run.
pub fn enable(occlusion: bool, shadows: bool, reflections: bool) {
    ENABLED.store(true, Relaxed);
    view::switch_on(occlusion, shadows, reflections);
    let on = |b: bool| if b { "on" } else { "off" };
    log(&format!(
        "rt: occlusion {}, sun shadows {}, water reflections {} ([ray_tracing] in the config)",
        on(occlusion),
        on(shadows),
        on(reflections)
    ));
}

/// Called by the device-creation hook before the game's D3D11 device is
/// created: with ray tracing enabled and a d3d11.dll other than the system's,
/// installs the Vulkan hooks that add ray tracing to the device DXVK is about
/// to create.
pub fn before_device_creation() {
    static ONCE: OnceLock<()> = OnceLock::new();
    ONCE.get_or_init(|| {
        if ENABLED.load(Relaxed) && d3d11_is_wrapped() {
            vulkan::install();
        }
    });
}

/// Called by the device-creation hook with the new D3D11 device: when DXVK's
/// device has ray tracing, takes its Vulkan handles and runs the self-test.
/// With ray tracing enabled and no such device (the system's d3d11.dll,
/// another wrapper, or a GPU without the extensions), logs once that the
/// game's own effects stay.
pub fn after_device_creation(device: *mut c_void) {
    if device.is_null() || INTEROP.get().is_some() {
        return;
    }
    if !vulkan::ray_tracing_enabled() {
        static WARNED: AtomicBool = AtomicBool::new(false);
        if ENABLED.load(Relaxed) && !WARNED.swap(true, Relaxed) {
            log_warn("rt: the D3D11 device is not DXVK's with ray tracing, so the game draws its own occlusion, shadows and water");
        }
        return;
    }
    let mut this: *mut c_void = std::ptr::null_mut();
    let query: unsafe extern "system" fn(*mut c_void, *const GUID, *mut *mut c_void) -> i32 =
        unsafe { std::mem::transmute(**(device as *const *const usize)) };
    if unsafe { query(device, &INTEROP_DEVICE, &mut this) } < 0 || this.is_null() {
        log_error("rt: the D3D11 device has no DXVK interop interface");
        return;
    }
    let vtbl = unsafe { &**(this as *const *const InteropVtbl) };
    let mut interop = Interop {
        this: this as usize,
        instance: vk::Instance::null(),
        physical_device: vk::PhysicalDevice::null(),
        device: vk::Device::null(),
        queue: vk::Queue::null(),
        queue_family: 0,
    };
    unsafe {
        (vtbl.get_vulkan_handles)(this, &mut interop.instance, &mut interop.physical_device, &mut interop.device);
        (vtbl.get_submission_queue)(this, &mut interop.queue, &mut interop.queue_family);
    }
    if interop.device.as_raw() != vulkan::ray_tracing_device() {
        log_error("rt: DXVK's device is not the one created with ray tracing");
        unsafe { (vtbl.release)(this) };
        return;
    }
    log(&format!("rt: DXVK device {:#x}, queue family {}", interop.device.as_raw(), interop.queue_family));
    let interop = INTEROP.get_or_init(|| interop);
    match selftest::run(vulkan::get_instance_proc_addr(), interop) {
        Ok(t) if t == [1.0, 1.0, -1.0, -1.0] => log(&format!("rt: self-test passed (hit distances {t:?})")),
        Ok(t) => return log_error(&format!("rt: self-test FAILED (hit distances {t:?}, expected [1, 1, -1, -1])")),
        Err(e) => return log_error(&format!("rt: self-test failed: {e}")),
    }
    if let Ok(exe) = unsafe { GetModuleHandleW(None) } {
        view::capture_scene(&ModuleInfo::new(exe));
    }
}
