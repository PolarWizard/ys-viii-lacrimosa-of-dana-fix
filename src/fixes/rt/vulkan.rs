//! Adds Vulkan's ray-tracing extensions to the device DXVK creates.

use std::ffi::{CStr, c_char, c_void};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use ash::vk::{self, Handle};
use windows::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};
use windows::core::{PCSTR, w};

use crate::utils::{ModuleInfo, detour_at, log, log_error, log_warn};

const EXTENSIONS: [&CStr; 3] =
    [ash::khr::acceleration_structure::NAME, ash::khr::ray_query::NAME, ash::khr::deferred_host_operations::NAME];

static CREATE_DEVICE: OnceLock<vk::PFN_vkCreateDevice> = OnceLock::new();
static GET_DEVICE_PROC_ADDR: OnceLock<vk::PFN_vkGetDeviceProcAddr> = OnceLock::new();
static CREATE_BUFFER: OnceLock<vk::PFN_vkCreateBuffer> = OnceLock::new();
static ENUMERATE_EXTENSIONS: OnceLock<vk::PFN_vkEnumerateDeviceExtensionProperties> = OnceLock::new();
static GET_INSTANCE_PROC_ADDR: OnceLock<vk::PFN_vkGetInstanceProcAddr> = OnceLock::new();

/// The device created with ray tracing, as its raw handle; 0 for none.
static RT_DEVICE: AtomicU64 = AtomicU64::new(0);

pub fn ray_tracing_enabled() -> bool {
    RT_DEVICE.load(Relaxed) != 0
}

pub fn ray_tracing_device() -> u64 {
    RT_DEVICE.load(Relaxed)
}

pub fn get_instance_proc_addr() -> vk::PFN_vkGetInstanceProcAddr {
    *GET_INSTANCE_PROC_ADDR.get().unwrap()
}

/// Whether `device` offers every extension ray tracing needs.
fn supports_ray_tracing(device: vk::PhysicalDevice) -> bool {
    let enumerate = ENUMERATE_EXTENSIONS.get().unwrap();
    let mut count = 0;
    if unsafe { enumerate(device, std::ptr::null(), &mut count, std::ptr::null_mut()) } != vk::Result::SUCCESS {
        return false;
    }
    let mut props = vec![vk::ExtensionProperties::default(); count as usize];
    if unsafe { enumerate(device, std::ptr::null(), &mut count, props.as_mut_ptr()) } != vk::Result::SUCCESS {
        return false;
    }
    EXTENSIONS.iter().all(|want| props.iter().any(|p| p.extension_name_as_c_str() == Ok(*want)))
}

/// Whether the create info's feature chain enables buffer device addresses,
/// which acceleration structure builds take their inputs by.
unsafe fn enables_device_addresses(info: &vk::DeviceCreateInfo) -> bool {
    let mut next = info.p_next as *const vk::BaseInStructure;
    while let Some(s) = unsafe { next.as_ref() } {
        match s.s_type {
            vk::StructureType::PHYSICAL_DEVICE_VULKAN_1_2_FEATURES => {
                let f = unsafe { &*(next as *const vk::PhysicalDeviceVulkan12Features) };
                if f.buffer_device_address == vk::TRUE {
                    return true;
                }
            }
            vk::StructureType::PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES => {
                let f = unsafe { &*(next as *const vk::PhysicalDeviceBufferDeviceAddressFeatures) };
                if f.buffer_device_address == vk::TRUE {
                    return true;
                }
            }
            _ => {}
        }
        next = s.p_next;
    }
    false
}

unsafe extern "system" fn create_device(
    physical_device: vk::PhysicalDevice,
    info: *const vk::DeviceCreateInfo<'_>,
    allocator: *const vk::AllocationCallbacks<'_>,
    device: *mut vk::Device,
) -> vk::Result {
    let original = CREATE_DEVICE.get().unwrap();
    let base = unsafe { &*info };
    if RT_DEVICE.load(Relaxed) != 0 || !supports_ray_tracing(physical_device) || !unsafe { enables_device_addresses(base) } {
        log_warn("rt: creating the Vulkan device without ray tracing (unsupported, or no buffer device addresses)");
        return unsafe { original(physical_device, info, allocator, device) };
    }
    let given = unsafe { std::slice::from_raw_parts(base.pp_enabled_extension_names, base.enabled_extension_count as usize) };
    let mut names: Vec<*const c_char> = given.to_vec();
    for want in EXTENSIONS {
        if !given.iter().any(|&n| unsafe { CStr::from_ptr(n) } == want) {
            names.push(want.as_ptr());
        }
    }
    let mut ray_query = vk::PhysicalDeviceRayQueryFeaturesKHR::default().ray_query(true);
    ray_query.p_next = base.p_next as *mut c_void;
    let mut acceleration = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default().acceleration_structure(true);
    acceleration.p_next = &mut ray_query as *mut _ as *mut c_void;
    let mut extended = *base;
    extended.p_next = &acceleration as *const _ as *const c_void;
    extended.enabled_extension_count = names.len() as u32;
    extended.pp_enabled_extension_names = names.as_ptr();
    let result = unsafe { original(physical_device, &extended, allocator, device) };
    if result == vk::Result::SUCCESS {
        let handle = unsafe { *device }.as_raw();
        RT_DEVICE.store(handle, Relaxed);
        log(&format!("rt: Vulkan device {handle:#x} created with acceleration structures and ray queries"));
        return result;
    }
    log_error(&format!("rt: the device with ray tracing failed ({result:?}), creating it without"));
    unsafe { original(physical_device, info, allocator, device) }
}

unsafe extern "system" fn get_device_proc_addr(device: vk::Device, name: *const c_char) -> vk::PFN_vkVoidFunction {
    let found = unsafe { GET_DEVICE_PROC_ADDR.get().unwrap()(device, name) };
    if let Some(f) = found
        && device.as_raw() == RT_DEVICE.load(Relaxed)
        && unsafe { CStr::from_ptr(name) } == c"vkCreateBuffer"
    {
        let _ = CREATE_BUFFER.set(unsafe { std::mem::transmute::<unsafe extern "system" fn(), vk::PFN_vkCreateBuffer>(f) });
        return Some(unsafe { std::mem::transmute::<vk::PFN_vkCreateBuffer, unsafe extern "system" fn()>(create_buffer) });
    }
    found
}

unsafe extern "system" fn create_buffer(
    device: vk::Device,
    info: *const vk::BufferCreateInfo<'_>,
    allocator: *const vk::AllocationCallbacks<'_>,
    buffer: *mut vk::Buffer,
) -> vk::Result {
    let original = CREATE_BUFFER.get().unwrap();
    let base = unsafe { &*info };
    if device.as_raw() == RT_DEVICE.load(Relaxed) && base.usage.contains(vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS) {
        let mut readable = *base;
        readable.usage |= vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR;
        return unsafe { original(device, &readable, allocator, buffer) };
    }
    unsafe { original(device, info, allocator, buffer) }
}

fn export<T>(module: windows::Win32::Foundation::HMODULE, name: &CStr) -> Option<T> {
    let f = unsafe { GetProcAddress(module, PCSTR(name.as_ptr() as *const u8)) }?;
    Some(unsafe { std::mem::transmute_copy::<unsafe extern "system" fn() -> isize, T>(&f) })
}

/// Adds the ray-tracing extensions to the Vulkan device DXVK creates, and lets
/// its buffers feed acceleration structure builds.
///
/// # How it was found
///
/// DXVK (3.2.1) loads `vulkan-1.dll`, takes `vkGetInstanceProcAddr` from its
/// exports and asks it for `vkCreateDevice` and `vkGetDeviceProcAddr`, then
/// fetches every device function through `vkGetDeviceProcAddr`. The Khronos
/// loader answers those two names with its own exported entry points, so
/// detours on the exports see DXVK's calls whenever DXVK looked them up. DXVK
/// enables no ray-tracing extension (its log lists the enabled ones), enables
/// buffer device addresses for its descriptor buffers, and suballocates D3D11
/// buffers from Vulkan buffers created with `SHADER_DEVICE_ADDRESS` usage.
///
/// # Why it works
///
/// The device is created with `VK_KHR_acceleration_structure`,
/// `VK_KHR_ray_query` and `VK_KHR_deferred_host_operations` added and their
/// features chained in front of DXVK's, which DXVK does not use and so never
/// notices. Buffers with device addresses get
/// `ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY` usage, which acceleration
/// structure builds require of their vertex, index and instance inputs. If the
/// GPU lacks an extension, or the device fails with them, it is created as
/// DXVK asked.
pub fn install() {
    let Ok(vulkan) = (unsafe { LoadLibraryW(w!("vulkan-1.dll")) }) else {
        log_warn("rt: no vulkan-1.dll, ray tracing off");
        return;
    };
    let (Some(gipa), Some(enumerate), Some(create), Some(gdpa)) = (
        export::<vk::PFN_vkGetInstanceProcAddr>(vulkan, c"vkGetInstanceProcAddr"),
        export::<vk::PFN_vkEnumerateDeviceExtensionProperties>(vulkan, c"vkEnumerateDeviceExtensionProperties"),
        export::<usize>(vulkan, c"vkCreateDevice"),
        export::<usize>(vulkan, c"vkGetDeviceProcAddr"),
    ) else {
        log_error("rt: vulkan-1.dll lacks an expected export, ray tracing off");
        return;
    };
    let _ = GET_INSTANCE_PROC_ADDR.set(gipa);
    let _ = ENUMERATE_EXTENSIONS.set(enumerate);
    let module = ModuleInfo::new(vulkan);
    let Some(original) = detour_at(&module, "rt (vkCreateDevice)", create, create_device as *const u8) else { return };
    let _ = CREATE_DEVICE.set(unsafe { std::mem::transmute::<usize, vk::PFN_vkCreateDevice>(original) });
    let Some(original) = detour_at(&module, "rt (vkGetDeviceProcAddr)", gdpa, get_device_proc_addr as *const u8) else { return };
    let _ = GET_DEVICE_PROC_ADDR.set(unsafe { std::mem::transmute::<usize, vk::PFN_vkGetDeviceProcAddr>(original) });
}
