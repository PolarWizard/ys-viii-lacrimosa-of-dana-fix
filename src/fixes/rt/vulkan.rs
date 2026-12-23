//! Adds Vulkan's ray-tracing extensions to the device DXVK creates.

use std::ffi::{CStr, c_char, c_void};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use ash::vk::{self, Handle};
use windows::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};
use windows::core::{PCSTR, w};

use crate::utils::{ModuleInfo, detour_at, log, log_error, log_warn};

const EXTENSIONS: [&CStr; 4] = [
    ash::khr::acceleration_structure::NAME,
    ash::khr::ray_query::NAME,
    ash::khr::deferred_host_operations::NAME,
    ash::khr::ray_tracing_position_fetch::NAME,
];

static CREATE_DEVICE: OnceLock<vk::PFN_vkCreateDevice> = OnceLock::new();
static ENUMERATE_EXTENSIONS: OnceLock<vk::PFN_vkEnumerateDeviceExtensionProperties> = OnceLock::new();
static GET_FEATURES: OnceLock<vk::PFN_vkGetPhysicalDeviceFeatures> = OnceLock::new();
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

/// The first extension ray tracing needs that `device` does not offer, or
/// `None` if it offers them all. A failed enumeration counts as none offered.
fn missing_extension(device: vk::PhysicalDevice) -> Option<&'static CStr> {
    let enumerate = ENUMERATE_EXTENSIONS.get().unwrap();
    let mut count = 0;
    let mut props = Vec::new();
    if unsafe { enumerate(device, std::ptr::null(), &mut count, std::ptr::null_mut()) } == vk::Result::SUCCESS {
        props = vec![vk::ExtensionProperties::default(); count as usize];
        if unsafe { enumerate(device, std::ptr::null(), &mut count, props.as_mut_ptr()) } != vk::Result::SUCCESS {
            props.clear();
        }
    }
    EXTENSIONS.into_iter().find(|want| !props.iter().any(|p| p.extension_name_as_c_str() == Ok(*want)))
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
    let without = if RT_DEVICE.load(Relaxed) != 0 {
        Some("ray tracing is already on another device".to_string())
    } else if let Some(missing) = missing_extension(physical_device) {
        Some(format!("the GPU's Vulkan driver lacks {}", missing.to_string_lossy()))
    } else if !unsafe { enables_device_addresses(base) } {
        Some("DXVK does not enable buffer device addresses".to_string())
    } else {
        None
    };
    if let Some(why) = without {
        log_warn(&format!("rt: creating the Vulkan device without ray tracing: {why}"));
        return unsafe { original(physical_device, info, allocator, device) };
    }
    let given = unsafe { std::slice::from_raw_parts(base.pp_enabled_extension_names, base.enabled_extension_count as usize) };
    let mut names: Vec<*const c_char> = given.to_vec();
    for want in EXTENSIONS {
        if !given.iter().any(|&n| unsafe { CStr::from_ptr(n) } == want) {
            names.push(want.as_ptr());
        }
    }
    let mut position_fetch = vk::PhysicalDeviceRayTracingPositionFetchFeaturesKHR::default().ray_tracing_position_fetch(true);
    position_fetch.p_next = base.p_next as *mut c_void;
    let mut ray_query = vk::PhysicalDeviceRayQueryFeaturesKHR::default().ray_query(true);
    ray_query.p_next = &mut position_fetch as *mut _ as *mut c_void;
    let mut acceleration = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default().acceleration_structure(true);
    acceleration.p_next = &mut ray_query as *mut _ as *mut c_void;
    let mut extended = *base;
    // The shadow passes keep storage images in r8 and rg32ui, two of the
    // formats Vulkan ties to this feature.
    let mut core;
    if let Some(asked) = unsafe { base.p_enabled_features.as_ref() } {
        let mut has = vk::PhysicalDeviceFeatures::default();
        unsafe { GET_FEATURES.get().unwrap()(physical_device, &mut has) };
        core = *asked;
        core.shader_storage_image_extended_formats |= has.shader_storage_image_extended_formats;
        extended.p_enabled_features = &core;
    }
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

fn export<T>(module: windows::Win32::Foundation::HMODULE, name: &CStr) -> Option<T> {
    let f = unsafe { GetProcAddress(module, PCSTR(name.as_ptr() as *const u8)) }?;
    Some(unsafe { std::mem::transmute_copy::<unsafe extern "system" fn() -> isize, T>(&f) })
}

/// Adds the ray-tracing extensions to the Vulkan device DXVK creates.
///
/// # How it was found
///
/// DXVK (3.2.1) loads `vulkan-1.dll`, takes `vkGetInstanceProcAddr` from its
/// exports and asks it for `vkCreateDevice`. The Khronos loader answers that
/// name with its own exported entry point, so a detour on the export sees
/// DXVK's call whenever DXVK looked it up. DXVK enables no ray-tracing
/// extension (its log lists the enabled ones) and enables buffer device
/// addresses for its descriptor buffers.
///
/// # Why it works
///
/// The device is created with `VK_KHR_acceleration_structure`,
/// `VK_KHR_ray_query`, `VK_KHR_deferred_host_operations` and
/// `VK_KHR_ray_tracing_position_fetch` (a hit's triangle read back from the
/// acceleration structure) added and their features chained in front of
/// DXVK's, which DXVK does not use and so never notices. DXVK names the core
/// features in `pEnabledFeatures` and leaves `shaderStorageImageExtendedFormats`
/// off, so the device is created with a copy of them that has it on where the
/// GPU supports it. DXVK's own buffers are left as they are. If the GPU lacks an extension, or the device fails
/// with them, it is created as DXVK asked.
pub fn install() {
    let Ok(vulkan) = (unsafe { LoadLibraryW(w!("vulkan-1.dll")) }) else {
        log_warn("rt: no vulkan-1.dll, ray tracing off");
        return;
    };
    let (Some(gipa), Some(enumerate), Some(features), Some(create)) = (
        export::<vk::PFN_vkGetInstanceProcAddr>(vulkan, c"vkGetInstanceProcAddr"),
        export::<vk::PFN_vkEnumerateDeviceExtensionProperties>(vulkan, c"vkEnumerateDeviceExtensionProperties"),
        export::<vk::PFN_vkGetPhysicalDeviceFeatures>(vulkan, c"vkGetPhysicalDeviceFeatures"),
        export::<usize>(vulkan, c"vkCreateDevice"),
    ) else {
        log_error("rt: vulkan-1.dll lacks an expected export, ray tracing off");
        return;
    };
    let _ = GET_INSTANCE_PROC_ADDR.set(gipa);
    let _ = ENUMERATE_EXTENSIONS.set(enumerate);
    let _ = GET_FEATURES.set(features);
    let module = ModuleInfo::new(vulkan);
    let Some(original) = detour_at(&module, "rt (vkCreateDevice)", create, create_device as *const u8) else { return };
    let _ = CREATE_DEVICE.set(unsafe { std::mem::transmute::<usize, vk::PFN_vkCreateDevice>(original) });
}
