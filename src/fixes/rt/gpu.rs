//! The Vulkan pieces the ray-traced passes share: buffers with their own
//! memory, top-level acceleration structures, compute pipelines, image views
//! and the barrier and fence wait between their steps.

use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

use ash::vk;

pub type Res<T> = Result<T, String>;

/// For the test harness: how many buffers are live, and their bytes.
#[cfg(feature = "autotest")]
pub static LIVE: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

pub fn err(what: &'static str) -> impl Fn(vk::Result) -> String {
    move |e| format!("{what}: {e:?}")
}

/// A type whose values can be read as bytes.
///
/// # Safety
///
/// Every byte of a value is initialised: the type has no padding, between
/// its fields or after them, and no field that may be uninitialised.
pub unsafe trait Plain: Copy {}

// SAFETY: numbers have no padding, nor has an array of a type without.
unsafe impl Plain for f32 {}
unsafe impl Plain for i32 {}
unsafe impl Plain for u32 {}
unsafe impl<T: Plain, const N: usize> Plain for [T; N] {}
// SAFETY: 12 floats, two 32-bit words and a 64-bit reference, 64 bytes.
unsafe impl Plain for vk::AccelerationStructureInstanceKHR {}
const _: () = assert!(size_of::<vk::AccelerationStructureInstanceKHR>() == 64);

/// The bytes of `v`, as a buffer upload or a push-constant block takes them.
pub fn bytes<T: Plain>(v: &[T]) -> &[u8] {
    // SAFETY: `Plain` values are initialised bytes, `size_of_val(v)` of them.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), size_of_val(v)) }
}

/// The bytes of one `v`.
pub fn bytes_of<T: Plain>(v: &T) -> &[u8] {
    bytes(std::slice::from_ref(v))
}

/// The shader module of the SPIR-V in `spv`.
pub fn shader_module(d: &ash::Device, spv: &[u8]) -> Res<vk::ShaderModule> {
    let code = ash::util::read_spv(&mut std::io::Cursor::new(spv)).map_err(|e| format!("shader: {e}"))?;
    unsafe { d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None) }.map_err(err("shader module"))
}

/// Whether the shaders read a hit's corners by a second ray, their
/// `CORNERS_AT_CANDIDATE`; set from the GPU's vendor before the first
/// pipeline is made.
///
/// # How it was found
///
/// On an RDNA 2 GPU with AMD's driver 26.12.1, the first frame that traced
/// a map's few hundred bottom levels and read its hits' corners lost the
/// device. A program that builds the bottom levels of `mp6201m.it3` and does
/// the same over them loses it too, and `VK_EXT_device_fault` reports an invalid read
/// past the end of the top level's memory. Building and tracing alone lose
/// nothing. `rayQueryGetIntersectionTriangleVertexPositionsEXT` on a
/// committed hit gives corners that are zero or of another triangle for most
/// pixels there, and the right ones on an NVIDIA GPU; at a candidate, or on a
/// ray ended at its first hit, the right ones on both.
///
/// # Why it works
///
/// The faulting addresses lie past the top level's start by less than the
/// size of the bottom level hit, which fits a driver that adds the hit's
/// offset in its own bottom level to the address of the structure the
/// traversal visited last. While a triangle is a candidate that is the
/// structure it is in, so the second ray stops at the candidate that is the
/// hit and reads its corners there.
pub static CORNERS_AT_CANDIDATE: AtomicBool = AtomicBool::new(false);

/// A compute pipeline of `layout` that runs the SPIR-V in `spv`, with
/// `special` as its specialisation constants, and [`CORNERS_AT_CANDIDATE`]
/// as constant 31, which a shader without it ignores. An error of the
/// pipeline's creation starts with `what`.
pub fn compute_pipeline(d: &ash::Device, layout: vk::PipelineLayout, spv: &[u8], special: Option<&vk::SpecializationInfo>, what: &str) -> Res<vk::Pipeline> {
    let module = shader_module(d, spv)?;
    let (mut entries, mut data) = special.map_or_else(Default::default, |s| unsafe {
        let entries = std::slice::from_raw_parts(s.p_map_entries, s.map_entry_count as usize);
        (entries.to_vec(), std::slice::from_raw_parts(s.p_data.cast::<u8>(), s.data_size).to_vec())
    });
    entries.push(vk::SpecializationMapEntry { constant_id: 31, offset: data.len() as u32, size: 4 });
    data.extend(u32::from(CORNERS_AT_CANDIDATE.load(Relaxed)).to_ne_bytes());
    let special = vk::SpecializationInfo::default().map_entries(&entries).data(&data);
    let shader = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main").specialization_info(&special);
    let pipeline = unsafe {
        d.create_compute_pipelines(vk::PipelineCache::null(), &[vk::ComputePipelineCreateInfo::default().stage(shader).layout(layout)], None)
    };
    unsafe { d.destroy_shader_module(module, None) };
    Ok(pipeline.map_err(|(_, e)| format!("{what}: {e:?}"))?[0])
}

/// A 2D view of mip level `level` of `image`'s first layer, as `format`
/// and of `aspect`. An error starts with `what`.
pub fn image_view(d: &ash::Device, image: vk::Image, format: vk::Format, aspect: vk::ImageAspectFlags, level: u32, what: &'static str) -> Res<vk::ImageView> {
    let range = vk::ImageSubresourceRange::default().aspect_mask(aspect).base_mip_level(level).level_count(1).layer_count(1);
    let info = vk::ImageViewCreateInfo::default().image(image).view_type(vk::ImageViewType::TYPE_2D).format(format).subresource_range(range);
    unsafe { d.create_image_view(&info, None) }.map_err(err(what))
}

/// Records a barrier that lets work in the stages `dst` read and write what
/// work in the stages `src` wrote.
pub fn barrier(d: &ash::Device, cmd: vk::CommandBuffer, src: vk::PipelineStageFlags, dst: vk::PipelineStageFlags) {
    let memory = [vk::MemoryBarrier::default()
        .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
        .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)];
    unsafe { d.cmd_pipeline_barrier(cmd, src, dst, vk::DependencyFlags::empty(), &memory, &[], &[]) };
}

/// Waits for `fence`, however long the GPU takes. A wait that times out says
/// only that the work is not done yet, so it is logged once and waited for
/// again: the objects the work uses can be neither reused nor freed before
/// it ends, and a GPU that never ends it has stopped the game's own frames
/// too. An error is a lost device or a wait the driver could not start.
pub fn wait(d: &ash::Device, fence: vk::Fence, what: &'static str) -> Res<()> {
    let mut logged = false;
    loop {
        match unsafe { d.wait_for_fences(&[fence], true, 2_000_000_000) } {
            Err(vk::Result::TIMEOUT) => {
                if !std::mem::replace(&mut logged, true) {
                    crate::utils::log_warn(&format!("rt: {what}: the GPU is not done after 2 s, still waiting"));
                }
            }
            done => return done.map_err(err(what)),
        }
    }
}

/// Whether the 256 bytes every acceleration structure build aligns its
/// scratch address to, and pads its scratch buffer by, satisfy the GPU; an
/// error names the alignment it asks for.
pub fn check_scratch_alignment(instance: &ash::Instance, physical_device: vk::PhysicalDevice) -> Res<()> {
    let mut structures = vk::PhysicalDeviceAccelerationStructurePropertiesKHR::default();
    let mut properties = vk::PhysicalDeviceProperties2::default().push_next(&mut structures);
    unsafe { instance.get_physical_device_properties2(physical_device, &mut properties) };
    match structures.min_acceleration_structure_scratch_offset_alignment {
        0..=256 => Ok(()),
        more => Err(format!("the GPU aligns build scratch to {more} bytes, over the 256 used")),
    }
}

/// A buffer with a device address. `mapped` is its host address when it is
/// host-visible, else 0.
pub struct Buffer {
    pub buffer: vk::Buffer,
    pub memory: vk::DeviceMemory,
    pub address: vk::DeviceAddress,
    pub mapped: usize,
}

impl Buffer {
    /// A buffer of `size` bytes in host-visible, coherent memory (mapped) when
    /// `host`, cached where the GPU offers it so the CPU reads it fast, else
    /// in device-local memory.
    pub fn new(
        d: &ash::Device,
        memory: &vk::PhysicalDeviceMemoryProperties,
        size: u64,
        usage: vk::BufferUsageFlags,
        host: bool,
    ) -> Res<Self> {
        let usage = usage | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        let buffer = unsafe { d.create_buffer(&vk::BufferCreateInfo::default().size(size).usage(usage), None) }
            .map_err(err("create buffer"))?;
        let req = unsafe { d.get_buffer_memory_requirements(buffer) };
        let want = if host {
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT
        } else {
            vk::MemoryPropertyFlags::DEVICE_LOCAL
        };
        let types = &memory.memory_types[..memory.memory_type_count as usize];
        let find = |want: vk::MemoryPropertyFlags| (0..types.len()).find(|&i| req.memory_type_bits & (1 << i) != 0 && types[i].property_flags.contains(want));
        let cached = if host { find(want | vk::MemoryPropertyFlags::HOST_CACHED) } else { None };
        let Some(index) = cached.or_else(|| find(want)) else {
            unsafe { d.destroy_buffer(buffer, None) };
            return Err(format!("no memory type with flags {:#x}", want.as_raw()));
        };
        let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let alloc = vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(index as u32).push_next(&mut flags);
        let memory = match unsafe { d.allocate_memory(&alloc, None) } {
            Ok(memory) => memory,
            Err(e) => {
                unsafe { d.destroy_buffer(buffer, None) };
                return Err(format!("allocate {size} bytes: {e:?}"));
            }
        };
        #[cfg(feature = "autotest")]
        {
            LIVE[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            LIVE[1].fetch_add(req.size, std::sync::atomic::Ordering::Relaxed);
        }
        let mut this = Buffer { buffer, memory, address: 0, mapped: 0 };
        let ready = (|| {
            unsafe { d.bind_buffer_memory(buffer, memory, 0) }.map_err(err("bind memory"))?;
            if host {
                this.mapped = unsafe { d.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) }.map_err(err("map"))? as usize;
            }
            this.address = unsafe { d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer)) };
            Ok(())
        })();
        match ready {
            Ok(()) => Ok(this),
            Err(e) => {
                unsafe { this.destroy(d) };
                Err(e)
            }
        }
    }

    /// Frees the buffer and its memory; the GPU must be done with them.
    pub unsafe fn destroy(self, d: &ash::Device) {
        #[cfg(feature = "autotest")]
        {
            LIVE[0].fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
            LIVE[1].fetch_sub(unsafe { d.get_buffer_memory_requirements(self.buffer) }.size, std::sync::atomic::Ordering::Relaxed);
        }
        unsafe {
            d.destroy_buffer(self.buffer, None);
            d.free_memory(self.memory, None);
        }
    }
}

/// A top-level acceleration structure with room for a set number of
/// instances, its storage and the scratch its builds use.
pub struct TopLevel {
    pub structure: vk::AccelerationStructureKHR,
    storage: Buffer,
    scratch: Buffer,
}

impl TopLevel {
    /// One sized for `max` instances. An error of its creation starts with
    /// `what`.
    // shortcut: a buffer made before a failing step is not freed, a one-off leak when a pass cannot start.
    pub fn new(
        d: &ash::Device,
        accel: &ash::khr::acceleration_structure::Device,
        memory: &vk::PhysicalDeviceMemoryProperties,
        max: u32,
        what: &'static str,
    ) -> Res<Self> {
        // The sizes depend on the count alone, not on where the instances are.
        let geometry = [instances_geometry(0)];
        let mut sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
        unsafe { accel.get_acceleration_structure_build_sizes(vk::AccelerationStructureBuildTypeKHR::DEVICE, &build_info(&geometry), &[max], &mut sizes) };
        let storage = Buffer::new(d, memory, sizes.acceleration_structure_size, vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR, false)?;
        let scratch = Buffer::new(d, memory, sizes.build_scratch_size + 256, vk::BufferUsageFlags::STORAGE_BUFFER, false)?;
        let info = vk::AccelerationStructureCreateInfoKHR::default()
            .buffer(storage.buffer)
            .size(sizes.acceleration_structure_size)
            .ty(vk::AccelerationStructureTypeKHR::TOP_LEVEL);
        let structure = unsafe { accel.create_acceleration_structure(&info, None) }.map_err(err(what))?;
        Ok(TopLevel { structure, storage, scratch })
    }

    /// Records its build from the first `count` of the 64-byte instances at
    /// the device address `instances`.
    pub fn build(&self, accel: &ash::khr::acceleration_structure::Device, cmd: vk::CommandBuffer, instances: vk::DeviceAddress, count: u32) {
        let geometry = [instances_geometry(instances)];
        let info = build_info(&geometry)
            .dst_acceleration_structure(self.structure)
            .scratch_data(vk::DeviceOrHostAddressKHR { device_address: self.scratch.address.next_multiple_of(256) });
        let range = [vk::AccelerationStructureBuildRangeInfoKHR::default().primitive_count(count)];
        unsafe { accel.cmd_build_acceleration_structures(cmd, &[info], &[&range]) };
    }

    /// Frees it and its buffers; the GPU must be done with them.
    pub unsafe fn destroy(self, d: &ash::Device, accel: &ash::khr::acceleration_structure::Device) {
        unsafe {
            accel.destroy_acceleration_structure(self.structure, None);
            self.storage.destroy(d);
            self.scratch.destroy(d);
        }
    }
}

fn instances_geometry(address: vk::DeviceAddress) -> vk::AccelerationStructureGeometryKHR<'static> {
    vk::AccelerationStructureGeometryKHR::default().geometry_type(vk::GeometryTypeKHR::INSTANCES).geometry(
        vk::AccelerationStructureGeometryDataKHR {
            instances: vk::AccelerationStructureGeometryInstancesDataKHR::default()
                .data(vk::DeviceOrHostAddressConstKHR { device_address: address }),
        },
    )
}

fn build_info<'a>(geometry: &'a [vk::AccelerationStructureGeometryKHR<'a>]) -> vk::AccelerationStructureBuildGeometryInfoKHR<'a> {
    vk::AccelerationStructureBuildGeometryInfoKHR::default()
        .ty(vk::AccelerationStructureTypeKHR::TOP_LEVEL)
        .flags(vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE)
        .geometries(geometry)
}
