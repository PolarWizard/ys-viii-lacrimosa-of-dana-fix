//! A one-triangle ray query on DXVK's device and queue, run once at startup.

use ash::vk;

use super::Interop;

const SHADER: &[u8] = include_bytes!("shaders/selftest.spv");

type Res<T> = Result<T, String>;

fn err(what: &'static str) -> impl Fn(vk::Result) -> String {
    move |e| format!("{what}: {e:?}")
}

/// A host-visible buffer with a device address, and what to free.
struct Buffer {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    address: vk::DeviceAddress,
}

struct Gpu {
    device: ash::Device,
    memory: vk::PhysicalDeviceMemoryProperties,
    buffers: Vec<Buffer>,
}

impl Gpu {
    fn buffer(&mut self, size: u64, usage: vk::BufferUsageFlags, data: &[u8]) -> Res<usize> {
        let d = &self.device;
        let usage = usage | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        let buffer = unsafe { d.create_buffer(&vk::BufferCreateInfo::default().size(size).usage(usage), None) }
            .map_err(err("create buffer"))?;
        let req = unsafe { d.get_buffer_memory_requirements(buffer) };
        let want = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let types = &self.memory.memory_types[..self.memory.memory_type_count as usize];
        let Some(index) = (0..types.len()).find(|&i| req.memory_type_bits & (1 << i) != 0 && types[i].property_flags.contains(want))
        else {
            unsafe { d.destroy_buffer(buffer, None) };
            return Err("no host-visible memory type".into());
        };
        let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let alloc = vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(index as u32).push_next(&mut flags);
        let memory = unsafe { d.allocate_memory(&alloc, None) }.map_err(err("allocate memory"))?;
        self.buffers.push(Buffer { buffer, memory, address: 0 });
        unsafe { d.bind_buffer_memory(buffer, memory, 0) }.map_err(err("bind memory"))?;
        if !data.is_empty() {
            let ptr = unsafe { d.map_memory(memory, 0, size, vk::MemoryMapFlags::empty()) }.map_err(err("map"))?;
            unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), ptr as *mut u8, data.len()) };
            unsafe { d.unmap_memory(memory) };
        }
        let last = self.buffers.len() - 1;
        self.buffers[last].address = unsafe { d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer)) };
        Ok(last)
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        for b in &self.buffers {
            unsafe {
                self.device.destroy_buffer(b.buffer, None);
                self.device.free_memory(b.memory, None);
            }
        }
    }
}

fn bytes<T: Copy>(v: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}

/// Builds an acceleration structure for one triangle, traces four rays at it
/// from a compute shader and returns their hit distances (-1 for a miss).
pub fn run(gipa: vk::PFN_vkGetInstanceProcAddr, vk_: &Interop) -> Res<[f32; 4]> {
    let static_fn = ash::StaticFn { get_instance_proc_addr: gipa };
    let instance = unsafe { ash::Instance::load(&static_fn, vk_.instance) };
    let device = unsafe { ash::Device::load(instance.fp_v1_0(), vk_.device) };
    let accel = ash::khr::acceleration_structure::Device::new(&instance, &device);
    let memory = unsafe { instance.get_physical_device_memory_properties(vk_.physical_device) };
    let mut gpu = Gpu { device: device.clone(), memory, buffers: Vec::new() };
    let d = &device;

    let input = vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR;
    let storage = vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR;
    let scratch_usage = vk::BufferUsageFlags::STORAGE_BUFFER;
    let vertices = gpu.buffer(36, input, bytes(&[0f32, 0., 0., 1., 0., 0., 0., 1., 0.]))?;
    let indices = gpu.buffer(12, input, bytes(&[0u32, 1, 2]))?;
    let results = gpu.buffer(16, vk::BufferUsageFlags::STORAGE_BUFFER, &[])?;

    // Bottom level: the triangle.
    let triangles = vk::AccelerationStructureGeometryTrianglesDataKHR::default()
        .vertex_format(vk::Format::R32G32B32_SFLOAT)
        .vertex_data(vk::DeviceOrHostAddressConstKHR { device_address: gpu.buffers[vertices].address })
        .vertex_stride(12)
        .max_vertex(2)
        .index_type(vk::IndexType::UINT32)
        .index_data(vk::DeviceOrHostAddressConstKHR { device_address: gpu.buffers[indices].address });
    let blas_geometry = [vk::AccelerationStructureGeometryKHR::default()
        .geometry_type(vk::GeometryTypeKHR::TRIANGLES)
        .geometry(vk::AccelerationStructureGeometryDataKHR { triangles })
        .flags(vk::GeometryFlagsKHR::OPAQUE)];
    let mut structures = Vec::new();
    let mut build = |gpu: &mut Gpu, ty, geometry: &[vk::AccelerationStructureGeometryKHR]| -> Res<(vk::AccelerationStructureKHR, usize, vk::AccelerationStructureBuildGeometryInfoKHR<'static>)> {
        let info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
            .ty(ty)
            .flags(vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE)
            .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
            .geometries(geometry);
        let mut sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
        unsafe { accel.get_acceleration_structure_build_sizes(vk::AccelerationStructureBuildTypeKHR::DEVICE, &info, &[1], &mut sizes) };
        let backing = gpu.buffer(sizes.acceleration_structure_size, storage, &[])?;
        let scratch = gpu.buffer(sizes.build_scratch_size + 256, scratch_usage, &[])?;
        let structure = unsafe {
            accel.create_acceleration_structure(
                &vk::AccelerationStructureCreateInfoKHR::default()
                    .buffer(gpu.buffers[backing].buffer)
                    .size(sizes.acceleration_structure_size)
                    .ty(ty),
                None,
            )
        }
        .map_err(err("create acceleration structure"))?;
        structures.push(structure);
        let scratch_address = (gpu.buffers[scratch].address + 255) & !255;
        let mut info = info.dst_acceleration_structure(structure).scratch_data(vk::DeviceOrHostAddressKHR { device_address: scratch_address });
        info.p_geometries = geometry.as_ptr();
        Ok((structure, backing, unsafe { std::mem::transmute::<vk::AccelerationStructureBuildGeometryInfoKHR<'_>, vk::AccelerationStructureBuildGeometryInfoKHR<'static>>(info) }))
    };
    let (blas, _, blas_build) = build(&mut gpu, vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL, &blas_geometry)?;
    let blas_address = unsafe {
        accel.get_acceleration_structure_device_address(&vk::AccelerationStructureDeviceAddressInfoKHR::default().acceleration_structure(blas))
    };

    // Top level: one instance of it with the identity transform.
    let instance_data = vk::AccelerationStructureInstanceKHR {
        transform: vk::TransformMatrixKHR { matrix: [1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0.] },
        instance_custom_index_and_mask: vk::Packed24_8::new(0, 0xff),
        instance_shader_binding_table_record_offset_and_flags: vk::Packed24_8::new(
            0,
            vk::GeometryInstanceFlagsKHR::TRIANGLE_FACING_CULL_DISABLE.as_raw() as u8,
        ),
        acceleration_structure_reference: vk::AccelerationStructureReferenceKHR { device_handle: blas_address },
    };
    let instances = gpu.buffer(64, input, bytes(&[instance_data]))?;
    let tlas_geometry = [vk::AccelerationStructureGeometryKHR::default()
        .geometry_type(vk::GeometryTypeKHR::INSTANCES)
        .geometry(vk::AccelerationStructureGeometryDataKHR {
            instances: vk::AccelerationStructureGeometryInstancesDataKHR::default()
                .data(vk::DeviceOrHostAddressConstKHR { device_address: gpu.buffers[instances].address }),
        })];
    let (tlas, _, tlas_build) = build(&mut gpu, vk::AccelerationStructureTypeKHR::TOP_LEVEL, &tlas_geometry)?;

    // The compute pipeline: binding 0 the scene, binding 1 the results.
    let bindings = [
        vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::COMPUTE),
        vk::DescriptorSetLayoutBinding::default()
            .binding(1)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::COMPUTE),
    ];
    let set_layout = unsafe { d.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings), None) }
        .map_err(err("descriptor set layout"))?;
    let pool_sizes = [
        vk::DescriptorPoolSize { ty: vk::DescriptorType::ACCELERATION_STRUCTURE_KHR, descriptor_count: 1 },
        vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_BUFFER, descriptor_count: 1 },
    ];
    let pool = unsafe { d.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(1).pool_sizes(&pool_sizes), None) }
        .map_err(err("descriptor pool"))?;
    let set = unsafe { d.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&[set_layout])) }
        .map_err(err("descriptor set"))?[0];
    let tlases = [tlas];
    let mut scene = vk::WriteDescriptorSetAccelerationStructureKHR::default().acceleration_structures(&tlases);
    let result_info = [vk::DescriptorBufferInfo { buffer: gpu.buffers[results].buffer, offset: 0, range: 16 }];
    let writes = [
        vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR)
            .descriptor_count(1)
            .push_next(&mut scene),
        vk::WriteDescriptorSet::default().dst_set(set).dst_binding(1).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&result_info),
    ];
    unsafe { d.update_descriptor_sets(&writes, &[]) };
    let code = ash::util::read_spv(&mut std::io::Cursor::new(SHADER)).map_err(|e| format!("shader: {e}"))?;
    let module = unsafe { d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None) }.map_err(err("shader module"))?;
    let layout = unsafe { d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&[set_layout]), None) }
        .map_err(err("pipeline layout"))?;
    let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
    let pipeline = unsafe { d.create_compute_pipelines(vk::PipelineCache::null(), &[vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)], None) }
        .map_err(|(_, e)| format!("compute pipeline: {e:?}"))?[0];

    // Record: build both levels, trace, make the results visible to the host.
    let command_pool = unsafe { d.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(vk_.queue_family), None) }
        .map_err(err("command pool"))?;
    let cmd = unsafe {
        d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(command_pool).command_buffer_count(1))
    }
    .map_err(err("command buffer"))?[0];
    let barrier = |src_stage, src, dst_stage, dst| unsafe {
        d.cmd_pipeline_barrier(
            cmd,
            src_stage,
            dst_stage,
            vk::DependencyFlags::empty(),
            &[vk::MemoryBarrier::default().src_access_mask(src).dst_access_mask(dst)],
            &[],
            &[],
        )
    };
    let one = [vk::AccelerationStructureBuildRangeInfoKHR::default().primitive_count(1)];
    unsafe {
        d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))
            .map_err(err("begin"))?;
        accel.cmd_build_acceleration_structures(cmd, &[blas_build], &[&one]);
    }
    let build_stage = vk::PipelineStageFlags::ACCELERATION_STRUCTURE_BUILD_KHR;
    barrier(build_stage, vk::AccessFlags::ACCELERATION_STRUCTURE_WRITE_KHR, build_stage, vk::AccessFlags::ACCELERATION_STRUCTURE_READ_KHR);
    unsafe { accel.cmd_build_acceleration_structures(cmd, &[tlas_build], &[&one]) };
    barrier(build_stage, vk::AccessFlags::ACCELERATION_STRUCTURE_WRITE_KHR, vk::PipelineStageFlags::COMPUTE_SHADER, vk::AccessFlags::ACCELERATION_STRUCTURE_READ_KHR);
    unsafe {
        d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
        d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, layout, 0, &[set], &[]);
        d.cmd_dispatch(cmd, 1, 1, 1);
    }
    barrier(vk::PipelineStageFlags::COMPUTE_SHADER, vk::AccessFlags::SHADER_WRITE, vk::PipelineStageFlags::HOST, vk::AccessFlags::HOST_READ);
    unsafe { d.end_command_buffer(cmd) }.map_err(err("end"))?;

    // Submit on DXVK's queue while it is ours, then wait.
    let fence = unsafe { d.create_fence(&vk::FenceCreateInfo::default(), None) }.map_err(err("fence"))?;
    let cmds = [cmd];
    let submitted = vk_.with_queue(|| unsafe { d.queue_submit(vk_.queue, &[vk::SubmitInfo::default().command_buffers(&cmds)], fence) });
    let waited = submitted.and_then(|_| unsafe { d.wait_for_fences(&[fence], true, 2_000_000_000) });
    let mut t = [0f32; 4];
    if waited.is_ok() {
        let memory = gpu.buffers[results].memory;
        let ptr = unsafe { d.map_memory(memory, 0, 16, vk::MemoryMapFlags::empty()) }.map_err(err("map results"))?;
        unsafe { std::ptr::copy_nonoverlapping(ptr as *const f32, t.as_mut_ptr(), 4) };
        unsafe { d.unmap_memory(memory) };
    }

    unsafe {
        d.destroy_fence(fence, None);
        d.destroy_command_pool(command_pool, None);
        d.destroy_pipeline(pipeline, None);
        d.destroy_pipeline_layout(layout, None);
        d.destroy_shader_module(module, None);
        d.destroy_descriptor_pool(pool, None);
        d.destroy_descriptor_set_layout(set_layout, None);
        for s in structures {
            accel.destroy_acceleration_structure(s, None);
        }
    }
    waited.map_err(err("submit or wait"))?;
    Ok(t)
}
