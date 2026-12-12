//! Which draws' colour textures cut their surfaces away, so the traced scene
//! leaves them out: grass clumps, flower patches and other cards whose
//! texture is mostly see-through.

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

use ash::vk;
use windows::Win32::Graphics::Direct3D11::{D3D11_TEXTURE2D_DESC, ID3D11Texture2D};
use windows::core::{GUID, Interface};

use super::super::gpu::{Buffer, Res, err};
use super::{Draw, Surface, log};

const CUTOUT_SHADER: &[u8] = include_bytes!("../shaders/cutout.spv");

/// The private data each measured texture carries: [`SOLID`], [`CUT_OUT`],
/// or [`REPORTED`] for a cut-out texture whose draws left out are logged.
/// It goes with the texture, so a texture freed and another made at its
/// address starts unmeasured.
const MEASURED: GUID = GUID::from_u128(0x6c1f4e7a_29b3_4d0e_9a51_c8d27f30b6e4);
const SOLID: u8 = 1;
const CUT_OUT: u8 = 2;
const REPORTED: u8 = 3;

/// The most textures measured in one frame; the rest wait for the next.
const MAX_MEASURED: u32 = 256;

/// The share of a texture's texels below its reference alpha past which its
/// draws are left out.
const CUT_SHARE: f32 = 0.05;

/// The mip level measured is the first no wider or taller than this; on a
/// larger level (a texture with too few mips) the count samples a grid this
/// size spread over it, as `cutout.comp` does.
const MEASURED_SIZE: u32 = 128;

/// A texture being measured, with its counter's texel total and the view
/// the count reads.
struct Measuring {
    texture: ID3D11Texture2D,
    texels: u32,
    view: vk::ImageView,
}

pub(super) struct Cutouts {
    pipeline: vk::Pipeline,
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
    /// Draws left out of the last frame's scene as cut out.
    pub(super) left_out: u32,
}

/// The first of a texture's `levels` mip levels no wider or taller than
/// [`MEASURED_SIZE`], or its last.
fn measured_level(width: u32, height: u32, levels: u32) -> u32 {
    let levels = levels.max(1);
    (0..levels).find(|l| width.max(height) >> l <= MEASURED_SIZE).unwrap_or(levels - 1)
}

fn measured(texture: &ID3D11Texture2D) -> Option<u8> {
    let (mut value, mut size) = (0u8, 1u32);
    unsafe { texture.GetPrivateData(&MEASURED, &mut size, Some((&raw mut value).cast::<c_void>())) }.ok()?;
    Some(value)
}

fn mark(texture: &ID3D11Texture2D, value: u8) {
    // A texture left unmarked is only measured again.
    let _ = unsafe { texture.SetPrivateData(&MEASURED, 1, Some((&raw const value).cast::<c_void>())) };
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
        let pool_sizes = [
            vk::DescriptorPoolSize { ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER, descriptor_count: MAX_MEASURED },
            vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_BUFFER, descriptor_count: MAX_MEASURED },
        ];
        let pool = unsafe { d.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(MAX_MEASURED).pool_sizes(&pool_sizes), None) }
            .map_err(err("cut-out descriptor pool"))?;
        let push = [vk::PushConstantRange { stage_flags: stage, offset: 0, size: 8 }];
        let layout = unsafe {
            d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&[set_layout]).push_constant_ranges(&push), None)
        }
        .map_err(err("cut-out pipeline layout"))?;
        let code = ash::util::read_spv(&mut std::io::Cursor::new(CUTOUT_SHADER)).map_err(|e| format!("shader: {e}"))?;
        let module = unsafe { d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None) }.map_err(err("shader module"))?;
        let shader = vk::PipelineShaderStageCreateInfo::default().stage(stage).module(module).name(c"main");
        let pipeline = unsafe {
            d.create_compute_pipelines(vk::PipelineCache::null(), &[vk::ComputePipelineCreateInfo::default().stage(shader).layout(layout)], None)
        };
        unsafe { d.destroy_shader_module(module, None) };
        let pipeline = pipeline.map_err(|(_, e)| format!("cut-out pipeline: {e:?}"))?[0];
        let counts = Buffer::new(d, memory, u64::from(MAX_MEASURED) * 4, vk::BufferUsageFlags::STORAGE_BUFFER, true)?;
        Ok(Cutouts { pipeline, layout, set_layout, pool, counts, queued: Vec::new(), measuring: Vec::new(), left_out: 0 })
    }

    /// Leaves out of `draws` those whose colour texture is cut out, and those
    /// whose texture is not measured yet, which this queues. The first frame
    /// a cut-out texture leaves draws out, it logs how many and their index
    /// total, which shows a texture shared with large solid geometry.
    pub(super) fn leave_out(&mut self, draws: &mut Vec<Draw>) {
        self.left_out = 0;
        // Cut-out textures not reported yet, with their draws and indices.
        let mut first: Vec<(ID3D11Texture2D, u32, u32)> = Vec::new();
        draws.retain(|d| {
            let Some((texture, reference)) = &d.texture else { return true };
            match measured(texture) {
                Some(SOLID) => return true,
                Some(CUT_OUT) => match first.iter_mut().find(|f| f.0.as_raw() == texture.as_raw()) {
                    Some(f) => (f.1, f.2) = (f.1 + 1, f.2 + d.indices),
                    None => first.push((texture.clone(), 1, d.indices)),
                },
                Some(_) => {}
                None => {
                    if self.queued.len() < MAX_MEASURED as usize && !self.queued.iter().any(|(t, _)| t.as_raw() == texture.as_raw()) {
                        self.queued.push((texture.clone(), *reference));
                    }
                    return false;
                }
            }
            self.left_out += 1;
            false
        });
        for (texture, count, indices) in first {
            let mut desc = D3D11_TEXTURE2D_DESC::default();
            unsafe { texture.GetDesc(&mut desc) };
            log(&format!("rt: cut-out texture {}x{} (format {}) leaves out {count} draws, {indices} indices", desc.Width, desc.Height, desc.Format.0));
            mark(&texture, REPORTED);
        }
    }

    /// A view of the level of `texture` to measure, the layout it is read
    /// in, and the width and height of the grid the count samples on it.
    fn level_view(d: &ash::Device, texture: &ID3D11Texture2D) -> Res<(vk::ImageView, vk::ImageLayout, u32, u32)> {
        let surface = unsafe { Surface::of(texture) }?;
        // DXVK keeps a texture between its commands in this layout.
        if ![vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL, vk::ImageLayout::GENERAL].contains(&surface.layout) {
            return Err(format!("image layout {}", surface.layout.as_raw()));
        }
        let mut desc = D3D11_TEXTURE2D_DESC::default();
        unsafe { texture.GetDesc(&mut desc) };
        let level = measured_level(desc.Width, desc.Height, desc.MipLevels);
        let range = vk::ImageSubresourceRange::default().aspect_mask(vk::ImageAspectFlags::COLOR).base_mip_level(level).level_count(1).layer_count(1);
        let view = unsafe {
            d.create_image_view(
                &vk::ImageViewCreateInfo::default().image(surface.image).view_type(vk::ImageViewType::TYPE_2D).format(surface.format).subresource_range(range),
                None,
            )
        }
        .map_err(err("image view"))?;
        let grid = |size: u32| (size >> level).clamp(1, MEASURED_SIZE);
        Ok((view, surface.layout, grid(desc.Width), grid(desc.Height)))
    }

    /// Records into `cmd` a count of each queued texture's see-through
    /// texels; textures that cannot be measured are taken as solid.
    pub(super) fn record(&mut self, d: &ash::Device, cmd: vk::CommandBuffer, sampler: vk::Sampler) -> Res<()> {
        if self.queued.is_empty() {
            return Ok(());
        }
        unsafe { std::ptr::write_bytes(self.counts.mapped as *mut u32, 0, self.queued.len()) };
        unsafe { d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipeline) };
        for (texture, reference) in std::mem::take(&mut self.queued) {
            let (view, layout, width, height) = match Self::level_view(d, &texture) {
                Ok(v) => v,
                Err(e) => {
                    static LOGGED: AtomicBool = AtomicBool::new(false);
                    if !LOGGED.swap(true, Relaxed) {
                        log(&format!("rt: a colour texture cannot be measured, taken as solid: {e}"));
                    }
                    mark(&texture, SOLID);
                    continue;
                }
            };
            let set = unsafe { d.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(self.pool).set_layouts(&[self.set_layout])) }
                .map_err(err("cut-out descriptor set"))?[0];
            let image = [vk::DescriptorImageInfo { sampler, image_view: view, image_layout: layout }];
            let buffer = [vk::DescriptorBufferInfo { buffer: self.counts.buffer, offset: 0, range: vk::WHOLE_SIZE }];
            let writes = [
                vk::WriteDescriptorSet::default().dst_set(set).dst_binding(0).descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER).image_info(&image),
                vk::WriteDescriptorSet::default().dst_set(set).dst_binding(1).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&buffer),
            ];
            let slot = self.measuring.len() as u32;
            unsafe {
                d.update_descriptor_sets(&writes, &[]);
                d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, self.layout, 0, &[set], &[]);
                let push = [slot.to_ne_bytes(), reference.to_ne_bytes()].concat();
                d.cmd_push_constants(cmd, self.layout, vk::ShaderStageFlags::COMPUTE, 0, &push);
                d.cmd_dispatch(cmd, width.div_ceil(8), height.div_ceil(8), 1);
            }
            self.measuring.push(Measuring { texture, texels: width * height, view });
        }
        let to_host = [vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::SHADER_WRITE).dst_access_mask(vk::AccessFlags::HOST_READ)];
        unsafe { d.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::HOST, vk::DependencyFlags::empty(), &to_host, &[], &[]) };
        Ok(())
    }

    /// Marks the textures measured in the frame the GPU just finished, and
    /// frees what measuring them took.
    pub(super) fn read(&mut self, d: &ash::Device) {
        if self.measuring.is_empty() {
            return;
        }
        let counts = unsafe { std::slice::from_raw_parts(self.counts.mapped as *const u32, self.measuring.len()) };
        for (m, &cut) in self.measuring.drain(..).zip(counts) {
            let share = cut as f32 / m.texels as f32;
            let value = if share > CUT_SHARE { CUT_OUT } else { SOLID };
            mark(&m.texture, value);
            if value == CUT_OUT {
                let mut desc = D3D11_TEXTURE2D_DESC::default();
                unsafe { m.texture.GetDesc(&mut desc) };
                log(&format!("rt: texture {}x{} (format {}) is {:.0}% see-through: its draws are left out", desc.Width, desc.Height, desc.Format.0, share * 100.0));
            }
            unsafe { d.destroy_image_view(m.view, None) };
        }
        let _ = unsafe { d.reset_descriptor_pool(self.pool, vk::DescriptorPoolResetFlags::empty()) };
    }
}

#[cfg(test)]
mod tests {
    use super::measured_level;

    #[test]
    fn level_fits_or_is_the_last() {
        assert_eq!(measured_level(1024, 512, 11), 3);
        assert_eq!(measured_level(128, 128, 8), 0);
        assert_eq!(measured_level(64, 2048, 12), 4);
        // Too few levels to shrink that far: the smallest there is.
        assert_eq!(measured_level(1024, 1024, 2), 1);
        // A count of 0 is read as one level.
        assert_eq!(measured_level(256, 256, 0), 0);
    }
}
