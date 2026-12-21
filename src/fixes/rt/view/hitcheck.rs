//! For the test harness: the colour `shadeHit` gives a ray's hit against the
//! colour the game drew there (`hitcheck.comp`). The eye's own ray to each
//! pixel's point meets a surface the game also drew, so the two colours
//! should agree; the samples go to a file the harness's analyzer bins by
//! the surface's pixel shader family.
//!
//! # How it was found
//!
//! While the game's Ambient Occlusion option is SSAO or off, the frame's
//! target at the HBAO+ command holds the scene's colour with no occlusion
//! on it, as SSAO darkens it only later, and the model pixel shaders write
//! the fog's share into the normals target's blue. The command's payload
//! starts with the views of the depth buffer and of the normals. The traced scene is in that frame's view space,
//! so a ray from the origin toward a pixel's rebuilt point runs along the
//! eye's line of sight.
//!
//! # Why it works
//!
//! Where the ray's first hit lies at the depth buffer's distance, within
//! 3 mm per metre and 1 cm,
//! the hit's surface is the one whose colour the pixel shows. The pass runs
//! `shadeHit` ungated on that hit, the function the water's pass runs on
//! its reflections' hits, with the same records and shading block.

use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

use ash::vk;
use windows::Win32::Graphics::Direct3D11::ID3D11Texture2D;

use super::super::gpu::{Buffer, Plain, Res, bytes_of, compute_pipeline, image_view};
use super::lights::viewed;
use super::tracer::Surface;
use crate::utils::{log, log_error, read};

/// What `hitcheck.comp` paints over the scene: 0 nothing, 1 the game's
/// colour, 2 the hit's colour where it has one, 3 their difference, 4 what
/// each pixel's ray met.
pub static SHOW: AtomicU32 = AtomicU32::new(0);
/// Where the next traced frame's samples go.
pub static DUMP: Mutex<Option<PathBuf>> = Mutex::new(None);

const SHADER: &[u8] = include_bytes!("../shaders/hitcheck.spv");
/// `Samples` in `hitcheck.comp`: 16 words the host writes, then 4 words per
/// sample.
const HEADER: usize = 64;
const SAMPLE: usize = 16;
/// The samples' room: every fourth pixel of 7680x2160 each way, with a
/// quarter to spare.
const MAX_SAMPLES: usize = 1_310_720;

/// `Params` in `hitcheck.comp`.
#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Params {
    unproject: [f32; 16],
    data: [u32; 2],
    records: [u32; 2],
    shading: [u32; 2],
    show: u32,
    step: u32,
}

// SAFETY: 24 four-byte values in its 96 bytes.
unsafe impl Plain for Params {}
const _: () = assert!(size_of::<Params>() == 96);

/// What a frame's pass needs of the tracer besides the target's size.
pub(super) struct Frame {
    pub unproject: [f32; 16],
    pub records: vk::DeviceAddress,
    /// The shading block's device address, 0 while no frame has filled it.
    pub shading: vk::DeviceAddress,
    pub number: u32,
    /// The direction to the sun the block holds, and the tangent of its
    /// radius.
    pub sun: [f32; 4],
    /// Whether the normals target's blue holds the fog's share.
    pub fog: bool,
}

/// The pass and the buffer it samples into, host-visible.
pub(super) struct HitCheck {
    pipeline: vk::Pipeline,
    data: Buffer,
    /// The samples across and down of the frame in flight, if the pass ran.
    ran: Option<(u32, u32)>,
    /// That frame's views of the depth and the normals.
    views: Vec<vk::ImageView>,
}

/// The main pass's depth and normals textures, the first two views in the
/// HBAO+ command's `payload`, if the pass is asked for.
pub(super) unsafe fn wanted_inputs(payload: usize) -> Option<[ID3D11Texture2D; 2]> {
    if SHOW.load(Relaxed) == 0 && DUMP.lock().unwrap().is_none() {
        return None;
    }
    unsafe { Some([viewed(payload)?, viewed(payload + 8)?]) }
}

impl HitCheck {
    pub(super) fn new(d: &ash::Device, memory: &vk::PhysicalDeviceMemoryProperties, layout: vk::PipelineLayout) -> Res<Self> {
        let pipeline = compute_pipeline(d, layout, SHADER, None, "hit check pipeline")?;
        let data = Buffer::new(d, memory, (HEADER + MAX_SAMPLES * SAMPLE) as u64, vk::BufferUsageFlags::STORAGE_BUFFER, true)?;
        Ok(HitCheck { pipeline, data, ran: None, views: Vec::new() })
    }

    /// Once the frame that ran the pass is done: writes the header and its
    /// samples where a dump waits, and logs how many rays met the pixel's
    /// surface and how many of those got a colour.
    pub(super) fn collect(&mut self, d: &ash::Device) {
        for view in self.views.drain(..) {
            unsafe { d.destroy_image_view(view, None) };
        }
        let Some((across, down)) = self.ran.take() else { return };
        let Some(path) = DUMP.lock().unwrap().take() else { return };
        let samples = (across * down) as usize;
        let bytes = unsafe { std::slice::from_raw_parts(self.data.mapped as *const u8, HEADER + samples * SAMPLE) }.to_vec();
        // Flags, in the first word's top byte: 0x02 the ray hit, 0x04 a
        // character, 0x08 at the pixel's depth, 0x20 shaded.
        let flags = |i: usize| bytes[HEADER + i * SAMPLE + 3];
        let count = |mask: u8, want: u8| (0..samples).filter(|&i| flags(i) & mask == want).count();
        log(&format!(
            "autotest: hitcheck: {samples} samples ({across}x{down}, every {} pixels), {} sky, {} hits, {} on characters, {} at the pixel's depth, {} of those shaded -> {}",
            unsafe { read::<u32>(self.data.mapped + 16) },
            count(0x01, 0x01),
            count(0x02, 0x02),
            count(0x04, 0x04),
            count(0x0c, 0x08),
            count(0x2c, 0x28),
            path.display()
        ));
        if let Err(e) = std::fs::write(&path, bytes) {
            log_error(&format!("autotest: cannot write {}: {e}", path.display()));
        }
    }

    /// Records the pass over the `width` x `height` copy of the scene colour
    /// in binding 1, with the depth in binding 2 and the normals in 3, sampling every `step`th pixel each way: the least step
    /// whose samples fit the buffer.
    pub(super) fn record(&mut self, d: &ash::Device, cmd: vk::CommandBuffer, (layout, set): (vk::PipelineLayout, vk::DescriptorSet), (sampler, inputs): (vk::Sampler, [&Surface; 2]), frame: &Frame, (width, height): (u32, u32)) -> Res<()> {
        let Some(step) = (1..=64u32).find(|s| (width.div_ceil(*s) * height.div_ceil(*s)) as usize <= MAX_SAMPLES) else { return Ok(()) };
        for (binding, input, aspect) in [(2, inputs[0], vk::ImageAspectFlags::DEPTH), (3, inputs[1], vk::ImageAspectFlags::COLOR)] {
            let view = image_view(d, input.image, input.format, aspect, 0, "hit check view")?;
            self.views.push(view);
            let info = [vk::DescriptorImageInfo { sampler, image_view: view, image_layout: vk::ImageLayout::GENERAL }];
            let write = vk::WriteDescriptorSet::default().dst_set(set).dst_binding(binding).descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER).image_info(&info);
            unsafe { d.update_descriptor_sets(&[write], &[]) };
        }
        let (across, down) = (width.div_ceil(step), height.div_ceil(step));
        let mut header = [0u32; HEADER / 4];
        header[..9].copy_from_slice(&[u32::from_le_bytes(*b"HITC"), 1, width, height, step, across, down, frame.number, u32::from(frame.fog)]);
        for (word, x) in header[9..13].iter_mut().zip(frame.sun) {
            *word = x.to_bits();
        }
        unsafe { *(self.data.mapped as *mut [u32; HEADER / 4]) = header };
        let halves = |address: u64| [address as u32, (address >> 32) as u32];
        let params = Params {
            unproject: frame.unproject,
            data: halves(self.data.address),
            records: halves(frame.records),
            shading: halves(frame.shading),
            show: SHOW.load(Relaxed),
            step,
        };
        unsafe {
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipeline);
            d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, layout, 0, &[set], &[]);
            d.cmd_push_constants(cmd, layout, vk::ShaderStageFlags::COMPUTE, 0, bytes_of(&params));
            d.cmd_dispatch(cmd, width.div_ceil(8), height.div_ceil(8), 1);
        }
        self.ran = Some((across, down));
        Ok(())
    }
}
