//! For the test harness: what replacing the game's lit pixel shaders with
//! ones that shadow the point lights would meet. `pscensus` counts the
//! samples each pixel shader draws in one frame's main pass; `lights`
//! counts, per pixel, the point lights of the frame's upload list in range,
//! facing, significant and reached by a traced ray (`lights.comp`).
//!
//! # How it was found
//!
//! `Cmd05_BindShaderStage` (0x140017ea0) binds stage 6, the pixel shader,
//! from entry `R+0x1ed8` of the shader table `**(R+0x4098)` (0x48 bytes per
//! entry, file name first), the table the vertex shader's index `R+0x1ec8`
//! counts into; `Cmd00_DrawIndexed` (0x1400173a0) binds no shader, so at its
//! entry those two are the draw's. The main pass alone binds two targets,
//! the scene colour and the normals. `Light_CullSortUpload` (0x1401f3120,
//! called from `GameMain_Update` at 0x14028d78e) packs at most 64 lights at
//! GameMain+0x14508, 0x20 bytes each: view position and radius, then colour
//! times intensity and falloff exponent, with the count at GameMain+0x1bf08;
//! `Mesh_BuildDrawConstants` (0x1403040b0) copies that list into each model
//! draw's pixel constants, and the model pixel shaders skip a light from
//! its radius on and weigh it by `pow(1 - d / r, exponent)`.
//!
//! # Why it works
//!
//! An occlusion query begun at a main-pass draw's entry and ended at the
//! next draw's counts the samples that draw writes past the depth test,
//! overdraw included. With the game's step frozen, the upload list is the
//! one the frame's draws were lit by, in the view space the depth buffer's
//! points are rebuilt in and the traced scene is placed in.

use std::ffi::c_void;
use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering::Relaxed};

use ash::vk;
use windows::Win32::Graphics::Direct3D11::{D3D11_ASYNC_GETDATA_DONOTFLUSH, D3D11_QUERY_DESC, D3D11_QUERY_OCCLUSION, ID3D11DeviceContext1, ID3D11Query, ID3D11ShaderResourceView, ID3D11Texture2D};
use windows::core::Interface;

use super::super::gpu::{Buffer, Plain, Res, bytes_of, compute_pipeline, image_view};
use super::capture::shader_name;
use super::tracer::Surface;
use crate::fixes::commands::{GAME_MAIN, R_CGAME};
use crate::utils::{log, log_error, read};

/// What `lights.comp` paints over the scene: 0 nothing, 1-7 its views.
pub static SHOW: AtomicU32 = AtomicU32::new(0);
/// Where the next traced frame's counts go.
pub static DUMP: Mutex<Option<PathBuf>> = Mutex::new(None);
/// The pixel shader census asked for: where it goes, and its progress.
pub static CENSUS: Mutex<Option<Census>> = Mutex::new(None);
/// GameMain at the last HBAO command.
static GAME_MAIN_AT: AtomicUsize = AtomicUsize::new(0);

const SHADER: &[u8] = include_bytes!("../shaders/lights.spv");
/// GameMain: the packed point lights and their count.
const LIGHTS: usize = 0x14508;
const LIGHT_COUNT: usize = 0x1bf08;
const MAX_LIGHTS: usize = 64;
/// `Data` in `lights.comp`: the light list, then the counts from `TOTALS`
/// up to the grid, two 16-byte entries per 8x8 block.
const LIST: usize = 16;
const TOTALS: usize = LIST + 2 * MAX_LIGHTS * 16;
const GRID: usize = TOTALS + (16 + 4 * 65 + 2 * MAX_LIGHTS * 8) * 4;
/// The grid's room: blocks for 7680x4320.
const MAX_BLOCKS: usize = 960 * 540;

pub struct Census {
    path: PathBuf,
    /// 0 armed, 1 recording, 2 waiting for the results.
    phase: u8,
    /// Per main-pass draw: its pixel and vertex shader indices and query.
    queries: Vec<(i32, i32, ID3D11Query)>,
    open: Option<ID3D11Query>,
    polls: u32,
}

/// Starts a census at the next HBAO command, of the main pass after it.
pub fn arm(path: PathBuf) {
    *CENSUS.lock().unwrap() = Some(Census { path, phase: 0, queries: Vec::new(), open: None, polls: 0 });
}

/// At a replayed draw: while recording, ends the last draw's query and,
/// for a main-pass draw, begins one.
pub(super) unsafe fn census_draw(r: usize) {
    let mut census = CENSUS.lock().unwrap();
    let Some(c) = census.as_mut().filter(|c| c.phase == 1) else { return };
    let raw = unsafe { read::<usize>(r + 0x1cd8) } as *mut c_void;
    let Some(context) = (unsafe { ID3D11DeviceContext1::from_raw_borrowed(&raw) }) else { return };
    unsafe {
        if let Some(query) = c.open.take() {
            context.End(&query);
        }
        let mut views = [None, None];
        context.OMGetRenderTargets(Some(&mut views), None);
        if views.iter().any(Option::is_none) {
            return;
        }
        let Ok(device) = context.GetDevice() else { return };
        let mut query = None;
        if device.CreateQuery(&D3D11_QUERY_DESC { Query: D3D11_QUERY_OCCLUSION, MiscFlags: 0 }, Some(&mut query)).is_err() {
            return;
        }
        let Some(query) = query else { return };
        context.Begin(&query);
        c.queries.push((read::<i32>(r + 0x1ed8), read::<i32>(r + 0x1ec8), query.clone()));
        c.open = Some(query);
    }
}

/// At each HBAO command: notes GameMain for [`Lights::record`], and moves
/// the census on: armed, it starts recording; recording, it stops; waiting,
/// once every query is done (or after 240 commands), it writes the samples
/// per pixel shader, with the vertex shaders it drew with, and ends.
pub(super) unsafe fn at_hbao(r: usize) {
    let cgame = unsafe { read::<usize>(r + R_CGAME) };
    GAME_MAIN_AT.store(if cgame == 0 { 0 } else { unsafe { read::<usize>(cgame + GAME_MAIN) } }, Relaxed);
    let mut census = CENSUS.lock().unwrap();
    let Some(c) = census.as_mut() else { return };
    let raw = unsafe { read::<usize>(r + 0x1cd8) } as *mut c_void;
    let Some(context) = (unsafe { ID3D11DeviceContext1::from_raw_borrowed(&raw) }) else { return };
    match c.phase {
        0 => c.phase = 1,
        1 => {
            if let Some(query) = c.open.take() {
                unsafe { context.End(&query) };
            }
            c.phase = 2;
        }
        _ => {
            c.polls += 1;
            let mut samples = Vec::with_capacity(c.queries.len());
            for (_, _, query) in &c.queries {
                // Not done, it returns S_FALSE and writes nothing.
                let mut n = u64::MAX;
                let read = unsafe { context.GetData(query, Some(&mut n as *mut u64 as *mut c_void), 8, D3D11_ASYNC_GETDATA_DONOTFLUSH.0 as u32) };
                if read.is_err() || n == u64::MAX {
                    break;
                }
                samples.push(n);
            }
            if samples.len() < c.queries.len() && c.polls < 240 {
                return;
            }
            let name = |index: i32| {
                let n = unsafe { shader_name(r, index.max(0) as usize) };
                String::from_utf8_lossy(&n[..n.iter().position(|&b| b == 0).unwrap_or(n.len())]).into_owned()
            };
            let mut out = String::from("ps\tvs\tdraws\tsamples\n");
            for (i, (ps, vs, _)) in c.queries.iter().enumerate() {
                out += &format!("{}\t{}\t1\t{}\n", name(*ps), name(*vs), samples.get(i).map_or(-1, |&n| n as i64));
            }
            let total: u64 = samples.iter().sum();
            match std::fs::write(&c.path, out) {
                Ok(()) => log(&format!("autotest: pixel shader census: {} main-pass draws, {} of them done, {total} samples -> {}", c.queries.len(), samples.len(), c.path.display())),
                Err(e) => log_error(&format!("autotest: cannot write {}: {e}", c.path.display())),
            }
            *census = None;
        }
    }
}

/// `Params` in `lights.comp`.
#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Params {
    unproject: [f32; 16],
    data: [u32; 2],
    records: [u32; 2],
    show: u32,
}

// SAFETY: 21 four-byte values in its 84 bytes.
unsafe impl Plain for Params {}
const _: () = assert!(size_of::<Params>() == 84);

/// The pass and the buffer it counts into, host-visible.
pub(super) struct Lights {
    pipeline: vk::Pipeline,
    data: Buffer,
    /// The size of the target the frame in flight counted over, if it ran,
    /// and the inverse of the projection it rebuilt points with.
    ran: Option<(u32, u32, [f32; 16])>,
    /// That frame's view of the depth.
    depth: Option<vk::ImageView>,
}

/// The main pass's depth texture, the first view in the HBAO+ command's
/// `payload`, if the pass is asked for.
pub(super) unsafe fn wanted_depth(payload: usize) -> Option<ID3D11Texture2D> {
    if SHOW.load(Relaxed) == 0 && DUMP.lock().unwrap().is_none() {
        return None;
    }
    unsafe { viewed(payload) }
}

/// The texture of the shader resource view held at address `at`.
pub(super) unsafe fn viewed(at: usize) -> Option<ID3D11Texture2D> {
    let view = unsafe { read::<usize>(at) } as *mut c_void;
    let view = unsafe { ID3D11ShaderResourceView::from_raw_borrowed(&view) }?;
    unsafe { view.GetResource() }.ok()?.cast().ok()
}

impl Lights {
    pub(super) fn new(d: &ash::Device, memory: &vk::PhysicalDeviceMemoryProperties, layout: vk::PipelineLayout) -> Res<Self> {
        let pipeline = compute_pipeline(d, layout, SHADER, None, "lights pipeline")?;
        let data = Buffer::new(d, memory, (GRID + MAX_BLOCKS * 32) as u64, vk::BufferUsageFlags::STORAGE_BUFFER, true)?;
        Ok(Lights { pipeline, data, ran: None, depth: None })
    }

    /// Once the frame that ran the pass is done: writes its buffer, up to the
    /// grid's last block, then the projection's inverse, where a dump
    /// waits, and logs its totals.
    pub(super) fn collect(&mut self, d: &ash::Device) {
        if let Some(view) = self.depth.take() {
            unsafe { d.destroy_image_view(view, None) };
        }
        let Some((width, height, unproject)) = self.ran.take() else { return };
        let Some(path) = DUMP.lock().unwrap().take() else { return };
        let blocks = width.div_ceil(8) as usize * height.div_ceil(8) as usize;
        let bytes = unsafe { std::slice::from_raw_parts(self.data.mapped as *const u8, GRID + blocks * 32) };
        let totals: [u32; 10] = unsafe { read(self.data.mapped + TOTALS) };
        let count = unsafe { read::<u32>(self.data.mapped) };
        let mean = |sum: u32| sum as f64 / totals[0].max(1) as f64;
        log(&format!(
            "autotest: lights: {count} in the list, {width}x{height}, {} pixels not sky, {} held; per pixel mean/max: in range {:.2}/{}, facing {:.2}/{}, significant {:.2}/{}, reached {:.2}/{}",
            totals[0],
            totals[1],
            mean(totals[2]),
            totals[6],
            mean(totals[3]),
            totals[7],
            mean(totals[4]),
            totals[8],
            mean(totals[5]),
            totals[9]
        ));
        let mut bytes = bytes.to_vec();
        bytes.extend(unproject.iter().flat_map(|x| x.to_le_bytes()));
        if let Err(e) = std::fs::write(&path, bytes) {
            log_error(&format!("autotest: cannot write {}: {e}", path.display()));
        }
    }

    /// Records the pass over the `width` x `height` copy of the scene colour
    /// in binding 1, with `depth` in binding 2: copies the upload list and
    /// empties the counts first.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn record(&mut self, d: &ash::Device, cmd: vk::CommandBuffer, (layout, set): (vk::PipelineLayout, vk::DescriptorSet), (sampler, depth): (vk::Sampler, &Surface), unproject: [f32; 16], records: u64, (width, height): (u32, u32)) -> Res<()> {
        let gm = GAME_MAIN_AT.load(Relaxed);
        let blocks = width.div_ceil(8) as usize * height.div_ceil(8) as usize;
        if gm == 0 || blocks > MAX_BLOCKS {
            return Ok(());
        }
        let view = image_view(d, depth.image, depth.format, vk::ImageAspectFlags::DEPTH, 0, "lights depth view")?;
        self.depth = Some(view);
        let info = [vk::DescriptorImageInfo { sampler, image_view: view, image_layout: vk::ImageLayout::GENERAL }];
        let write = vk::WriteDescriptorSet::default().dst_set(set).dst_binding(2).descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER).image_info(&info);
        unsafe { d.update_descriptor_sets(&[write], &[]) };
        let at = self.data.mapped;
        unsafe {
            let count = read::<i32>(gm + LIGHT_COUNT).clamp(0, MAX_LIGHTS as i32) as usize;
            std::ptr::write_bytes(at as *mut u8, 0, GRID);
            std::ptr::copy_nonoverlapping((gm + LIGHTS) as *const u8, (at + LIST) as *mut u8, count * 32);
            *(at as *mut [u32; 4]) = [count as u32, width.div_ceil(8), width, height];
        }
        let params = Params {
            unproject,
            data: [self.data.address as u32, (self.data.address >> 32) as u32],
            records: [records as u32, (records >> 32) as u32],
            show: SHOW.load(Relaxed),
        };
        unsafe {
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipeline);
            d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, layout, 0, &[set], &[]);
            d.cmd_push_constants(cmd, layout, vk::ShaderStageFlags::COMPUTE, 0, bytes_of(&params));
            d.cmd_dispatch(cmd, width.div_ceil(8), height.div_ceil(8), 1);
        }
        self.ran = Some((width, height, unproject));
        Ok(())
    }
}
