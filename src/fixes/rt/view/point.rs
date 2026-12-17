//! Traced shadows for the game's point lights on the map's 3MAT and BASIC
//! surfaces, an experiment in builds with developer keys: the pixel shaders
//! `23_p`, `120_p` to `150_p` and `00_p`, with the sun's shadow map and
//! without it (`r`), are drawn as copies patched to scale each light by
//! its visibility in a per-pixel mask, and the mask is traced
//! before the first such draw of each frame. Numpad 3 steps through off,
//! traced with the fill lights untraced, and a view of only the light the
//! trace takes away.
//!
//! # How it was found
//!
//! `Cmd05_BindShaderStage` (0x140017ea0) binds the pixel shader of entry
//! `R+0x1ed8` of the shader table `**(R+0x4098)` (0x48 bytes per entry, the
//! file name first, the loaded bytecode's address at +0x38 and its size at
//! +0x40, as `XLibShd_LoadShader` 0x140009f00 stores them), and
//! `Cmd00_DrawIndexed` (0x1400173a0) binds none, so at its draw that entry
//! is the draw's. `Light_CullSortUpload` (0x1401f3120) packs at most 64
//! point lights per frame, and `Mesh_BuildDrawConstants` (0x1403040b0)
//! copies the whole list into every model draw's pixel cb0: the count as a
//! float at +0x1c, then 32 bytes per light from the register the
//! material's shader reads, +0xa0 (cb0[10]) for 3MAT and +0x70 (cb0[7])
//! for BASIC, view position and radius, colour times intensity and falloff
//! exponent. So bit i of a mask means light i in every draw of a frame. By
//! a per-draw occlusion-query census of the main pass's samples, the 3MAT
//! shaders, which are drawn as the patched copies, cover 86 to 98 percent
//! in the Dana-era Sanctuary Crypt rooms (23r_p), 83 in Waterfall Grotto
//! (120r_p, 125r_p), 92 in Castaway Village at night (150_p, 23_p) and 72
//! at the Nameless Coast camp at night (23_p, 150_p; the instanced grass
//! and cut-out leaves of 00_p, which stay the game's, are most of the
//! rest). Their vertex shaders,
//! `23_vv`, `04_vv` and their `r` and `u` kin, hold the world, view and
//! projection matrices at the start of their cb0. The game has no depth
//! prepass, and the main pass draws before the HBAO+ command, so the
//! frame's depth is not there to trace from.
//!
//! # Why it works
//!
//! The draw hook of the traced sun shadows calls [`before_draw`] and
//! [`after_draw`] around each replayed draw, before its own swap, which
//! binds copies of the cb0s, and the record hook copies the draws' cb0s;
//! the sun's swap of a shadow-map draw changes only its cb0s and shadow
//! map, so both apply to one draw. A main-pass draw (two targets bound)
//! of a patched shader, by the FNV-1 hash of its bytecode, of a mesh the
//! traced scene holds whole at the draw's world matrix (no instanced,
//! see-through or cut-out draw, whose surface the eye's ray does not find),
//! gets the patched copy and the mask at t8 and the lights' fields at cb2,
//! and all three are put back after it, so the game's state caches hold.
//! Before the first such draw of a frame and camera, a Vulkan submission of
//! its own, after DXVK's work so far, traces the mask at half the target's
//! resolution each way: from the eye through each 2 x 2 block's centre
//! into the scene the last HBAO+ command built (in that frame's view space,
//! which the camera's change since is applied to), then toward a point of
//! a 5 cm sphere round each light that turns from texel to texel, the light
//! taken from the draw's own cb0 and moved into the scene's space. Nothing
//! within 1 m of the light blocks it, nor does its body, the static mesh
//! its probe meets first if within that 1 m: the game sets a glow's light
//! just off the mesh that glows, such as a warp crystal, which would
//! otherwise shadow its own light. On a facet turned from the light,
//! neither its own mesh nor anything within 1 m of the facet blocks it: the
//! game shades by normals smoothed across facets, which still face the
//! light there, so it already darkens the mesh's side away from the light,
//! and a model may lay a second mesh just over the first (at the Nameless
//! Coast camp a boulder facet turned 5 degrees from the campfire meets one
//! 0.33 to 0.43 m along its ray), while other meshes shadow the facet as
//! they do the facets beside it. The lights nearest the eye take the mask's
//! 15 slots of 4 bits, the fills (radius 50 or more) none but in the
//! harness's traced-everything mode; a light in no slot reads the 16th, 15
//! (whole), or 0 in the debug view, which shows only what the trace takes
//! away. A second dispatch averages each slot's bits over 5 x 5 texels by a
//! gaussian of one texel's deviation, only from texels at the texel's own
//! depth. A light that a 64-ray probe finds inside a static mesh, 16 back
//! faces or more within 4 m, is not traced, nor are lights the pixel lies
//! outside of or whose facet is turned more than 30 degrees past edge-on
//! from, and lights whose share there, taken without the facet's cosine, is
//! under one step of the target's colour. The late passes of the frame,
//! which share its camera, read the same mask, so one submission serves the
//! frame. Later draws whose list differs from the one traced stay the
//! game's. The scene is the last frame's, so a moving character's shadows
//! lag a frame.

mod dxbc;

use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::c_void;
use std::mem::ManuallyDrop;
#[cfg(feature = "autotest")]
use std::sync::atomic::{AtomicBool, AtomicU32};
use std::sync::atomic::{AtomicU8, Ordering::Relaxed};
use std::time::{Duration, Instant};

use ash::vk;
use windows::Win32::Graphics::Direct3D11::{
    D3D11_BIND_CONSTANT_BUFFER, D3D11_BUFFER_DESC, D3D11_CPU_ACCESS_WRITE, D3D11_MAP_WRITE_DISCARD, D3D11_MAPPED_SUBRESOURCE, D3D11_TEXTURE2D_DESC,
    D3D11_USAGE_DYNAMIC, ID3D11Buffer, ID3D11Device, ID3D11DeviceContext1, ID3D11PixelShader, ID3D11RenderTargetView, ID3D11ShaderResourceView,
    ID3D11Texture2D,
};
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32G32_UINT;
use windows::core::Interface;

use super::super::gpu::{self, Buffer, Res, bytes_of, compute_pipeline, err, wait};
use super::super::{INTEROP, Interop};
use super::TRACER;
use super::capture::{MeshKey, shader_name};
use super::math::{invert, multiply};
use super::tracer::Image;
use crate::utils::{SUMMARY_PERIOD, log, log_error, read, readable};

const SHADER: &[u8] = include_bytes!("../shaders/point.spv");

/// The pixel shaders patched, by the FNV-1 64 hash (offset basis 0) of
/// their bytecode: the map's 3MAT family without the sun's shadow map,
/// `23r_p`, `120r_p` to `150r_p`, and with it, `23_p`, `120_p` to `150_p`;
/// the BASIC map shaders `00r_p` and `00_p`.
const PATCHED: [u64; 18] = [
    0x1a36_b24c_8cb5_1a4d, // 23r_p
    0x3b41_6260_42af_562e, // 120r_p
    0x5e05_ddbb_2690_ea1d, // 125r_p
    0x8e3d_2773_7312_12c1, // 130r_p
    0x8bd7_0771_1f09_d93d, // 135r_p
    0x1df3_50ce_a05f_3541, // 140r_p
    0xae24_ec65_087a_1092, // 145r_p
    0xfe50_7424_0680_dafc, // 150r_p
    0x5b7c_da1b_0007_85b2, // 23_p
    0x281c_d8c2_79b7_d07f, // 120_p
    0x345d_0908_68ca_ecab, // 125_p
    0xe136_ddd7_82ef_fcd9, // 130_p
    0xefd5_0e10_3fcb_ec44, // 135_p
    0x513f_e291_c86b_7e22, // 140_p
    0xb88f_4a99_3521_ad90, // 145_p
    0x2bb3_1cc4_d70c_46e1, // 150_p
    0xc1fa_dc3c_1ab8_fe22, // 00r_p
    0x24e3_aa74_c4fd_8879, // 00_p
];
/// The BASIC ones of [`PATCHED`], whose lights start at cb0[7].
const BASIC: [u64; 2] = [0xc1fa_dc3c_1ab8_fe22, 0x24e3_aa74_c4fd_8879];
/// The texture slot the mask is read at, free in every lit model shader.
const SLOT: u32 = 8;
/// Their pixel cb0: the light count, a float, and the lights, from cb0[10]
/// in 3MAT and cb0[7] in BASIC.
const COUNT: usize = 0x1c;
const LIST: usize = 0xa0;
const BASIC_LIST: usize = 0x70;
const MAX_LIGHTS: usize = 64;
/// The radius from which a light counts as a fill, left untraced in every
/// mode but traced (1): the designers' broad lights that light caves
/// through their walls.
const FILL_RADIUS: f32 = 50.0;
/// Pixels per mask texel, each way, as `point.comp` and the patch read it.
const SCALE: u32 = 1 << dxbc::SHIFT;
/// The mask's slots of four bits; the last, read by the lights traced in
/// none, holds 15 (all the light), or 0 in the debug mode (3).
const SLOTS: usize = 16;
/// The radius of the sphere each light's ray aims at a point of, and the
/// mask filter's gaussian deviation in mask texels.
const LIGHT_SIZE: f32 = 0.05;
const BLUR: f32 = 1.0;
/// How far from a light nothing blocks it, how near its probe must meet a
/// static mesh for that mesh to be the light's body, which never blocks it,
/// and how far from a facet turned from the light nothing blocks it. The
/// game sets a light a little off the glowing mesh it stands for: in
/// Waterfall Grotto (mp7471) one sits 0.42 m behind a translucent crystal,
/// which its probe meets with 27 front faces, and a warp crystal's light at
/// the Nameless Coast camp (mp1105t2) 0.43 m from its crystal; rays from
/// the ground round a warp crystal meet it more than 1 m from the light.
/// The corridor lights of mp6522m meet their walls at 2.04 m and the camp's
/// campfire its nearest mesh at 1.9 to 2.0 m, beyond it.
const LIGHT_REACH: f32 = 1.0;
/// The cosine to a light down to which a facet turned from it is traced, 30
/// degrees past edge-on: a smoothed normal that leans less than that off
/// its facet faces away from the light beyond, where the game gives the
/// light no share and the bit changes nothing.
const TURNED: f32 = -0.5;
/// The harness's records: a grid of 16 x 9 samples, two words of header and
/// two per light for up to eight lights each, after the lights, what their
/// probes met and their slots.
const RECORDS: usize = 16 * 9;
const RECORD_WORDS: usize = 2 + 2 * 8;
const PROBED: usize = 16 + 2 * MAX_LIGHTS * 16;
const LIGHT_SLOTS: usize = PROBED + MAX_LIGHTS * 16;
const LIGHTS_BYTES: usize = LIGHT_SLOTS + MAX_LIGHTS * 4;

/// For the test harness: the light size, the blur, the light reach and the
/// turned facets' cosine (f32 bits) in place of `LIGHT_SIZE`, `BLUR`,
/// `LIGHT_REACH` and `TURNED`, NaN keeping those; whether the next mask pass logs its grid's records, and the pixel
/// they centre on plus one (0 spreads them over the target).
#[cfg(feature = "autotest")]
pub static TEST_TUNE: [AtomicU32; 4] = [const { AtomicU32::new(u32::MAX) }; 4];
#[cfg(feature = "autotest")]
pub static TEST_RECORDS: AtomicBool = AtomicBool::new(false);
#[cfg(feature = "autotest")]
pub static TEST_RECORDS_AT: [AtomicU32; 2] = [const { AtomicU32::new(0) }; 2];

/// The light size, the blur, the light reach and the turned facets' cosine.
fn tune() -> [f32; 4] {
    let built = [LIGHT_SIZE, BLUR, LIGHT_REACH, TURNED];
    #[cfg(feature = "autotest")]
    return std::array::from_fn(|i| Some(f32::from_bits(TEST_TUNE[i].load(Relaxed))).filter(|v| !v.is_nan()).unwrap_or(built[i]));
    #[cfg(not(feature = "autotest"))]
    built
}

/// The renderer's Present count.
const PRESENTS: usize = 0x644fc;

/// The modes: off; traced; traced with the fills left out; only the light
/// a ray finds blocked; every light whole (the patched shaders, drawing as the
/// game's). Numpad 3 steps through off, fills left out and the blocked
/// light; the others are the harness's.
const OFF: u8 = 0;
const KEYED: [u8; 3] = [OFF, 2, 3];
const NAMES: [&str; 5] = ["off", "traced", "traced, fills untraced", "only the light the trace takes away", "every light whole"];

/// The mode, switched with Numpad 3 and by the harness.
pub static MODE: AtomicU8 = AtomicU8::new(OFF);

/// Whether the point lights are traced, so the draws are captured and the
/// constants copied: never without the draw hooks that put the game's
/// shader and t8 back.
pub fn on() -> bool {
    MODE.load(Relaxed) != OFF && super::shadow::installed()
}

/// Switches the mode off, after an error.
pub(super) fn off() {
    MODE.store(OFF, Relaxed);
}

/// Whether the vertex shader at `index` of renderer `r`'s table is one the
/// patched pixel shaders are drawn with, whose cb0 the record hook copies.
pub(super) unsafe fn copies_vertex(r: usize, index: i32) -> bool {
    let Ok(index) = usize::try_from(index) else { return false };
    let name = unsafe { shader_name(r, index) };
    [&b"23r_vv.shd\0"[..], b"23ur_vv.shd\0", b"04r_vv.shd\0", b"04ur_vv.shd\0"].iter().any(|n| name.starts_with(n))
}

/// FNV-1, 64-bit, from 0, as the shader hashes above are taken.
fn fnv(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0u64, |h, &b| h.wrapping_mul(0x0000_0100_0000_01b3) ^ u64::from(b))
}

/// The traced state between two HBAO+ commands.
#[derive(Default)]
struct Window {
    opened: Option<u32>,
    /// The Present count and camera the mask was traced for, and the light
    /// count and list it was traced with.
    camera: Option<(u32, [u32; 32])>,
    lights: Vec<u8>,
    target: Option<(usize, (u32, u32))>,
    swapped: u32,
    vanilla: u32,
    /// Patched draws the scene does not hold whole, left the game's.
    unheld: u32,
    passes: u32,
    submit: Duration,
    logged: Option<Instant>,
}

/// The mask: a D3D11 texture the patched shaders read, written through its
/// Vulkan image; the image the trace writes its slots' bits and depths to,
/// which the filter reads; and the constant buffer of the lights' fields.
struct Mask {
    image: Image,
    srv: ID3D11ShaderResourceView,
    traced: Image,
    fields: ID3D11Buffer,
    size: (u32, u32),
}

/// The mask pass's objects, made once; two submissions' worth, used in
/// turn.
struct Masker {
    device: ash::Device,
    layout: vk::PipelineLayout,
    /// The trace, the probe and the filter, by `point.comp`'s `STAGE`.
    pipelines: [vk::Pipeline; 3],
    sets: [vk::DescriptorSet; 2],
    cmds: [vk::CommandBuffer; 2],
    fences: [vk::Fence; 2],
    in_flight: [bool; 2],
    /// Each slot's lights, host-visible.
    lights: [Buffer; 2],
    next: usize,
    mask: Option<Mask>,
    /// Two timestamps per slot, their valid bits, ms per tick, and the GPU
    /// time and count of the passes since the last log line.
    stamps: vk::QueryPool,
    stamp_mask: u64,
    tick_ms: f64,
    gpu_ms: f64,
    timed: u32,
    /// The enclosed lights' bits the last settled pass's probe found.
    enclosed: u64,
    /// Per slot, whether its pass wrote the harness's records, and its
    /// lights' count.
    records: [bool; 2],
    count: [usize; 2],
}

/// `Params` in `point.comp`.
#[repr(C)]
#[derive(Clone, Copy)]
struct Params {
    unproject: [f32; 16],
    eye: [f32; 4],
    info: [u32; 4],
    lights: [u32; 2],
    records: [u32; 2],
    tune: [f32; 4],
}

// SAFETY: 32 four-byte values in its 128 bytes.
unsafe impl gpu::Plain for Params {}
const _: () = assert!(size_of::<Params>() == 128);

/// A pixel shader table entry's bytecode address and, if it is one of
/// [`PATCHED`], its patched copy and where its cb0's lights start.
type Seen = (usize, Option<(ID3D11PixelShader, usize)>);
/// The game's pixel shader, t8 view and cb2, put back after a draw.
type Bound = (Option<ID3D11PixelShader>, Option<ID3D11ShaderResourceView>, Option<ID3D11Buffer>);

// The main thread's; never dropped, as at exit the D3D11 objects may
// outlive DXVK's device.
thread_local! {
    static WINDOW: RefCell<Window> = RefCell::new(Window::default());
    static MASKER: ManuallyDrop<RefCell<Option<Masker>>> = const { ManuallyDrop::new(RefCell::new(None)) };
    /// Per pixel shader table entry: the bytecode address it was seen with
    /// and its patched copy, if it is one of [`PATCHED`].
    static SHADERS: ManuallyDrop<RefCell<HashMap<i32, Seen>>> = ManuallyDrop::new(RefCell::new(HashMap::new()));
    /// The game's pixel shader and t8 view, put back after the draw.
    static PENDING: ManuallyDrop<RefCell<Option<Bound>>> = const { ManuallyDrop::new(RefCell::new(None)) };
}

impl Masker {
    // shortcut: objects made before a failing step are not freed, a one-off leak when the pass cannot start.
    fn new(d: &ash::Device, memory: &vk::PhysicalDeviceMemoryProperties, vk_: &Interop) -> Res<Self> {
        use vk::DescriptorType as T;
        let stage = vk::ShaderStageFlags::COMPUTE;
        let binding = |binding, ty| vk::DescriptorSetLayoutBinding::default().binding(binding).descriptor_type(ty).descriptor_count(1).stage_flags(stage);
        let bindings = [binding(0, T::ACCELERATION_STRUCTURE_KHR), binding(1, T::STORAGE_IMAGE), binding(2, T::STORAGE_IMAGE)];
        let set_layout = unsafe { d.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings), None) }
            .map_err(err("point descriptor set layout"))?;
        let sizes = [(T::ACCELERATION_STRUCTURE_KHR, 2), (T::STORAGE_IMAGE, 4)].map(|(ty, descriptor_count)| vk::DescriptorPoolSize { ty, descriptor_count });
        let pool = unsafe { d.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(2).pool_sizes(&sizes), None) }
            .map_err(err("point descriptor pool"))?;
        let sets = unsafe { d.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&[set_layout; 2])) }
            .map_err(err("point descriptor set"))?;
        let push = [vk::PushConstantRange { stage_flags: stage, offset: 0, size: size_of::<Params>() as u32 }];
        let layout = unsafe { d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&[set_layout]).push_constant_ranges(&push), None) }
            .map_err(err("point pipeline layout"))?;
        let pipeline = |stage: i32| {
            let entries = [0, 1].map(|id| vk::SpecializationMapEntry { constant_id: id, offset: id * 4, size: 4 });
            let data = [stage.to_le_bytes(), SCALE.to_le_bytes()].concat();
            compute_pipeline(d, layout, SHADER, Some(&vk::SpecializationInfo::default().map_entries(&entries).data(&data)), "point pipeline")
        };
        let pipelines = [pipeline(0)?, pipeline(1)?, pipeline(2)?];
        let command_pool = unsafe {
            d.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(vk_.queue_family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER), None)
        }
        .map_err(err("point command pool"))?;
        let cmds = unsafe { d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(command_pool).command_buffer_count(2)) }
            .map_err(err("point command buffer"))?;
        let fence = || unsafe { d.create_fence(&vk::FenceCreateInfo::default(), None) }.map_err(err("point fence"));
        let buffer = || Buffer::new(d, memory, (LIGHTS_BYTES + RECORDS * RECORD_WORDS * 16) as u64, vk::BufferUsageFlags::STORAGE_BUFFER, true);
        let stamps = unsafe { d.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(4), None) }
            .map_err(err("point timestamps"))?;
        let instance = vk_.load_instance();
        let tick_ms = f64::from(unsafe { instance.get_physical_device_properties(vk_.physical_device) }.limits.timestamp_period) / 1e6;
        let families = unsafe { instance.get_physical_device_queue_family_properties(vk_.physical_device) };
        let bits = families.get(vk_.queue_family as usize).map_or(0, |f| f.timestamp_valid_bits);
        Ok(Masker {
            device: d.clone(),
            layout,
            pipelines,
            sets: [sets[0], sets[1]],
            cmds: [cmds[0], cmds[1]],
            fences: [fence()?, fence()?],
            in_flight: [false; 2],
            lights: [buffer()?, buffer()?],
            next: 0,
            mask: None,
            stamps,
            stamp_mask: u64::MAX.checked_shr(64u32.saturating_sub(bits)).unwrap_or(0),
            tick_ms,
            gpu_ms: 0.0,
            timed: 0,
            enclosed: 0,
            records: [false; 2],
            count: [0; 2],
        })
    }

    /// Waits for slot `i`'s pass, if any, and takes its GPU time and the
    /// enclosed lights its probe found.
    fn settle(&mut self, i: usize) -> Res<()> {
        if !self.in_flight[i] {
            return Ok(());
        }
        let d = &self.device;
        wait(d, self.fences[i], "point wait")?;
        unsafe { d.reset_fences(&[self.fences[i]]) }.map_err(err("point reset fence"))?;
        self.in_flight[i] = false;
        let mut ticks = [0u64; 2];
        if unsafe { d.get_query_pool_results(self.stamps, 2 * i as u32, &mut ticks, vk::QueryResultFlags::TYPE_64) }.is_ok() {
            self.gpu_ms += (ticks[1].wrapping_sub(ticks[0]) & self.stamp_mask) as f64 * self.tick_ms;
            self.timed += 1;
        }
        self.enclosed = unsafe { read::<u64>(self.lights[i].mapped) };
        if std::mem::take(&mut self.records[i]) {
            // SAFETY: the buffer holds the lights, then what each light's probe met.
            let probed = unsafe { std::slice::from_raw_parts((self.lights[i].mapped + PROBED) as *const [u32; 4], self.count[i]) };
            for (light, &[id, custom, t, faces]) in probed.iter().enumerate() {
                if id != 0 {
                    log(&format!("rt: point light {light} probe: nearest instance {} custom {custom:#x} at {:.3}, {} back and {} front faces", id - 1, f32::from_bits(t), faces & 0xff, faces >> 8 & 0xff));
                }
            }
            // SAFETY: the buffer holds the lights and then the records, and the pass is done.
            let words = unsafe { std::slice::from_raw_parts((self.lights[i].mapped + LIGHTS_BYTES) as *const u32, RECORDS * RECORD_WORDS * 4) };
            log_records(words);
        }
        Ok(())
    }

    /// The mask for a target of `target`'s size, a texel per `SCALE` x
    /// `SCALE` pixels, and the image traced into, made again when it
    /// changes; the fields' constant buffer.
    fn ensure_mask(&mut self, device: &ID3D11Device, target: (u32, u32)) -> Res<()> {
        let size = (target.0.div_ceil(SCALE), target.1.div_ceil(SCALE));
        if self.mask.as_ref().is_some_and(|m| m.size == size) {
            return Ok(());
        }
        // DXVK does not see the passes, so they must be done before the mask goes.
        self.settle(0)?;
        self.settle(1)?;
        if let Some(old) = self.mask.take() {
            unsafe {
                self.device.destroy_image_view(old.image.view, None);
                self.device.destroy_image_view(old.traced.view, None);
            }
        }
        let image = Image::new(&self.device, device, size.0, size.1, DXGI_FORMAT_R32G32_UINT, vk::Format::R32G32_UINT)?;
        let traced = Image::new(&self.device, device, size.0, size.1, DXGI_FORMAT_R32G32_UINT, vk::Format::R32G32_UINT)?;
        let mut srv = None;
        unsafe { device.CreateShaderResourceView(&image.texture, None, Some(&mut srv)) }.map_err(|e| format!("CreateShaderResourceView: {e}"))?;
        let srv = srv.ok_or_else(|| "CreateShaderResourceView gave no view".to_string())?;
        let desc = D3D11_BUFFER_DESC {
            ByteWidth: (MAX_LIGHTS * 16) as u32,
            Usage: D3D11_USAGE_DYNAMIC,
            BindFlags: D3D11_BIND_CONSTANT_BUFFER.0 as u32,
            CPUAccessFlags: D3D11_CPU_ACCESS_WRITE.0 as u32,
            ..Default::default()
        };
        let mut fields = None;
        unsafe { device.CreateBuffer(&desc, None, Some(&mut fields)) }.map_err(|e| format!("CreateBuffer: {e}"))?;
        let fields = fields.ok_or_else(|| "CreateBuffer gave no buffer".to_string())?;
        log(&format!("rt: point light mask {}x{}", size.0, size.1));
        self.mask = Some(Mask { image, srv, traced, fields, size });
        Ok(())
    }

    /// Traces the mask by `params` with `lights` (eight floats each, in the
    /// scene's space) and their `slots` in a submission of its own, after
    /// DXVK's work so far. Returns the CPU time of the flush and the submit.
    fn pass(&mut self, vk_: &Interop, mut params: Params, lights: &[[f32; 8]], slots: &[u32; MAX_LIGHTS], scene: vk::AccelerationStructureKHR) -> Res<Duration> {
        let i = self.next;
        self.next ^= 1;
        self.settle(i)?;
        let buffer = &self.lights[i];
        unsafe {
            std::ptr::write_bytes(buffer.mapped as *mut u8, 0, 16);
            std::ptr::copy_nonoverlapping(lights.as_ptr() as *const u8, (buffer.mapped + 16) as *mut u8, lights.len() * 32);
            std::ptr::write((buffer.mapped + LIGHT_SLOTS) as *mut [u32; MAX_LIGHTS], *slots);
        }
        #[cfg(feature = "autotest")]
        if TEST_RECORDS.swap(false, Relaxed) {
            unsafe {
                std::ptr::write_bytes((buffer.mapped + LIGHTS_BYTES) as *mut u8, 0, RECORDS * RECORD_WORDS * 16);
                std::ptr::write((buffer.mapped + 8) as *mut [u32; 2], TEST_RECORDS_AT.each_ref().map(|a| a.load(Relaxed)));
            }
            params.tune[2] = 1.0;
        }
        self.records[i] = params.tune[2] > 0.0;
        self.count[i] = lights.len().min(MAX_LIGHTS);
        params.lights = [buffer.address as u32, (buffer.address >> 32) as u32];
        let d = &self.device;
        let mask = self.mask.as_ref().ok_or_else(|| "no mask".to_string())?;
        let (set, cmd) = (self.sets[i], self.cmds[i]);
        let tlas = [scene];
        let mut structures = vk::WriteDescriptorSetAccelerationStructureKHR::default().acceleration_structures(&tlas);
        let info = |view| [vk::DescriptorImageInfo { sampler: vk::Sampler::null(), image_view: view, image_layout: vk::ImageLayout::GENERAL }];
        let (image, traced) = (info(mask.image.view), info(mask.traced.view));
        let writes = [
            vk::WriteDescriptorSet::default().dst_set(set).dst_binding(0).descriptor_type(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR).descriptor_count(1).push_next(&mut structures),
            vk::WriteDescriptorSet::default().dst_set(set).dst_binding(1).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&image),
            vk::WriteDescriptorSet::default().dst_set(set).dst_binding(2).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&traced),
        ];
        let lent = [mask.image.surface.lent(), mask.traced.surface.lent()];
        let (all, compute) = (vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::COMPUTE_SHADER);
        unsafe {
            d.update_descriptor_sets(&writes, &[]);
            d.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty()).map_err(err("reset"))?;
            d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).map_err(err("begin"))?;
            d.cmd_reset_query_pool(cmd, self.stamps, 2 * i as u32, 2);
            // After the draws that read the last mask.
            gpu::barrier(d, cmd, all, compute);
            Interop::relayout(d, cmd, &lent, false);
            d.cmd_write_timestamp(cmd, vk::PipelineStageFlags::BOTTOM_OF_PIPE, self.stamps, 2 * i as u32);
            d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, self.layout, 0, &[set], &[]);
            d.cmd_push_constants(cmd, self.layout, vk::ShaderStageFlags::COMPUTE, 0, bytes_of(&params));
            let [trace, probe, filter] = self.pipelines;
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, probe);
            d.cmd_dispatch(cmd, 1, 1, 1);
            gpu::barrier(d, cmd, compute, compute);
            for pipeline in [trace, filter] {
                d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
                d.cmd_dispatch(cmd, mask.size.0.div_ceil(8), mask.size.1.div_ceil(8), 1);
                gpu::barrier(d, cmd, compute, compute);
            }
            d.cmd_write_timestamp(cmd, vk::PipelineStageFlags::BOTTOM_OF_PIPE, self.stamps, 2 * i as u32 + 1);
            Interop::relayout(d, cmd, &lent, true);
            gpu::barrier(d, cmd, compute, all);
            // The probe's enclosed bits, which `settle` reads.
            gpu::barrier(d, cmd, compute, vk::PipelineStageFlags::HOST);
            d.end_command_buffer(cmd).map_err(err("end"))?;
        }
        let (submitted, cpu) = vk_.submit_after_dxvk(d, cmd, self.fences[i], &lent);
        submitted.map_err(err("point submit"))?;
        self.in_flight[i] = true;
        Ok(cpu)
    }
}

/// Waits for every mask pass in flight: they trace the top level the HBAO+
/// command built last.
pub(super) fn settle_all() -> Res<()> {
    MASKER.with(|m| {
        let mut m = m.try_borrow_mut().map_err(|_| "point masker in use".to_string())?;
        let Some(masker) = m.as_mut() else { return Ok(()) };
        masker.settle(0).and_then(|()| masker.settle(1))
    })
}

/// Settles the passes that are done, without waiting for the others.
pub(super) fn settle_done() {
    MASKER.with(|m| {
        let Ok(mut m) = m.try_borrow_mut() else { return };
        let Some(masker) = m.as_mut() else { return };
        for i in 0..2 {
            if unsafe { masker.device.get_fence_status(masker.fences[i]) } == Ok(true) {
                let _ = masker.settle(i);
            }
        }
    });
}

/// Frees the mask's view and the lights' buffers, after an error of the
/// tracer's; the GPU must be done with every pass.
// shortcut: the pipelines, pool, layouts, fences and query pool are not freed, a one-off leak after an error.
pub(super) unsafe fn release() {
    let masker = MASKER.with(|m| m.try_borrow_mut().ok().and_then(|mut m| m.take()));
    if let Some(masker) = masker {
        unsafe {
            if let Some(mask) = masker.mask {
                masker.device.destroy_image_view(mask.image.view, None);
                masker.device.destroy_image_view(mask.traced.view, None);
            }
            for buffer in masker.lights {
                buffer.destroy(&masker.device);
            }
        }
    }
}

/// The patched copy of the pixel shader at `index` of renderer `r`'s table,
/// made the first time it is met with its bytecode, and where its cb0's
/// lights start.
unsafe fn patched_shader(r: usize, index: i32, context: &ID3D11DeviceContext1) -> Option<(ID3D11PixelShader, usize)> {
    let entry = unsafe { read::<usize>(read::<usize>(r + 0x4098)) } + usize::try_from(index).ok()? * 0x48;
    let (code, size) = unsafe { (read::<usize>(entry + 0x38), read::<i32>(entry + 0x40)) };
    SHADERS.with(|s| {
        let mut s = s.borrow_mut();
        if let Some((seen, shader)) = s.get(&index)
            && *seen == code
        {
            return shader.clone();
        }
        let bytes = (code != 0 && size > 32 && readable(code, size as usize)).then(|| unsafe { std::slice::from_raw_parts(code as *const u8, size as usize) });
        let shader = bytes.filter(|b| PATCHED.contains(&fnv(b))).and_then(|bytes| {
            let name = unsafe { shader_name(r, index as usize) };
            let name = String::from_utf8_lossy(&name[..name.iter().position(|&c| c == 0).unwrap_or(name.len())]).into_owned();
            let Some(patched) = dxbc::patch(bytes, SLOT) else {
                log_error(&format!("rt: point lights: pixel shader {name} ({:016x}) has no light loop to patch", fnv(bytes)));
                return None;
            };
            let device = unsafe { context.GetDevice() }.ok()?;
            let mut shader = None;
            match unsafe { device.CreatePixelShader(&patched, None, Some(&mut shader)) } {
                Ok(()) => log(&format!("rt: point lights: pixel shader {name} ({:016x}) patched, {} bytes to {}", fnv(bytes), bytes.len(), patched.len())),
                Err(e) => log_error(&format!("rt: point lights: CreatePixelShader for the patched {name}: {e}")),
            }
            shader.map(|shader| (shader, if BASIC.contains(&fnv(bytes)) { BASIC_LIST } else { LIST }))
        });
        s.insert(index, (code, shader.clone()));
        shader
    })
}

/// Before a replayed draw of renderer `r`: binds the patched copy of a
/// patched shader and the mask, tracing the mask first where the frame's
/// camera has none.
pub(super) unsafe fn before_draw(r: usize, payload: usize, copies: impl FnOnce(&ID3D11DeviceContext1) -> Option<(Vec<u8>, Vec<u8>)>) -> Res<()> {
    unsafe {
        let raw = read::<usize>(r + 0x1cd8) as *mut c_void;
        let Some(context) = ID3D11DeviceContext1::from_raw_borrowed(&raw) else { return Ok(()) };
        let Some((patched, at)) = patched_shader(r, read::<i32>(r + 0x1ed8), context) else { return Ok(()) };
        let mut targets = [None, None];
        context.OMGetRenderTargets(Some(&mut targets), None);
        let [Some(colour), Some(_)] = &targets else { return Ok(()) };
        let vanilla = || WINDOW.with(|w| w.borrow_mut().vanilla += 1);
        let Some((vs, ps)) = copies(context).filter(|(vs, ps)| vs.len() >= 192 && ps.len() >= at) else {
            vanilla();
            return Ok(());
        };
        let count = (f32::from_le_bytes(ps[COUNT..COUNT + 4].try_into().unwrap()) as usize).min(MAX_LIGHTS);
        let Some(list) = ps.get(at..at + count * 32) else {
            vanilla();
            return Ok(());
        };
        let m: [f32; 48] = std::array::from_fn(|i| f32::from_le_bytes(vs[i * 4..i * 4 + 4].try_into().unwrap()));
        // Only draws the scene holds whole, by mesh and world matrix: the
        // eye's ray finds no instanced, see-through or cut-out surface, so
        // the mask there is of what lies behind it.
        let key: MeshKey = (read::<usize>(payload + 0x18), read::<usize>(payload + 0x10), read::<u32>(payload));
        let world: [u32; 16] = std::array::from_fn(|i| m[i].to_bits());
        let held = TRACER.with(|t| {
            let t = t.try_borrow();
            t.ok().and_then(|t| t.as_ref().map(|t| t.meshes.contains_key(&key) && t.kept.get(&(key, world)).is_some_and(|kept| kept.0.leaf.is_none())))
        }) == Some(true);
        if !held {
            WINDOW.with(|w| w.borrow_mut().unheld += 1);
            return Ok(());
        }
        if !ensure_written(context, colour, &m, read::<u32>(r + PRESENTS), &ps[COUNT..COUNT + 4], list)? {
            vanilla();
            return Ok(());
        }
        let bound = MASKER.with(|m| m.borrow().as_ref().and_then(|m| m.mask.as_ref().map(|mask| (mask.srv.clone(), mask.fields.clone()))));
        let Some((srv, fields)) = bound else { return Ok(()) };
        let mut shader = None;
        context.PSGetShader(&mut shader, None, None);
        let mut view = [None];
        context.PSGetShaderResources(SLOT, Some(&mut view));
        let mut buffer = [None];
        context.PSGetConstantBuffers(dxbc::FIELDS, Some(&mut buffer));
        context.PSSetShader(&patched, None);
        context.PSSetShaderResources(SLOT, Some(&[Some(srv)]));
        context.PSSetConstantBuffers(dxbc::FIELDS, Some(&[Some(fields)]));
        let ([view], [buffer]) = (view, buffer);
        PENDING.with(|p| *p.borrow_mut() = Some((shader, view, buffer)));
        WINDOW.with(|w| w.borrow_mut().swapped += 1);
        Ok(())
    }
}

/// Puts back what [`before_draw`] swapped.
pub(super) unsafe fn after_draw(r: usize) {
    let Some((shader, view, buffer)) = PENDING.with(|p| p.borrow_mut().take()) else { return };
    unsafe {
        let raw = read::<usize>(r + 0x1cd8) as *mut c_void;
        let Some(context) = ID3D11DeviceContext1::from_raw_borrowed(&raw) else { return };
        context.PSSetShader(shader.as_ref(), None);
        context.PSSetShaderResources(SLOT, Some(&[view]));
        context.PSSetConstantBuffers(dxbc::FIELDS, Some(&[buffer]));
    }
}

/// A point `p` times the row-vector matrix `m`.
fn transform(p: [f64; 3], m: &[f64; 16]) -> [f64; 3] {
    std::array::from_fn(|j| (0..3).map(|i| p[i] * m[i * 4 + j]).sum::<f64>() + m[12 + j])
}

/// The slot of each light of `list` (eight floats each, in view space) in
/// `mode`, and each light's field as the patched shaders read it from cb2:
/// the word (bit 5) and the shift (bits 0-4) of its four bits. The lights
/// that may be traced, in every mode but traced (1) those under
/// `FILL_RADIUS`, take the slots nearest the eye first, the nearest point
/// of their reach; the rest share the last slot.
fn slots(list: &[[f32; 8]], mode: u8) -> ([u32; MAX_LIGHTS], [[u32; 4]; MAX_LIGHTS]) {
    let mut order: Vec<(f32, usize)> = list
        .iter()
        .enumerate()
        .filter(|(_, l)| mode == 1 || l[3] < FILL_RADIUS)
        .map(|(i, l)| (((l[0] * l[0] + l[1] * l[1] + l[2] * l[2]).sqrt() - l[3]).max(0.0), i))
        .collect();
    order.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut slots = [(SLOTS - 1) as u32; MAX_LIGHTS];
    for (slot, &(_, i)) in order.iter().take(SLOTS - 1).enumerate() {
        if let Some(s) = slots.get_mut(i) {
            *s = slot as u32;
        }
    }
    let fields = slots.map(|s| [((s >> 3) << 5) | ((s & 7) * 4), 0, 0, 0]);
    (slots, fields)
}

/// Whether the mask holds the lights for a patched draw to `colour` with
/// vertex cb0 `m` (world, view, projection) and light count and list
/// `count` and `list`, at a Present count of `presents`: traces it first
/// when it was not traced for this frame and camera, and writes the
/// lights' fields through `context`.
unsafe fn ensure_written(context: &ID3D11DeviceContext1, colour: &ID3D11RenderTargetView, m: &[f32; 48], presents: u32, count: &[u8], list: &[u8]) -> Res<bool> {
    let camera: [u32; 32] = std::array::from_fn(|i| m[16 + i].to_bits());
    MASKER.with(|slot| {
        let mut slot = slot.borrow_mut();
        WINDOW.with(|w| unsafe {
            let w = &mut *w.borrow_mut();
            // Past the frame after the HBAO+ command, the scene is of an older frame.
            if !w.opened.is_some_and(|at| presents.wrapping_sub(at) <= 1) {
                return Ok(false);
            }
            let target = match w.target {
                Some((view, size)) if view == colour.as_raw() as usize => size,
                _ => {
                    let texture: ID3D11Texture2D = colour.GetResource().map_err(|e| format!("GetResource: {e}"))?.cast().map_err(|e| format!("cast: {e}"))?;
                    let mut desc = D3D11_TEXTURE2D_DESC::default();
                    texture.GetDesc(&mut desc);
                    w.target.insert((colour.as_raw() as usize, (desc.Width, desc.Height))).1
                }
            };
            let key = [count, list].concat();
            if w.camera == Some((presents, camera)) && slot.as_ref().is_some_and(|s| s.mask.as_ref().is_some_and(|mask| mask.size == (target.0.div_ceil(SCALE), target.1.div_ceil(SCALE)))) {
                return Ok(w.lights == key);
            }
            if w.passes >= 2 {
                return Ok(false);
            }
            let Some((made, tlas, scene_view, records)) = TRACER.with(|t| {
                t.try_borrow().ok().and_then(|t| t.as_ref().map(|t| (slot.is_none().then(|| (t.device.clone(), t.memory)), t.tlas.structure, t.camera.map(|c| c.0), t.records.address)))
            }) else {
                return Ok(false);
            };
            let Some(scene_view) = scene_view else { return Ok(false) };
            let vk_ = INTEROP.get().ok_or_else(|| "no DXVK interop".to_string())?;
            if let Some((d, memory)) = made {
                *slot = Some(Masker::new(&d, &memory, vk_)?);
            }
            let masker = slot.as_mut().unwrap();
            let wide = |m: &[f32]| -> [f64; 16] { std::array::from_fn(|i| f64::from(m[i])) };
            let (view, scene_view) = (wide(&m[16..32]), wide(&scene_view));
            let (Some(unproject), Some(camera_to_world)) = (invert(&multiply(&view, &wide(&m[32..48]))), invert(&view)) else { return Ok(false) };
            let unproject = multiply(&unproject, &scene_view);
            let to_scene = multiply(&camera_to_world, &scene_view);
            let eye = transform([0.0; 3], &to_scene);
            let viewed: Vec<[f32; 8]> =
                list.as_chunks::<32>().0.iter().map(|l| std::array::from_fn(|i| f32::from_le_bytes(l[i * 4..i * 4 + 4].try_into().unwrap()))).collect();
            let lights: Vec<[f32; 8]> = viewed
                .iter()
                .map(|f| {
                    let p = transform([f[0], f[1], f[2]].map(f64::from), &to_scene);
                    [p[0] as f32, p[1] as f32, p[2] as f32, f[3], f[4], f[5], f[6], f[7]]
                })
                .collect();
            let mode = MODE.load(Relaxed);
            let (slots, fields) = slots(&viewed, mode);
            let [size, blur, reach, turned] = tune();
            let params = Params {
                unproject: unproject.map(|x| x as f32),
                eye: [eye[0] as f32, eye[1] as f32, eye[2] as f32, turned],
                info: [target.0, target.1, u32::from(mode), lights.len() as u32],
                lights: [0; 2],
                records: [records as u32, (records >> 32) as u32],
                tune: [size, blur, 0.0, reach],
            };
            let device = colour.GetDevice().map_err(|e| format!("GetDevice: {e}"))?;
            masker.ensure_mask(&device, target)?;
            if let Some(mask) = &masker.mask {
                let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
                context.Map(&mask.fields, 0, D3D11_MAP_WRITE_DISCARD, 0, Some(&mut mapped)).map_err(|e| format!("Map: {e}"))?;
                std::ptr::write(mapped.pData as *mut [[u32; 4]; MAX_LIGHTS], fields);
                context.Unmap(&mask.fields, 0);
            }
            w.submit += masker.pass(vk_, params, &lights, &slots, tlas)?;
            w.passes += 1;
            w.camera = Some((presents, camera));
            w.lights = key;
            Ok(true)
        })
    })
}

/// Called at the HBAO+ command of `renderer`, once the main pass is drawn:
/// polls Numpad 3, logs the tallies once a summary period and lets the next
/// frame trace its mask.
pub fn after_main_pass(renderer: usize) {
    use windows::Win32::UI::Input::KeyboardAndMouse::VK_NUMPAD3;

    use crate::fixes::window::DevKey;

    static KEY: DevKey = DevKey::new(VK_NUMPAD3);
    if KEY.pressed() {
        let next = KEYED.iter().position(|&m| m == MODE.load(Relaxed)).map_or(0, |i| (i + 1) % KEYED.len());
        let mode = KEYED.get(next).copied().unwrap_or(OFF);
        MODE.store(mode, Relaxed);
        log(&format!("rt: point light shadows (Numpad 3): {}", name(mode)));
    }
    WINDOW.with(|w| {
        let w = &mut *w.borrow_mut();
        if on() && w.logged.is_none_or(|t| t.elapsed() >= SUMMARY_PERIOD) {
            w.logged = Some(Instant::now());
            let (gpu, enclosed) = MASKER.with(|m| {
                let mut m = m.borrow_mut();
                m.as_mut().map_or((0.0, 0), |m| {
                    let gpu = m.gpu_ms / f64::from(m.timed.max(1));
                    (m.gpu_ms, m.timed) = (0.0, 0);
                    (gpu, m.enclosed)
                })
            });
            let enclosed: Vec<u32> = (0..64).filter(|i| enclosed >> i & 1 != 0).collect();
            log(&format!(
                "rt: point lights ({}): {} draws patched, {} left the game's ({} not held whole by the scene), {} mask passes, submit {} us, {gpu:.3} ms GPU per pass, lights left untraced as enclosed {enclosed:?}",
                name(MODE.load(Relaxed)),
                w.swapped,
                w.vanilla + w.unheld,
                w.unheld,
                w.passes,
                w.submit.as_micros()
            ));
        }
        (w.swapped, w.vanilla, w.unheld, w.passes, w.submit) = (0, 0, 0, 0, Duration::ZERO);
        w.opened = Some(unsafe { read::<u32>(renderer + PRESENTS) });
        // The camera stays: the late passes read the mask the main pass traced for their frame.
        w.target = None;
    });
}

/// Mode `mode`'s name.
fn name(mode: u8) -> &'static str {
    NAMES.get(usize::from(mode)).copied().unwrap_or("?")
}

/// Logs the harness's records of a mask pass, `words` as `point.comp`
/// writes them: per grid sample its pixel, the eye's hit (instance id + 1,
/// triangle, distance, facet normal) and per light in range its index, why
/// it was kept or that it was blocked, the blocker (instance id + 1,
/// triangle, custom index, front face) and the light's distance, radius,
/// cosine to the facet and the blocker's distance.
fn log_records(words: &[u32]) {
    let f = |w: u32| f32::from_bits(w);
    for record in words.as_chunks::<{ RECORD_WORDS * 4 }>().0 {
        let (Some(head), Some(surface)) = (record.get(..4), record.get(4..8)) else { continue };
        let count = (head[0] >> 16) as usize;
        if head[2] == 0 {
            continue;
        }
        let mut line = format!(
            "rt: point record at ({}, {}): eye instance {} triangle {} t {:.3} n ({:.3}, {:.3}, {:.3})",
            head[0] & 0xffff,
            head[1],
            head[2] - 1,
            head[3],
            f(surface[0]),
            f(surface[1]),
            f(surface[2]),
            f(surface[3])
        );
        for &[a, id, triangle, custom, distance, radius, cosine, t] in record.get(8..).unwrap_or(&[]).as_chunks::<8>().0.iter().take(count) {
            // Kept: 1 enclosed, 2 in no slot, 4 turned away, 8 too faint.
            let kept = (a >> 8) & 0xf;
            let what = if a >> 12 & 1 != 0 {
                format!(
                    "blocked by instance {}{} triangle {triangle} custom {custom} {} at {:.3}",
                    id.wrapping_sub(1),
                    if id.wrapping_sub(1) == head[2] - 1 { " (its own)" } else { "" },
                    if a >> 13 & 1 != 0 { "front" } else { "back" },
                    f(t)
                )
            } else if kept != 0 {
                format!("kept {kept:#x}")
            } else {
                "open".to_string()
            };
            line += &format!("; light {} d {:.2} r {:.1} cos {:.3} {what}", a & 0xff, f(distance), f(radius), f(cosine));
        }
        log(&line);
    }
}

/// Logs an error of the mask pass and switches the point lights off.
pub(super) fn fail(e: &str) {
    log_error(&format!("rt: point lights off: {e}"));
    off();
}
