//! Ray-traced reflections on water, switched with Numpad 4: the water
//! surfaces the game draws, found by ray tracing a scene of their own, with
//! the static scene mirrored in them.

use std::cell::RefCell;
use std::mem::ManuallyDrop;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
#[cfg(feature = "autotest")]
use std::sync::atomic::AtomicU32;

use ash::vk;
use grapnel::Context;
use windows::Win32::Graphics::Direct3D11::{D3D11_TEXTURE2D_DESC, ID3D11DeviceContext1, ID3D11RenderTargetView, ID3D11Texture2D};
use windows::Win32::UI::Input::KeyboardAndMouse::VK_NUMPAD4;
use windows::core::Interface;

use super::super::gpu::{Buffer, Res, err};
use super::super::timing::Timing;
use super::super::{INTEROP, Interop};
use super::{Draw, Surface, TRACER, Tracer, VIEW, instances_geometry, invert, multiply, tracing};
use crate::fixes::commands;
use crate::fixes::window::{dev_key, game_in_front};
use crate::utils::{ModuleInfo, SignatureHook, find, hook_at, log, log_error, read};

const WATER_SHADER: &[u8] = include_bytes!("../shaders/water.spv");
const SKY_SHADER: &[u8] = include_bytes!("../shaders/water_sky.spv");
const RECALL_SHADER: &[u8] = include_bytes!("../shaders/water_recall.spv");

/// The recall's grid of world directions, azimuth by elevation: a cell
/// spans about 0.18 degrees.
const RECALL: [u32; 2] = [2048, 1024];

/// Vertex shader families that draw water: 155 the refracting map surfaces,
/// 156 the ones that blend in the refraction drawn small.
pub(super) const FAMILIES: [&[u8]; 2] = [b"155", b"156"];

/// The most water draws one pass places.
const MAX_WATER: u32 = 256;

/// The first eight bytes of a water marker's payload. No pointer, which is
/// what an HBAO+ command's payload starts with, can be non-canonical like it.
const MAGIC: u64 = 0x8000_5741_5445_5221;

/// Water reflections: on from the config, switched with Numpad 4 in builds
/// with developer keys.
pub(super) static REFLECT: AtomicBool = AtomicBool::new(false);
static KEY_DOWN: AtomicBool = AtomicBool::new(false);

/// For the test harness: the last water pass's draws, those placed in its
/// scene, those whose mesh is not built yet, those recorded with another
/// camera than the traced scene's; how many water passes the last frame ran;
/// and, from the last pass waited for, its water pixels, their reflections
/// that hit the scene, those of the hits off screen, and those that missed.
#[cfg(feature = "autotest")]
pub static LAST_WATER_DRAWS: AtomicU32 = AtomicU32::new(0);
#[cfg(feature = "autotest")]
pub static LAST_WATER_PLACED: AtomicU32 = AtomicU32::new(0);
#[cfg(feature = "autotest")]
pub static LAST_WATER_UNBUILT: AtomicU32 = AtomicU32::new(0);
#[cfg(feature = "autotest")]
pub static LAST_WATER_STALE: AtomicU32 = AtomicU32::new(0);
#[cfg(feature = "autotest")]
pub static LAST_WATER_PASSES: AtomicU32 = AtomicU32::new(0);
#[cfg(feature = "autotest")]
pub static LAST_WATER_PIXELS: AtomicU32 = AtomicU32::new(0);
#[cfg(feature = "autotest")]
pub static LAST_WATER_HITS: AtomicU32 = AtomicU32::new(0);
#[cfg(feature = "autotest")]
pub static LAST_WATER_OFFSCREEN: AtomicU32 = AtomicU32::new(0);
#[cfg(feature = "autotest")]
pub static LAST_WATER_MISSES: AtomicU32 = AtomicU32::new(0);
/// The frame's draws, placed, unbuilt, stale and passes so far, published
/// to the `LAST_WATER_` counters as the next frame records.
#[cfg(feature = "autotest")]
static RUNNING: [AtomicU32; 5] = [const { AtomicU32::new(0) }; 5];

/// The water draws since the last marker, and the scene colour and depth
/// they drew into.
struct Batch {
    draws: Vec<Draw>,
    colour: Option<ID3D11Texture2D>,
    depth: Option<ID3D11Texture2D>,
}

impl Batch {
    const EMPTY: Batch = Batch { draws: Vec::new(), colour: None, depth: None };
}

// The render thread's, as the view's state is; never dropped, as they hold
// D3D11 objects.
thread_local! {
    static BATCH: ManuallyDrop<RefCell<Batch>> = const { ManuallyDrop::new(RefCell::new(Batch::EMPTY)) };
    /// Water draws whose mesh the next traced frame builds.
    static UNBUILT: ManuallyDrop<RefCell<Vec<Draw>>> = const { ManuallyDrop::new(RefCell::new(Vec::new())) };
    static WATER: ManuallyDrop<RefCell<Option<Water>>> = const { ManuallyDrop::new(RefCell::new(None)) };
}

pub(super) fn reflecting() -> bool {
    REFLECT.load(Relaxed)
}

/// Adds a water draw, and the targets it draws into, to what the next marker
/// reflects.
pub(super) unsafe fn push(draw: Draw, context: &ID3D11DeviceContext1, colour: &ID3D11RenderTargetView) {
    let mut depth = None;
    unsafe { context.OMGetRenderTargets(None, Some(&mut depth)) };
    let texture = |view: Option<windows::Win32::Graphics::Direct3D11::ID3D11Resource>| view.and_then(|r| r.cast::<ID3D11Texture2D>().ok());
    BATCH.with(|b| {
        let mut b = b.borrow_mut();
        if b.draws.len() < MAX_WATER as usize {
            b.colour = texture(unsafe { colour.GetResource() }.ok());
            b.depth = texture(depth.and_then(|d| unsafe { d.GetResource() }.ok()));
            b.draws.push(draw);
        }
    });
}

/// The water draws whose meshes are not built yet.
pub(super) fn to_build() -> Vec<Draw> {
    UNBUILT.with(|u| std::mem::take(&mut *u.borrow_mut()))
}

/// Waits for the water passes in flight, which read and write the tracer's
/// traced images, before those are freed.
pub(super) fn settle(device: &ash::Device) -> Res<()> {
    WATER.with(|water| water.borrow_mut().as_mut().map_or(Ok(()), |water| water.settle(device)))
}

/// Whether command `entry`, of the HBAO+ type, is a water marker.
pub(super) fn is_marker(entry: usize) -> bool {
    unsafe { read::<u64>(read::<usize>(entry + 8)) == MAGIC }
}

fn poll_key() {
    let down = dev_key(VK_NUMPAD4);
    if down && !KEY_DOWN.load(Relaxed) && game_in_front() {
        let on = !REFLECT.fetch_xor(true, Relaxed);
        log(&format!("rt: water reflections (Numpad 4) {}", if on { "on" } else { "off" }));
    }
    KEY_DOWN.store(down, Relaxed);
}

/// After a late-pass flush, while it records: queues a water marker. The
/// first of the frame also polls Numpad 4.
fn after_flush(ctx: &Context, first: bool) {
    if first {
        poll_key();
        #[cfg(feature = "autotest")]
        for (last, running) in [&LAST_WATER_DRAWS, &LAST_WATER_PLACED, &LAST_WATER_UNBUILT, &LAST_WATER_STALE, &LAST_WATER_PASSES].into_iter().zip(&RUNNING) {
            last.store(running.swap(0, Relaxed), Relaxed);
        }
    }
    // A traced pass is on only once the HBAO+ detour, which takes the
    // markers, has run.
    if REFLECT.load(Relaxed) && tracing() {
        let payload = [MAGIC as u32 as i32, (MAGIC >> 32) as u32 as i32, 0, 0];
        commands::record(unsafe { read::<usize>(ctx.rdi as usize + 0x28) }, 0x14, &payload);
    } else if first {
        // Nothing reflects them, and they hold the game's buffers.
        BATCH.with(|b| *b.borrow_mut() = Batch::EMPTY);
        UNBUILT.with(|u| u.borrow_mut().clear());
        #[cfg(feature = "autotest")]
        for counter in [&LAST_WATER_PIXELS, &LAST_WATER_HITS, &LAST_WATER_OFFSCREEN, &LAST_WATER_MISSES] {
            counter.store(0, Relaxed);
        }
    }
}

/// Reflects the static scene in the water the game draws, while [`REFLECT`]
/// is on: the traced frame builds the scene with or without the occlusion
/// and the shadows.
///
/// # How it was found
///
/// `Game_Draw3DPass` (0x14028e4b0) records the main pass, `Post_HbaoPlus`
/// (0x14028effe, which queues command 0x14), then the late passes:
/// `DrawQueue_Flush` (0x14037e720) of layer 1 (call at 0x14028f43f),
/// `DRAWEFX_ONWATER`, layer 2 (call at 0x14028f4ac), `CRipple_DrawWorld`,
/// weather and overlays, `DRAWEFX_DELAY1` and layers 3 and 4. A node's layer
/// is its own data (`Node_QueueForDraw` 0x140372ea0 queues it with
/// `node+0x154`), so water may be in layer 1 or 2. At both calls `RDI` is the
/// game and `[RDI+0x28]` the renderer. `R_QueueCommand` (0x140012180) copies a
/// command's payload into the command list (`CmdCue_Push` 0x140012280), and
/// `CmdCue_Execute` (0x14001dd70) hands every command of type 0x14 to
/// `Cmd14_HBAO` (0x1400175e0), which reads its payload through `[entry+8]`;
/// the payload of the game's own starts with the depth view's pointer.
/// `Mesh_BuildDrawConstants` (0x1403040b0) binds the refraction copy
/// (`CGame+0x251aa8`) for materials 0xa5 and 0xa7 and the small refraction
/// target (`CGame+0x251ab0`) for 0xa6; their vertex shaders are families 155
/// (`MAP_REFRACT`) and 156 (`MAP_HEAVYSHADER`) of the shader list, 157 being
/// the skinned `CHARA_REFRACT`. Family 155 places its vertices by world, view
/// and projection from cb0 with no displacement (RenderDoc captures; ripples
/// are a distortion map in the pixel shader), so the mesh is the surface's
/// shape. The refraction pixel shader samples the scene copy through that
/// distortion, times the vertex colour, with no reflection term, and no pass
/// draws one.
///
/// # Why it works
///
/// Water draws, captured like the static models but kept apart, form a scene
/// of their own, placed in view space by the traced frame's camera, with the
/// meshes the traced frame builds. After each late-pass flush a hook records
/// a command of type 0x14 whose payload starts with a non-canonical value; at
/// replay the HBAO+ detour sees that value and runs the water pass in place of
/// HBAO+, right after the water draws. The pass reads the scene colour (the
/// image itself where it can be sampled, else a copy) and casts one ray per
/// pixel of the rectangle the water meshes' boxes cover on
/// screen (the whole screen when one reaches behind the eye, or its mesh's
/// box is not read back yet) from the eye into the water scene, no farther
/// than the depth buffer's point, so water behind a nearer surface is not
/// found; a hit on a surface facing up in the world is water. From the hit a mirrored ray goes
/// into the traced frame's static scene, which holds no water, so water never
/// mirrors itself. The mirrored colour is the scene colour where the ray's hit
/// projects on screen, as that is the surface's lit colour, but only where
/// the screen shows that hit: the depth buffer there lies at the hit's
/// distance, and the point is clear of the screen's edges. A hit off screen,
/// behind the eye or behind a nearer surface (foliage, which the traced scene
/// leaves out, or a trunk before a cliff) has no colour on screen; the edge
/// pixel or the nearer surface taken for it stretches that colour over the
/// water in streaks and patches. A hidden hit takes instead the pixels around
/// its own that show a surface at its distance, the hidden surface seen past
/// leaves or a trunk; what that leaves unsure takes the blurred screen around
/// the hit at half weight, as the water's own colour there would outline the
/// occluder in light streaks. Off screen or behind the eye, the hit takes
/// what the camera last saw in its direction: each pass first stores, for
/// every cell of a grid of world directions (azimuth about world up by
/// elevation) that lies on screen, the scene colour and world position of
/// the surface shown there, or for a cell that shows sky its colour and the
/// camera's position, so the cells off screen keep what was seen while they
/// were on. Looking down at water
/// puts most of what it mirrors (trees, cliffs, the far shore) above the
/// screen's top edge; without the grid those reflections vanish as the camera
/// tilts. The cell's colour counts only where its surface lies at the hit,
/// within a tolerance wide enough for the few meters the camera moves as it
/// swings round the party; else, or where the camera never looked, the pixel
/// keeps the water's own colour. Toward the screen's edges the screen's
/// colour gives way to the grid's, and the weight fades at the depth
/// tolerance, so the regions have no hard borders. A camera cut empties the
/// grid, as it then holds another place. Water
/// mirrors about world up, so the slightly tilted triangles of a level
/// stretch mirror one continuous image, with no seam at each polygon edge.
/// The water's ripples, read as the slope of its own colour around the pixel,
/// tilt the mirror by up to about a degree before the ray is cast, so the
/// reflection breaks up as on rippled water, across silhouettes too; a flat
/// mirror copies upright trunks and posts into sharp stripes over the moving
/// water. A
/// ray that hits nothing takes the sky where its direction projects on
/// screen. The far scenery (the hills, a lone tree out at sea) is not in the
/// traced scene and the depth buffer holds it as sky, so its reflection is
/// this lookup, and it lies where the mirrored direction points, above the
/// screen's top once the camera tilts down to the water. Off screen the ray
/// takes the grid's sky cells around its direction, which count less as the
/// camera moves 10 to 20 m from where it saw them, as that scenery is not
/// infinitely far; toward the screen's edges the screen gives way to them.
/// Where neither holds sky, it takes a running average of the sky pixels in
/// the top of the frame.
/// It is mixed into the water's colour by Schlick's Fresnel with water's
/// reflectance of 0.02 head on, so looking down the water keeps the game's
/// look and at grazing angles it mirrors, and faded out as the surface turns
/// steep (rapids, falls), whose white water does not mirror. Only the water
/// pixels are read and written, into an output holding a copy of the scene
/// colour's rectangle, which is copied back over the scene colour, so the
/// effects and post-processing after it draw on top.
pub(super) fn install(module: &ModuleInfo) {
    const AFTER_LAYER_1_SIG: &str = "C7 44 24 20 01 00 00 00    45 33 C9    4D 8B C4    49 8B D6    48 8D 8D E0 1C 00 00    \
         E8 ?? ?? ?? ??    41 B8 FF FF FF FF";
    const AFTER_LAYER_2_SIG: &str = "C7 44 24 20 02 00 00 00    45 33 C9    4D 8B C4    49 8B D6    48 8D 8D E0 1C 00 00    \
         E8 ?? ?? ?? ??    89 74 24 20";
    // Past the flush's CALL.
    const AFTER_CALL: usize = 0x1d;
    let site = |tag, signature| find(module, &SignatureHook { tag, signature, offset: AFTER_CALL });
    let (Some(first), Some(second)) = (site("rt (water, layer 1)", AFTER_LAYER_1_SIG), site("rt (water, layer 2)", AFTER_LAYER_2_SIG)) else {
        return;
    };
    if !commands::init(module) {
        return;
    }
    if hook_at(module, "rt (water, layer 1)", first, |ctx| after_flush(ctx, true))
        && hook_at(module, "rt (water, layer 2)", second, |ctx| after_flush(ctx, false))
    {
        log("rt: water reflections ready (Numpad 4)");
    }
}

/// Runs the water pass for the draws since the last marker.
pub(super) fn run() {
    let batch = BATCH.with(|b| std::mem::replace(&mut *b.borrow_mut(), Batch::EMPTY));
    #[cfg(feature = "autotest")]
    {
        RUNNING[0].fetch_add(batch.draws.len() as u32, Relaxed);
        RUNNING[4].fetch_add(1, Relaxed);
    }
    let Some(vk_) = INTEROP.get().filter(|_| !batch.draws.is_empty()) else { return };
    TRACER.with(|tracer| {
        let mut tracer = tracer.borrow_mut();
        let Some(tracer) = tracer.as_mut() else { return };
        WATER.with(|water| {
            let mut water = water.borrow_mut();
            let result = (|| {
                if water.is_none() {
                    *water = Some(Water::new(tracer, vk_)?);
                }
                water.as_mut().unwrap().reflect(tracer, vk_, batch)
            })();
            if let Err(e) = result {
                log_error(&format!("rt: water reflections off: {e}"));
                REFLECT.store(false, Relaxed);
                // Its passes in flight use the traced images, which no
                // settle could wait for once it is gone.
                if let Some(water) = water.as_mut() {
                    let _ = water.settle(&tracer.device);
                }
                // shortcut: drops the water pass without freeing its Vulkan objects, a one-off leak after an error.
                *water = None;
            }
        });
    });
}

/// Whether two view matrices are the same camera, but for rounding.
fn views_close(a: &[f32], b: &[f32; 16]) -> bool {
    a.iter().zip(b).all(|(x, y)| (x - y).abs() <= 1e-3 * y.abs().max(1.0))
}

/// The pixels of a `width` x `height` target that a box, its least and
/// greatest corners in model space, can cover through `to_clip`, the
/// row-vector matrix from model space to D3D clip space: least x and y,
/// greatest x and y (exclusive), padded by 2 pixels against rounding and
/// clamped to the target. None when a corner lies at or behind the eye, as
/// the box can then cover any pixel.
fn screen_rect(bounds: &[f32; 6], to_clip: &[f64; 16], width: u32, height: u32) -> Option<[u32; 4]> {
    let (mut least, mut most) = ([f64::MAX; 2], [f64::MIN; 2]);
    for corner in 0..8 {
        let p: [f64; 3] = std::array::from_fn(|axis| f64::from(bounds[axis + 3 * (corner >> axis & 1)]));
        let [x, y, _, w]: [f64; 4] = std::array::from_fn(|j| p[0] * to_clip[j] + p[1] * to_clip[4 + j] + p[2] * to_clip[8 + j] + to_clip[12 + j]);
        if w <= 1e-4 {
            return None;
        }
        let at = [(x / w * 0.5 + 0.5) * f64::from(width), (0.5 - y / w * 0.5) * f64::from(height)];
        for axis in 0..2 {
            least[axis] = least[axis].min(at[axis]);
            most[axis] = most[axis].max(at[axis]);
        }
    }
    let clamp = |v: f64, size: u32| v.clamp(0.0, f64::from(size)) as u32;
    Some([clamp(least[0].floor() - 2.0, width), clamp(least[1].floor() - 2.0, height), clamp(most[0].ceil() + 2.0, width), clamp(most[1].ceil() + 2.0, height)])
}

/// The water shader's push constants.
#[repr(C)]
struct Params {
    projection: [f32; 16],
    unproject: [f32; 16],
    /// The row-vector view matrix: its rows are the world axes in view
    /// space, world up (+Z) the third, then the translation.
    view: [f32; 16],
    /// The pixels traced: origin and size.
    rect: [i32; 4],
    show: u32,
}

/// What one water pass writes from the host or reads while it runs. A frame
/// can run two passes, one per late-pass layer, so two of these take turns,
/// and a pass waits only for the one two runs back, never for the frame's
/// other one.
struct Slot {
    set: vk::DescriptorSet,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    in_flight: bool,
    instances: Buffer,
    /// The pass's counts, copied from the shader's: water pixels, hits, hits
    /// off screen, misses.
    counts: Buffer,
    /// The views of the game's images the pass in flight reads.
    views: Vec<vk::ImageView>,
    /// The pass's start and end timestamps.
    stamps: vk::QueryPool,
}

impl Slot {
    /// Waits for the pass in flight, takes its counts and time and frees its
    /// views.
    fn settle(&mut self, d: &ash::Device, timing: Option<&mut Timing>) -> Res<()> {
        if self.in_flight {
            unsafe { d.wait_for_fences(&[self.fence], true, 2_000_000_000) }.map_err(err("water wait"))?;
            unsafe { d.reset_fences(&[self.fence]) }.map_err(err("water reset fence"))?;
            self.in_flight = false;
            let mut stamps = [0u64; 2];
            if let Some(timing) = timing
                && unsafe { d.get_query_pool_results(self.stamps, 0, &mut stamps, vk::QueryResultFlags::TYPE_64) }.is_ok()
            {
                timing.water(stamps[0], stamps[1]);
            }
            #[cfg(feature = "autotest")]
            for (i, counter) in [&LAST_WATER_PIXELS, &LAST_WATER_HITS, &LAST_WATER_OFFSCREEN, &LAST_WATER_MISSES].into_iter().enumerate() {
                counter.store(unsafe { read::<u32>(self.counts.mapped + 4 * i) }, Relaxed);
            }
        }
        for view in self.views.drain(..) {
            unsafe { d.destroy_image_view(view, None) };
        }
        Ok(())
    }
}

/// The water pass's own Vulkan objects; the static scene, the sampler and the
/// traced images are the tracer's. The water scene, its scratch and the
/// shader's stats are shared by both slots: only the GPU uses them, and each
/// pass's barriers order it after the one before on the queue.
struct Water {
    layout: vk::PipelineLayout,
    /// The sky average's, the recall's, then the water's.
    pipelines: [vk::Pipeline; 3],
    slots: [Slot; 2],
    /// The slot the next pass takes.
    next: usize,
    tlas: vk::AccelerationStructureKHR,
    tlas_scratch: Buffer,
    /// The shader's: the running sky average, then the pass's counts. In
    /// device memory, as the shader's atomics on host memory would each cross
    /// the bus, at a cost that grows with the water on screen.
    stats: Buffer,
    /// Whether a pass has cleared the sky average yet.
    sky_cleared: bool,
    /// What the camera has seen in each direction, for the reflections of
    /// what is off screen: per cell of [`RECALL`], 16 bytes of colour and
    /// world position, written and read by the GPU only.
    recall: Buffer,
    /// The tracer's count of camera cuts when the recall was last emptied:
    /// past a cut it holds another place.
    recall_cuts: Option<u32>,
    logged: bool,
}

impl Water {
    // shortcut: objects made before a failing step are not freed, a one-off leak when the pass cannot start.
    fn new(t: &Tracer, vk_: &Interop) -> Res<Self> {
        let d = &t.device;
        let input = vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR;
        let instances = [
            Buffer::new(d, &t.memory, u64::from(MAX_WATER) * 64, input, true)?,
            Buffer::new(d, &t.memory, u64::from(MAX_WATER) * 64, input, true)?,
        ];
        let geometry = [instances_geometry(instances[0].address)];
        let info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
            .ty(vk::AccelerationStructureTypeKHR::TOP_LEVEL)
            .flags(vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE)
            .geometries(&geometry);
        let mut sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
        unsafe { t.accel.get_acceleration_structure_build_sizes(vk::AccelerationStructureBuildTypeKHR::DEVICE, &info, &[MAX_WATER], &mut sizes) };
        let storage = Buffer::new(d, &t.memory, sizes.acceleration_structure_size, vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR, false)?;
        let tlas_scratch = Buffer::new(d, &t.memory, sizes.build_scratch_size + 256, vk::BufferUsageFlags::STORAGE_BUFFER, false)?;
        let tlas = unsafe {
            t.accel.create_acceleration_structure(
                &vk::AccelerationStructureCreateInfoKHR::default()
                    .buffer(storage.buffer)
                    .size(sizes.acceleration_structure_size)
                    .ty(vk::AccelerationStructureTypeKHR::TOP_LEVEL),
                None,
            )
        }
        .map_err(err("create water top level"))?;
        let transfer = vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST;
        let stats = Buffer::new(d, &t.memory, 32, vk::BufferUsageFlags::STORAGE_BUFFER | transfer, false)?;
        let cells = u64::from(RECALL[0]) * u64::from(RECALL[1]);
        let recall = Buffer::new(d, &t.memory, cells * 16, vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST, false)?;
        let counts = [
            Buffer::new(d, &t.memory, 16, vk::BufferUsageFlags::TRANSFER_DST, true)?,
            Buffer::new(d, &t.memory, 16, vk::BufferUsageFlags::TRANSFER_DST, true)?,
        ];

        // Bindings: 0 the static scene, 1 the water, 2 the depth, 3 the colour
        // copied, 4 the colour written, 5 the sky average and counts, 6 the
        // recall.
        use vk::DescriptorType as T;
        let stage = vk::ShaderStageFlags::COMPUTE;
        let types = [
            T::ACCELERATION_STRUCTURE_KHR,
            T::ACCELERATION_STRUCTURE_KHR,
            T::COMBINED_IMAGE_SAMPLER,
            T::COMBINED_IMAGE_SAMPLER,
            T::STORAGE_IMAGE,
            T::STORAGE_BUFFER,
            T::STORAGE_BUFFER,
        ];
        let bindings: Vec<_> = (0..)
            .zip(types)
            .map(|(binding, ty)| vk::DescriptorSetLayoutBinding::default().binding(binding).descriptor_type(ty).descriptor_count(1).stage_flags(stage))
            .collect();
        let set_layout = unsafe { d.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings), None) }
            .map_err(err("water descriptor set layout"))?;
        let pool_sizes = types.map(|ty| vk::DescriptorPoolSize { ty, descriptor_count: 2 });
        let pool = unsafe { d.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(2).pool_sizes(&pool_sizes), None) }
            .map_err(err("water descriptor pool"))?;
        let sets = unsafe {
            d.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&[set_layout, set_layout]))
        }
        .map_err(err("water descriptor sets"))?;
        let push = [vk::PushConstantRange { stage_flags: stage, offset: 0, size: size_of::<Params>() as u32 }];
        let layout = unsafe {
            d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&[set_layout]).push_constant_ranges(&push), None)
        }
        .map_err(err("water pipeline layout"))?;
        // The water shader counts only for the test harness; then the
        // recall's grid.
        let constants = [vk::Bool32::from(cfg!(feature = "autotest")), RECALL[0], RECALL[1]];
        let entries: [_; 3] = std::array::from_fn(|i| vk::SpecializationMapEntry { constant_id: i as u32, offset: 4 * i as u32, size: 4 });
        let data: Vec<u8> = constants.iter().flat_map(|c| c.to_ne_bytes()).collect();
        let specialization = vk::SpecializationInfo::default().map_entries(&entries).data(&data);
        let pipeline = |spv: &[u8]| -> Res<vk::Pipeline> {
            let code = ash::util::read_spv(&mut std::io::Cursor::new(spv)).map_err(|e| format!("shader: {e}"))?;
            let module = unsafe { d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None) }.map_err(err("shader module"))?;
            let shader = vk::PipelineShaderStageCreateInfo::default().stage(stage).module(module).name(c"main").specialization_info(&specialization);
            let pipeline = unsafe {
                d.create_compute_pipelines(vk::PipelineCache::null(), &[vk::ComputePipelineCreateInfo::default().stage(shader).layout(layout)], None)
            };
            unsafe { d.destroy_shader_module(module, None) };
            Ok(pipeline.map_err(|(_, e)| format!("water pipeline: {e:?}"))?[0])
        };
        let pipelines = [pipeline(SKY_SHADER)?, pipeline(RECALL_SHADER)?, pipeline(WATER_SHADER)?];

        let pool = unsafe {
            d.create_command_pool(
                &vk::CommandPoolCreateInfo::default().queue_family_index(vk_.queue_family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )
        }
        .map_err(err("water command pool"))?;
        let cmds = unsafe { d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(2)) }
            .map_err(err("water command buffers"))?;
        let fences = [
            unsafe { d.create_fence(&vk::FenceCreateInfo::default(), None) }.map_err(err("water fence"))?,
            unsafe { d.create_fence(&vk::FenceCreateInfo::default(), None) }.map_err(err("water fence"))?,
        ];
        let timestamps = vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(2);
        let stamps = [
            unsafe { d.create_query_pool(&timestamps, None) }.map_err(err("water timestamps"))?,
            unsafe { d.create_query_pool(&timestamps, None) }.map_err(err("water timestamps"))?,
        ];
        let ([first, second], [first_counts, second_counts]) = (instances, counts);
        let slot = |i: usize, instances, counts| Slot {
            set: sets[i],
            cmd: cmds[i],
            fence: fences[i],
            in_flight: false,
            instances,
            counts,
            views: Vec::new(),
            stamps: stamps[i],
        };
        let slots = [slot(0, first, first_counts), slot(1, second, second_counts)];
        Ok(Water { layout, pipelines, slots, next: 0, tlas, tlas_scratch, stats, sky_cleared: false, recall, recall_cuts: None, logged: false })
    }

    /// Waits for both slots' passes.
    fn settle(&mut self, d: &ash::Device) -> Res<()> {
        self.slots.iter_mut().try_for_each(|slot| slot.settle(d, None))
    }

    /// Places `batch`'s water in the water scene and traces it into its scene
    /// colour, after the traced frame's work on the queue.
    fn reflect(&mut self, tracer: &mut Tracer, vk_: &Interop, batch: Batch) -> Res<()> {
        let slot = &mut self.slots[self.next];
        // Two runs back: at least the frame's other pass, so this does not
        // stall.
        slot.settle(&tracer.device, tracer.timing.as_mut())?;
        let tracer = &*tracer;
        let d = &tracer.device;
        let (Some(colour), Some(depth), Some((view, _))) = (batch.colour, batch.depth, tracer.camera) else { return Ok(()) };
        let mut desc = D3D11_TEXTURE2D_DESC::default();
        unsafe { colour.GetDesc(&mut desc) };
        let (width, height) = (desc.Width, desc.Height);

        // One instance per water draw, placed as the traced frame's are.
        let wide_view = view.map(f64::from);
        let out = slot.instances.mapped as *mut vk::AccelerationStructureInstanceKHR;
        let total = batch.draws.len();
        let (mut placed, mut stale, mut unbuilt) = (0u32, 0u32, 0u32);
        let mut projection = None;
        // The pixels the placed water can cover, least and greatest corners.
        let mut covered: Option<[u32; 4]> = None;
        for draw in batch.draws {
            if !views_close(&draw.matrices[16..32], &view) {
                stale += 1;
                continue;
            }
            let Some(mesh) = tracer.meshes.get(&draw.key()) else {
                unbuilt += 1;
                UNBUILT.with(|u| u.borrow_mut().push(draw));
                continue;
            };
            let world: [f64; 16] = std::array::from_fn(|i| f64::from(draw.matrices[i]));
            let world_view = multiply(&world, &wide_view);
            let to_clip = multiply(&world_view, &std::array::from_fn(|i| f64::from(draw.matrices[32 + i])));
            let r = mesh.bounds.and_then(|bounds| screen_rect(&bounds, &to_clip, width, height)).unwrap_or([0, 0, width, height]);
            covered = Some(covered.map_or(r, |c| [c[0].min(r[0]), c[1].min(r[1]), c[2].max(r[2]), c[3].max(r[3])]));
            let w = world_view.map(|x| x as f32);
            let instance = vk::AccelerationStructureInstanceKHR {
                transform: vk::TransformMatrixKHR { matrix: [w[0], w[4], w[8], w[12], w[1], w[5], w[9], w[13], w[2], w[6], w[10], w[14]] },
                instance_custom_index_and_mask: vk::Packed24_8::new(mesh.index, 0xff),
                instance_shader_binding_table_record_offset_and_flags: vk::Packed24_8::new(
                    0,
                    vk::GeometryInstanceFlagsKHR::TRIANGLE_FACING_CULL_DISABLE.as_raw() as u8,
                ),
                acceleration_structure_reference: vk::AccelerationStructureReferenceKHR { device_handle: mesh.address },
            };
            unsafe { out.add(placed as usize).write(instance) };
            projection.get_or_insert_with(|| std::array::from_fn::<f32, 16, _>(|i| draw.matrices[32 + i]));
            placed += 1;
        }
        #[cfg(feature = "autotest")]
        {
            RUNNING[1].fetch_add(placed, Relaxed);
            RUNNING[2].fetch_add(unbuilt, Relaxed);
            RUNNING[3].fetch_add(stale, Relaxed);
        }
        let (Some(projection), Some([left, top, right, bottom])) = (projection, covered) else { return Ok(()) };
        let Some(unproject) = invert(&projection.map(f64::from)) else { return Ok(()) };
        if left >= right || top >= bottom {
            return Ok(());
        }
        let dest = unsafe { Surface::of(&colour) }?;
        let depth = unsafe { Surface::of(&depth) }?;
        if !dest.usage.contains(vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST) || !depth.usage.contains(vk::ImageUsageFlags::SAMPLED) {
            return Err("the scene colour cannot be copied, or the depth sampled".into());
        }
        let Some(o) = tracer.output.as_ref().filter(|o| (o.width, o.height) == (width, height)) else {
            return Err(format!("the scene colour is {width}x{height}, the traced images are not"));
        };
        if !self.logged {
            self.logged = true;
            log(&format!("rt: water pass: {total} draws, {placed} placed ({stale} with another camera, {unbuilt} not built), target {width}x{height}"));
        }
        let general = vk::ImageLayout::GENERAL;
        let depth_view = unsafe {
            d.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(depth.image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(depth.format)
                    .subresource_range(vk::ImageSubresourceRange::default().aspect_mask(vk::ImageAspectFlags::DEPTH).level_count(1).layer_count(1)),
                None,
            )
        }
        .map_err(err("water depth view"))?;
        slot.views.push(depth_view);
        // The shader reads the scene colour itself where it can sample it as
        // the copy's format, else a copy of it.
        let sampled = dest.usage.contains(vk::ImageUsageFlags::SAMPLED) && dest.format == vk::Format::R8G8B8A8_UNORM;
        let source = if sampled {
            let view = unsafe {
                d.create_image_view(
                    &vk::ImageViewCreateInfo::default()
                        .image(dest.image)
                        .view_type(vk::ImageViewType::TYPE_2D)
                        .format(dest.format)
                        .subresource_range(vk::ImageSubresourceRange::default().aspect_mask(vk::ImageAspectFlags::COLOR).level_count(1).layer_count(1)),
                    None,
                )
            }
            .map_err(err("water colour view"))?;
            slot.views.push(view);
            view
        } else {
            o.before.view
        };

        let scenes = [tracer.tlas, self.tlas];
        let mut scene = vk::WriteDescriptorSetAccelerationStructureKHR::default().acceleration_structures(&scenes);
        let image = |sampler, image_view| [vk::DescriptorImageInfo { sampler, image_view, image_layout: general }];
        let (depth_info, before_info, colour_info) =
            (image(tracer.sampler, depth_view), image(tracer.sampler, source), image(vk::Sampler::null(), o.colour.view));
        let stats = [vk::DescriptorBufferInfo { buffer: self.stats.buffer, offset: 0, range: vk::WHOLE_SIZE }];
        let recall = [vk::DescriptorBufferInfo { buffer: self.recall.buffer, offset: 0, range: vk::WHOLE_SIZE }];
        use vk::DescriptorType as T;
        let write = |binding, ty| vk::WriteDescriptorSet::default().dst_set(slot.set).dst_binding(binding).descriptor_type(ty);
        let writes = [
            // Two descriptors from binding 0 run on into binding 1.
            write(0, T::ACCELERATION_STRUCTURE_KHR).descriptor_count(2).push_next(&mut scene),
            write(2, T::COMBINED_IMAGE_SAMPLER).image_info(&depth_info),
            write(3, T::COMBINED_IMAGE_SAMPLER).image_info(&before_info),
            write(4, T::STORAGE_IMAGE).image_info(&colour_info),
            write(5, T::STORAGE_BUFFER).buffer_info(&stats),
            write(6, T::STORAGE_BUFFER).buffer_info(&recall),
        ];
        unsafe { d.update_descriptor_sets(&writes, &[]) };
        // The counts start again; the sky average carries over once cleared.
        let cleared = if std::mem::replace(&mut self.sky_cleared, true) { 16 } else { 0 };
        let forget = self.recall_cuts.replace(tracer.cuts) != Some(tracer.cuts);

        // Record: copy the colour, build the water scene, trace, blit back.
        let cmd = slot.cmd;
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
        let whole = vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1);
        let copy = vk::ImageCopy { src_subresource: whole, dst_subresource: whole, extent: vk::Extent3D { width, height, depth: 1 }, ..Default::default() };
        // The rectangle traced: copied into the output, whose water pixels the
        // shader writes, and back. Copies, like the one into `before`, move
        // the bits without converting, so the round trip is exact.
        let offset = vk::Offset3D { x: left as i32, y: top as i32, z: 0 };
        let traced = vk::ImageCopy {
            src_subresource: whole,
            src_offset: offset,
            dst_subresource: whole,
            dst_offset: offset,
            extent: vk::Extent3D { width: right - left, height: bottom - top, depth: 1 },
        };
        let geometry = [instances_geometry(slot.instances.address)];
        let build = vk::AccelerationStructureBuildGeometryInfoKHR::default()
            .ty(vk::AccelerationStructureTypeKHR::TOP_LEVEL)
            .flags(vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE)
            .geometries(&geometry)
            .dst_acceleration_structure(self.tlas)
            .scratch_data(vk::DeviceOrHostAddressKHR { device_address: self.tlas_scratch.address.next_multiple_of(256) });
        let range = [vk::AccelerationStructureBuildRangeInfoKHR::default().primitive_count(placed)];
        let params = Params {
            projection,
            unproject: unproject.map(|x| x as f32),
            view,
            rect: [left, top, right - left, bottom - top].map(|x| x as i32),
            show: u32::from(VIEW.load(Relaxed)),
        };
        let params = unsafe { std::slice::from_raw_parts(&params as *const Params as *const u8, size_of::<Params>()) };
        let all = Stage::ALL_COMMANDS;
        unsafe {
            d.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty()).map_err(err("reset"))?;
            d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))
                .map_err(err("begin"))?;
            barrier(all, all);
            // From once the work before it on the queue is done.
            d.cmd_reset_query_pool(cmd, slot.stamps, 0, 2);
            d.cmd_write_timestamp(cmd, Stage::BOTTOM_OF_PIPE, slot.stamps, 0);
            if !sampled {
                d.cmd_copy_image(cmd, dest.image, general, o.before.surface.image, general, &[copy]);
            }
            d.cmd_copy_image(cmd, dest.image, general, o.colour.surface.image, general, &[traced]);
            d.cmd_fill_buffer(cmd, self.stats.buffer, cleared, 32 - cleared, 0);
            if forget {
                d.cmd_fill_buffer(cmd, self.recall.buffer, 0, vk::WHOLE_SIZE, 0);
            }
            barrier(Stage::TRANSFER, Stage::ACCELERATION_STRUCTURE_BUILD_KHR | Stage::COMPUTE_SHADER);
            tracer.accel.cmd_build_acceleration_structures(cmd, &[build], &[&range]);
            barrier(Stage::ACCELERATION_STRUCTURE_BUILD_KHR, Stage::COMPUTE_SHADER);
            d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, self.layout, 0, &[slot.set], &[]);
            d.cmd_push_constants(cmd, self.layout, vk::ShaderStageFlags::COMPUTE, 0, params);
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipelines[0]);
            d.cmd_dispatch(cmd, 1, 1, 1);
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipelines[1]);
            d.cmd_dispatch(cmd, RECALL[0] / 8, RECALL[1] / 8, 1);
            barrier(Stage::COMPUTE_SHADER, Stage::COMPUTE_SHADER);
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipelines[2]);
            d.cmd_dispatch(cmd, (right - left).div_ceil(8), (bottom - top).div_ceil(8), 1);
            barrier(Stage::COMPUTE_SHADER, Stage::TRANSFER);
            d.cmd_copy_image(cmd, o.colour.surface.image, general, dest.image, general, &[traced]);
            d.cmd_copy_buffer(cmd, self.stats.buffer, slot.counts.buffer, &[vk::BufferCopy { src_offset: 16, dst_offset: 0, size: 16 }]);
            barrier(Stage::TRANSFER, Stage::HOST);
            d.cmd_write_timestamp(cmd, Stage::BOTTOM_OF_PIPE, slot.stamps, 1);
            // Every later submission, the next traced frame's included, waits
            // for this one's reads and writes.
            barrier(all, all);
            d.end_command_buffer(cmd).map_err(err("end"))?;
        }

        // As the traced frame does: DXVK's pending work first, ours after it.
        let ours = [(o.before.surface.this, o.before.surface.layout), (o.colour.surface.this, o.colour.surface.layout)];
        let colour_aspect = vk::ImageAspectFlags::COLOR;
        for &(surface, layout) in ours.iter().filter(|(_, layout)| *layout != general) {
            vk_.transition(surface, colour_aspect, layout, general);
        }
        vk_.transition(dest.this, colour_aspect, dest.layout, general);
        vk_.transition(depth.this, depth.aspects(), depth.layout, general);
        vk_.flush();
        let cmds = [cmd];
        let submitted = vk_.with_queue(|| unsafe { d.queue_submit(vk_.queue, &[vk::SubmitInfo::default().command_buffers(&cmds)], slot.fence) });
        vk_.transition(depth.this, depth.aspects(), general, depth.layout);
        vk_.transition(dest.this, colour_aspect, general, dest.layout);
        for &(surface, layout) in ours.iter().filter(|(_, layout)| *layout != general) {
            vk_.transition(surface, colour_aspect, general, layout);
        }
        submitted.map_err(err("water submit"))?;
        slot.in_flight = true;
        self.next ^= 1;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{screen_rect, views_close};

    /// Row-vector model to clip: x and y as they are, w = z.
    const PERSPECTIVE: [f64; 16] = [1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 0., 1., 0., 0., 0., 0.];

    #[test]
    fn rect_of_a_box_in_front() {
        // x and y in [-0.5, 0.5] at w 1..2: NDC within [-0.5, 0.5], pixels 25..75 of 100.
        let bounds = [-0.5, -0.5, 1.0, 0.5, 0.5, 2.0];
        assert_eq!(screen_rect(&bounds, &PERSPECTIVE, 100, 100), Some([23, 23, 77, 77]));
        // Past the right edge: clamped to the target.
        let right = [0.5, -0.5, 1.0, 3.0, 0.5, 1.0];
        assert_eq!(screen_rect(&right, &PERSPECTIVE, 100, 100), Some([73, 23, 100, 77]));
    }

    #[test]
    fn rect_of_a_box_behind_the_eye_is_none() {
        let bounds = [-0.5, -0.5, -1.0, 0.5, 0.5, 2.0];
        assert_eq!(screen_rect(&bounds, &PERSPECTIVE, 100, 100), None);
    }

    #[test]
    fn close_views() {
        let view: [f32; 16] = std::array::from_fn(|i| i as f32 * 100.0);
        assert!(views_close(&view.map(|x| x + 1e-4), &view));
        assert!(!views_close(&view.map(|x| x + 1e-2 * x.abs().max(1.0)), &view));
    }
}
