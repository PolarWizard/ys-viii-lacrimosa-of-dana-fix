//! Ray-traced reflections on water, on from the config: the water surfaces
//! the game draws, found by ray tracing a scene of their own, with the
//! static scene mirrored in them.

use std::cell::{Cell, RefCell};
use std::mem::ManuallyDrop;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
#[cfg(feature = "autotest")]
use std::sync::atomic::AtomicU32;
use std::time::Instant;

use ash::vk;
use grapnel::Context;
use windows::Win32::Graphics::Direct3D11::{
    D3D11_BIND_SHADER_RESOURCE, D3D11_CULL_NONE, D3D11_DEPTH_STENCIL_DESC, D3D11_DEPTH_WRITE_MASK_ZERO, D3D11_RASTERIZER_DESC, D3D11_TEXTURE2D_DESC, ID3D11DeviceContext1, ID3D11RenderTargetView, ID3D11Resource, ID3D11Texture2D,
};
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
use windows::core::Interface;

use super::super::gpu::{self, Buffer, Res, TopLevel, bytes, bytes_of, compute_pipeline, err, image_view, wait};
use super::super::timing::Timing;
use super::super::{INTEROP, Interop};
use super::capture::{Draw, MeshKey};
use super::math::{invert, multiply};
use super::tracer::{Mesh, Surface, Tracer};
use super::{HBAO_RAN, TRACER, VIEW};
use crate::fixes::commands;
use crate::utils::{ModuleInfo, SignatureHook, find, hook_at, log, log_error, read};

const WATER_SHADER: &[u8] = include_bytes!("../shaders/water.spv");
const SKY_SHADER: &[u8] = include_bytes!("../shaders/water_sky.spv");
const RECALL_SHADER: &[u8] = include_bytes!("../shaders/water_recall.spv");
const PUT_VERTEX_SHADER: &[u8] = include_bytes!("../shaders/water_put_vert.spv");
const PUT_FRAGMENT_SHADER: &[u8] = include_bytes!("../shaders/water_put_frag.spv");

/// The recall's grid of world directions, azimuth by elevation: a cell
/// spans about 0.18 degrees.
const RECALL: [u32; 2] = [2048, 1024];

/// The pixels across and down a tile the water shader lists; it runs on each
/// in four groups.
const TILE: u32 = 16;

/// What the shader's list of tiles starts with: the arguments of the dispatch
/// over the tiles listed, 64 to a row, those of the draw of the groups
/// with water, and how many tiles are listed.
const NO_TILES: [u32; 8] = [4 * 64, 0, 1, 0, 1, 0, 0, 0];

/// Vertex shader families that draw water: 155 the refracting map surfaces,
/// 156 the ones that blend in the refraction drawn small.
pub(super) const FAMILIES: [&[u8]; 2] = [b"155", b"156"];

/// How the names of the vertex shaders the backdrops draw their sea with
/// start: the variants of three static families whose texture coordinates
/// scroll.
pub(super) const SEA_SHADERS: [&[u8]; 3] = [b"04u", b"23u", b"32u"];

/// The most water draws one pass places.
const MAX_WATER: u32 = 512;

/// The water scene's instance masks: the water the main pass draws, and the
/// backdrop's sea.
const NEAR_WATER: u8 = 0x01;
const FAR_SEA: u8 = 0x02;

/// The greatest height span, in meters, of a backdrop surface counted as sea,
/// and of water whose level a map's other surfaces can continue.
const FLAT: f32 = 1.0;

/// How far below water's lowest height or above its highest, in meters, a
/// surface that continues it may reach.
const LEVEL: f64 = 0.1;

/// The seconds in which the sea's openness goes most of the way (all but 1/e)
/// to what the horizon shows now.
const OPENNESS_TIME: f32 = 0.5;

/// The first eight bytes of a marker's payload. No pointer, which is what an
/// HBAO+ command's payload starts with, can be non-canonical like it.
const MAGIC: u64 = 0x8000_5741_5445_5221;
/// What a marker does, its payload's third value: run the water pass after
/// layer 1 or after layer 2, start or end the backdrop.
const AFTER_LAYER_1: i32 = 0;
const BACKDROP_START: i32 = 1;
const BACKDROP_END: i32 = 2;
const AFTER_LAYER_2: i32 = 3;

/// Water reflections: on from the config, switched with Numpad 4 in builds
/// with developer keys.
pub(super) static REFLECT: AtomicBool = AtomicBool::new(false);
/// Whether the backdrop's start marker was recorded, so its end is too.
static BACKDROP_RECORDED: AtomicBool = AtomicBool::new(false);

/// For the test harness: the last water pass's draws, those placed in its
/// scene, those whose mesh is not built yet, those recorded with another
/// camera than the traced scene's; how many water passes the last frame ran;
/// and, from the last pass waited for, its water pixels, their reflections
/// that hit the scene, those of the hits off screen, those that missed, and
/// the hits the screen left a share of: those shaded and those not.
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
#[cfg(feature = "autotest")]
pub static LAST_WATER_SHADED: AtomicU32 = AtomicU32::new(0);
#[cfg(feature = "autotest")]
pub static LAST_WATER_UNSHADED: AtomicU32 = AtomicU32::new(0);
/// The pass's counters, in the order the shader keeps its counts.
#[cfg(feature = "autotest")]
static OF_PASS: [&AtomicU32; 6] =
    [&LAST_WATER_PIXELS, &LAST_WATER_HITS, &LAST_WATER_OFFSCREEN, &LAST_WATER_MISSES, &LAST_WATER_SHADED, &LAST_WATER_UNSHADED];
/// The frame's draws, placed, unbuilt, stale and passes so far, published
/// to the `LAST_WATER_` counters as the next frame records.
#[cfg(feature = "autotest")]
static RUNNING: [AtomicU32; 5] = [const { AtomicU32::new(0) }; 5];

/// The water draws since the last marker, the backdrop's sea draws, the
/// map's surfaces whose texture coordinates scroll, and the scene colour and
/// depth the water drew into.
struct Batch {
    draws: Vec<Draw>,
    far: Vec<Draw>,
    sea: Vec<Draw>,
    colour: Option<ID3D11Texture2D>,
    depth: Option<ID3D11Texture2D>,
}

impl Batch {
    const EMPTY: Batch = Batch { draws: Vec::new(), far: Vec::new(), sea: Vec::new(), colour: None, depth: None };

    fn len(&self) -> usize {
        self.draws.len() + self.far.len() + self.sea.len()
    }
}

/// The backdrop's depth and colour: the context and the two textures its sea
/// drew with, until the backdrop's end; whether what wrote the depth last are
/// veils, whose depth the copy leaves out; the copies, which the water pass
/// reads; and each texture's width, height and format its copy was last made
/// for, whether or not that succeeded.
struct Backdrop {
    drawn: Option<(ID3D11DeviceContext1, [ID3D11Texture2D; 2])>,
    veiled: bool,
    copies: [Option<ID3D11Texture2D>; 2],
    made_for: [Option<(u32, u32, DXGI_FORMAT)>; 2],
}

// The main thread's, which replays the commands, as the view's state is;
// never dropped, as they hold D3D11 objects.
thread_local! {
    static BATCH: ManuallyDrop<RefCell<Batch>> = const { ManuallyDrop::new(RefCell::new(Batch::EMPTY)) };
    /// Water draws whose mesh the next traced frame builds.
    static UNBUILT: ManuallyDrop<RefCell<Vec<Draw>>> = const { ManuallyDrop::new(RefCell::new(Vec::new())) };
    static WATER: ManuallyDrop<RefCell<Option<Water>>> = const { ManuallyDrop::new(RefCell::new(None)) };
    /// Whether the replay is between the backdrop's markers.
    static IN_BACKDROP: Cell<bool> = const { Cell::new(false) };
    /// Whether a water or backdrop sea draw came this frame so far, and
    /// whether one came in the frame before.
    static WATER_DRAWN: Cell<bool> = const { Cell::new(false) };
    static WANTS_SEA: Cell<bool> = const { Cell::new(false) };
    static BACKDROP: ManuallyDrop<RefCell<Backdrop>> = const { ManuallyDrop::new(RefCell::new(Backdrop { drawn: None, veiled: false, copies: [None, None], made_for: [None; 2] })) };
}

pub(super) fn reflecting() -> bool {
    REFLECT.load(Relaxed)
}

/// Whether the reflections' hits are shaded from the surface they meet, not
/// only from the screen's pixels: off, but for the test harness and, in
/// builds with developer keys, Numpad 6.
pub static SHADE_HITS: AtomicBool = AtomicBool::new(false);

pub(super) fn shades_hits() -> bool {
    reflecting() && SHADE_HITS.load(Relaxed)
}

/// The colour and depth textures `context` draws into, its colour target
/// being `colour`.
unsafe fn targets(context: &ID3D11DeviceContext1, colour: &ID3D11RenderTargetView) -> (Option<ID3D11Texture2D>, Option<ID3D11Texture2D>) {
    let mut depth = None;
    unsafe { context.OMGetRenderTargets(None, Some(&mut depth)) };
    let texture = |view: Option<ID3D11Resource>| view.and_then(|r| r.cast::<ID3D11Texture2D>().ok());
    (texture(unsafe { colour.GetResource() }.ok()), texture(depth.and_then(|d| unsafe { d.GetResource() }.ok())))
}

/// Adds a water draw, or with `sea` a map surface whose texture coordinates
/// scroll and which writes no depth, to what the next marker reflects, a
/// water draw with the targets it draws into.
pub(super) unsafe fn push(draw: Draw, context: &ID3D11DeviceContext1, colour: &ID3D11RenderTargetView, sea: bool) {
    BATCH.with(|b| {
        let mut b = b.borrow_mut();
        if b.len() >= MAX_WATER as usize {
            return;
        }
        if !sea {
            (b.colour, b.depth) = unsafe { targets(context, colour) };
            b.draws.push(draw);
        } else if b.sea.len() < MAX_WATER as usize / 4 {
            // At most a quarter of the instances for the scrolling surfaces,
            // most of which are not water.
            b.sea.push(draw);
        }
    });
}

/// Whether the map's scrolling surfaces are worth keeping for the water
/// pass: the last frame drew water or a backdrop sea they could continue.
pub(super) fn wants_sea() -> bool {
    WANTS_SEA.get()
}

/// Whether the replay is drawing the backdrop.
pub(super) fn in_backdrop() -> bool {
    IN_BACKDROP.get()
}

/// Whether a backdrop surface whose texture coordinates scroll is flat
/// enough to be sea; clouds and falls are not.
fn flat(mesh: &Mesh) -> bool {
    mesh.bounds.is_some_and(|b| b[5] - b[2] < FLAT)
}

/// Before the backdrop draws with vertex shader `name`, None for one of no
/// static family: copies its depth when its sea is in it and this draw is the
/// first of a run of veils, fog cards the sea shows through. A draw that
/// writes no depth neither starts a run nor ends one.
pub(super) unsafe fn before_backdrop_draw(name: Option<&[u8]>) {
    BACKDROP.with(|b| {
        let mut b = b.borrow_mut();
        let Some((context, _)) = &b.drawn else { return };
        let mut state = None;
        unsafe { context.OMGetDepthStencilState(Some(&mut state), None) };
        if let Some(state) = state {
            let mut desc = D3D11_DEPTH_STENCIL_DESC::default();
            unsafe { state.GetDesc(&mut desc) };
            if desc.DepthWriteMask == D3D11_DEPTH_WRITE_MASK_ZERO {
                return;
            }
        }
        let two_sided = || {
            unsafe { context.RSGetState() }.is_ok_and(|raster| {
                let mut desc = D3D11_RASTERIZER_DESC::default();
                unsafe { raster.GetDesc(&mut desc) };
                desc.CullMode == D3D11_CULL_NONE
            })
        };
        let veil = name.is_some_and(|n| n.starts_with(b"40u") || n.starts_with(b"32u") && two_sided());
        if veil && !b.veiled {
            b.copy(DEPTH);
        }
        b.veiled = veil;
    });
}

/// Whether mesh `key` is built and not flat.
fn not_flat(key: &MeshKey) -> bool {
    TRACER.with(|t| t.try_borrow().ok()?.as_ref()?.meshes.get(key).map(|mesh| !flat(mesh))).unwrap_or(false)
}

/// Adds a backdrop sea draw to what the next marker reflects, and notes the
/// depth and colour it draws into, which are copied for the pass. The backdrop
/// draws into the main pass's colour and depth textures, which the water pass
/// takes from it when no water draw follows.
pub(super) unsafe fn push_far(draw: Draw, context: &ID3D11DeviceContext1, colour: &ID3D11RenderTargetView) {
    // A surface already built and not flat is not sea, and needs no copy.
    if not_flat(&draw.key()) {
        return;
    }
    let (Some(scene), Some(depth)) = (unsafe { targets(context, colour) }) else { return };
    BACKDROP.with(|b| {
        b.borrow_mut().drawn.get_or_insert_with(|| (context.clone(), [depth.clone(), scene.clone()]));
    });
    BATCH.with(|b| {
        let mut b = b.borrow_mut();
        // At most half the instances, so the water drawn after it keeps room.
        if b.far.len() < MAX_WATER as usize / 2 && b.len() < MAX_WATER as usize {
            b.colour.get_or_insert(scene);
            b.depth.get_or_insert(depth);
            b.far.push(draw);
        }
    });
}

/// The backdrop's textures, by their places in [`Backdrop`].
const DEPTH: usize = 0;
const COLOUR: usize = 1;

impl Backdrop {
    /// Copies texture `which` of the two the backdrop's sea drew into, if it
    /// drew this frame.
    fn copy(&mut self, which: usize) {
        let Some((context, drawn)) = &self.drawn else { return };
        let (texture, copy, made_for) = (&drawn[which], &mut self.copies[which], &mut self.made_for[which]);
        let mut desc = D3D11_TEXTURE2D_DESC::default();
        unsafe { texture.GetDesc(&mut desc) };
        let size = (desc.Width, desc.Height, desc.Format);
        // Made again only when the texture changes, so a failure is not
        // retried each frame.
        if *made_for != Some(size) {
            *made_for = Some(size);
            // Bound as the texture is, so DXVK makes the depth's a depth
            // image like it, which shaders can also read.
            desc.BindFlags |= D3D11_BIND_SHADER_RESOURCE.0 as u32;
            desc.CPUAccessFlags = 0;
            desc.MiscFlags = 0;
            *copy = None;
            let made = unsafe { texture.GetDevice() }.and_then(|device| unsafe { device.CreateTexture2D(&desc, None, Some(copy)) });
            if let Err(e) = made {
                log_error(&format!("rt: no copy of the backdrop's depth or colour, the far sea is not reflected: {e}"));
            }
        }
        if let Some(copy) = copy {
            unsafe { context.CopyResource(&*copy, texture) };
        }
    }
}

/// At the backdrop's end, before the main pass clears the depth buffer:
/// copies the colour, and the depth unless its copy is from before the veils
/// that ended the backdrop, and lets go of the textures.
fn end_backdrop() {
    IN_BACKDROP.set(false);
    BACKDROP.with(|b| {
        let mut b = b.borrow_mut();
        b.copy(COLOUR);
        if !std::mem::take(&mut b.veiled) {
            b.copy(DEPTH);
        }
        b.drawn = None;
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

/// Frees the water pass's buffers and scene, after an error of the tracer's;
/// the GPU must be done with every pass.
pub(super) unsafe fn release(d: &ash::Device, accel: &ash::khr::acceleration_structure::Device) {
    if let Some(water) = WATER.with(|water| water.borrow_mut().take()) {
        unsafe { water.release(d, accel) };
    }
}

/// Settles the water passes that are done, without waiting for the others,
/// so the game's textures they hold are let go when no pass follows.
pub(super) fn settle_done(d: &ash::Device, mut timing: Option<&mut Timing>) {
    WATER.with(|water| {
        let Ok(mut water) = water.try_borrow_mut() else { return };
        for slot in water.iter_mut().flat_map(|water| &mut water.slots) {
            if unsafe { d.get_fence_status(slot.fence) } == Ok(true) {
                let _ = slot.settle(d, timing.as_deref_mut());
            }
        }
    });
}

/// Whether command `entry`, of the HBAO+ type, is a marker.
pub(super) fn is_marker(entry: usize) -> bool {
    unsafe { read::<u64>(read::<usize>(entry + 8)) == MAGIC }
}

/// Does what marker `entry` asks for.
pub(super) fn run_marker(entry: usize) {
    match unsafe { read::<i32>(read::<usize>(entry + 8) + 8) } {
        BACKDROP_START => IN_BACKDROP.set(true),
        BACKDROP_END => end_backdrop(),
        kind => run(kind == AFTER_LAYER_2),
    }
}

/// Records a marker of `kind` into the command list of the renderer of game
/// `ctx.rdi`.
fn record(ctx: &Context, kind: i32) {
    let payload = [MAGIC as u32 as i32, (MAGIC >> 32) as u32 as i32, kind, 0];
    commands::record(unsafe { read::<usize>(ctx.rdi as usize + 0x28) }, 0x14, &payload);
}

/// Records a marker of `kind` while a traced pass reflects, and returns
/// whether it did.
fn record_marker(ctx: &Context, kind: i32) -> bool {
    // The hooks that call this go in only once the HBAO+ command's detour,
    // which takes the markers, is in.
    let on = reflecting();
    if on {
        record(ctx, kind);
    }
    on
}

/// Whether the shown map lays a sea of its own over the backdrop's, so its
/// reflection is left out.
///
/// # How it was found
///
/// `map/mp6115/mp6115.it3` holds `BG_water_alpha`, a sheet of render type 85
/// about 2.9 km across whose top lies 10 m below `BG2_sea_wat`, the sea of its
/// backdrop `map/bg0002/bg0002.it3`. The main pass draws it with `23ur_vv`, two-sided
/// and with depth writes on, and as it draws over the backdrop, the sheet
/// hides the higher sea up to its own edge. Not drawn, that edge is gone from the
/// picture. `warter_alpha` of mp5104m and `mp1116_BG_sea` of mp1201v1 draw the
/// same edges, within 3 m of their backdrops' seas. Of the map files
/// (`map/mp*/*.it3`), 34 hold nodes whose names start like one of these three:
/// each is a sea or river laid round the map, none a cloud, fog or lava. 27 of them
/// have a backdrop with a sea that is mirrored: mp1201v1, mp5104, mp5104m,
/// mp6101, mp6101m, mp6103, mp6104, mp6109, mp6113m, mp6114m, mp6115, and
/// mp6201 to mp6204 with their variants m, m1 and m2. The sheets of the coasts, such as
/// `HS_water_alpha` of mp1120, lie under refracting water, which is mirrored
/// as the sea past it is.
///
/// `Map_DrawModels` (0x140284830) takes the shown map's index from
/// GameMain+0x1df4 and its model's root node from +0x2f0 of its slot, 0x1ce0
/// bytes each. `Node_FindByPrefix_Nth` (0x14037fe40) reads a node's name at
/// +0xc0, its number of children at +0x134 and their pointers at +0x4b0.
///
/// # Why it works
///
/// The sheet is opaque and refracts nothing, so it is no water draw and
/// keeps the game's own colour. The sea past its edge mirrored alone turns
/// that edge into a straight line across the sea; with neither mirrored the
/// two meet as the game draws them. The answer comes from the map's model, not
/// from what a frame draws, so it holds however the camera turns.
unsafe fn lays_own_sea(ctx: &Context) -> bool {
    const SHEETS: [&[u8]; 3] = [b"BG_water", b"warter_alpha", b"mp1116_BG_sea"];
    const AREA_INDEX: usize = 0x1df4;
    const MODELS: usize = 0x2f0;
    const SLOT: usize = 0x1ce0;

    unsafe fn holds(node: usize) -> bool {
        node != 0
            && unsafe {
                let name = read::<[u8; 16]>(node + 0xc0);
                SHEETS.iter().any(|sheet| name.starts_with(sheet))
                    || (0..read::<i32>(node + 0x134).max(0) as usize).any(|i| holds(read(read::<usize>(node + 0x4b0) + 8 * i)))
            }
    }
    unsafe {
        let game_main = read::<usize>(ctx.rdi as usize + commands::GAME_MAIN);
        holds(read(game_main + MODELS + read::<i32>(game_main + AREA_INDEX) as usize * SLOT))
    }
}

/// In builds with developer keys, Numpad 4 switches the reflections and
/// Numpad 6 the shading of their hits.
#[cfg(feature = "dev-keys")]
fn poll_key() {
    use windows::Win32::UI::Input::KeyboardAndMouse::{VK_NUMPAD4, VK_NUMPAD6};

    use crate::fixes::window::DevKey;

    static KEY: DevKey = DevKey::new(VK_NUMPAD4);
    if KEY.pressed() {
        let on = !REFLECT.fetch_xor(true, Relaxed);
        log(&format!("rt: water reflections (Numpad 4) {}", if on { "on" } else { "off" }));
    }
    static SHADE: DevKey = DevKey::new(VK_NUMPAD6);
    if SHADE.pressed() {
        let on = !SHADE_HITS.fetch_xor(true, Relaxed);
        // A mesh's vertices, colours and material are kept at its draws.
        log(&format!("rt: water hit shading (Numpad 6) {}", if on { "on: a surface is shaded once it was drawn since" } else { "off" }));
    }
}

/// After a late-pass flush, while it records: queues a water marker. The
/// first of the frame also polls the developer key.
fn after_flush(ctx: &Context, first: bool) {
    if first {
        #[cfg(feature = "dev-keys")]
        poll_key();
        #[cfg(feature = "autotest")]
        for (last, running) in [&LAST_WATER_DRAWS, &LAST_WATER_PLACED, &LAST_WATER_UNBUILT, &LAST_WATER_STALE, &LAST_WATER_PASSES].into_iter().zip(&RUNNING) {
            last.store(running.swap(0, Relaxed), Relaxed);
        }
    }
    if !record_marker(ctx, if first { AFTER_LAYER_1 } else { AFTER_LAYER_2 }) && first {
        // Nothing reflects them, and they hold the game's buffers; nor does
        // anything read the backdrop's copies, two images of the target's size.
        BATCH.with(|b| *b.borrow_mut() = Batch::EMPTY);
        UNBUILT.with(|u| u.borrow_mut().clear());
        BACKDROP.with(|b| {
            let mut b = b.borrow_mut();
            (b.copies, b.made_for) = ([None, None], [None; 2]);
        });
        #[cfg(feature = "autotest")]
        for counter in OF_PASS {
            counter.store(0, Relaxed);
        }
    }
}

/// Reflects the static scene in the water the game draws, while [`REFLECT`]
/// is on: the traced frame builds the scene with or without the
/// shadows.
///
/// # How it was found
///
/// `Game_Draw3DPass` (0x14028e4b0) records the main pass, `Post_HbaoPlus`
/// (0x140282720, call at 0x14028effe), which queues command 0x14, then the
/// late passes: `DrawQueue_Flush` (0x14037e720) of layer 1 (call at
/// 0x14028f43f), `DRAWEFX_ONWATER`, layer 2 (call at 0x14028f4ac),
/// `CRipple_DrawWorld`, weather and overlays, `DRAWEFX_DELAY1` and layers 3
/// and 4. A node's layer is its own data (`Node_QueueForDraw` 0x140372ea0
/// queues it with `node+0x154`), so water may be in layer 1 or 2. At both
/// calls `RDI` is the game and `[RDI+0x28]` the renderer. `R_QueueCommand`
/// (0x140012180) copies a command's payload into the command list
/// (`CmdCue_Push` 0x140012280), and `CmdCue_Execute` (0x14001dd70) hands every
/// command of type 0x14 to `Cmd14_HBAO` (0x1400175e0), which reads its payload
/// through `[entry+8]`; the payload of the game's own starts with the depth
/// view's pointer. `Mesh_BuildDrawConstants` (0x1403040b0) binds the
/// refraction copy (`CGame+0x251aa8`) for materials 0xa5 and 0xa7 and the
/// small refraction target (`CGame+0x251ab0`) for 0xa6; their vertex shaders
/// are families 155 (`MAP_REFRACT`) and 156 (`MAP_HEAVYSHADER`) of the shader
/// list, 157 being the skinned `CHARA_REFRACT`. Family 155 places its vertices
/// by world, view and projection from cb0 with no displacement (RenderDoc
/// captures; ripples are a distortion map in the pixel shader), so the mesh is
/// the surface's shape. The refraction pixel shader samples the scene copy
/// through that distortion, times the vertex colour, with no reflection term,
/// and no pass draws one.
///
/// Past the zone's water the sea is the backdrop's. Before the main pass,
/// `Game_Draw3DPass` calls `Map_DrawModels` (0x140284830) in mode 1 at
/// 0x14028e954: it draws the backdrop model and flushes its queue layers. A
/// census of one frame's draws at the south coast shows those draws binding
/// the scene colour as their only target, with the main pass's depth texture
/// and depth writes on, the main pass's view, and a projection with near and
/// far planes of 5 and 16002 m against the main pass's 0.1 and 801, at the
/// same field of view. The south coast's backdrop, `map/bg0001/bg0001.it3`,
/// holds `BG2_sea`, a plane at Z 0 about 10.8 km across, of render type 94
/// (`UV_SUPERLIGHT` in `pcshader/shdlist.csv`), whose animation scrolls its
/// texture coordinates. It draws with vertex shader `32ur_vv`, a variant of
/// family 32, like the backdrop's clouds, which write no depth, and its
/// rivers. The main pass's water mesh ends at a straight line short of the
/// horizon, and the depth buffer, cleared before the main pass, holds the sky
/// over the backdrop's sea. In the backdrop models, `map/bg*/*.it3` and the
/// `map/mp*/bg*.it3` some zones have of their own, the nodes of render types
/// 93 and 94, the two drawn with `32u` vertex shaders, are water by name and
/// material (sea, lake, pool, river, falls and swamp), clouds, ground fog and
/// smoke with an alpha-test chunk (`ALTT`) like the clouds, and sky fog domes.
/// Other backdrops draw a plane as large with other scrolling shaders:
/// `BG_sea` of `map/bg0001/bg0001t1.it3` to `bg0001t3.it3`, the same coast at
/// other hours, is of type 70 (`04u_vv`), and `BG2_sea` of
/// `map/mp4333/bg4333.it3` of type 85 (`23u_vv`). The other nodes of those two
/// types are lakes, pools and rivers, whose level stretches are mirrored too,
/// birds and light effects whose boxes are tens of meters high, a cloud and a
/// fog layer on the sea's own plane, and a campfire of the village. The `40u`
/// nodes are skies, ground fog, smoke and falls, never a sea.
///
/// A zone's own sea also runs past the stretch that refracts. At the
/// south-east cape, `map/mp1116/mp1116.it3` holds `HS_dist` (render type 155)
/// and `hstarget` (156) over X 699..1005 at Z 0, and at the same height
/// `BG_sea`, of render type 85 (`UV_MAP_3MAT`), over X 631..1455, with wave
/// overlays of type 70 (`UV_BASIC`). A census of one frame's draws there,
/// taken at `Cmd00_DrawIndexed` (0x1400173a0) with the vertex shader's name
/// read from the shader table `**(R+0x4098)` at the entry whose index
/// `R+0x1ec8` holds, the bound vertex shader's, shows them after the water
/// draws, in the flush of layer 1 (the call at 0x14028f43f), in pieces up to
/// about 190 m across, with vertex shaders `23ur_vv` and `04ur_vv`, depth test
/// on, depth writes off and blending on; the letter "u" after a family's
/// number marks its variants whose texture coordinates scroll. With only
/// families 155 and 156 mirrored, and the backdrop's sea past them, these
/// planes show between the two as a dark band with straight edges. Across the
/// zones' it3 files, the other flat surfaces of those scrolling render types
/// are lava, a cloud floor, swamps and pools with no water of families 155 and
/// 156, none of them at the height of such water where it lies, and fire,
/// bubble and other effect cards, some of which float on it.
///
/// # Why it works
///
/// Water draws, captured like the static models but kept apart, form a scene
/// of their own with the meshes the traced frame builds, placed in world
/// space: water stands still there, so the scene is built again only when its
/// draws change or a mesh it may hold was destroyed.
///
/// In a frame after one that drew water or a backdrop sea, the map's surfaces
/// drawn with scrolling vertex shaders and depth writes off are kept as well,
/// and join that scene where they continue the water. The water they can
/// continue is each water draw and each backdrop sea draw whose world box is
/// less than [`FLAT`] high. A surface continues it when its world box overlaps
/// the water's across the ground and lies between the water's lowest height
/// less [`LEVEL`] and its highest plus [`LEVEL`]; a surface that does passes
/// those heights on, with its own extent across the ground, to the surfaces
/// that overlap it, as the sea comes in pieces. The backdrop's sea counts
/// because a cliff top may show the map's planes with no refracting water in
/// view. Its box is about 10 km across at the sea's height, so through it any
/// flat scrolling surface of the map at that height joins, sea or not. A
/// surface joins only through water or sea of its own batch, the draws since
/// the last marker. The pass then mirrors in them as in the water beside them.
/// They join a frame or two after they first draw: whether to keep them is the
/// frame before's state, and a mesh's box is read back only once its build is
/// done. An effect card floating on the water covers pixels the water under it
/// mirrors anyway, and solid surfaces that scroll, which write depth, stay in
/// the static scene.
///
/// After each late-pass flush a hook records a command of type 0x14 whose
/// payload starts with a non-canonical value; at replay the HBAO+ detour sees
/// that value and runs the water pass in place of HBAO+, right after the water
/// draws. The pass reads the scene colour and casts one ray per pixel of the
/// rectangle the water meshes' boxes cover on screen (the whole screen when
/// one reaches behind the eye, or its mesh's box is not read back yet) from
/// the eye into the water scene, no farther than the depth buffer's point, so
/// water behind a nearer surface is not found; a hit on a surface facing up in
/// the world is water.
///
/// The plane of a sea reaches behind the eye, so its rectangle is the whole
/// width of the screen however little of it shows: at the camp of
/// `map/mp1105t2` a strip of sea of 20313 pixels in a gap of the cliffs makes
/// one of 7680x2160. Two bounds keep that cheap and leave every water pixel as
/// it is. A surface facing up is seen by a ray going down only, so the
/// rectangle starts at the horizon's row and no other ray is cast. And a ray
/// that starts and ends above the top of every water box reaching behind the
/// eye meets none of those, as over most ground a camera above the sea sees;
/// a higher water box, a pool on a hill, counts in the pixels it can cover.
/// A first dispatch reads the depth buffer by these bounds and lists the tiles
/// of 16x16 pixels where a ray may be cast; the water shader is dispatched
/// indirectly over those, so its cost follows the water in view, in the same
/// frame.
///
/// From the hit a mirrored ray goes into the traced frame's static scene,
/// which holds no water, so water never mirrors itself. The mirrored colour is
/// the scene colour where the ray's hit projects on screen, as that is the
/// surface's lit colour, but only where the screen shows that hit: the depth
/// buffer there lies at the hit's distance, and the point is clear of the
/// screen's edges.
///
/// A hit off screen, behind the eye or behind a nearer surface (foliage, which
/// the traced scene leaves out, or a trunk before a cliff) has no colour on
/// screen; the edge pixel or the nearer surface taken for it stretches that
/// colour over the water in streaks and patches. A hidden hit takes instead
/// the pixels around its own that show a surface at its distance, the hidden
/// surface seen past leaves or a trunk; what that leaves unsure takes the
/// blurred screen around the hit at half weight, as the water's own colour
/// there would outline the occluder in light streaks.
///
/// Off screen or behind the eye, the hit takes what the camera last saw in its
/// direction: each pass first stores, for every cell of a grid of world
/// directions (azimuth about world up by elevation) that lies on screen, the
/// scene colour and world position of the surface shown there, or for a cell
/// that shows sky its colour and the camera's position, so the cells off
/// screen keep what was seen while they were on. Looking down at water puts
/// most of what it mirrors (trees, cliffs, the far shore) above the screen's
/// top edge; without the grid those reflections vanish as the camera tilts.
/// The cell's colour counts only where its surface lies at the hit, within a
/// tolerance wide enough for the few meters the camera moves as it swings
/// round the party; else, or where the camera never looked, the pixel keeps
/// the water's own colour. Toward the screen's edges the screen's colour gives
/// way to the grid's, and the weight fades at the depth tolerance, so the
/// regions have no hard borders. A jump of the camera or a map change empties
/// the grid, as it then holds another place; a pause, such as a menu, keeps it.
///
/// While [`SHADE_HITS`] is on, the share of a hit's colour the screen leaves
/// takes the surface's own, so what the camera never saw is mirrored too,
/// and what it saw is not mirrored in the grid's coarse cells. The grid
/// keeps the hits that are not shaded and the share a see-through surface
/// lets by. The hit's record gives the mesh's kept vertices, its colour
/// textures' places in the colour table and its draw's constants, and the
/// frame's shading block the light and the fog, so the shader repeats the
/// game's own shading. The pixel shaders `00_p` and the `23_p` family
/// multiply the texture at t0 by the vertex colour times `uColor[0]` (the
/// vertex shader's `mul o3, v2, cb0[16]` in `04_vv`), `23_p` after blending
/// in its second texture by that texture's alpha and the second vertex
/// colour's (`23_p` instructions 67-69, 105-107), and by `lightColor`; then
/// blend toward that colour times `shadowcolor` by the larger of the shadow
/// map's share and a term of how far the normal turns from `lightvec`,
/// `min(1 - N.L, 1)` squared in `04_vv` (instructions 104-107) and
/// `saturate(1 - N.L)` to the power `lightvec.w` in `23_p` (110-114); add
/// the second vertex colour and clamp (`00_p` 215-222, `23_p` 258-288). A
/// ray toward the sun stands in for the shadow map, on the surfaces whose
/// shader reads one. The fog is the vertex shader's two height fogs
/// (`04_vv` instructions 30-57) at the eye's depth to the hit, as the screen's
/// colour of the same surface carries it. The point lights of the pixel
/// cb0's `lightinfo`, each within its radius `max(N.L, 0)` times one less
/// the distance's share of the radius to the light's exponent, times its
/// colour, are summed, screened over the lit colour on the texture's own
/// and take `0.75` of their brightness off the shade (`00_p` 173-217, `23_p`
/// 212-260); a ray to each stands in for the shadows this mod's point
/// light mask gives them on screen. The `23_p` family's rim light,
/// `rimcolor.rgb` times the light's colour screened with the point lights'
/// sum, times `saturate(1 - N.V)` to the power `rimcolor.w` (`23_p` 89-94,
/// 261-266), is added unshaded, with the ray's origin for the eye.
/// Highlights, normal maps and the fog's volumes are left out. The colour
/// table holds each texture at one size, where the game's sampler takes a
/// smaller level of a distant surface's, so the hit reads its textures over
/// its ray's footprint, the mean of 4 x 4 places across it. The footprint is
/// how far the rays of two pixels side by side lie apart at the hit: a
/// pixel's own angle times the ray's whole length from the eye, plus twice
/// what the ripples' tilt changes by from one pixel to the next times the
/// length from the water on, since the tilt parts the rays only at the
/// mirror. Rippled water, which scatters its rays, so reads wider the
/// farther behind it the surface lies, and the foot of a post or a bank in
/// far water reads as fine as a pixel there. Read at a point, a texture's
/// detail finer than the rays lie apart flickers as the camera turns:
/// looking down at the river of mp1131, a turn of half a degree a frame
/// changes the shaded reflections by 2.46 levels a frame. The mirrored
/// ray then also goes on through the back of a one-sided surface, a second ray
/// from that hit with back faces culled: the game's rasterizer culls that
/// face, so a true mirror image shows what lies behind it. Such a ray
/// counts only where the eye sees its start, as a miss does, since a start
/// inside a rock leaves through the rock's back.
///
/// Water mirrors about world up, so the slightly tilted triangles of a level
/// stretch mirror one continuous image, with no seam at each polygon edge. The
/// water's ripples, read as the slope of its own colour around the pixel, tilt
/// the mirror by up to about a degree before the ray is cast, so the
/// reflection breaks up as on rippled water, across silhouettes too; a flat
/// mirror copies upright trunks and posts into sharp stripes over the moving
/// water. Under that turn of half a degree a frame the slope, between the
/// pixels a 540th of the height either side, differs from one frame to the
/// next at the same place in the scene by what moves the ray 5 pixels at
/// 7680x2160, on a tilt that moves it 27. The screen's colour of a hit is as
/// coarse as the screen and bears that; a shaded hit's is as fine as its
/// texture and its leaves' outlines, and shimmers under a turning camera.
/// While [`SHADE_HITS`] is on, the slope is read between ends twice as far
/// apart as the mean of three rows: two thirds of the tilt, changing half as
/// much. With that and the footprint, the same turn changes the shaded
/// reflections by 1.63 levels a frame, where the same water changes by 1.52
/// with its hits unshaded.
///
/// A ray that hits nothing takes the sky where its direction projects on
/// screen. The far scenery (the hills, a lone tree out at sea) is not in the
/// traced scene and the depth buffer holds it as sky, so its reflection is
/// this lookup, and it lies where the mirrored direction points, above the
/// screen's top once the camera tilts down to the water. Off screen the ray
/// takes the grid's sky cells around its direction, which count less as the
/// camera moves 10 to 20 m from where it saw them, as that scenery is not
/// infinitely far; toward the screen's edges the screen gives way to them.
/// Where neither holds sky, it takes a running average of the sky pixels in
/// the top of the frame, which a camera cut or a pause empties. Where that
/// holds none either, in a cave or a room, the pixel keeps the water's own
/// colour.
///
/// The mirrored colour is mixed into the water's colour by Schlick's Fresnel
/// with water's reflectance of 0.02 head on, so looking down the water keeps
/// the game's look and at grazing angles it mirrors, and faded out as the
/// surface turns steep (rapids, falls), whose white water does not mirror.
/// DXVK gives the scene colour no storage usage, so the shader writes to an
/// image of its own: the groups of 8x8 pixels with water, their other pixels
/// as the scene colour has them. An indirect draw puts those over the scene
/// colour, so the effects and post-processing after it draw on top.
///
/// The backdrop's sea is a second water scene in the same structure, under its
/// own instance mask. Hooks before and after the backdrop's call record
/// markers, commands of type 0x14 like the pass's own, but on a map that lays
/// its own sea over the backdrop's ([`lays_own_sea`]). Between them, a draw
/// whose vertex shader is one of [`SEA_SHADERS`] is kept for a water pass, not
/// the scene, and the pass places those whose mesh is flat within a meter; one
/// whose mesh is already built and not flat is dropped at once. The sea goes
/// into the pass after layer 1 when water was drawn in layer 1, else into the
/// pass after layer 2, so it is reflected once whichever layer holds the map's
/// water, and also where no water of the map is in view. At the second marker,
/// before the main pass clears it, the depth texture is copied into a texture
/// made like it that shaders also read, and the scene colour into another.
/// Where the depth buffer holds the sky and the eye's ray finds no water, a
/// second ray looks for the backdrop's sea, no farther than the copied depth's
/// point by the backdrop's projection, so the sea behind an island, the lone
/// tree or the far shore is not found. Fog cards stand over some seas:
/// `BG2_groundfog_SE2` of `map/bg0001/bg0001t1.it3`, seen from the bay of
/// `map/mp1120t1`, stands 1 km out down to the water, and the sea shows through
/// it. Such nodes of the south coast's backdrops, of render types 102
/// (`40u_vv`) and at night 94 (`32ur_vv`), lack the flag 0x800000 at
/// `node+0x148` with which `Node_Draw` (0x14037d060) turns depth writes off, so
/// the depth buffer holds the card in place of the sea behind it, which would
/// stay dark between the mirrored water and the sky. `Node_Draw` draws the
/// backdrop's nodes in the model's order, and the cards come last, after the
/// land. So the depth is copied before a run of cards, and that copy stands
/// when the backdrop ends with the run. The seas, pools, rivers and falls
/// `32ur_vv` also draws are no cards: `BG2_pool` comes before the land at dusk
/// and night, and a copy before it would stand for nothing. The cards alone
/// are drawn two-sided: on 17 maps each two-sided `32u` draw that
/// writes depth had the alpha test 1/255 of a card's node, and each
/// single-sided one the 15/255 of a node without the chunk `ALTT`.
/// What the main pass and the late passes drew over the sea without depth is in
/// the scene colour but not in the backdrop's copy: at the mouth of the cave in
/// `map/mp7411` the wall and the floor run on and fade into white light in
/// surfaces that leave the depth buffer at the sky. The reflection fades out as
/// the two colours part, else the mirrored sky replaces those surfaces. The
/// game's HBAO+, which runs between the two, darkens even the sky, so after it
/// the copy counts as darkened alike, by up to a fifth. As the mirrored ray
/// depends only on the eye's ray and the sea's roughness on no distance, the
/// far sea and the near water join with no seam. The pass unprojects the depth
/// buffer with the traced frame's projection, which the main pass's draws
/// share.
///
/// A flat mirror's Fresnel is 1 at the horizon, where it shows the sky just
/// above it, so a flat sea has no horizon and shows none of its waves: at
/// `map/mp7305` by day and `map/mp1201t2` by night it reads as more sky. Waves
/// turn the facets the eye sees toward it. The shader takes the mean Fresnel of
/// facets with normally distributed slopes in the closed form of Bruneton,
/// Neyret and Holzschuch (2010), `0.02 + 0.98 (1 - cos)^(5 exp(-2.69 s)) / (1 +
/// 22.7 s^1.5)`. `s` is the slopes' deviation along the view, 0.17 for a wind of
/// 10 m/s by Cox and Munk's measurements (1954); there the form lies within
/// 0.02 of the integral over the facets seen, and gives 0.4 at the horizon, so
/// more than half of the game's own sea stays. The ray keeps the flat mirror's
/// direction: leaned as the mean facet leans, it goes over the far shore, whose
/// peaks then hang in the water apart from it.
///
/// Only the open sea is rough. Nothing the water is drawn with tells it from a
/// calm bay: the cove of `map/mp1131`, the ship graveyard and the open cliff of
/// `map/mp1116` and the bay of `map/mp1201` all draw the same node set
/// (`HS_dist`, `hstarget`, a plane of type 85) at the same height, and their
/// drawn waves are as strong. Two things do. Lakes and rivers lie above the
/// backdrop's sea: water is sea within 0.3 m of the lowest flat backdrop sea's
/// height and calm past 3 m, so a river's mouth turns from one to the other.
/// And land across the water shelters it: the grid's row 0.8 degrees above the
/// horizon knows, per direction, whether the eye saw sky there or land, the
/// backdrop's by its copied depth (nearer than its sky dome) or the zone's own
/// past 150 m. The share of sky, weighted over 17 degrees to either side, gives
/// a value per 1.4 degrees of azimuth, which scales the roughness of the sea
/// seen that way. As the grid holds what is off screen, it stays when the camera
/// tilts down to the water.
///
/// The value must not jump on water in view. A rock or a wall closer than 150 m
/// can hide the horizon for more than the window's width, and as the party walks
/// past it or the camera first turns that way, the share goes from unknown to
/// known: along the beach of `map/mp1116` from one end to the other in a tenth of
/// a second. So where the window holds nothing the nearest directions known stand
/// in, and where the screen shows anything below the horizon the value goes to
/// the new share over [`OPENNESS_TIME`], timed by the clock, as a blend per pass
/// would take eight times as long at 30 frames a second as at 240. A direction
/// off screen takes the share at once, so it is up to date when the camera turns
/// there. Only the pass that places the backdrop's sea moves it, at most one a
/// frame, and it is forgotten only in another place, not when the game pauses.
pub(super) fn install(module: &ModuleInfo) {
    const AFTER_LAYER_1_SIG: &str = "C7 44 24 20 01 00 00 00    45 33 C9    4D 8B C4    49 8B D6    48 8D 8D E0 1C 00 00    \
         E8 ?? ?? ?? ??    41 B8 FF FF FF FF";
    const AFTER_LAYER_2_SIG: &str = "C7 44 24 20 02 00 00 00    45 33 C9    4D 8B C4    49 8B D6    48 8D 8D E0 1C 00 00    \
         E8 ?? ?? ?? ??    89 74 24 20";
    // Map_DrawModels(game map, 1): the backdrop.
    const BACKDROP_SIG: &str = "BA 01 00 00 00    48 8B 8F ?? ?? ?? ??    E8 ?? ?? ?? ??    48 8B 87 ?? ?? ?? ??    81 A0 ?? ?? ?? ?? FF FE FF FF";
    // Past the flush's CALL.
    const AFTER_CALL: usize = 0x1d;
    // Past the backdrop's CALL.
    const AFTER_BACKDROP: usize = 0x11;
    let site = |tag, signature| find(module, &SignatureHook { tag, signature, offset: AFTER_CALL });
    let sites = (site("rt (water, layer 1)", AFTER_LAYER_1_SIG), site("rt (water, layer 2)", AFTER_LAYER_2_SIG));
    let hooked = if let (Some(first), Some(second)) = sites {
        // Layer 1's hook reads the key that switches the reflections, so it
        // goes in last: alone, layer 2's can never find them on.
        commands::init(module)
            && hook_at(module, "rt (water, layer 2)", second, |ctx| after_flush(ctx, false))
            && hook_at(module, "rt (water, layer 1)", first, |ctx| after_flush(ctx, true))
    } else {
        false
    };
    if !hooked {
        // Only these hooks run the pass and empty the batch: with the switch
        // left on, water draws would be captured and held, and the scene built, for nothing.
        if REFLECT.swap(false, Relaxed) {
            log_error("rt: water reflections off, their hooks are not in -- see the lines above");
        }
        return;
    }
    log("rt: water reflections ready");
    let Some(backdrop) = find(module, &SignatureHook { tag: "rt (water, backdrop)", signature: BACKDROP_SIG, offset: 0 }) else { return };
    // The end goes in first, so a start is never recorded without it.
    if hook_at(module, "rt (water, backdrop end)", backdrop + AFTER_BACKDROP, |ctx| {
        if BACKDROP_RECORDED.swap(false, Relaxed) {
            record(ctx, BACKDROP_END);
        }
    }) && hook_at(module, "rt (water, backdrop start)", backdrop, |ctx| {
        BACKDROP_RECORDED.store(!unsafe { lays_own_sea(ctx) } && record_marker(ctx, BACKDROP_START), Relaxed);
    })
    {
        log("rt: the backdrop's sea reflects too");
    }
}

/// Runs the water pass for the draws since the last marker; `last` is the
/// marker after layer 2. While no water draw came, the backdrop's sea waits
/// for that marker.
fn run(last: bool) {
    let Some(batch) = BATCH.with(|b| {
        let mut b = b.borrow_mut();
        (last || !b.draws.is_empty()).then(|| std::mem::replace(&mut *b, Batch::EMPTY))
    }) else {
        return;
    };
    if !batch.draws.is_empty() || !batch.far.is_empty() {
        WATER_DRAWN.set(true);
    }
    if last {
        WANTS_SEA.set(WATER_DRAWN.replace(false));
    }
    #[cfg(feature = "autotest")]
    {
        RUNNING[0].fetch_add(batch.len() as u32, Relaxed);
        RUNNING[4].fetch_add(1, Relaxed);
    }
    let Some(vk_) = INTEROP.get().filter(|_| !batch.draws.is_empty() || !batch.far.is_empty()) else { return };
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
                // Its passes in flight use the traced images and the scene.
                // While one cannot be waited for the pass stays, so each
                // free of the tracer's that settles it first fails too.
                if let Some(done) = water.take_if(|water| water.settle(&tracer.device).is_ok()) {
                    unsafe { done.release(&tracer.device, &tracer.accel) };
                }
            }
        });
    });
}

/// The world box of a mesh's `bounds`, least and greatest corners in model
/// space, placed by the row-vector matrix `world`.
fn world_box(bounds: &[f32; 6], world: &[f64; 16]) -> [f64; 6] {
    let mut out = [f64::MAX, f64::MAX, f64::MAX, f64::MIN, f64::MIN, f64::MIN];
    for corner in 0..8 {
        let p: [f64; 3] = std::array::from_fn(|axis| f64::from(bounds[axis + 3 * (corner >> axis & 1)]));
        for axis in 0..3 {
            let v = p[0] * world[axis] + p[1] * world[4 + axis] + p[2] * world[8 + axis] + world[12 + axis];
            out[axis] = out[axis].min(v);
            out[3 + axis] = out[3 + axis].max(v);
        }
    }
    out
}

/// Whether a surface's world box continues water's: it overlaps the water's
/// box across the ground and lies between the water's lowest height less
/// [`LEVEL`] and its highest plus [`LEVEL`].
fn continues(water: &[f64; 6], surface: &[f64; 6]) -> bool {
    (0..2).all(|axis| surface[axis] <= water[3 + axis] && water[axis] <= surface[3 + axis])
        && surface[2] >= water[2] - LEVEL
        && surface[5] <= water[5] + LEVEL
}

/// Which of `surfaces` continue the water in the boxes `water`, directly or
/// through other surfaces that do: a sea drawn in pieces reaches past the
/// water it starts at. A surface passes on the heights of the water it
/// continues, not its own, so a chain does not climb.
fn continuing(mut water: Vec<[f64; 6]>, surfaces: &[Option<[f64; 6]>]) -> Vec<bool> {
    let mut found = vec![false; surfaces.len()];
    loop {
        let before = water.len();
        for (found, surface) in found.iter_mut().zip(surfaces) {
            if let (false, Some(s)) = (*found, surface)
                && let Some(w) = water.iter().find(|w| continues(w, s))
            {
                *found = true;
                water.push([s[0], s[1], w[2], s[3], s[4], w[5]]);
            }
        }
        if water.len() == before {
            return found;
        }
    }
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

/// The least rectangle around `all`, if any, and `r`.
fn union(all: Option<[u32; 4]>, r: [u32; 4]) -> [u32; 4] {
    all.map_or(r, |a| [a[0].min(r[0]), a[1].min(r[1]), a[2].max(r[2]), a[3].max(r[3])])
}

/// The first row of a `height` pixels high target that shows anything below
/// the horizon, 2 rows early against rounding, by `unproject`, the row-vector
/// inverse projection, and `up`, the world's up in view space.
fn horizon_row(unproject: &[f64; 16], up: [f64; 3], height: u32) -> u32 {
    // Up along the direction through a place on screen is linear in it.
    let [x, y, _, c]: [f64; 4] = std::array::from_fn(|row| (0..3).map(|axis| up[axis] * unproject[4 * row + axis]).sum());
    let c = c + 0.5 * (0..3).map(|axis| up[axis] * unproject[8 + axis]).sum::<f64>();
    // Upside down or looking straight up or down: every row.
    if y <= 1e-6 {
        return 0;
    }
    let highest = (x.abs() - c) / y;
    ((0.5 - 0.5 * highest) * f64::from(height) - 2.0).clamp(0.0, f64::from(height)) as u32
}

/// The water shader's push constants.
#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Params {
    projection: [f32; 16],
    unproject: [f32; 16],
    /// The row-vector view matrix: its rows are the world axes in view
    /// space, world up (+Z) the third, then the translation.
    view: [f32; 16],
    /// The pixels traced: origin and size.
    rect: [i32; 4],
    show: u32,
    /// Elements 10 and 14 of the backdrop's projection, which turn its depth
    /// into view-space z; 0 when no backdrop sea is placed.
    backdrop: [f32; 2],
    /// The world height of the backdrop's sea.
    sea_level: f32,
    /// The device address of the scene's records, at a multiple of 8
    /// bytes as the shader's `uvec2` is; 0 keeps the leaves out of the
    /// reflected rays.
    records: [u32; 2],
    /// The device address of the frame's shading block; 0 when the
    /// reflections' hits are not shaded.
    shading: [u32; 2],
    /// How much of the way to what the horizon shows now the sea's openness
    /// goes: 0 when no backdrop sea is placed, 1 at a place's first.
    blend: f32,
    /// [`LEVEL`] above the greatest world height of the main pass's water that
    /// reaches behind the eye, or `f32::MAX` while a mesh's box is not read
    /// back yet.
    top: f32,
    /// The pixels the main pass's water higher than that can cover: least x
    /// and y, greatest x and y (exclusive).
    above: [u16; 4],
}

// Where water.comp's std430 block places each member, the recall's dispatch
// in whole groups of 8, the water scene's masks as water.comp holds them,
// and a marker's first value no pointer can equal.
const _: () = {
    use std::mem::offset_of;
    assert!(offset_of!(Params, unproject) == 64 && offset_of!(Params, view) == 128 && offset_of!(Params, rect) == 192);
    assert!(offset_of!(Params, show) == 208 && offset_of!(Params, backdrop) == 212 && offset_of!(Params, records) == 224);
    assert!(offset_of!(Params, shading) == 232 && offset_of!(Params, blend) == 240 && offset_of!(Params, top) == 244 && size_of::<Params>() == 256);
    assert!(RECALL[0].is_multiple_of(8) && RECALL[1].is_multiple_of(8));
    let shader = include_str!("../shaders/water.comp");
    assert!(super::tracer::glsl_uint(shader, "NEAR_WATER = ") == NEAR_WATER as u32 && super::tracer::glsl_uint(shader, "FAR_SEA = ") == FAR_SEA as u32);
    assert!(MAGIC >> 47 != 0 && MAGIC >> 47 != 0x1ffff);
};

// SAFETY: 62 four-byte and 4 two-byte values in its 256 bytes, as asserted above.
unsafe impl gpu::Plain for Params {}

/// For the test harness, whether the reflected rays leave the leaves out.
#[cfg(feature = "autotest")]
pub static TEST_NO_LEAVES: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// For the test harness, whether a pass leaves its hits unshaded while
/// [`SHADE_HITS`] is on, and bits 1 to 3 of the shader's `show`.
#[cfg(feature = "autotest")]
pub static TEST_NO_SHADE: AtomicBool = AtomicBool::new(false);
#[cfg(feature = "autotest")]
pub static TEST_SHOW: AtomicU32 = AtomicU32::new(0);

/// The stages that read the pass's descriptors and push constants.
const STAGES: vk::ShaderStageFlags = vk::ShaderStageFlags::from_raw(
    vk::ShaderStageFlags::COMPUTE.as_raw() | vk::ShaderStageFlags::VERTEX.as_raw() | vk::ShaderStageFlags::FRAGMENT.as_raw(),
);

/// The pipeline of `layout` that draws the groups with water over the scene
/// colour.
fn put_pipeline(d: &ash::Device, layout: vk::PipelineLayout) -> Res<vk::Pipeline> {
    let modules = [gpu::shader_module(d, PUT_VERTEX_SHADER)?, gpu::shader_module(d, PUT_FRAGMENT_SHADER)?];
    let stage = |stage, module| vk::PipelineShaderStageCreateInfo::default().stage(stage).module(module).name(c"main");
    let stages = [stage(vk::ShaderStageFlags::VERTEX, modules[0]), stage(vk::ShaderStageFlags::FRAGMENT, modules[1])];
    let inputs = vk::PipelineVertexInputStateCreateInfo::default();
    let assembly = vk::PipelineInputAssemblyStateCreateInfo::default().topology(vk::PrimitiveTopology::TRIANGLE_LIST);
    let viewport = vk::PipelineViewportStateCreateInfo::default().viewport_count(1).scissor_count(1);
    let raster = vk::PipelineRasterizationStateCreateInfo::default().line_width(1.0);
    let samples = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let written = [vk::PipelineColorBlendAttachmentState::default().color_write_mask(vk::ColorComponentFlags::RGBA)];
    let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&written);
    let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&[vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR]);
    let formats = [vk::Format::R8G8B8A8_UNORM];
    let mut rendering = vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&formats);
    let info = vk::GraphicsPipelineCreateInfo::default()
        .stages(&stages)
        .vertex_input_state(&inputs)
        .input_assembly_state(&assembly)
        .viewport_state(&viewport)
        .rasterization_state(&raster)
        .multisample_state(&samples)
        .color_blend_state(&blend)
        .dynamic_state(&dynamic)
        .layout(layout)
        .push_next(&mut rendering);
    let pipeline = unsafe { d.create_graphics_pipelines(vk::PipelineCache::null(), &[info], None) };
    for module in modules {
        unsafe { d.destroy_shader_module(module, None) };
    }
    Ok(pipeline.map_err(|(_, e)| format!("water draw pipeline: {e:?}"))?[0])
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
    /// off screen, misses, hits shaded and hits left unshaded.
    #[cfg(feature = "autotest")]
    counts: Buffer,
    /// The views of the game's images the pass in flight reads, and those
    /// images' textures, held until it is done: DXVK frees a texture's
    /// image once the game has released it and DXVK's own work with it is
    /// done, and does not see the pass.
    views: Vec<vk::ImageView>,
    held: Vec<ID3D11Texture2D>,
    /// The pass's start and end timestamps.
    stamps: vk::QueryPool,
}

impl Slot {
    /// Waits for the pass in flight, takes its counts and time and frees its
    /// views.
    fn settle(&mut self, d: &ash::Device, timing: Option<&mut Timing>) -> Res<()> {
        if self.in_flight {
            wait(d, self.fence, "water wait")?;
            unsafe { d.reset_fences(&[self.fence]) }.map_err(err("water reset fence"))?;
            self.in_flight = false;
            let mut stamps = [0u64; 2];
            if let Some(timing) = timing
                && unsafe { d.get_query_pool_results(self.stamps, 0, &mut stamps, vk::QueryResultFlags::TYPE_64) }.is_ok()
            {
                timing.water(stamps[0], stamps[1]);
            }
            #[cfg(feature = "autotest")]
            for (i, counter) in OF_PASS.into_iter().enumerate() {
                counter.store(unsafe { read::<u32>(self.counts.mapped + 4 * i) }, Relaxed);
            }
        }
        for view in self.views.drain(..) {
            unsafe { d.destroy_image_view(view, None) };
        }
        self.held.clear();
        Ok(())
    }
}

/// The water pass's own Vulkan objects; the static scene, the sampler and the
/// traced images are the tracer's. The water scene, its scratch and the
/// shader's stats are shared by both slots: only the GPU uses them, and each
/// pass's barriers order it after the one before on the queue.
struct Water {
    layout: vk::PipelineLayout,
    /// The sky average's, the recall's, then the water's without and with
    /// its hits' shading; that is the one before it in a build that cannot
    /// turn the shading on. Then the one that lists the tiles, and the one that
    /// draws the groups with water.
    pipelines: [vk::Pipeline; 6],
    slots: [Slot; 2],
    /// The slot the next pass takes.
    next: usize,
    tlas: TopLevel,
    /// The instances `tlas` was last built from, and [`Tracer::buried`] then.
    built: (Vec<vk::AccelerationStructureInstanceKHR>, u32),
    /// The shader's list of tiles, and the width and height it has room for.
    tiles: Option<(Buffer, [u32; 2])>,
    /// The shader's: the running sky average, then the pass's counts. In
    /// device memory, as the shader's atomics on host memory would each cross
    /// the bus, at a cost that grows with the water on screen.
    stats: Buffer,
    /// What the camera has seen in each direction, for the reflections of
    /// what is off screen: per cell of [`RECALL`], 16 bytes of colour and
    /// world position, written and read by the GPU only.
    recall: Buffer,
    /// The tracer's count of camera cuts, a pause among them, when the sky
    /// average was last emptied.
    sky_cuts: Option<u32>,
    /// The tracer's count of places when the recall and the sea's openness
    /// and level were last forgotten: a pause keeps them.
    place: Option<u32>,
    /// The world height of the backdrop's sea last placed in this place,
    /// `f32::MAX` before: a frame's second pass places none.
    sea_level: f32,
    /// When a pass last placed the backdrop's sea in this place.
    opened: Option<Instant>,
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
        let tlas = TopLevel::new(d, &t.accel, &t.memory, MAX_WATER, "create water top level")?;
        let transfer = vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST;
        let stats = Buffer::new(d, &t.memory, 40 + 256 * 4, vk::BufferUsageFlags::STORAGE_BUFFER | transfer, false)?;
        let cells = u64::from(RECALL[0]) * u64::from(RECALL[1]);
        let recall = Buffer::new(d, &t.memory, cells * 16, vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST, false)?;
        #[cfg(feature = "autotest")]
        let counts = [
            Buffer::new(d, &t.memory, 24, vk::BufferUsageFlags::TRANSFER_DST, true)?,
            Buffer::new(d, &t.memory, 24, vk::BufferUsageFlags::TRANSFER_DST, true)?,
        ];

        // Bindings: 0 the static scene, 1 the water, 2 the depth, 3 the
        // scene's colour, 4 the reflections' colour written, 5 the sky
        // average, the counts and how open the sea is, 6 the recall, 7 the
        // backdrop's depth, 8 its colour, 9 the tiles, 10 the sun's shadow
        // map.
        use vk::DescriptorType as T;
        let stage = STAGES;
        let types = [
            T::ACCELERATION_STRUCTURE_KHR,
            T::ACCELERATION_STRUCTURE_KHR,
            T::COMBINED_IMAGE_SAMPLER,
            T::COMBINED_IMAGE_SAMPLER,
            T::STORAGE_IMAGE,
            T::STORAGE_BUFFER,
            T::STORAGE_BUFFER,
            T::COMBINED_IMAGE_SAMPLER,
            T::COMBINED_IMAGE_SAMPLER,
            T::STORAGE_BUFFER,
            T::COMBINED_IMAGE_SAMPLER,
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
        // recall's grid, whether the water shader shades its hits, and whether
        // it lists the tiles.
        let entries: [_; 5] = std::array::from_fn(|i| vk::SpecializationMapEntry { constant_id: i as u32, offset: 4 * i as u32, size: 4 });
        let pipeline = |spv, shades: bool, finds: bool| {
            let constants = [vk::Bool32::from(cfg!(feature = "autotest")), RECALL[0], RECALL[1], vk::Bool32::from(shades), vk::Bool32::from(finds)];
            let data: Vec<u8> = constants.iter().flat_map(|c| c.to_ne_bytes()).collect();
            compute_pipeline(d, layout, spv, Some(&vk::SpecializationInfo::default().map_entries(&entries).data(&data)), "water pipeline")
        };
        // A thread each: the game waits for the slowest instead of their sum.
        let pipeline = &pipeline;
        let (made, shading) = std::thread::scope(|s| {
            let make = |spv, shades, finds| s.spawn(move || pipeline(spv, shades, finds));
            let made = [
                make(SKY_SHADER, false, false),
                make(RECALL_SHADER, false, false),
                make(WATER_SHADER, false, false),
                make(WATER_SHADER, false, true),
            ];
            // Only the developer keys and the test harness turn the shading
            // on; any other build has no use for its pipeline and takes the
            // plain one.
            let shading = cfg!(any(feature = "dev-keys", feature = "autotest")).then(|| make(WATER_SHADER, true, false));
            (made.map(|thread| thread.join().unwrap()), shading.map(|thread| thread.join().unwrap()))
        });
        let [sky, seen, plain, finds] = made;
        let plain = plain?;
        let pipelines = [sky?, seen?, plain, shading.unwrap_or(Ok(plain))?, finds?, put_pipeline(d, layout)?];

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
        let mut instances = instances.into_iter();
        #[cfg(feature = "autotest")]
        let mut counts = counts.into_iter();
        let slots = [0, 1].map(|i| Slot {
            set: sets[i],
            cmd: cmds[i],
            fence: fences[i],
            in_flight: false,
            instances: instances.next().unwrap(),
            #[cfg(feature = "autotest")]
            counts: counts.next().unwrap(),
            views: Vec::new(),
            held: Vec::new(),
            stamps: stamps[i],
        });
        Ok(Water { layout, pipelines, slots, next: 0, tlas, built: (Vec::new(), 0), tiles: None, stats, recall, sky_cuts: None, place: None, sea_level: f32::MAX, opened: None, logged: false })
    }

    /// Frees the buffers, the water scene and the slots' views; the GPU must
    /// be done with every pass.
    // shortcut: the pipelines, pools, layouts and fences are not freed, a one-off leak after an error.
    unsafe fn release(self, d: &ash::Device, accel: &ash::khr::acceleration_structure::Device) {
        unsafe { self.tlas.destroy(d, accel) };
        let mut buffers = vec![self.stats, self.recall];
        buffers.extend(self.tiles.map(|(buffer, _)| buffer));
        for slot in self.slots {
            for view in slot.views {
                unsafe { d.destroy_image_view(view, None) };
            }
            buffers.push(slot.instances);
            #[cfg(feature = "autotest")]
            buffers.push(slot.counts);
        }
        for buffer in buffers {
            unsafe { buffer.destroy(d) };
        }
    }

    /// Waits for both slots' passes.
    fn settle(&mut self, d: &ash::Device) -> Res<()> {
        self.slots.iter_mut().try_for_each(|slot| slot.settle(d, None))
    }

    /// Places `batch`'s water in the water scene and traces it into its scene
    /// colour, after the traced frame's work on the queue.
    fn reflect(&mut self, tracer: &mut Tracer, vk_: &Interop, batch: Batch) -> Res<()> {
        let (Some(colour), Some(depth), Some((view, _))) = (&batch.colour, &batch.depth, tracer.camera) else { return Ok(()) };
        let (colour, depth) = (colour.clone(), depth.clone());
        let mut desc = D3D11_TEXTURE2D_DESC::default();
        unsafe { colour.GetDesc(&mut desc) };
        let (width, height) = (desc.Width, desc.Height);
        if self.tiles.as_ref().is_none_or(|(_, size)| *size != [width, height]) {
            self.settle(&tracer.device)?;
            if let Some((old, _)) = self.tiles.take() {
                unsafe { old.destroy(&tracer.device) };
            }
            let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::INDIRECT_BUFFER | vk::BufferUsageFlags::TRANSFER_DST;
            let tiles = u64::from(width.div_ceil(TILE)) * u64::from(height.div_ceil(TILE));
            // Those listed, then the groups with water, four to a tile.
            let size = size_of_val(&NO_TILES) as u64 + 5 * 4 * tiles;
            self.tiles = Some((Buffer::new(&tracer.device, &tracer.memory, size, usage, false)?, [width, height]));
        }
        let tiles = self.tiles.as_ref().unwrap().0.buffer;
        let slot = &mut self.slots[self.next];
        // Two runs back: at least the frame's other pass, so this does not
        // stall.
        slot.settle(&tracer.device, tracer.timing.as_mut())?;
        let tracer = &*tracer;
        let d = &tracer.device;
        let total = batch.len();
        let projection = tracer.projection;

        // One instance per water draw, placed in world space, where water
        // stands still, so the scene is built again only when its draws change.
        let wide_view = view.map(f64::from);
        let mut instances = Vec::new();
        let (mut stale, mut unbuilt) = (0u32, 0u32);
        let mut backdrop = [0.0; 2];
        // The pixels the placed water can cover, least and greatest corners.
        let mut covered: Option<[u32; 4]> = None;
        // The main pass's water: each surface's top and the pixels it can
        // cover, none when it reaches behind the eye.
        let mut near = Vec::new();
        // The map's scrolling surfaces that continue its level water or the
        // backdrop's sea: the sea's planes past the stretch that refracts.
        let world_box_of = |draw: &Draw| {
            let bounds = tracer.meshes.get(&draw.key())?.bounds?;
            views_close(&draw.matrices[16..32], &view).then(|| world_box(&bounds, &std::array::from_fn(|i| f64::from(draw.matrices[i]))))
        };
        // Past a camera cut the sky average is forgotten, as a cave is not
        // under the sky of the map before it. A pause counts as a cut but
        // moves nothing, so the recall, which nothing off screen fills again,
        // the sea's level and how open it is go only in another place.
        let forget = self.sky_cuts != Some(tracer.cuts);
        let elsewhere = self.place != Some(tracer.places);
        if elsewhere {
            (self.sea_level, self.opened) = (f32::MAX, None);
        }
        // The lowest, as a backdrop's level pools stand above its sea.
        let seas = batch.far.iter().filter_map(world_box_of).filter(|b| b[5] - b[2] < f64::from(FLAT));
        self.sea_level = seas.fold(self.sea_level, |level, b| level.min(b[5] as f32));
        let water: Vec<_> = batch.draws.iter().chain(&batch.far).filter_map(world_box_of).filter(|b| b[5] - b[2] < f64::from(FLAT)).collect();
        let continuing = continuing(water, &batch.sea.iter().map(world_box_of).collect::<Vec<_>>());
        let draws = batch.draws.into_iter().map(|d| (d, false, true));
        let far = batch.far.into_iter().map(|d| (d, true, true));
        let sea = batch.sea.into_iter().zip(continuing).map(|(d, continues)| (d, false, continues));
        for (draw, far, wanted) in draws.chain(far).chain(sea) {
            if !views_close(&draw.matrices[16..32], &view) {
                stale += 1;
                continue;
            }
            let Some(mesh) = tracer.meshes.get(&draw.key()) else {
                unbuilt += 1;
                UNBUILT.with(|u| u.borrow_mut().push(draw));
                continue;
            };
            if far && !flat(mesh) || !wanted {
                continue;
            }
            let world: [f64; 16] = std::array::from_fn(|i| f64::from(draw.matrices[i]));
            let world_view = multiply(&world, &wide_view);
            let to_clip = multiply(&world_view, &std::array::from_fn(|i| f64::from(draw.matrices[32 + i])));
            let bounded = mesh.bounds.and_then(|bounds| screen_rect(&bounds, &to_clip, width, height));
            covered = Some(union(covered, bounded.unwrap_or([0, 0, width, height])));
            instances.push(vk::AccelerationStructureInstanceKHR {
                transform: super::math::instance_transform(&world.map(|x| x as f32)),
                instance_custom_index_and_mask: vk::Packed24_8::new(mesh.index, if far { FAR_SEA } else { NEAR_WATER }),
                instance_shader_binding_table_record_offset_and_flags: vk::Packed24_8::new(
                    0,
                    vk::GeometryInstanceFlagsKHR::TRIANGLE_FACING_CULL_DISABLE.as_raw() as u8,
                ),
                acceleration_structure_reference: vk::AccelerationStructureReferenceKHR { device_handle: mesh.address },
            });
            if !far {
                near.push((mesh.bounds.map_or(f32::MAX, |bounds| (world_box(&bounds, &world)[5] + LEVEL) as f32), bounded));
            } else {
                backdrop = [draw.matrices[32 + 10], draw.matrices[32 + 14]];
            }
        }
        let placed = instances.len() as u32;
        #[cfg(feature = "autotest")]
        {
            RUNNING[1].fetch_add(placed, Relaxed);
            RUNNING[2].fetch_add(unbuilt, Relaxed);
            RUNNING[3].fetch_add(stale, Relaxed);
        }
        let Some([left, top, right, bottom]) = covered else { return Ok(()) };
        let Some(unproject) = invert(&projection.map(f64::from)) else { return Ok(()) };
        if left >= right || top >= bottom {
            return Ok(());
        }
        // Water is seen from above only, so none lies over the horizon. A row
        // is left of water all over it, as the recall and the sky average
        // take what the screen shows then too.
        let top = top.max(horizon_row(&unproject, [8, 9, 10].map(|i| wide_view[i]), height)).min(bottom - 1);
        let highest = near.iter().filter(|(_, r)| r.is_none()).fold(f32::MIN, |highest, (top, _)| highest.max(*top));
        let above = near.iter().filter(|(top, _)| *top > highest).filter_map(|(_, r)| *r).fold(None, |all, r| Some(union(all, r)));
        slot.held.extend([colour.clone(), depth.clone()]);
        let dest = unsafe { Surface::of(&colour) }?;
        let depth = unsafe { Surface::of(&depth) }?;
        use vk::ImageUsageFlags as Usage;
        if dest.format != vk::Format::R8G8B8A8_UNORM || !dest.usage.contains(Usage::SAMPLED | Usage::COLOR_ATTACHMENT) || !depth.usage.contains(Usage::SAMPLED) {
            return Err("the scene colour cannot be sampled or drawn into, or the depth sampled".into());
        }
        let Some(o) = tracer.output.as_ref().filter(|o| (o.width, o.height) == (width, height)) else {
            return Err(format!("the scene colour is {width}x{height}, the traced images are not"));
        };
        if !self.logged {
            self.logged = true;
            log(&format!("rt: water pass: {total} draws, {placed} placed ({stale} with another camera, {unbuilt} not built), target {width}x{height}"));
        }
        let general = vk::ImageLayout::GENERAL;
        let depth_view_of = |surface: &Surface| image_view(d, surface.image, surface.format, vk::ImageAspectFlags::DEPTH, 0, "water depth view");
        let depth_view = depth_view_of(&depth)?;
        slot.views.push(depth_view);
        // For the hits' shading; without it the shader reads none, and the
        // depth stands in.
        let map = tracer.sun_map.as_ref().filter(|_| shades_hits()).map(|(map, _)| map);
        slot.held.extend(map.cloned());
        let map = map.map(|map| unsafe { Surface::of(map) }).transpose()?;
        let map_view = map.as_ref().map(depth_view_of).transpose()?;
        slot.views.extend(map_view);
        // The map is read in the layout DXVK keeps it in, where a shader can:
        // a move to GENERAL and back takes an AMD integrated GPU 8 ms, which
        // LIKELY unpacks the compressed depth for it. Only another layout has
        // it lent as the other images are.
        let map_layout = map.as_ref().map(|map| map.layout).filter(|kept| {
            [vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL, general].contains(kept)
        });
        // The backdrop's depth and colour, copied at its end; while no
        // backdrop sea is placed, or a copy cannot be read, the shader reads
        // neither, the bindings take the depth and the colour, and the near
        // water reflects alone.
        let copied = BACKDROP.with(|b| b.borrow().copies.clone()).map(|copy| copy.filter(|_| backdrop[0] != 0.0));
        slot.held.extend(copied.iter().flatten().cloned());
        let far = match copied.map(|copy| copy.and_then(|copy| unsafe { Surface::of(&copy) }.ok()).filter(|s| s.usage.contains(vk::ImageUsageFlags::SAMPLED))) {
            [Some(depth), Some(colour)] => {
                let depth_view = depth_view_of(&depth)?;
                slot.views.push(depth_view);
                let colour_view = image_view(d, colour.image, colour.format, vk::ImageAspectFlags::COLOR, 0, "backdrop colour view")?;
                slot.views.push(colour_view);
                Some(([depth, colour], [depth_view, colour_view]))
            }
            _ => {
                backdrop = [0.0; 2];
                None
            }
        };
        let source = image_view(d, dest.image, dest.format, vk::ImageAspectFlags::COLOR, 0, "water colour view")?;
        slot.views.push(source);

        let scenes = [tracer.tlas.structure, self.tlas.structure];
        let mut scene = vk::WriteDescriptorSetAccelerationStructureKHR::default().acceleration_structures(&scenes);
        let image = |sampler, image_view| [vk::DescriptorImageInfo { sampler, image_view, image_layout: general }];
        let (depth_info, before_info, colour_info) =
            (image(tracer.sampler, depth_view), image(tracer.sampler, source), image(vk::Sampler::null(), o.colour.view));
        let map_info = image(tracer.sampler, map_view.unwrap_or(depth_view)).map(|info| info.image_layout(map_layout.unwrap_or(general)));
        let [far_depth, far_colour] = far.as_ref().map_or([depth_view, source], |(_, views)| *views).map(|view| image(tracer.sampler, view));
        let stats = [vk::DescriptorBufferInfo { buffer: self.stats.buffer, offset: 0, range: vk::WHOLE_SIZE }];
        let recall = [vk::DescriptorBufferInfo { buffer: self.recall.buffer, offset: 0, range: vk::WHOLE_SIZE }];
        let list = [vk::DescriptorBufferInfo { buffer: tiles, offset: 0, range: vk::WHOLE_SIZE }];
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
            write(7, T::COMBINED_IMAGE_SAMPLER).image_info(&far_depth),
            write(8, T::COMBINED_IMAGE_SAMPLER).image_info(&far_colour),
            write(9, T::STORAGE_BUFFER).buffer_info(&list),
            write(10, T::COMBINED_IMAGE_SAMPLER).image_info(&map_info),
        ];
        unsafe { d.update_descriptor_sets(&writes, &[]) };
        (self.sky_cuts, self.place) = (Some(tracer.cuts), Some(tracer.places));
        // The counts start again; the sky average carries over but past a
        // cut, and how open the sea is but into another place.
        let cleared = if elsewhere { (0, vk::WHOLE_SIZE) } else if forget { (0, 40) } else { (16, 24) };
        let blend = if backdrop[0] == 0.0 {
            0.0
        } else {
            let now = Instant::now();
            self.opened.replace(now).map_or(1.0, |then| 1.0 - (-(now - then).as_secs_f32() / OPENNESS_TIME).exp())
        };

        let same = self.built.1 == tracer.buried && bytes(&self.built.0) == bytes(&instances);
        if !same {
            unsafe { std::ptr::copy_nonoverlapping(instances.as_ptr(), slot.instances.mapped as *mut _, instances.len()) };
            self.built = (instances, tracer.buried);
        }

        // Record: build the water scene, list the tiles where water can be,
        // trace those, draw the groups with water.
        let cmd = slot.cmd;
        type Stage = vk::PipelineStageFlags;
        let barrier = |src, dst| gpu::barrier(d, cmd, src, dst);
        let (records, shading) = (tracer.records.address, tracer.shading());
        #[cfg(feature = "autotest")]
        let records = if TEST_NO_LEAVES.load(Relaxed) { 0 } else { records };
        #[cfg(feature = "autotest")]
        let shading = if TEST_NO_SHADE.load(Relaxed) { 0 } else { shading };
        let show = u32::from(VIEW.on()) | u32::from(HBAO_RAN.load(Relaxed)) << 4;
        #[cfg(feature = "autotest")]
        let show = show | (TEST_SHOW.load(Relaxed) & 7) << 1;
        let shading = if shades_hits() { shading } else { 0 };
        let params = Params {
            projection,
            unproject: unproject.map(|x| x as f32),
            view,
            rect: [left, top, right - left, bottom - top].map(|x| x as i32),
            show,
            backdrop,
            sea_level: self.sea_level,
            records: [records as u32, (records >> 32) as u32],
            shading: [shading as u32, (shading >> 32) as u32],
            blend,
            top: highest,
            above: above.unwrap_or([0; 4]).map(|x| x as u16),
        };
        let params = bytes_of(&params);
        let all = Stage::ALL_COMMANDS;
        let mut lent = vec![o.colour.surface.lent(), dest.lent(), depth.lent()];
        // The settling of these leaves the map in its kept layout too, and the
        // barriers around the pass order its reads with the game's draws.
        lent.extend(far.iter().flat_map(|(copies, _)| copies).chain(map.as_ref().filter(|_| map_layout.is_none())).map(Surface::lent));
        unsafe {
            d.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty()).map_err(err("reset"))?;
            d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))
                .map_err(err("begin"))?;
            barrier(all, all);
            Interop::relayout(d, cmd, &lent, false);
            // From once the work before it on the queue is done.
            d.cmd_reset_query_pool(cmd, slot.stamps, 0, 2);
            d.cmd_write_timestamp(cmd, Stage::BOTTOM_OF_PIPE, slot.stamps, 0);
            d.cmd_fill_buffer(cmd, self.stats.buffer, cleared.0, cleared.1, 0);
            if elsewhere {
                d.cmd_fill_buffer(cmd, self.recall.buffer, 0, vk::WHOLE_SIZE, 0);
            }
            d.cmd_update_buffer(cmd, tiles, 0, bytes(&NO_TILES));
            barrier(Stage::TRANSFER, Stage::COMPUTE_SHADER);
            // Neither the recall nor the list reads the water scene, so its
            // build runs beside them.
            if !same {
                self.tlas.build(&tracer.accel, cmd, slot.instances.address, placed);
            }
            for point in [vk::PipelineBindPoint::COMPUTE, vk::PipelineBindPoint::GRAPHICS] {
                d.cmd_bind_descriptor_sets(cmd, point, self.layout, 0, &[slot.set], &[]);
            }
            d.cmd_push_constants(cmd, self.layout, STAGES, 0, params);
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipelines[1]);
            d.cmd_dispatch(cmd, RECALL[0] / 8, RECALL[1] / 8, 1);
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipelines[4]);
            d.cmd_dispatch(cmd, (right - left).div_ceil(TILE), (bottom - top).div_ceil(TILE), 1);
            barrier(Stage::COMPUTE_SHADER, Stage::COMPUTE_SHADER);
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipelines[0]);
            d.cmd_dispatch(cmd, 1, 1, 1);
            barrier(Stage::ACCELERATION_STRUCTURE_BUILD_KHR | Stage::COMPUTE_SHADER, Stage::DRAW_INDIRECT | Stage::COMPUTE_SHADER);
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipelines[if shading != 0 { 3 } else { 2 }]);
            d.cmd_dispatch_indirect(cmd, tiles, 0);
            barrier(Stage::COMPUTE_SHADER, Stage::DRAW_INDIRECT | Stage::ALL_GRAPHICS);
            let rect = vk::Rect2D { offset: vk::Offset2D { x: left as i32, y: top as i32 }, extent: vk::Extent2D { width: right - left, height: bottom - top } };
            let into = [vk::RenderingAttachmentInfo::default()
                .image_view(source)
                .image_layout(general)
                .load_op(vk::AttachmentLoadOp::LOAD)
                .store_op(vk::AttachmentStoreOp::STORE)];
            d.cmd_begin_rendering(cmd, &vk::RenderingInfo::default().render_area(rect).layer_count(1).color_attachments(&into));
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.pipelines[5]);
            d.cmd_set_viewport(cmd, 0, &[vk::Viewport { x: 0.0, y: 0.0, width: width as f32, height: height as f32, min_depth: 0.0, max_depth: 1.0 }]);
            d.cmd_set_scissor(cmd, 0, &[rect]);
            // After the three arguments of the dispatch.
            d.cmd_draw_indirect(cmd, tiles, 12, 1, 0);
            d.cmd_end_rendering(cmd);
            #[cfg(feature = "autotest")]
            {
                barrier(Stage::COMPUTE_SHADER, Stage::TRANSFER);
                d.cmd_copy_buffer(cmd, self.stats.buffer, slot.counts.buffer, &[vk::BufferCopy { src_offset: 16, dst_offset: 0, size: 24 }]);
                barrier(Stage::TRANSFER, Stage::HOST);
            }
            d.cmd_write_timestamp(cmd, Stage::BOTTOM_OF_PIPE, slot.stamps, 1);
            Interop::relayout(d, cmd, &lent, true);
            // Every later submission, the next traced frame's included, waits
            // for this one's reads and writes.
            barrier(all, all);
            d.end_command_buffer(cmd).map_err(err("end"))?;
        }

        // As the traced frame does: DXVK's pending work first, ours after it.
        let (submitted, _) = vk_.submit_after_dxvk(d, cmd, slot.fence, &lent);
        submitted.map_err(err("water submit"))?;
        slot.in_flight = true;
        self.next ^= 1;
        Ok(())
    }
}
