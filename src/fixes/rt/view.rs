//! Ray tracing over the triangles the game draws. Each frame's model draws
//! are captured into a traced scene, which the ambient occlusion traced here
//! in place of the game's SSAO or HBAO+, the sun shadows ([`shadow`]) and
//! the water reflections ([`water`]) trace. The `[ray_tracing]` config
//! switches each of the three; builds with developer keys also have a debug
//! view of the scene.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::ffi::c_void;
use std::mem::{ManuallyDrop, offset_of};
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, Ordering::Relaxed};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use ash::vk;
use grapnel::Context;
use range_alloc::RangeAllocator;
use windows::Win32::Graphics::Direct3D11::{
    D3D11_BIND_SHADER_RESOURCE, D3D11_BIND_UNORDERED_ACCESS, D3D11_BLEND_DESC, D3D11_BUFFER_DESC, D3D11_CULL_NONE, D3D11_DEPTH_STENCIL_DESC,
    D3D11_DEPTH_WRITE_MASK_ZERO, D3D11_RASTERIZER_DESC, D3D11_SHADER_RESOURCE_VIEW_DESC, D3D11_TEXTURE2D_DESC,
    D3D11_USAGE_DEFAULT, ID3D11Buffer, ID3D11DeviceContext1, ID3D11RenderTargetView, ID3D11ShaderResourceView, ID3D11Texture2D,
};
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT, DXGI_FORMAT_B8G8R8X8_UNORM, DXGI_FORMAT_B8G8R8X8_UNORM_SRGB, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R16G16B16A16_FLOAT,
    DXGI_SAMPLE_DESC,
};
use windows::Win32::UI::Input::KeyboardAndMouse::{VK_DELETE, VK_NEXT, VK_NUMPAD1, VK_NUMPAD6, VK_PRIOR};
use windows::core::{HRESULT, IUnknown, IUnknown_Vtbl, Interface, interface};

use super::gpu::{Buffer, Res, err, wait};
use super::timing::{self, Timing};
use super::{INTEROP, Interop, Lent, vulkan};
use crate::fixes::grass_shadows;
use crate::fixes::window::{dev_key, game_in_front};
use crate::utils::{ModuleInfo, SignatureHook, find, hook_at, log, log_error, log_warn, read, rip_target};

mod cutout;
pub mod shadow;
pub mod skin;
pub mod water;

const VIEW_SHADER: &[u8] = include_bytes!("shaders/view.spv");
const AO_SHADER: &[u8] = include_bytes!("shaders/ao.spv");
const FILTER_SHADER: &[u8] = include_bytes!("shaders/filter.spv");
const COMPOSITE_SHADER: &[u8] = include_bytes!("shaders/composite.spv");

/// HBAO+'s radius as `Cmd14_HBAO` sets it, in view-space units (one meter
/// per unit): how far an occluder darkens a point.
const AO_RADIUS: f32 = 2.0;

/// DXVK's Vulkan handles behind a D3D11 buffer and behind a D3D11 texture,
/// with their methods in vtable order.
#[interface("0493ad63-b9db-40d6-a5fa-33629de9d66b")]
unsafe trait IDXGIVkInteropBuffer: IUnknown {
    fn get_device(&self, device: *mut *mut c_void) -> HRESULT;
    fn get_vulkan_buffer_info(
        &self,
        address: *mut vk::DeviceAddress,
        buffer: *mut vk::Buffer,
        offset: *mut vk::DeviceSize,
        info: *mut vk::BufferCreateInfo<'static>,
    ) -> HRESULT;
}

#[interface("5546cf8c-77e7-4341-b05d-8d4d5000e77d")]
unsafe trait IDXGIVkInteropSurface: IUnknown {
    fn get_device(&self, device: *mut *mut c_void) -> HRESULT;
    fn get_vulkan_image_info(&self, image: *mut vk::Image, layout: *mut vk::ImageLayout, info: *mut vk::ImageCreateInfo<'static>) -> HRESULT;
}

/// The most instances one frame's scene holds, drawn and kept.
pub(super) const MAX_INSTANCES: u32 = 16384;

/// How long the camera may move, after the game last drew an instance, before
/// the instance leaves the scene: while the camera holds still nothing kept
/// is seen again, so a still camera ages nothing.
const KEEP_MOVING: Duration = Duration::from_secs(60);
/// A camera move between traced frames longer than this, in meters, or a
/// pause in them longer than [`CUT_GAP`], empties the kept instances: past
/// either the game has moved to another place or map. The gap is a loading
/// screen's, longer than the hitches of shader compiles and autosaves.
const CUT_DISTANCE: f64 = 50.0;
const CUT_GAP: Duration = Duration::from_secs(2);

/// Vertex shader families, the digits that start their file names, whose
/// vertices only the world matrix moves: no bones, no instance stream.
pub(super) const STATIC_FAMILIES: [&[u8]; 8] = [b"04", b"19", b"21", b"23", b"32", b"40", b"115", b"170"];
/// The static families whose cut-out draws are traced as leaves, by the
/// shaders named with the family's digits alone or with an `r`, which leaves
/// out the shadow matrix: the `u` variants move the texture coordinates by a
/// constant the rays do not have.
const LEAFY_FAMILIES: [&[u8]; 3] = [b"04", b"19", b"23"];
/// The family of the grass shaders, which place each vertex by an instance
/// stream and then the world matrix, and are in the scene only as leaves.
const FOLIAGE_FAMILY: &[u8] = b"45";
/// An instance stream's record: three float4 columns of a 4x3 placement,
/// then the instance's alpha.
const GROUP_RECORD: usize = 0x34;
/// The most group-object instances one frame's scene holds, the nearest the
/// eye: each costs the sun's rays and the top level's build.
const MAX_GROUPED: usize = 4096;
/// The vertex these families draw with: the colour's alpha at byte 43 and the
/// texture coordinates, two floats, at byte 48.
const LEAFY_STRIDE: u32 = 88;
/// The scene's instance mask bits: the static meshes, the skinned meshes'
/// instance and the leaves. The occlusion's rays from a point on a skinned
/// mesh trace only the static bit; a ray that tests leaves adds theirs.
const STATIC_MASK: u8 = 0x01;
pub(super) const SKINNED_MASK: u8 = 0x02;
const LEAF_MASK: u8 = 0x04;
/// The custom index bit of the skinned meshes' instance, by which the
/// occlusion tells its hits; static meshes' indices stay far below it.
pub(super) const SKINNED_INDEX: u32 = 0x80_0000;
/// Vertex shader families whose vertices bones move, by the palette in cb1.
const SKINNED_FAMILIES: [&[u8]; 5] = [b"00", b"15", b"17", b"35", b"110"];

/// The debug view ([`Pass::View`]), switched with Page Up; it exists only in
/// builds with developer keys.
static VIEW: AtomicBool = AtomicBool::new(false);
/// Ray-traced ambient occlusion in place of the game's SSAO or HBAO+: on
/// from the config, switched with Page Down in builds with developer keys.
static AO: AtomicBool = AtomicBool::new(false);
/// Whether HBAO+ still runs, under the ray-traced occlusion, for the points
/// the traced scene does not hold: a debug switch on Delete, only in builds
/// with developer keys.
static HBAO_KEPT: AtomicBool = AtomicBool::new(false);
/// The occlusion traced and averaged at a third of the target's resolution
/// instead of half, for less than half the rays: creases come out softer and
/// lighter, as each occlusion pixel and each averaged block then covers one
/// and a half times as many screen pixels in each direction. A debug switch
/// on Numpad 6, only in builds with developer keys.
static THIRD: AtomicBool = AtomicBool::new(false);
/// Whether the draw and constant hooks are in, so ray tracing can run.
static CAPTURING: AtomicBool = AtomicBool::new(false);
/// For the test harness: 1 shows the occlusion alone, in grey, 2 how many
/// frames it averages, 3 the points the traced scene holds, 4 HBAO+'s
/// occlusion alone, and 5 the normals target's blue.
#[cfg(feature = "autotest")]
pub static SHOW_OCCLUSION: AtomicU32 = AtomicU32::new(0);
/// For the test harness: bit 0 casts all four occlusion rays at every point,
/// settled or not.
#[cfg(feature = "autotest")]
pub static FULL_RAYS: AtomicU32 = AtomicU32::new(0);
/// For the test harness: the last HBAO command's raw max view depth (f32
/// bits) and the last traced frame's instance count.
#[cfg(feature = "autotest")]
pub static LAST_MAX_DEPTH: AtomicU32 = AtomicU32::new(0);
#[cfg(feature = "autotest")]
pub static LAST_INSTANCES: AtomicU32 = AtomicU32::new(0);
#[cfg(feature = "autotest")]
pub static LAST_DROPPED: AtomicU32 = AtomicU32::new(0);
/// For the test harness: the last traced frame's draws left out as cut out.
#[cfg(feature = "autotest")]
pub static LAST_CUT_OUT: AtomicU32 = AtomicU32::new(0);
/// For the test harness: how many of the last traced frame's instances the
/// game did not draw that frame, and how many leaf draws (records) it holds.
#[cfg(feature = "autotest")]
pub static LAST_KEPT: AtomicU32 = AtomicU32::new(0);
#[cfg(feature = "autotest")]
pub static LAST_LEAVES: AtomicU32 = AtomicU32::new(0);
/// For the test harness, at the last traced frame: the cached meshes and
/// their bottom levels' bytes, the blocks, their bytes and the bytes handed
/// out from them, and the bottom levels waiting to be destroyed.
#[cfg(feature = "autotest")]
pub static LAST_POOL: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];
/// For the test harness: how many of the last traced frame's instances are
/// group objects', and whether the group objects' draws are left out.
#[cfg(feature = "autotest")]
pub static LAST_GROUPED: AtomicU32 = AtomicU32::new(0);
#[cfg(feature = "autotest")]
pub static TEST_NO_GROUPS: AtomicBool = AtomicBool::new(false);
/// For the test harness: leave out of the scene the instances the game did
/// not draw this frame.
#[cfg(feature = "autotest")]
pub static TEST_NO_KEPT: AtomicBool = AtomicBool::new(false);
/// For the test harness, at the last traced frame: the static draws the late
/// passes recorded with another camera than the frame's, and those of them
/// the frame's own passes did not draw too; then, since the start, the
/// instances dropped as undrawn in view that the game drew again at the same
/// pose, and those of them it drew again within 120 frames.
#[cfg(feature = "autotest")]
pub static LAST_LATE: [AtomicU32; 4] = [const { AtomicU32::new(0) }; 4];
/// For the test harness: logs the next frame's late-only static draws.
#[cfg(feature = "autotest")]
pub static TEST_LOG_LATE: AtomicBool = AtomicBool::new(false);
/// For the test harness: the instances dropped as undrawn in view, and the
/// frame that dropped each.
#[cfg(feature = "autotest")]
static TEST_HIDDEN: LazyLock<Mutex<HashMap<Instance, u32>>> = LazyLock::new(Default::default);
/// Whether the map changed since the last traced frame, which then empties
/// the kept instances and takes none of the late passes' draws recorded
/// before it: set by the hook on the HBAO+ strength check, which runs once
/// per 3D frame with GameMain in RSI, when the map path at GameMain+0x22920
/// is not the frame before's.
///
/// # How it was found
///
/// GameMain+0x22920 holds the path of the map's `.arg` file.
/// `GameMain_Update` (0x140288610) writes the next map's path there and
/// queues its load: in step 1 of a map transition (the step is at
/// CGame+0x2c7068), and for fast travel in step 0x65, once the screen has
/// faded out. `Map_Load` (0x1402f0580, `ys8.exe+0x2f0580`), which the queue
/// runs, releases the old map and copies the path it loads to the same
/// field. Walking from Nostalgia Cape (`mp1116`) into `mp2106` is a load of
/// 1.8 s that leaves the camera some 12 m from where it was, so no camera
/// cut. At the first traced frame after it three instances were still kept:
/// meshes of 72 indices with an identity world matrix, boxes of about
/// 2 x 2 x 0.5 m at the world's origin. The rest had left as the game freed
/// their buffers. After loads with a camera cut none was kept at that frame.
///
/// # Why it works
///
/// An instance whose buffers the game does not free at the load stays kept
/// unless the load is long or the camera lands far away. The path differs
/// between any two maps, so its change empties the kept instances however
/// short the load. In each load measured, the first traced frame to see the
/// new path came after `Map_Load` had freed the old map's buffers, as the
/// counts above show.
static MAP_CHANGED: AtomicBool = AtomicBool::new(false);

/// The test harness's `SHOW_OCCLUSION` and `FULL_RAYS`, 0 in other builds.
fn harness_views() -> (u32, u32) {
    #[cfg(feature = "autotest")]
    return (SHOW_OCCLUSION.load(Relaxed), FULL_RAYS.load(Relaxed));
    #[cfg(not(feature = "autotest"))]
    (0, 0)
}

/// Whether the group objects' draws are captured: while the game draws them
/// into the shadow map, as only then do they cast shadows at all.
fn groups_traced() -> bool {
    #[cfg(feature = "autotest")]
    if TEST_NO_GROUPS.load(Relaxed) {
        return false;
    }
    grass_shadows::casting()
}
static KEYS_DOWN: [AtomicBool; 5] = [const { AtomicBool::new(false) }; 5];

/// The world, view and projection matrices a model vertex shader's cb0
/// starts with.
type Matrices = [f32; 48];

/// A mesh, by its vertex and index buffers and index count.
pub(super) type MeshKey = (usize, usize, u32);

/// An instance, by its mesh and world matrix: the same mesh placed twice is
/// two instances, and a mesh that moves is a new one where it moved to.
pub(super) type Instance = (MeshKey, [u32; 16]);

/// cb0 as recorded for each vertex shader constant binding, by (buffer,
/// first constant), since the last replayed draw: the first record after a
/// draw empties it. `CmdCue_Close` (0x14002e770, `ys8.exe+0x2e770`) replays
/// the whole command list it closes and moves the constant ring on to its
/// next buffer (`Gfx_RotateCB` 0x140027680) before it does, so no draw
/// replayed later binds a constant recorded before that draw. The ring
/// hands the same (buffer, first constant) out again every 16 buffers of
/// 4096 offsets; a copy left under a key would pass for the matrices of a
/// later draw whose own cb0 was not copied.
static CONSTANTS: LazyLock<Mutex<HashMap<(usize, u32), Matrices>>> = LazyLock::new(Default::default);
/// Set by each replayed draw, so the next record starts a new list's copies.
static REPLAYED: AtomicBool = AtomicBool::new(false);

/// The instance records the game last wrote into each instance stream's
/// vertex buffer since the last camera cut, by the buffer.
pub(super) static GROUPS: LazyLock<Mutex<HashMap<usize, Vec<u8>>>> = LazyLock::new(Default::default);

/// A model draw, holding its buffers so the game cannot free them before the
/// view reads them.
pub(super) struct Draw {
    pub(super) vb: ID3D11Buffer,
    pub(super) ib: ID3D11Buffer,
    pub(super) indices: u32,
    pub(super) stride: u32,
    pub(super) matrices: Matrices,
    /// The colour texture whose alpha the pixel shader cuts the surface by,
    /// and the alpha below which its texels count as see-through.
    pub(super) texture: Option<(ID3D11Texture2D, f32)>,
    /// Whether the draw may be traced as a leaf if its texture is a cut-out,
    /// and its texture's alpha once it is.
    pub(super) leafy: bool,
    leaf: Option<cutout::Leaf>,
    /// Whether the draw is in the scene only as a leaf: a two-sided one, or
    /// one of the grass shaders.
    pub(super) leaf_only: bool,
    /// Whether the draw is one of the grass shaders: a leaf whatever its
    /// texture, placed by its world matrix whichever view it was recorded
    /// with.
    pub(super) foliage: bool,
    /// A group object's draw: the world matrix of each of its instances. It
    /// is in the scene only for the frame that drew it.
    pub(super) group: Option<Vec<[f32; 16]>>,
    /// A skinned draw's bone palette.
    pub(super) bones: Option<Arc<[[f32; 4]]>>,
    /// Whether the draw's rasterizer state takes counter-clockwise triangles
    /// as front faces.
    pub(super) front_ccw: bool,
    /// Whether the draw's rasterizer state culls no face.
    pub(super) two_sided: bool,
}

impl Draw {
    pub(super) fn key(&self) -> MeshKey {
        (self.vb.as_raw() as usize, self.ib.as_raw() as usize, self.indices)
    }

    pub(super) fn instance(&self) -> Instance {
        let world = self.group.as_ref().map_or(&self.matrices[..16], |group| &group[0][..]);
        (self.key(), std::array::from_fn(|i| world[i].to_bits()))
    }
}

/// Per entry of the game's shader table: 0 not seen yet, else its kind.
static SHADERS: [AtomicU8; 0x240] = [const { AtomicU8::new(0) }; 0x240];

// The draws, the scene target and the tracer belong to the thread that
// records the game's commands and replays them, the main thread. They are
// never dropped: at exit the D3D11 objects they hold may outlive DXVK's
// device.
thread_local! {
    /// The model draws since the last HBAO pass.
    static DRAWS: ManuallyDrop<RefCell<Vec<Draw>>> = const { ManuallyDrop::new(RefCell::new(Vec::new())) };
    /// The scene colour: render target 0 of the last captured draw that bound
    /// the main pass's two targets, and that target's view.
    static SCENE: ManuallyDrop<RefCell<Option<ID3D11Texture2D>>> = const { ManuallyDrop::new(RefCell::new(None)) };
    static SCENE_VIEW: Cell<usize> = const { Cell::new(0) };
    static TRACER: ManuallyDrop<RefCell<Option<Tracer>>> = const { ManuallyDrop::new(RefCell::new(None)) };
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// How many references a COM object has: `Release` returns the count left
/// after the `AddRef` before it.
unsafe fn references(object: &ID3D11Buffer) -> u32 {
    let (this, unknown) = (object.as_raw(), <&IUnknown>::from(object).vtable());
    unsafe {
        (unknown.AddRef)(this);
        (unknown.Release)(this)
    }
}

fn poll_keys() {
    let keys = [
        (VK_PRIOR, &VIEW, "debug view (Page Up)"),
        (VK_NEXT, &AO, "ray-traced ambient occlusion (Page Down)"),
        (VK_DELETE, &HBAO_KEPT, "HBAO+ for points the traced scene does not hold (Delete)"),
        (VK_NUMPAD1, &skin::SKINNED, "skinned meshes in the traced scene (Numpad 1, with NumLock on)"),
        (VK_NUMPAD6, &THIRD, "occlusion at a third of the resolution (Numpad 6, with NumLock on)"),
    ];
    for ((key, state, name), was_down) in keys.into_iter().zip(&KEYS_DOWN) {
        let down = dev_key(key);
        if down && !was_down.load(Relaxed) && game_in_front() {
            let on = !state.fetch_xor(true, Relaxed);
            DRAWS.with(|d| d.borrow_mut().clear());
            log(&format!("rt: {name} {}", if on { "on" } else { "off" }));
        }
        was_down.store(down, Relaxed);
    }
}

/// Turns on each requested effect; each runs once its hooks are in.
pub(super) fn switch_on(occlusion: bool, shadows: bool, reflections: bool) {
    AO.store(occlusion, Relaxed);
    shadow::TRACED.store(shadows, Relaxed);
    water::REFLECT.store(reflections, Relaxed);
}

/// The game's Ambient Occlusion option (PC settings +0x4c: 0 off, 1 SSAO,
/// 2 HBAO+) as [`follow_switches_over_ao_option`]'s hook last read it, 2
/// (the game's default) until then.
static AO_OPTION: AtomicU32 = AtomicU32::new(2);

/// Stand-ins for the PC settings at the Ambient Occlusion option's checks:
/// in entry n the option (+0x4c) is n. The checks read nothing else.
static AO_STAND_INS: [[u32; 20]; 3] = {
    let mut blocks = [[0; 20]; 3];
    blocks[1][0x4c / 4] = 1;
    blocks[2][0x4c / 4] = 2;
    blocks
};

/// Whether a ray-traced pass is on, so the draws are captured.
fn tracing() -> bool {
    VIEW.load(Relaxed) || AO.load(Relaxed) || shadow::on() || water::reflecting()
}

/// Whether a pass whose rays test the leaves is on: the sun's, the water's
/// reflected ones and the debug view's. The occlusion's rays pass the
/// leaves, so with it alone no leaf is captured, copied or built.
fn leaves_traced() -> bool {
    VIEW.load(Relaxed) || shadow::on() || water::reflecting()
}

/// Whether the hook that puts the fog into the normals target is in.
static FOG_HOOKED: AtomicBool = AtomicBool::new(false);

/// Whether the model pixel shaders write the fog's share into the normals
/// target's blue: while the traced occlusion runs without HBAO+, the
/// target's one reader, which takes it as normals.
fn fog_in_normals() -> bool {
    FOG_HOOKED.load(Relaxed) && AO.load(Relaxed) && !HBAO_KEPT.load(Relaxed)
}

/// Makes the model pixel shaders write the fog into the normals target while
/// [`fog_in_normals`], for the composite to scale the occlusion by.
///
/// # How it was found
///
/// The model pixel shaders (`pcshader/usershd/*_p.shd`, DXBC) end their colour
/// with the fog: `colour * f + fogColour * (1 - f)`, where `f`, the share of
/// the lit colour the fog leaves, is the vertex shader's `TEXCOORD8.w`, with
/// the distance fog, the height fog and the fog volumes in it (04_vv:
/// `o5.w = 1 - fog`). So the colour HBAO+ and the traced occlusion darken is
/// already fogged. Their second target, the normals, takes
/// `(N.xy * 0.5 + 0.5, f, 1)` where `zwrite` (pixel cb0 +0x18) is above 0 and
/// `(N * 0.5 + 0.5, 1)` where it is 8; with 0 they write zero, which the
/// target's blend by its own alpha keeps out of its colour. `zwrite` has no
/// other use but a test against 0 for the near fade. The toon shaders (15_p,
/// 17_p, 166_p), 40_p and 155_p write 0 in place of `f`.
/// `Mesh_BuildDrawConstants` (0x1403040b0) sets `zwrite` to 1 when the draw
/// tests and writes depth, and to 8 when the PC settings' ambient occlusion
/// (+0x4c) is 2, HBAO+: `CMP dword [RAX+0x4c],2` at 0x1403042a4
/// (`ys8.exe+0x3042a4`, RAX the settings from `PcSystem_GetSettings`), then
/// `JNZ` past `MOV dword [R14+0x18],8.0`. The game's own SSAO (setting 1)
/// reads that blue as `f` (custom/ssao_p: no occlusion where it is 0, the
/// darkening scaled by it), and HBAO+ (`Post_HbaoPlus` 0x140282720, payload
/// +8) is the target's only reader at setting 2.
///
/// # Why it works
///
/// Pointing RAX at a block whose setting is 1 makes the check fail, so
/// `zwrite` stays 1 and the normals target holds `f` by the time HBAO+'s
/// command runs; RAX is not read again before the next call. The
/// constants are recorded after the check, so the recorded ones are the
/// ones changed. HBAO+ is skipped while the traced occlusion replaces it,
/// and kept by the debug key only with the switch off, so it does not read
/// `f` as a normal. With the traced occlusion off, the check reads the
/// player's option, so the normals target holds what that option's reader
/// expects.
fn fog_into_normals(module: &ModuleInfo) {
    const SETTINGS_CHECK_SIG: &str = "83 78 4C 02    75 08    41 C7 46 18 00 00 00 41";
    let tag = "rt (fog into the normals)";
    let Some(at) = find(module, &SignatureHook { tag, signature: SETTINGS_CHECK_SIG, offset: 0 }) else { return };
    let hooked = hook_at(module, tag, at, |ctx| {
        if fog_in_normals() {
            ctx.rax = AO_STAND_INS[1].as_ptr() as u64;
        }
    });
    FOG_HOOKED.store(hooked, Relaxed);
}

/// Makes the `[ray_tracing]` switches, not the game's Ambient Occlusion
/// option or the area's occlusion strength, decide whether the traced passes
/// run. While any of them traces, the HBAO+ command they run from is
/// recorded whatever the option and the strength; while the traced
/// occlusion is on, the game's SSAO stays off. HBAO+ itself runs only where
/// the game would run it ([`around_hbao`]).
///
/// # How it was found
///
/// The option is the PC settings' +0x4c, PC-system +0x124:
/// `PcSystem_GetSettings` (0x1401af650) returns PC-system +0xd8. A scan of
/// every function that calls `PcSystem_GetSettings` for a read of +0x4c
/// through its result, and of every read of +0x124, finds the Options
/// menu's getter and setter (0x1401af5f0, 0x1401b3660), settings.ini's
/// reader and writer (0x1401afbb0, 0x1401b31d0), and five checks in the 3D
/// pass. Each check is a `CMP dword [RAX+0x4c],n` on the settings the call
/// before it returned, then a `JNZ` to the function's epilogue:
///
/// * `Post_SsaoBuf_Generate` (0x1402870c0) renders the SSAO buffer and
///   `Post_SsaoBuf_Filter` (0x140277780) blurs it, only at 1 (checks at
///   0x1402870d9 and 0x14027779f, `ys8.exe+0x2870d9`, `+0x27779f`).
/// * `Post_HbaoPlus` (0x140282720) records the HBAO+ command, type 0x14,
///   only at 2 (check at 0x140282759, `ys8.exe+0x282759`).
/// * `Pass_CompositeSSAO` (0x140286cd0) darkens the scene by the SSAO
///   buffer, only at 1 (check at 0x140286ce9, `ys8.exe+0x286ce9`).
/// * `Mesh_BuildDrawConstants` (0x1403040b0), which [`fog_into_normals`]
///   handles.
///
/// `Game_Draw3DPass` (0x14028e4b0) calls generate, filter and
/// `Post_HbaoPlus` in that order under the profiler marker `DRAWSSAOBUF`,
/// and the composite later under `DRAWSSAO`. After each check, on either
/// path, RAX is written before it is read again, or the function returns.
/// The three SSAO checks match the same six bytes; the instruction after the
/// `JNZ` tells them apart.
///
/// Past their option checks, the SSAO generate, filter and composite and
/// `Post_HbaoPlus` also return where the current area's occlusion strength
/// is 0 or below. The current area is GameMain + 0x1ce0 times the index at
/// GameMain+0x1df4, and its strength is at the area's +0x2d0. In
/// `Post_HbaoPlus`, `MOVSS XMM7,[RDI+0x2d0]` at 0x140282786,
/// `COMISS XMM6,XMM7` with XMM6 zero, then `JNC` at 0x140282791
/// (`ys8.exe+0x282791`) to the epilogue. The command's payload then takes
/// XMM7 as HBAO+'s strength (+0x98). The map's `[SSAO]` section sets the
/// strength, its second value, blend (chunk 0x401e of the map's `.arb`,
/// `Arg_RunChunks` 0x140426500), and the default is 0.7
/// (`Map_BuildNodeLists` 0x14026f4f0). The event scripts' `SetSSAOParam`
/// sets it too. A scan of every `.arb` in the game folder finds a 0 blend in
/// two maps, `mp1201v1` (an event-only map of Castaway Village) and
/// `mp6409v1` (Temple of the Great Tree - Front, fast-travel crystal 39).
/// Three event scripts set 0 for the length of the event (`EV_M00S010` on
/// the Lombardia, `EV_M07S000` in Castaway Village, `EV_M06S230` at Octus
/// Overlook).
///
/// # Why it works
///
/// The hooks sit on the checks and point RAX at a stand-in holding the
/// option wanted, so the player's value is never written, and settings.ini
/// and the Options menu keep it. While anything traces, `Post_HbaoPlus`
/// sees 2. While the traced occlusion is on, the SSAO checks see 0, so the
/// scene is darkened once whatever the option. With it off they see the
/// player's option, and so does `Mesh_BuildDrawConstants`: SSAO gets the
/// fog's share it reads from the normals target. The hook in
/// `Post_HbaoPlus` keeps the player's option in [`AO_OPTION`] and logs each
/// change. It runs every 3D frame before the command is recorded, so the
/// command replays later in the frame under the option it was recorded
/// with. The four hooks change the option only once all four are in: with
/// the one in `Post_HbaoPlus` alone, the SSAO option would darken the scene
/// twice under the traced occlusion, and with the SSAO ones alone it would
/// darken nothing, as no command would be recorded to trace from.
///
/// While anything traces, the hook on the strength's `JNC` sets the carry
/// flag, as `COMISS` does when the strength is above 0, so the command is
/// recorded there too. XMM7 keeps the area's strength, so the payload
/// carries it, and [`around_hbao`] neither traces the occlusion nor runs
/// HBAO+ where it is 0 or below: the area stays as undarkened as the game
/// leaves it, while the sun shadows and the water reflections trace. The
/// SSAO passes keep their own strength checks. The hook logs each time the
/// strength crosses 0.
///
/// As it runs once per 3D frame with GameMain in RSI, the strength hook
/// also compares the map path at GameMain+0x22920 with the one it last read
/// and sets [`MAP_CHANGED`] when they differ.
fn follow_switches_over_ao_option(module: &ModuleInfo) {
    const STRENGTH_CHECK_SIG: &str = "F3 0F 10 BF D0 02 00 00    0F 2F F7    0F 83";
    const CF: u64 = 1;
    /// GameMain's map path: the current map's `.arg` file, or the next
    /// map's while its load is queued.
    const MAP_PATH: usize = 0x22920;
    // The hook runs on the one thread that records the 3D pass.
    thread_local!(static MAP: std::cell::Cell<[u8; 32]> = const { std::cell::Cell::new([0; 32]) });
    /// Whether the area's occlusion strength, as the hook last read it, is 0
    /// or below.
    static NO_STRENGTH: AtomicBool = AtomicBool::new(false);
    /// Whether all four option checks are hooked.
    static OPTION_HOOKED: AtomicBool = AtomicBool::new(false);
    // shortcut: unless all four option checks are hooked, none changes the
    // option, so at SSAO or Off no HBAO+ command runs: the shadows stay the
    // game's and the water reflects the last traced scene. The strength
    // hook is on its own, with the same result in an area of strength 0
    // when it is missing. Gate tracing() on both if a game update breaks
    // one.
    let tag = "rt (HBAO+ strength check)";
    // The JNC, after the MOVSS and the COMISS.
    if let Some(at) = find(module, &SignatureHook { tag, signature: STRENGTH_CHECK_SIG, offset: 11 }) {
        hook_at(module, tag, at, |ctx| {
            let map = unsafe { read::<[u8; 32]>(ctx.rsi as usize + MAP_PATH) };
            if MAP.replace(map) != map {
                MAP_CHANGED.store(true, Relaxed);
            }
            let none = ctx.xmm7.f32()[0] <= 0.0;
            if NO_STRENGTH.swap(none, Relaxed) != none {
                log(if none {
                    "rt: this area's ambient occlusion strength is 0, so it gets no occlusion, traced or not"
                } else {
                    "rt: this area's ambient occlusion strength is above 0"
                });
            }
            if tracing() {
                ctx.rflags |= CF;
            }
        });
    }
    let sites = [
        ("rt (HBAO+ option check)", "83 78 4C 02    0F 85 ?? ?? ?? ??    F3 44 0F 10 05"),
        ("rt (SSAO generate option check)", "83 78 4C 01    0F 85 ?? ?? ?? ??    49 63 87 F4 1D 00 00"),
        ("rt (SSAO filter option check)", "83 78 4C 01    0F 85 ?? ?? ?? ??    48 63 83 F4 1D 00 00"),
        ("rt (SSAO composite option check)", "83 78 4C 01    0F 85 ?? ?? ?? ??    E8"),
    ]
    .map(|(tag, signature)| (tag, find(module, &SignatureHook { tag, signature, offset: 0 })));
    let [(tag, Some(hbao)), (tag1, Some(at1)), (tag2, Some(at2)), (tag3, Some(at3))] = sites else { return };
    let mut hooked = hook_at(module, tag, hbao, |ctx| {
        let option = unsafe { read::<u32>(ctx.rax as usize + 0x4c) };
        if AO_OPTION.swap(option, Relaxed) != option {
            let name = ["off", "SSAO", "HBAO+"].get(option as usize).unwrap_or(&"unknown");
            let traced = if AO.load(Relaxed) { "; the traced occlusion replaces it" } else { "" };
            log(&format!("rt: the game's Ambient Occlusion option is {name}{traced}"));
        }
        if OPTION_HOOKED.load(Relaxed) && tracing() {
            ctx.rax = AO_STAND_INS[2].as_ptr() as u64;
        }
    });
    for (tag, at) in [(tag1, at1), (tag2, at2), (tag3, at3)] {
        hooked &= hook_at(module, tag, at, |ctx| {
            if OPTION_HOOKED.load(Relaxed) && AO.load(Relaxed) {
                ctx.rax = AO_STAND_INS[0].as_ptr() as u64;
            }
        });
    }
    OPTION_HOOKED.store(hooked, Relaxed);
}

/// Copies the matrices a vertex shader's cb0 starts with while the game
/// records them: by the time the draw runs, that constant buffer is unmapped.
pub(super) unsafe fn record_constants(ctx: &mut Context, mapped: usize, next: usize) {
    unsafe { shadow::record(ctx, mapped, next) };
    if !tracing() || ctx.rdx as u32 != 5 || ctx.r8 as u32 != 0 {
        return;
    }
    unsafe {
        let size = read::<u32>(ctx.rsp as usize + 0x28);
        if (size as usize) < size_of::<Matrices>() {
            return;
        }
        let base = read::<usize>(mapped);
        if base == 0 {
            return;
        }
        let first = ctx.r9 as u32;
        let matrices = read_mapped::<Matrices>(base + first as usize * 16);
        #[cfg(feature = "autotest")]
        check_mapped_read(&matrices, base + first as usize * 16);
        let mut constants = lock(&CONSTANTS);
        if REPLAYED.swap(false, Relaxed) {
            constants.clear();
        }
        constants.insert((read::<usize>(next), first), matrices);
    }
}

/// Reads a `T` from memory DXVK maps for the CPU to write, such as the game's
/// constant ring, with streaming loads where `at` and `T` allow.
///
/// # How it was found
///
/// `record_constants` copies 192 bytes of cb0 from the ring `Gfx_AllocCB`
/// (0x140023140) hands out from `g_CurCBMapped` (0x14069f128), at offsets
/// rounded to 256 bytes, about 250 times a frame. Timed in the harness, the
/// plain copy took 3.8 us each, 0.93 ms a frame; with streaming loads, 0.6 us.
///
/// # Why it works
///
/// DXVK maps a dynamic constant buffer in write-combined memory, which the CPU
/// does not cache: every ordinary 16-byte load is its own trip to memory.
/// `MOVNTDQA` fetches the whole 64-byte line once into a streaming buffer and
/// serves the next loads of it from there; on cached memory it is an ordinary
/// load. The fence first drains the game's own pending writes and any line a
/// streaming buffer still holds from an earlier read, so the copy sees what
/// the game just wrote.
unsafe fn read_mapped<T: Copy>(at: usize) -> T {
    if !at.is_multiple_of(16) || !size_of::<T>().is_multiple_of(16) || !std::arch::is_x86_feature_detected!("sse4.1") {
        return unsafe { read::<T>(at) };
    }
    let mut out = std::mem::MaybeUninit::<T>::uninit();
    unsafe {
        stream_copy(at as *const u8, out.as_mut_ptr().cast(), size_of::<T>());
        out.assume_init()
    }
}

/// Copies `to.len()` bytes of the game's constant ring at `from` into `to`,
/// with streaming loads when both are multiples of 16, as [`read_mapped`].
pub(super) unsafe fn copy_mapped(from: usize, to: &mut [u8]) {
    if from.is_multiple_of(16) && to.len().is_multiple_of(16) && std::arch::is_x86_feature_detected!("sse4.1") {
        unsafe { stream_copy(from as *const u8, to.as_mut_ptr(), to.len()) }
    } else {
        to.copy_from_slice(unsafe { std::slice::from_raw_parts(from as *const u8, to.len()) });
    }
}

/// Copies `size` bytes, a multiple of 16, from 16-aligned `from` with
/// streaming loads.
#[target_feature(enable = "sse4.1")]
unsafe fn stream_copy(from: *const u8, to: *mut u8, size: usize) {
    use std::arch::x86_64::{__m128i, _mm_mfence, _mm_storeu_si128, _mm_stream_load_si128};
    _mm_mfence();
    for i in (0..size).step_by(16) {
        unsafe { _mm_storeu_si128(to.add(i).cast(), _mm_stream_load_si128(from.add(i).cast::<__m128i>())) };
    }
}

/// For the test harness: compares the first 100 000 streaming reads with plain
/// ones of the same bytes and logs how many differed.
#[cfg(feature = "autotest")]
fn check_mapped_read(streamed: &Matrices, at: usize) {
    static CHECKED: AtomicU32 = AtomicU32::new(0);
    static DIFFERED: AtomicU32 = AtomicU32::new(0);
    let checked = CHECKED.fetch_add(1, Relaxed);
    if checked >= 100_000 {
        return;
    }
    let plain = unsafe { read::<Matrices>(at) };
    if plain.map(f32::to_bits) != streamed.map(f32::to_bits) {
        DIFFERED.fetch_add(1, Relaxed);
    }
    if checked == 99_999 {
        log(&format!("rt: streaming constant reads checked: {} of 100000 differed from plain reads", DIFFERED.load(Relaxed)));
    }
}

/// Kinds of vertex shader: a model that only its world matrix places, one
/// the scene skips, a skinned model, one that draws water, a static model of
/// the [`LEAFY_FAMILIES`], and the two grass shaders the scene takes: `45_vv`
/// and `45r_vv`, which casts no shadow when a group object draws with it.
const STATIC: u8 = 1;
const SKIPPED: u8 = 2;
const SKINNED: u8 = 3;
const WATER: u8 = 4;
const LEAFY: u8 = 5;
const FOLIAGE: u8 = 6;
const FOLIAGE_UNLIT: u8 = 7;

/// The kind of the bound vertex shader. Logs each shader the first time it is
/// seen.
unsafe fn shader_kind(r: usize) -> u8 {
    let index = unsafe { read::<i32>(r + 0x1ec8) };
    let Some(seen) = usize::try_from(index).ok().and_then(|i| SHADERS.get(i)) else { return SKIPPED };
    let kind = seen.load(Relaxed);
    if kind != 0 {
        return kind;
    }
    let name = unsafe { shader_name(r, index as usize) };
    let digits = &name[..name.iter().take_while(|c| c.is_ascii_digit()).count()];
    let variant = &name[digits.len()..];
    let kind = if digits == FOLIAGE_FAMILY {
        if variant.starts_with(b"_") {
            FOLIAGE
        } else if variant.starts_with(b"r_") {
            FOLIAGE_UNLIT
        } else {
            SKIPPED
        }
    } else if LEAFY_FAMILIES.contains(&digits) && (variant.starts_with(b"_") || variant.starts_with(b"r_")) {
        LEAFY
    } else if STATIC_FAMILIES.contains(&digits) {
        STATIC
    } else if SKINNED_FAMILIES.contains(&digits) {
        SKINNED
    } else if water::FAMILIES.contains(&digits) {
        WATER
    } else {
        SKIPPED
    };
    seen.store(kind, Relaxed);
    let end = name.iter().position(|&c| c == 0).unwrap_or(name.len());
    let label = match kind {
        STATIC => "traced",
        SKINNED => "skinned",
        WATER => "water",
        LEAFY => "traced, its cut-outs as leaves",
        FOLIAGE => "traced as leaves, group objects too",
        FOLIAGE_UNLIT => "traced as leaves",
        _ => "skipped",
    };
    log(&format!("rt: vertex shader {} {label}", String::from_utf8_lossy(&name[..end])));
    kind
}

/// The file name of the vertex shader at `index` of the game's shader table.
unsafe fn shader_name(r: usize, index: usize) -> [u8; 0x20] {
    unsafe { read::<[u8; 0x20]>(read::<usize>(read::<usize>(r + 0x4098)) + index * 0x48) }
}

/// The texture at pixel shader slot 0, the colour texture whose alpha the
/// model pixel shaders test and blend by, and the alpha below which its
/// texels count as see-through: one half for a draw that blends, which
/// mostly shows what is behind such texels, and the low alpha-test
/// reference, 15/255, for one that does not, which discards them. None when
/// the texture's format has no alpha.
///
/// # How it was found
///
/// Every model pixel shader samples its colour texture at slot 0 and discards
/// the pixel when that alpha times the vertex alpha is below `altest`, the
/// first float of its cb0 (DXBC of the `usershd` pixel shaders: `mad` of
/// `t0.w` and `v.w` minus `cb0[0].x`, `lt`, `discard_nz`). `altest` is never
/// zero for models: `Mesh_ApplyMaterialRenderState` (0x14002d020) turns the
/// alpha test on for every material, `Gfx_SetRenderState(R, 2, 1, ref)`, with
/// a reference of 15 or 240 of 255 (`R+0x644c0` / `R+0x644c4`, set in
/// `C3DBase_InitDrawThread` 0x140023350) by the material's param 3, and
/// `Mesh_BuildDrawConstants` (0x1403040b0) writes it as `ref / 255`. So the
/// shader and its constants cannot tell a cut-out card from a solid wall; only
/// the texture's alpha can. The same material code picks alpha blending
/// (`SRC_ALPHA`, `INV_SRC_ALPHA`) unless the material is marked opaque and
/// none of its textures has alpha (`Mesh_BindMaterialTextures` 0x14002fac0
/// through `TexMgr_WaitSlotHasAlpha` 0x1403729a0), in which case blending is
/// off and alpha only tests against the low reference.
pub(super) unsafe fn colour_texture(context: &ID3D11DeviceContext1) -> Option<(ID3D11Texture2D, f32)> {
    unsafe {
        let mut blend = None;
        context.OMGetBlendState(Some(&mut blend), None, None);
        let blends = blend.is_some_and(|b| {
            let mut desc = D3D11_BLEND_DESC::default();
            b.GetDesc(&mut desc);
            desc.RenderTarget[0].BlendEnable.as_bool()
        });
        let reference = if blends { 0.5 } else { 15.0 / 255.0 };
        let mut views = [None];
        context.PSGetShaderResources(0, Some(&mut views));
        let [Some(view)] = views else { return None };
        let mut desc = D3D11_SHADER_RESOURCE_VIEW_DESC::default();
        view.GetDesc(&mut desc);
        if [DXGI_FORMAT_B8G8R8X8_UNORM, DXGI_FORMAT_B8G8R8X8_UNORM_SRGB].contains(&desc.Format) {
            return None;
        }
        Some((view.GetResource().ok()?.cast().ok()?, reference))
    }
}

/// Notes a draw's mesh and matrices if it is a model the view shows.
pub(super) unsafe fn capture(r: usize, entry: usize) {
    REPLAYED.store(true, Relaxed);
    unsafe {
        let p = read::<usize>(entry + 8);
        let [indices, primitive, stride, offset] = read::<[u32; 4]>(p);
        let (ib, vb) = (read::<usize>(p + 0x10), read::<usize>(p + 0x18));
        let (stream, instances) = (read::<usize>(r + 0x648f0), read::<i32>(r + 0x648fc));
        let instanced = stream != 0 && read::<u32>(r + 0x648f8) != 0 && instances >= 1;
        if primitive & 0xff != 0 || offset != 0 || indices < 3 || stride < 12 || vb == 0 || ib == 0 {
            return;
        }
        let kind = shader_kind(r);
        let is_water = kind == WATER && water::reflecting();
        let skinned = kind == SKINNED;
        // The grass shaders always draw with a stream: a map node with the
        // one-instance identity stream, a group object with its own.
        let foliage = kind == FOLIAGE || kind == FOLIAGE_UNLIT;
        let identity = grass_shadows::identity_buffer();
        let grouped = instanced && stream != identity;
        if instanced != foliage || foliage && (identity == 0 || stride != LEAFY_STRIDE || grouped && (kind != FOLIAGE || !groups_traced())) {
            return;
        }
        let leafy = (kind == LEAFY || foliage) && stride == LEAFY_STRIDE;
        if kind != STATIC && kind != LEAFY && !foliage && !skinned && !is_water {
            return;
        }
        // Static surfaces whose texture coordinates scroll, the "u" variants
        // of a family: the backdrop's (family 32's) are its sea, kept apart
        // from the scene for the water pass; the map's that write no depth,
        // as its sea's planes do, go to the water pass too, which mirrors in
        // those that continue its water.
        let name = (kind == STATIC && water::reflecting() && (water::in_backdrop() || water::wants_sea()))
            .then(|| shader_name(r, read::<i32>(r + 0x1ec8) as usize));
        let scrolls = name.is_some_and(|n| n.iter().find(|c| !c.is_ascii_digit()) == Some(&b'u'));
        let far = water::in_backdrop() && name.is_some_and(|n| n.starts_with(b"32u"));
        let mut sea = false;
        let raw = read::<usize>(r + 0x1cd8) as *mut c_void;
        let Some(context) = ID3D11DeviceContext1::from_raw_borrowed(&raw) else { return };
        let mut views = [None, None];
        context.OMGetRenderTargets(Some(&mut views), None);
        // Only the main pass binds two targets, the scene colour and normals;
        // the backdrop, drawn before it, binds the colour alone.
        let [Some(colour), normals] = &views else { return };
        if normals.is_none() && !far {
            return;
        }
        // See-through surfaces write no depth, and block no light; water
        // goes to a scene of its own whatever its depth and cull state.
        let mut state = None;
        context.OMGetDepthStencilState(Some(&mut state), None);
        if let Some(state) = state {
            let mut desc = D3D11_DEPTH_STENCIL_DESC::default();
            state.GetDesc(&mut desc);
            if desc.DepthWriteMask == D3D11_DEPTH_WRITE_MASK_ZERO && !is_water {
                sea = scrolls && !water::in_backdrop();
                if !sea {
                    return;
                }
            }
        }
        // Two-sided draws, such as leaf cards, are cut out by their textures:
        // those of the leafy shaders are in the scene only as leaves, the rest
        // not at all. Skinned ones are a character's cloth and some of its
        // skin (4 of a party of three's 31 draws), solid like the rest of it;
        // left out, the occlusion would not hold those parts.
        let (mut front_ccw, mut two_sided) = (false, false);
        let mut leaf_only = foliage;
        if let Ok(raster) = context.RSGetState() {
            let mut desc = D3D11_RASTERIZER_DESC::default();
            raster.GetDesc(&mut desc);
            two_sided = desc.CullMode == D3D11_CULL_NONE;
            if two_sided && !is_water && !skinned && !sea {
                if !leafy {
                    return;
                }
                leaf_only = true;
            }
            front_ccw = desc.FrontCounterClockwise.as_bool();
        }
        if leaf_only && !leaves_traced() {
            return;
        }
        if !far && (SCENE_VIEW.get() != colour.as_raw() as usize || SCENE.with(|s| s.borrow().is_none())) {
            SCENE_VIEW.set(colour.as_raw() as usize);
            let target = colour.GetResource().ok().and_then(|r| r.cast().ok());
            SCENE.with(|s| *s.borrow_mut() = target);
        }
        let bones = if skinned {
            if !skin::on() {
                return;
            }
            if stride != skin::STRIDE {
                static LOGGED: AtomicBool = AtomicBool::new(false);
                if !LOGGED.swap(true, Relaxed) {
                    log(&format!("rt: a skinned draw with a {stride}-byte vertex is skipped"));
                }
                skin::skip();
                return;
            }
            let (mut buffer, mut first) = (None, 0u32);
            context.VSGetConstantBuffers1(1, 1, Some(&mut buffer), Some(&mut first), None);
            let Some(bones) = buffer.and_then(|b| skin::palette(b.as_raw() as usize, first)) else {
                skin::skip();
                return;
            };
            Some(bones)
        } else {
            None
        };
        let (mut buffer, mut first) = (None, 0u32);
        context.VSGetConstantBuffers1(0, 1, Some(&mut buffer), Some(&mut first), None);
        let Some(buffer) = buffer else { return };
        let Some(matrices) = lock(&CONSTANTS).get(&(buffer.as_raw() as usize, first)).copied() else { return };
        if vanishing(&matrices[..16]) {
            return;
        }
        let group = if grouped {
            let Some(group) = group_worlds(stream, instances as usize, &matrices[..16]) else { return };
            Some(group)
        } else {
            None
        };
        let (vb, ib) = (vb as *mut c_void, ib as *mut c_void);
        let (Some(vb), Some(ib)) = (ID3D11Buffer::from_raw_borrowed(&vb), ID3D11Buffer::from_raw_borrowed(&ib)) else { return };
        // A skinned draw's texture alpha is not measured: every one blends, and
        // a share over the whole texture says nothing of the texels it uses.
        let texture = if skinned || is_water || far || sea { None } else { colour_texture(context) };
        let draw = Draw { vb: vb.clone(), ib: ib.clone(), indices, stride, matrices, texture, leafy, leaf: None, leaf_only, foliage, group, bones, front_ccw, two_sided };
        if far {
            return water::push_far(draw, context, colour);
        }
        if is_water || sea {
            return water::push(draw, context, colour, sea);
        }
        DRAWS.with(|d| {
            let mut draws = d.borrow_mut();
            // Without HBAO passes (menus) nothing takes the draws.
            if draws.len() >= MAX_INSTANCES as usize {
                draws.clear();
            }
            draws.push(draw);
        });
    }
}

/// Copies the instance records the game writes into an instance stream's
/// buffer, `GpuBuffer_UpdateHolder`'s arguments in `ctx`: RDX the holder,
/// whose first field is the buffer and whose int at +8 must be positive for
/// the game to write, R8 the records and R9 their size.
pub(super) unsafe fn record_group(ctx: &Context) {
    let holder = ctx.rdx as usize;
    let (buffer, size) = (unsafe { read::<usize>(holder) }, ctx.r9 as u32 as usize);
    if !leaves_traced() || buffer == 0 || unsafe { read::<i32>(holder + 8) } <= 0 || size == 0 || !size.is_multiple_of(GROUP_RECORD) {
        return;
    }
    let records = unsafe { std::slice::from_raw_parts(ctx.r8 as *const u8, size) };
    let mut groups = lock(&GROUPS);
    let kept = groups.entry(buffer).or_default();
    kept.clear();
    kept.extend_from_slice(records);
}

/// The world matrices of the first `count` instances in the stream buffer
/// `stream`, each its record's placement times the draw's `world`; without
/// those whose alpha, which fades an instance out with distance, is under a
/// half. None if the buffer's records were not seen or none is left.
fn group_worlds(stream: usize, count: usize, world: &[f32]) -> Option<Vec<[f32; 16]>> {
    let groups = lock(&GROUPS);
    let records = groups.get(&stream)?.get(..count * GROUP_RECORD)?;
    let worlds: Vec<[f32; 16]> = records
        .chunks_exact(GROUP_RECORD)
        .filter_map(|record| {
            let f: [f32; 13] = std::array::from_fn(|i| f32::from_le_bytes(record[i * 4..i * 4 + 4].try_into().unwrap()));
            // Row i of the placement is component i of the three columns.
            let placed: [f32; 16] = std::array::from_fn(|i| if i % 4 == 3 { if i == 15 { 1.0 } else { 0.0 } } else { f[i % 4 * 4 + i / 4] });
            (f[12] >= 0.5).then(|| std::array::from_fn(|i| (0..4).map(|k| placed[i / 4 * 4 + k] * world[k * 4 + i % 4]).sum()))
        })
        .collect();
    (!worlds.is_empty()).then_some(worlds)
}

/// What a traced frame draws.
enum Pass {
    /// The debug view: one ray per pixel from the eye, with HBAO+'s
    /// projection, into an image of the scene colour's size, which a Vulkan
    /// blit then writes over the scene colour after HBAO+, converting it to
    /// the scene's format, so the late effects, post-processing and HUD still
    /// draw on top.
    View,
    /// Ambient occlusion from the `depth` texture, multiplied into the target
    /// in place of HBAO+'s, with HBAO+'s `strength`, by the share of the
    /// colour the fog leaves, from the `normals` target.
    ///
    /// # How it was found
    ///
    /// The skinned vertex shaders write the view-space vertex normal for the
    /// pixel shaders: in `15b_vv`, TEXCOORD3 is the skinned normal turned by
    /// the world matrix (cb0 rows 0-2), normalized, turned by the view matrix
    /// (rows 4-6), normalized again. The view rows are the ones that take the
    /// world position to the point the projection (rows 8-11) places, so the
    /// normal is in the space the depth buffer's points are rebuilt in. The
    /// character pixel shaders (`15_p`, `17_p`, `166_p`, `00_p`, `32_p`) write
    /// it to the normals target as `(N.xy * 0.5 + 0.5, ..., 1)` where `zwrite`
    /// is above 0, and `(N * 0.5 + 0.5, 1)` where it is 8. Characters are
    /// coarse meshes that those normals shade smooth. In the harness, a
    /// character stood by a wall, barrels and a ship's deck. Traced over the
    /// hit triangle's normal, the occlusion showed each triangle of the arms,
    /// legs and face as a flat patch. Traced over the drawn normal, it showed
    /// smooth gradients with the same mean darkening.
    ///
    /// The frame is bound by the GPU with the occlusion on (the GPU's frame
    /// time is the frame time), and the occlusion's trace is the largest part
    /// of the traced work. Timed with GPU timestamps at 7680x2160, the
    /// occlusion at 3840x1080, in a field with rocks, trees and a river: the
    /// trace takes 1.87 ms, 0.05 ms of it without any ray, 0.33 ms for the
    /// eye's ray and 1.50 ms for the four occlusion rays; with two occlusion
    /// rays it takes 1.12 ms, with one 0.75 ms. So each ray a pixel casts
    /// costs about 0.37 ms a frame, and the number of rays is what the trace's
    /// time follows: a top level built for a fast build instead of a fast
    /// trace makes the trace slower (1.88 to 2.39 ms), and leaving the undrawn
    /// instances out of it saves 0.01 ms. One ray where a point's average is
    /// merely old doubles the flicker in creases, and an average over more
    /// frames darkens whatever sways.
    ///
    /// # Why it works
    ///
    /// HBAO+ does not run, unless the debug switch on Delete keeps it for the
    /// points the traced scene does not hold: then a Vulkan submission of its
    /// own first copies the target's colour, and HBAO+ darkens the target as
    /// usual.
    ///
    /// At half resolution the occlusion rebuilds each pixel's view-space point
    /// from the depth buffer and the same projection, and looks for the traced
    /// surface there, along the eye's ray within 1 cm plus 0.3% of the
    /// distance of the point: nearer, the scene holds back faces and
    /// near-clipped parts the depth buffer never got, and the depth buffer
    /// holds plants the scene leaves out, whose points a hand above the ground
    /// are not the ground's (rays cast from them would start in the air, hit
    /// the ground at once and darken a ring round every plant). In the harness
    /// the points of the surfaces the scene holds lay within 2 mm plus 0.05%
    /// of the distance of them. A held point is shaded from the ray's hit,
    /// with the hit triangle's normal, or on a skinned mesh with the normal
    /// the game drew there, read from the normals target's red and green, so a
    /// character shades smooth as it is drawn. Of the two z that complete that
    /// normal, it takes the one pointing away from the eye along the view axis
    /// where that normal faces the eye's ray and the hit triangle's normal
    /// points away too, else the one toward the eye: off the middle of a wide
    /// view, a surface that faces the eye's ray can have its normal point away
    /// along the axis.
    ///
    /// Each point casts four short rays weighted by their nearest hit's
    /// distance, each 4x4 block of pixels covering 64 directions, which turn
    /// each frame. A point casts fewer of the four where the last frame's
    /// average at it, found as the filter pass finds it, holds eight frames or
    /// more, has no skinned mesh near and is open: one ray from 0.98 open and
    /// two from 0.92, the next of the four each frame. Rays seldom hit there,
    /// so one ray's answer differs little from four rays' mean, and the same
    /// average over the block's sixteen pixels and 32 frames settles on the
    /// same value; a crease, a point near a character and a point new to the
    /// view cast all four.
    ///
    /// A filter pass averages each block over the pixels at its depth and
    /// blends that into the last frame's average at the same point, found
    /// through both frames' view and projection matrices and read from the
    /// four nearest pixels at its depth, keeping at most four frames where a
    /// point or ray of the block meets a skinned mesh (its instance's custom
    /// index bit), so a moving character leaves no trail. The skinned instance
    /// has its own instance mask bit, and the rays from a point the eye's ray
    /// finds on it trace only the static instances, so a character is darkened
    /// by the world but not by its own limbs, its hair cards (traced as whole
    /// quads) or another character. The occlusion's rays, its eye's ray
    /// included, pass the leaves ([`cutout`]). HBAO+ sees only the depth
    /// buffer, so it has no occluder the eye does not see; the rays find those
    /// in the traced scene.
    ///
    /// At full resolution the target's colour times the open share, with
    /// HBAO+'s scale and power, is blitted back over the target, so the passes
    /// after it see it as they saw HBAO+'s. The colour is already fogged, so
    /// the darkening is scaled by the share of it the fog leaves, which
    /// [`fog_into_normals`] has the pixel shaders write into the normals
    /// target (a pixel whose shader writes none there takes the whole
    /// darkening); that takes the place of HBAO+'s depth threshold
    /// ([`occlusion`]). With HBAO+ kept, the copied colour times the open
    /// share is mixed with the colour HBAO+ darkened by the share of the four
    /// nearest points at the pixel's depth that the traced scene holds.
    Occlusion { depth: ID3D11Texture2D, normals: ID3D11Texture2D, strength: f32 },
    /// The scene alone, for the shadow mask and the water reflections; HBAO+
    /// runs as the game runs it.
    // shortcut: with the shadows alone, still allocates the two full-size colour images of the other passes (about 130 MB at 7680x2160); skip them if memory matters.
    Scene,
}

/// HBAO+'s inputs in its command's payload: the depth texture, the normals
/// target, the target it multiplies its occlusion into, and its strength.
///
/// # How it was found
///
/// Command 0x14 (`Cmd14_HBAO`, 0x1400175e0) runs HBAO+ once the main pass is
/// drawn; ray tracing detours it ([`super::detour_hbao`]) and traces from that
/// detour through [`around_hbao`]. Its payload holds the views of the depth
/// texture (+0), the normals target (+8) and the target HBAO+ multiplies its
/// occlusion into (+0x10; the game's leftover F7 debug key makes it
/// overwrite), the frame's projection at +0x18 (row-major), which it copies
/// into HBAO+'s depth input, the occlusion scale (+0x98) and a view depth
/// (+0x9c). `Post_HbaoPlus` (0x140282720) records the projection from the
/// scene's +0x1e18 and gives HBAO+ an identity world-to-view matrix (+0x58),
/// as the normals are in view space; it takes the scale from the area's
/// occlusion strength, and the depth from the area's active fog sets, the
/// least of their distances, or 2000 where none is active. `Cmd14_HBAO` sets a
/// radius of 2.0, at one meter per view-space unit, and a power of 1.5. With
/// the depth below 1000 (84 in the field) it turns on HBAO+'s depth threshold
/// at that depth with a sharpness of 1.0 (the `DepthThreshold` of
/// `GFSDK_SSAO_Parameters`: enable 1, the depth, 1.0; otherwise disabled).
/// HBAO+'s threshold pixel shaders then scale the occlusion by (1 - z / depth)
/// times the sharpness, clamped to 0..1 (`mad`, `mul_sat`, `dp2`, `add_sat` at
/// the end of their DXBC in `GFSDK_SSAO_D3D11.win64.dll`): by 1 - z / 84 in
/// the field, 0.88 at 10 m, a half at 42 m and nothing from 84 m.
///
/// # Why it works
///
/// The traced occlusion takes the scale but not that depth: in its place, the
/// composite scales the darkening by the share of the colour the fog leaves
/// ([`Pass::Occlusion`]), as the colour it darkens is already fogged.
unsafe fn occlusion(payload: usize) -> Option<(ID3D11Texture2D, Pass)> {
    let [depth, normals, target] = unsafe { read::<[usize; 3]>(payload) }.map(|p| p as *mut c_void);
    let depth = unsafe { ID3D11ShaderResourceView::from_raw_borrowed(&depth) }?;
    let normals = unsafe { ID3D11ShaderResourceView::from_raw_borrowed(&normals) }?;
    let target = unsafe { ID3D11RenderTargetView::from_raw_borrowed(&target) }?;
    let depth = unsafe { depth.GetResource() }.ok()?.cast().ok()?;
    let normals = unsafe { normals.GetResource() }.ok()?.cast().ok()?;
    let target = unsafe { target.GetResource() }.ok()?.cast().ok()?;
    let strength = unsafe { read::<f32>(payload + 0x98) };
    #[cfg(feature = "autotest")]
    LAST_MAX_DEPTH.store(unsafe { read::<u32>(payload + 0x9c) }, Relaxed);
    Some((target, Pass::Occlusion { depth, normals, strength }))
}

/// Runs `pass`, the game's HBAO pass for command `entry`, with ray tracing:
/// with the debug view on, the frame's model draws are traced over the scene
/// colour after it; with ray-traced occlusion on, that occlusion replaces it.
/// With only the sun shadows or the water reflections on, the scene is built
/// for them and `pass` runs as the game runs it. A command 0x14 that is one of
/// the water pass's markers runs that pass instead. Ray tracing's detour of
/// `Cmd14_HBAO` ([`super::detour_hbao`]) calls this around the original. While
/// anything traces, the command is recorded whatever the game's Ambient
/// Occlusion option and the area's occlusion strength
/// ([`follow_switches_over_ao_option`]), so `pass` runs only while that option
/// is HBAO+ and the strength is above 0, and the occlusion is traced only
/// while the strength is above 0.
///
/// The scene is built from the model draws recorded since the last HBAO
/// command. Those the late passes drew after it carry the view of the frame
/// before, not the one most of the frame's draws share ([`shared_view`]): of
/// them the static draws go into the scene and the skinned ones are left
/// out. In the first traced frame after a map change the static ones are
/// left out too.
///
/// # How it was found
///
/// The warp crystal at Nostalgia Cape (two draws, of 504 and 204 indices) and
/// three leaf draws there are drawn only in the late passes. With every draw
/// recorded with another view left out, they left the scene on each frame
/// the camera moved and came back when it stood still, and the crystal's
/// occlusion on the ground went and came with them: over a few slow pans 86
/// instances dropped as undrawn were drawn again at the same pose, 79 of
/// them within 120 frames.
///
/// # Why it works
///
/// A static draw lies where its world matrix puts it whichever camera
/// recorded it, so the late passes' static draws are in the scene with the
/// camera moving as they are with it still. A skinned draw recorded with
/// another view holds the pose of the frame before. The recorded draws wait
/// for the next HBAO command, and a map's load runs none, so the late
/// passes' draws of a map's last frame are still there in the first frame
/// of the next map, where they would stand at the old map's poses; while
/// [`MAP_CHANGED`] is set, which [`Tracer::keep`] clears later in the same
/// frame, only the draws recorded with the frame's own view are the new
/// map's.
pub fn around_hbao(renderer: usize, entry: usize, pass: impl FnOnce() -> usize) -> usize {
    if water::is_marker(entry) {
        water::run_marker(entry);
        return 0;
    }
    if !CAPTURING.load(Relaxed) {
        return pass();
    }
    let payload = unsafe { read::<usize>(entry + 8) };
    let occluded = !(unsafe { read::<f32>(payload + 0x98) } <= 0.0);
    let pass = move || if AO_OPTION.load(Relaxed) == 2 && occluded { pass() } else { 0 };
    static FRAMES: AtomicU32 = AtomicU32::new(0);
    let frame = FRAMES.fetch_add(1, Relaxed);
    skin::next_frame();
    poll_keys();
    shadow::after_main_pass(renderer);
    let scene = SCENE.with(|s| s.borrow_mut().take());
    let work = if VIEW.load(Relaxed) {
        scene.map(|target| (target, Pass::View))
    } else if AO.load(Relaxed) && occluded {
        unsafe { occlusion(payload) }
    } else if shadow::on() || water::reflecting() {
        scene.map(|target| (target, Pass::Scene))
    } else {
        None
    };
    let Some((target, work)) = work else {
        // Untraced, the captured draws, the kept instances and the cached
        // meshes would hold buffers the game frees.
        DRAWS.with(|d| d.borrow_mut().clear());
        TRACER.with(|slot| {
            if let Some(tracer) = slot.borrow_mut().as_mut()
                && tracer.wait().is_ok()
            {
                tracer.kept.clear();
                tracer.skins.release();
                let dead = tracer.dead.len();
                tracer.evict_freed();
                tracer.dead_untraced |= tracer.dead.len() > dead;
            }
        });
        return pass();
    };
    let projection = unsafe { read::<[f32; 16]>(payload + 0x18) };
    let mut pass = Some(pass);
    let mut result = 0;
    if matches!(work, Pass::View | Pass::Scene) {
        result = pass.take().map_or(0, |pass| pass());
    }
    let mut draws = DRAWS.with(|d| std::mem::take(&mut *d.borrow_mut()));
    // The next frame records about as many, so its list grows once, not from empty.
    DRAWS.with(|d| d.borrow_mut().reserve(draws.len()));
    // Draws after the last HBAO pass, in the late passes, were recorded with
    // the camera of the frame before. A static one lies where its world
    // matrix puts it whichever camera recorded it, unless the map changed
    // since; a skinned one holds the pose of the frame before and is left
    // out.
    #[cfg(feature = "autotest")]
    let total = draws.len();
    let view = shared_view(&draws);
    #[cfg(feature = "autotest")]
    if let Some(view) = view {
        let fixed = |d: &&Draw| !d.foliage && d.bones.is_none() && d.group.is_none();
        let on_time: std::collections::HashSet<Instance> = draws.iter().filter(fixed).filter(|d| d.matrices[16..32] == view).map(Draw::instance).collect();
        let late: Vec<&Draw> = draws.iter().filter(fixed).filter(|d| d.matrices[16..32] != view).collect();
        let only: Vec<&&Draw> = late.iter().filter(|d| !on_time.contains(&d.instance())).collect();
        LAST_LATE[0].store(late.len() as u32, Relaxed);
        LAST_LATE[1].store(only.len() as u32, Relaxed);
        if !only.is_empty() && TEST_LOG_LATE.swap(false, Relaxed) {
            for d in only.iter().take(24) {
                log(&format!("rt: late-only static draw: {} indices, stride {}, at {:?}, leaf only {}, texture {}", d.indices, d.stride, &d.matrices[12..15], d.leaf_only, d.texture.is_some()));
            }
        }
    }
    let same_map = !MAP_CHANGED.load(Relaxed);
    if let Some(view) = view {
        draws.retain(|d| (same_map && d.bones.is_none()) || d.matrices[16..32] == view);
    }
    #[cfg(feature = "autotest")]
    LAST_DROPPED.store((total - draws.len()) as u32, Relaxed);
    TRACER.with(|slot| {
        let mut slot = slot.borrow_mut();
        let traced = (|| -> Res<()> {
            let interop = INTEROP.get().ok_or_else(|| "no DXVK interop".to_string())?;
            if slot.is_none() {
                *slot = Some(Tracer::new(interop)?);
            }
            let tracer = slot.as_mut().unwrap();
            // The CPU time of the frame's tracing, past the tracer's creation and without HBAO+.
            let (started, mut hbao_time) = (Instant::now(), Duration::ZERO);
            // Draws cut out by their textures, such as grass clumps, are left
            // out, as their whole quads would occlude, or become leaves; draws
            // whose texture is not measured yet, which this frame measures,
            // are left out.
            tracer.wait()?;
            tracer.cutouts.classify(&tracer.device, &mut draws);
            #[cfg(feature = "autotest")]
            LAST_CUT_OUT.store(tracer.cutouts.left_out, Relaxed);
            // HBAO+ still darkens the target, for the points the traced scene
            // does not hold; the colour before it is kept for those it does.
            if let (Pass::Occlusion { .. }, true, Some(hbao)) = (&work, HBAO_KEPT.load(Relaxed), pass.take()) {
                tracer.save_colour(interop, &target)?;
                let hbao_started = Instant::now();
                result = hbao();
                hbao_time = hbao_started.elapsed();
            }
            tracer.frame(interop, frame, draws, view, &projection, &target, &work)?;
            if let Some(timing) = &mut tracer.timing {
                timing.cpu(started.elapsed().saturating_sub(hbao_time));
            }
            Ok(())
        })();
        if let Err(e) = traced {
            log_error(&format!("rt: ray tracing off: {e}"));
            VIEW.store(false, Relaxed);
            AO.store(false, Relaxed);
            shadow::off();
            water::REFLECT.store(false, Relaxed);
            if let (Some(tracer), Some(interop)) = (slot.take(), INTEROP.get()) {
                tracer.shut(interop);
            }
        }
    });
    result
}

/// DXVK's Vulkan buffer and offset behind a D3D11 buffer.
pub(super) unsafe fn vulkan_buffer(buffer: &ID3D11Buffer) -> Option<(vk::Buffer, u64)> {
    let interop = buffer.cast::<IDXGIVkInteropBuffer>().ok()?;
    let (mut address, mut handle, mut offset, mut info) = (0, vk::Buffer::null(), 0, vk::BufferCreateInfo::default());
    let got = unsafe { interop.get_vulkan_buffer_info(&mut address, &mut handle, &mut offset, &mut info) };
    got.is_ok().then_some((handle, offset))
}

/// `a * b` for 4x4 row-major matrices.
pub(super) fn multiply(a: &[f64; 16], b: &[f64; 16]) -> [f64; 16] {
    std::array::from_fn(|i| (0..4).map(|k| a[i / 4 * 4 + k] * b[k * 4 + i % 4]).sum())
}

/// The inverse of a 4x4 row-major matrix, by Gauss-Jordan elimination.
pub(super) fn invert(m: &[f64; 16]) -> Option<[f64; 16]> {
    let mut a = *m;
    let mut inverse: [f64; 16] = std::array::from_fn(|i| if i % 5 == 0 { 1.0 } else { 0.0 });
    for col in 0..4 {
        let pivot = (col..4).max_by(|&x, &y| a[x * 4 + col].abs().total_cmp(&a[y * 4 + col].abs()))?;
        if a[pivot * 4 + col].abs() < 1e-12 {
            return None;
        }
        for k in 0..4 {
            a.swap(col * 4 + k, pivot * 4 + k);
            inverse.swap(col * 4 + k, pivot * 4 + k);
        }
        let scale = 1.0 / a[col * 4 + col];
        for k in 0..4 {
            a[col * 4 + k] *= scale;
            inverse[col * 4 + k] *= scale;
        }
        for row in (0..4).filter(|&row| row != col) {
            let f = a[row * 4 + col];
            for k in 0..4 {
                a[row * 4 + k] -= f * a[col * 4 + k];
                inverse[row * 4 + k] -= f * inverse[col * 4 + k];
            }
        }
    }
    Some(inverse)
}

/// Whether a box, its least and greatest corners in model space, lies wholly
/// outside the view frustum of `to_clip`, the row-vector matrix from model
/// space to D3D clip space: all its corners beyond one of the six planes.
///
/// # How it was found
///
/// In the Castaway Village rest cave the rock round the exit arch carried
/// black straight-edged wedges that the debug key for the occlusion removed
/// and the harness's switch that leaves the undrawn instances out removed
/// too (237 of 1169 instances there). The cave is a node group of the
/// village's own map: the entry script hides the outdoor group and shows the
/// cave's, with no map change and no camera jump, so the outdoor terrain
/// stayed in the scene, crossing the cave's walls. Those pieces are large and
/// lay across the view's edge, never wholly inside it.
///
/// # Why it works
///
/// The game's frustum test is the looser one, so a mesh it culls for the
/// view is always outside here and stays. `Node_CullCallback` (0x1401c1100,
/// `ys8.exe+0x1c1100`) rejects a node whose bounding sphere lies wholly
/// beyond one of six planes: the near plane at half the camera's near
/// distance, the far plane at 1.1 times its far distance, and the four side
/// planes (`Camera_SelectActive` 0x140208e20 sets them). The sphere is
/// centred on the box of the node's vertices with half the box's diagonal as
/// its radius (`Node_ComputeBoundsFromPacks` 0x140391e80), times the node
/// matrix's largest scale (`Node_Draw` 0x14037d060), so it holds the box of
/// each of the node's meshes. The test has no term for distance or level of
/// detail. A mesh whose box is not wholly outside and that the frame did not
/// draw is therefore one the game hides or has freed: by a script's node
/// group, by the callback's visibility boxes, or by `Node_Draw`'s group
/// fade (the node's +0x10e at 0). The callback's cover clipping
/// (`Map_IsMeshBGClipped` 0x1402a3bb0) hides none of the map's meshes: the
/// callback calls it only while bit 0x100 of the scene's flag word
/// (GameMain+0x1dd50) is set, and `Game_Draw3DPass` sets that bit
/// (0x14028e91c) only round the backdrop's `Map_DrawModels(GameMain, 1)`,
/// clearing it after (0x14028e960). A box outside the frustum past a corner,
/// beyond no single plane, reads as in view and is dropped until the game
/// draws it again; the game's sphere test reads such a node as in view
/// too, and draws it.
pub(super) fn outside(bounds: &[f32; 6], to_clip: &[f64; 16]) -> bool {
    let corners: [[f64; 4]; 8] = std::array::from_fn(|corner| {
        let p: [f64; 3] = std::array::from_fn(|axis| f64::from(bounds[axis + 3 * (corner >> axis & 1)]));
        std::array::from_fn(|j| p[0] * to_clip[j] + p[1] * to_clip[4 + j] + p[2] * to_clip[8 + j] + to_clip[12 + j])
    });
    let planes: [fn(&[f64; 4]) -> bool; 6] =
        [|c| c[0] < -c[3], |c| c[0] > c[3], |c| c[1] < -c[3], |c| c[1] > c[3], |c| c[2] < 0.0, |c| c[2] > c[3]];
    planes.iter().any(|beyond| corners.iter().all(beyond))
}

/// Whether a mesh placed by `world`, with model-space `bounds`, has its origin
/// within half the box's world-space diagonal of `at`: a pose that close to
/// one the game drew this frame and not the frame before is the same object
/// moved there.
pub(super) fn near(bounds: &[f32; 6], world: &[f64; 16], at: &[f64; 3]) -> bool {
    let diagonal: [f64; 3] = std::array::from_fn(|j| (0..3).map(|i| f64::from(bounds[i + 3] - bounds[i]) * world[4 * i + j]).sum());
    let distance: f64 = (0..3).map(|i| (world[12 + i] - at[i]).powi(2)).sum();
    distance < diagonal.iter().map(|d| d * d).sum::<f64>() / 4.0
}

/// Whether `world` scales its mesh to nothing: by under a millionth along
/// each axis, going by its determinant.
///
/// # How it was found
///
/// With the camera still, the harness's count of instances kept undrawn rose
/// by some 150 at a time, to over a thousand in a minute, all of one mesh:
/// 192 triangles, 2.5 m long and a hand wide, drawn every frame at the hand
/// of a party member standing across the screen's edge, with the axes of its
/// world matrix 9.5e-13 long. The game hides it by scaling it to 1e-12.
///
/// # Why it works
///
/// A mesh that small has no surface a ray could hit. Kept, it also has no
/// size by which [`near`] could tell an earlier pose of it as the same
/// object moved, so while its point lay outside the view every frame's pose
/// would stay in the scene.
pub(super) fn vanishing(world: &[f32]) -> bool {
    volume(world).abs() < 1e-18
}

/// The determinant of a 4x4 row-major matrix's upper 3x3: how it scales a
/// volume, negative where it mirrors.
fn volume(m: &[f32]) -> f32 {
    m[0] * (m[5] * m[10] - m[6] * m[9]) - m[1] * (m[4] * m[10] - m[6] * m[8]) + m[2] * (m[4] * m[9] - m[5] * m[8])
}

/// The game's row-vector matrix `t` (translation in row 3) as a Vulkan
/// instance transform, which acts on column vectors: the transpose without
/// its last row.
pub(super) fn instance_transform(t: &[f32; 16]) -> vk::TransformMatrixKHR {
    vk::TransformMatrixKHR { matrix: [t[0], t[4], t[8], t[12], t[1], t[5], t[9], t[13], t[2], t[6], t[10], t[14]] }
}

/// Whether an instance placed by `t`, from model to view space, needs its
/// triangles' facing flipped for a ray to cull the faces the game's
/// rasterizer culls: when `t` mirrors, unless the draw takes
/// counter-clockwise triangles as front faces.
pub(super) fn flips_facing(t: &[f32; 16], front_ccw: bool) -> bool {
    (volume(t) < 0.0) != front_ccw
}

/// The view matrix most of the frame's draws were recorded with, the grass
/// shaders' aside, many of which the late passes draw, unless there are no
/// others.
pub(super) fn shared_view(draws: &[Draw]) -> Option<[f32; 16]> {
    let most = |foliage: bool| {
        // A frame's draws share two or three views: a list, compared by bits.
        let mut counts: Vec<([u32; 16], usize)> = Vec::new();
        for draw in draws.iter().filter(|d| d.foliage == foliage) {
            let bits: [u32; 16] = std::array::from_fn(|i| draw.matrices[16 + i].to_bits());
            match counts.iter_mut().find(|(view, _)| *view == bits) {
                Some((_, n)) => *n += 1,
                None => counts.push((bits, 1)),
            }
        }
        counts.into_iter().max_by_key(|(_, n)| *n).map(|(bits, _)| bits.map(f32::from_bits))
    };
    most(false).or_else(|| most(true))
}

/// The matrix taking a point's clip position (NDC and depth) in this frame to
/// its clip position in the previous one, from both frames' view and
/// projection matrices. It is worked out in f64, as the world's points are
/// far from its origin.
pub(super) fn reprojection(view: &[f32; 16], projection: &[f32; 16], old_view: &[f32; 16], old_projection: &[f32; 16]) -> Option<[f32; 16]> {
    let wide = |m: &[f32; 16]| m.map(f64::from);
    let back = multiply(&invert(&wide(projection))?, &invert(&wide(view))?);
    Some(multiply(&multiply(&back, &wide(old_view)), &wide(old_projection)).map(|x| x as f32))
}

/// Waits for the shadow mask's and the water's passes, which trace the top
/// level built last and so the bottom levels it holds.
pub(super) fn settle_tracing(d: &ash::Device) -> Res<()> {
    water::settle(d)?;
    shadow::settle_all()
}

pub(super) struct Mesh {
    /// Its static and water instances' custom index, which the debug view
    /// reads as a tint: how many meshes the cache held when this one
    /// entered it, so two meshes can share one once others were evicted.
    /// Below [`SKINNED_INDEX`], the bit by which the occlusion tells
    /// the skinned instance's hits.
    pub(super) index: u32,
    structure: vk::AccelerationStructureKHR,
    /// The block its bottom level is in, and the bytes of it the bottom
    /// level takes.
    block: usize,
    range: Range<u64>,
    pub(super) address: vk::DeviceAddress,
    /// The least and greatest corners of its vertices, once read back.
    pub(super) bounds: Option<[f32; 6]>,
    /// Its vertex and index buffers, held so their addresses, the cache's
    /// key, cannot pass to new buffers while the mesh is cached.
    buffers: [ID3D11Buffer; 2],
    /// Once drawn as a leaf: the block of [`Tracer::leaf_blocks`] and the
    /// range of it that hold a copy of its vertices and indices, and their
    /// device addresses.
    leaf: Option<(usize, Range<u64>, vk::DeviceAddress, vk::DeviceAddress)>,
}

/// What a ray reads at a leaf instance, whose custom index is its record's
/// place in the scene's records: the device addresses of the mesh's vertices
/// and indices and of its texture's alpha, the alpha grid's width and
/// height, and whether the game culls the leaf's back faces. `Leaf` in
/// `leaf.glsl` holds the same layout.
#[repr(C)]
#[derive(Clone, Copy, PartialEq)]
struct LeafRecord {
    vertices: vk::DeviceAddress,
    indices: vk::DeviceAddress,
    alpha: vk::DeviceAddress,
    size: [u16; 2],
    one_sided: u32,
}

/// The number after the first `key` in a shader's source, hexadecimal after
/// `0x` and else decimal, so a constant both sides hold is compared when
/// the crate is built.
pub(super) const fn glsl_uint(source: &str, key: &str) -> u32 {
    let (source, key) = (source.as_bytes(), key.as_bytes());
    let mut at = 0;
    'find: while at + key.len() <= source.len() {
        let mut i = 0;
        while i < key.len() {
            if source[at + i] != key[i] {
                at += 1;
                continue 'find;
            }
            i += 1;
        }
        at += key.len();
        let hex = at + 1 < source.len() && source[at] == b'0' && source[at + 1] == b'x';
        if hex {
            at += 2;
        }
        let mut value = 0;
        while at < source.len() {
            let digit = match source[at] {
                c @ b'0'..=b'9' => c - b'0',
                c @ b'a'..=b'f' if hex => c - b'a' + 10,
                _ => break,
            };
            value = value * if hex { 16 } else { 10 } + digit as u32;
            at += 1;
        }
        return value;
    }
    panic!("the shader's source does not hold the constant");
}

// The shaders read these by fixed offsets: `leaf.glsl`'s `Leaf`; the push
// constants, whose `records` `common.glsl` places by a `layout(offset)`;
// and the 64-byte instances the instance buffers are sized by. They hold
// the instance masks and the skinned index bit under their own names.
const _: () = {
    assert!(size_of::<LeafRecord>() == 32 && offset_of!(LeafRecord, alpha) == 16 && offset_of!(LeafRecord, size) == 24 && offset_of!(LeafRecord, one_sided) == 28);
    assert!(offset_of!(Params, reproject) == 128 && offset_of!(Params, radius) == 192 && offset_of!(Params, fog) == 224 && size_of::<Params>() == 240);
    assert!(size_of::<vk::AccelerationStructureInstanceKHR>() == 64);
    let common = include_str!("shaders/common.glsl");
    assert!(glsl_uint(common, "layout(offset = ") as usize == offset_of!(Params, records));
    assert!(glsl_uint(common, "STATIC_INSTANCES = ") == STATIC_MASK as u32 && glsl_uint(common, "SKINNED_INSTANCES = ") == SKINNED_MASK as u32);
    assert!(glsl_uint(common, "LEAF_INSTANCES = ") == LEAF_MASK as u32 && glsl_uint(common, "SKINNED_INDEX = ") == SKINNED_INDEX);
};

/// A mesh seen for the first time this frame, on its way into the cache.
struct Fresh {
    key: MeshKey,
    buffers: [ID3D11Buffer; 2],
    stride: u32,
    copies: [(vk::Buffer, vk::BufferCopy); 2],
    vertices: u64,
    structure: vk::AccelerationStructureKHR,
    block: usize,
    range: Range<u64>,
    address: vk::DeviceAddress,
    scratch_at: u64,
}

/// DXVK's Vulkan image behind a D3D11 texture, through its
/// `IDXGIVkInteropSurface`, released when dropped.
pub(super) struct Surface {
    this: IDXGIVkInteropSurface,
    pub(super) image: vk::Image,
    pub(super) layout: vk::ImageLayout,
    pub(super) usage: vk::ImageUsageFlags,
    pub(super) format: vk::Format,
}

impl Surface {
    pub(super) unsafe fn of(texture: &ID3D11Texture2D) -> Res<Self> {
        let this = texture.cast::<IDXGIVkInteropSurface>().map_err(|e| format!("no DXVK surface: {e}"))?;
        let mut surface = Surface {
            this,
            image: vk::Image::null(),
            layout: vk::ImageLayout::UNDEFINED,
            usage: vk::ImageUsageFlags::empty(),
            format: vk::Format::UNDEFINED,
        };
        let mut info = vk::ImageCreateInfo::default();
        unsafe { surface.this.get_vulkan_image_info(&mut surface.image, &mut surface.layout, &mut info) }
            .ok()
            .map_err(|e| format!("GetVulkanImageInfo: {e}"))?;
        surface.usage = info.usage;
        surface.format = info.format;
        Ok(surface)
    }

    /// The image as a pass of ours borrows it from DXVK.
    pub(super) fn lent(&self) -> Lent {
        Lent { surface: self.this.as_raw() as usize, image: self.image, aspects: self.aspects(), layout: self.layout }
    }

    /// The image's aspects, for layout changes.
    pub(super) fn aspects(&self) -> vk::ImageAspectFlags {
        use vk::Format as F;
        match self.format {
            F::D16_UNORM | F::X8_D24_UNORM_PACK32 | F::D32_SFLOAT => vk::ImageAspectFlags::DEPTH,
            F::D16_UNORM_S8_UINT | F::D24_UNORM_S8_UINT | F::D32_SFLOAT_S8_UINT => vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL,
            _ => vk::ImageAspectFlags::COLOR,
        }
    }
}

/// A D3D11 texture the compute shaders use through DXVK's Vulkan image.
pub(super) struct Image {
    pub(super) texture: ID3D11Texture2D,
    pub(super) surface: Surface,
    pub(super) view: vk::ImageView,
}

/// The traced images: the colour written over the target, the target's
/// colour before HBAO+, and at one `scale`th of its resolution the occlusion
/// traced and its running average, one per frame parity, as each frame reads
/// the last one's. Those of the occlusion are made by the first frame that
/// traces it.
pub(super) struct Output {
    pub(super) colour: Image,
    pub(super) before: Image,
    occlusion: Option<(Image, [Image; 2])>,
    pub(super) width: u32,
    pub(super) height: u32,
    scale: u32,
}

impl Output {
    fn images(&self) -> impl Iterator<Item = &Image> {
        [&self.colour, &self.before].into_iter().chain(self.occlusion.iter().flat_map(|(traced, history)| std::iter::once(traced).chain(history)))
    }
}

/// Bottom levels live in 64 MB blocks, and the leaves' vertices and indices
/// in 16 MB blocks, of one buffer each. Each takes the smallest free range
/// of a block that fits it, and its range is free again once it is
/// destroyed, joined to any free neighbour. A mesh the game keeps across map
/// loads then holds only its own bytes, and a map's bottom levels reuse the
/// ranges of maps unloaded before it. Those of the map it replaces are
/// destroyed one traced frame after it is built, so at a map change a block
/// holds both. The last blocks are freed once nothing is left in them, so
/// the blocks a large map needed do not stay for the smaller ones after it.
struct Block {
    buffer: Buffer,
    free: RangeAllocator<u64>,
}

/// Room for `size` bytes in `blocks`, whose buffers are made for `usage`
/// with at least `least` bytes: the block and the range of it. Every range's
/// length is a nonzero multiple of 256 and every block starts at 0, so every
/// offset is aligned as a bottom level's must be.
fn room(
    blocks: &mut Vec<Block>,
    d: &ash::Device,
    memory: &vk::PhysicalDeviceMemoryProperties,
    size: u64,
    usage: vk::BufferUsageFlags,
    least: u64,
) -> Res<(usize, Range<u64>)> {
    let size = size.max(1).next_multiple_of(256);
    for (i, block) in blocks.iter_mut().enumerate() {
        if let Ok(range) = block.free.allocate_range(size) {
            return Ok((i, range));
        }
    }
    let block_size = size.max(least);
    let buffer = Buffer::new(d, memory, block_size, usage, false)?;
    let mut free = RangeAllocator::new(0..block_size);
    let range = free.allocate_range(size).expect("a new block holds its first range");
    blocks.push(Block { buffer, free });
    Ok((blocks.len() - 1, range))
}

/// Notes, once, that the GPU refused the memory for a new mesh.
fn log_starved(e: &str) {
    static LOGGED: AtomicBool = AtomicBool::new(false);
    if !LOGGED.swap(true, Relaxed) {
        log_warn(&format!("rt: no memory for a new mesh ({e}); such meshes stay out of the scene until there is"));
    }
}

pub(super) struct Tracer {
    pub(super) device: ash::Device,
    pub(super) accel: ash::khr::acceleration_structure::Device,
    pub(super) memory: vk::PhysicalDeviceMemoryProperties,
    pub(super) meshes: HashMap<MeshKey, Mesh>,
    /// The instances traced, with the frame each was last drawn in and
    /// [`Tracer::moving`] then: the frame's draws and the ones drawn before
    /// that are not known to be gone, so occluders the game culls outside the
    /// view still cast occlusion.
    pub(super) kept: HashMap<Instance, (Draw, u32, Duration)>,
    /// The meshes built by the frame in flight, whose bounds are read from
    /// its build input once it is done: mesh, host address of the first
    /// vertex, stride and vertex count.
    pending: Vec<(MeshKey, usize, u32, u64)>,
    /// The camera's view matrix at the last traced frame, and when.
    pub(super) camera: Option<([f32; 16], Instant)>,
    /// The last traced frame's projection, the main pass's.
    pub(super) projection: [f32; 16],
    /// How long the camera has moved over the traced frames.
    moving: Duration,
    /// How many camera cuts the traced frames have seen.
    pub(super) cuts: u32,
    blocks: Vec<Block>,
    /// The blocks of the leaves' vertices and indices.
    leaf_blocks: Vec<Block>,
    /// When the GPU last refused the memory for a mesh seen for the first
    /// time. Such a mesh is left out of the scene and built at a later
    /// draw; none is tried for a second after a refusal, as each try
    /// allocates the frame's whole build input first.
    starved: Option<Instant>,
    /// The scene's leaf records, in device memory, and what it holds.
    pub(super) records: Buffer,
    recorded: Vec<LeafRecord>,
    /// The bottom levels of the meshes evicted, with their block and range
    /// and their leaf block and range, destroyed at the next traced frame,
    /// after its wait for the last one: work submitted before that frame's
    /// may still reach them.
    pub(super) dead: Vec<(vk::AccelerationStructureKHR, usize, Range<u64>, Option<(usize, Range<u64>)>)>,
    /// Whether `dead` holds bottom levels evicted on an untraced frame. The
    /// top level, not built again then, still holds them, and the water's
    /// passes since may still trace it.
    pub(super) dead_untraced: bool,
    pub(super) tlas: vk::AccelerationStructureKHR,
    tlas_storage: Buffer,
    tlas_scratch: Buffer,
    instances: Buffer,
    set: vk::DescriptorSet,
    layout: vk::PipelineLayout,
    /// The debug view's, and the occlusion's trace, filter and composite.
    pipelines: [vk::Pipeline; 4],
    pub(super) sampler: vk::Sampler,
    cmd: vk::CommandBuffer,
    /// Copies the target's colour before HBAO+; done once `fence` is, as it
    /// is submitted ahead of `cmd` on the same queue.
    before_cmd: vk::CommandBuffer,
    fence: vk::Fence,
    in_flight: bool,
    temp: Vec<Buffer>,
    /// The frame's views of D3D11 images, which can be freed after it.
    views: Vec<vk::ImageView>,
    /// The game's textures the frame in flight reads and writes, let go
    /// once it is done. DXVK frees a texture's image once the game has
    /// released it and DXVK's own work with it is done, and does not see
    /// this work.
    held: Vec<ID3D11Texture2D>,
    pub(super) output: Option<Output>,
    /// The last occlusion frame's number, view and projection.
    previous: Option<(u32, [f32; 16], [f32; 16])>,
    cutouts: cutout::Cutouts,
    pub(super) timing: Option<Timing>,
    skins: skin::Skins,
}

/// The shaders' push constants, `Params` in `common.glsl`; the debug view
/// reads only the projection's inverse and the leaf records' device address.
#[repr(C)]
struct Params {
    projection: [f32; 16],
    /// The projection's inverse, worked out in f64.
    unproject: [f32; 16],
    reproject: [f32; 16],
    radius: f32,
    strength: f32,
    history: u32,
    show: u32,
    frame: u32,
    hbao: u32,
    full: u32,
    scale: u32,
    fog: u32,
    /// Keeps `records` at a multiple of 8 bytes.
    unused: u32,
    records: [u32; 2],
}

pub(super) fn instances_geometry(address: vk::DeviceAddress) -> vk::AccelerationStructureGeometryKHR<'static> {
    vk::AccelerationStructureGeometryKHR::default().geometry_type(vk::GeometryTypeKHR::INSTANCES).geometry(
        vk::AccelerationStructureGeometryDataKHR {
            instances: vk::AccelerationStructureGeometryInstancesDataKHR::default()
                .data(vk::DeviceOrHostAddressConstKHR { device_address: address }),
        },
    )
}

impl Tracer {
    // shortcut: objects made before a failing step are not freed, a one-off leak when the view cannot start.
    pub(super) fn new(vk_: &Interop) -> Res<Self> {
        let static_fn = ash::StaticFn { get_instance_proc_addr: vulkan::get_instance_proc_addr() };
        let instance = unsafe { ash::Instance::load(&static_fn, vk_.instance) };
        let device = unsafe { ash::Device::load(instance.fp_v1_0(), vk_.device) };
        let accel = ash::khr::acceleration_structure::Device::new(&instance, &device);
        let memory = unsafe { instance.get_physical_device_memory_properties(vk_.physical_device) };
        // The largest block of the passes that trace this scene.
        let limit = unsafe { instance.get_physical_device_properties(vk_.physical_device) }.limits.max_push_constants_size;
        if (limit as usize) < size_of::<Params>().max(size_of::<shadow::Params>()).max(size_of::<water::Params>()) {
            return Err(format!("the GPU takes only {limit} bytes of push constants"));
        }
        let d = &device;

        // The top level, sized once for the most instances.
        let input = vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR;
        let instances = Buffer::new(d, &memory, u64::from(MAX_INSTANCES) * 64, input, true)?;
        let geometry = [instances_geometry(instances.address)];
        let info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
            .ty(vk::AccelerationStructureTypeKHR::TOP_LEVEL)
            .flags(vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE)
            .geometries(&geometry);
        let mut sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
        unsafe { accel.get_acceleration_structure_build_sizes(vk::AccelerationStructureBuildTypeKHR::DEVICE, &info, &[MAX_INSTANCES], &mut sizes) };
        let storage = vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR;
        let tlas_storage = Buffer::new(d, &memory, sizes.acceleration_structure_size, storage, false)?;
        let tlas_scratch = Buffer::new(d, &memory, sizes.build_scratch_size + 256, vk::BufferUsageFlags::STORAGE_BUFFER, false)?;
        let tlas = unsafe {
            accel.create_acceleration_structure(
                &vk::AccelerationStructureCreateInfoKHR::default()
                    .buffer(tlas_storage.buffer)
                    .size(sizes.acceleration_structure_size)
                    .ty(vk::AccelerationStructureTypeKHR::TOP_LEVEL),
                None,
            )
        }
        .map_err(err("create top level"))?;

        // The compute pipelines: binding 0 the scene, 1 the image written, and
        // for the occlusion 2 the depth, 3 the colour it darkens, 4 and 5 the
        // occlusion traced, 6 the last frame's average, 7 and 8 this one's,
        // 9 the colour before HBAO+ and 10 the normals target.
        let stage = vk::ShaderStageFlags::COMPUTE;
        let sampled = |binding| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(binding)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(stage)
        };
        let storage = |binding| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(binding)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .descriptor_count(1)
                .stage_flags(stage)
        };
        let bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR)
                .descriptor_count(1)
                .stage_flags(stage),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .descriptor_count(1)
                .stage_flags(stage),
            sampled(2),
            sampled(3),
            storage(4),
            sampled(5),
            sampled(6),
            storage(7),
            sampled(8),
            sampled(9),
            sampled(10),
        ];
        let set_layout = unsafe { d.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings), None) }
            .map_err(err("descriptor set layout"))?;
        let pool_sizes = [
            vk::DescriptorPoolSize { ty: vk::DescriptorType::ACCELERATION_STRUCTURE_KHR, descriptor_count: 1 },
            vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_IMAGE, descriptor_count: 3 },
            vk::DescriptorPoolSize { ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER, descriptor_count: 7 },
        ];
        let pool = unsafe { d.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(1).pool_sizes(&pool_sizes), None) }
            .map_err(err("descriptor pool"))?;
        let set = unsafe { d.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&[set_layout])) }
            .map_err(err("descriptor set"))?[0];
        let push = [vk::PushConstantRange { stage_flags: stage, offset: 0, size: size_of::<Params>() as u32 }];
        let layout = unsafe {
            d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&[set_layout]).push_constant_ranges(&push), None)
        }
        .map_err(err("pipeline layout"))?;
        let pipeline = |spv: &[u8]| -> Res<vk::Pipeline> {
            let code = ash::util::read_spv(&mut std::io::Cursor::new(spv)).map_err(|e| format!("shader: {e}"))?;
            let module = unsafe { d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None) }.map_err(err("shader module"))?;
            let shader = vk::PipelineShaderStageCreateInfo::default().stage(stage).module(module).name(c"main");
            let pipeline = unsafe {
                d.create_compute_pipelines(vk::PipelineCache::null(), &[vk::ComputePipelineCreateInfo::default().stage(shader).layout(layout)], None)
            };
            unsafe { d.destroy_shader_module(module, None) };
            Ok(pipeline.map_err(|(_, e)| format!("compute pipeline: {e:?}"))?[0])
        };
        let pipelines = [pipeline(VIEW_SHADER)?, pipeline(AO_SHADER)?, pipeline(FILTER_SHADER)?, pipeline(COMPOSITE_SHADER)?];
        let sampler = unsafe { d.create_sampler(&vk::SamplerCreateInfo::default(), None) }.map_err(err("sampler"))?;

        let command_pool = unsafe {
            d.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(vk_.queue_family)
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )
        }
        .map_err(err("command pool"))?;
        let [cmd, before_cmd] = unsafe {
            d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(command_pool).command_buffer_count(2))
        }
        .map_err(err("command buffer"))?[..] else {
            return Err("two command buffers asked, other count given".into());
        };
        let fence = unsafe { d.create_fence(&vk::FenceCreateInfo::default(), None) }.map_err(err("fence"))?;
        let cutouts = cutout::Cutouts::new(d, &memory)?;
        let record_usage = vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::STORAGE_BUFFER;
        let records = Buffer::new(d, &memory, u64::from(MAX_INSTANCES) * size_of::<LeafRecord>() as u64, record_usage, false)?;
        let timing = Timing::new(&instance, d, vk_.physical_device, vk_.queue_family);
        let skins = skin::Skins::new(d)?;
        Ok(Tracer {
            device,
            accel,
            memory,
            meshes: HashMap::new(),
            kept: HashMap::new(),
            pending: Vec::new(),
            camera: None,
            projection: [0.0; 16],
            moving: Duration::ZERO,
            cuts: 0,
            blocks: Vec::new(),
            leaf_blocks: Vec::new(),
            starved: None,
            records,
            recorded: Vec::new(),
            dead: Vec::new(),
            dead_untraced: false,
            tlas,
            tlas_storage,
            tlas_scratch,
            instances,
            set,
            layout,
            pipelines,
            sampler,
            cmd,
            before_cmd,
            fence,
            in_flight: false,
            temp: Vec::new(),
            views: Vec::new(),
            held: Vec::new(),
            output: None,
            previous: None,
            cutouts,
            timing,
            skins,
        })
    }

    /// Ends the tracer after an error. Once DXVK's queue is idle, nothing
    /// submitted uses its objects or the mask and water passes', which trace
    /// its scene, so what holds video memory or the game's buffers and
    /// textures is freed: the blocks, the scene, the alpha table, the traced
    /// images, and those passes' own.
    // shortcut: the pipelines, pools, layouts, samplers and fences are not freed, a one-off leak after an error.
    pub(super) fn shut(mut self, vk_: &Interop) {
        let d = self.device.clone();
        if let Err(e) = vk_.with_queue(|| unsafe { d.queue_wait_idle(vk_.queue) }) {
            // shortcut: leaks the tracer, Vulkan and D3D11 objects alike, as work it submitted may still use them; a one-off leak after an error.
            log_error(&format!("rt: the queue did not go idle ({e:?}); the traced scene stays allocated"));
            std::mem::forget(self);
            return;
        }
        drop(water::to_build());
        #[cfg(feature = "autotest")]
        LAST_POOL.iter().for_each(|stat| stat.store(0, Relaxed));
        unsafe {
            water::release(&d, &self.accel);
            shadow::release();
            for view in self.views.drain(..).chain(self.output.iter().flat_map(Output::images).map(|image| image.view)) {
                d.destroy_image_view(view, None);
            }
            let structures = self.meshes.values().map(|mesh| mesh.structure).chain(self.dead.iter().map(|dead| dead.0));
            for structure in structures.chain([self.tlas]) {
                self.accel.destroy_acceleration_structure(structure, None);
            }
            let blocks = self.blocks.drain(..).chain(self.leaf_blocks.drain(..)).map(|block| block.buffer);
            for buffer in blocks.chain(self.temp.drain(..)).chain([self.records, self.instances, self.tlas_storage, self.tlas_scratch]) {
                buffer.destroy(&d);
            }
            self.cutouts.release(&d);
            self.skins.destroy(&d, &self.accel);
        }
    }

    /// Waits for the last frame's work, then takes its texture measures and
    /// frees its build inputs and views.
    pub(super) fn wait(&mut self) -> Res<()> {
        if self.in_flight {
            let waited = Instant::now();
            wait(&self.device, self.fence, "wait")?;
            let waited = waited.elapsed();
            unsafe { self.device.reset_fences(&[self.fence]) }.map_err(err("reset fence"))?;
            self.in_flight = false;
            self.cutouts.read(&self.device);
            if let Some(timing) = &mut self.timing {
                timing.read(&self.device);
                timing.wait(waited);
            }
        }
        for (key, at, stride, vertices) in self.pending.drain(..) {
            let mut bounds = [f32::MAX, f32::MAX, f32::MAX, f32::MIN, f32::MIN, f32::MIN];
            for i in 0..vertices as usize {
                let p = unsafe { ((at + i * stride as usize) as *const [f32; 3]).read_unaligned() };
                for axis in 0..3 {
                    bounds[axis] = bounds[axis].min(p[axis]);
                    bounds[axis + 3] = bounds[axis + 3].max(p[axis]);
                }
            }
            if let Some(mesh) = self.meshes.get_mut(&key).filter(|_| vertices > 0) {
                mesh.bounds = Some(bounds);
                #[cfg(feature = "autotest")]
                if mesh.leaf.is_some() {
                    log(&format!("rt: a mesh of {} triangles is traced as a leaf, its vertices within {bounds:?}", key.2 / 3));
                }
            }
        }
        for b in self.temp.drain(..) {
            unsafe { b.destroy(&self.device) };
        }
        for v in self.views.drain(..) {
            unsafe { self.device.destroy_image_view(v, None) };
        }
        self.held.clear();
        // The mask and water passes that are done let go of theirs too, as
        // a slot is otherwise settled only by its next pass.
        water::settle_done(&self.device, self.timing.as_mut());
        shadow::settle_done();
        Ok(())
    }

    /// A view of one aspect of `surface`'s image for this frame.
    fn view_of(&mut self, surface: &Surface, aspect: vk::ImageAspectFlags) -> Res<vk::ImageView> {
        let view = unsafe {
            self.device.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(surface.image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(surface.format)
                    .subresource_range(vk::ImageSubresourceRange::default().aspect_mask(aspect).level_count(1).layer_count(1)),
                None,
            )
        }
        .map_err(err("image view"))?;
        self.views.push(view);
        Ok(view)
    }

    /// Destroys the bottom levels of the meshes evicted before this frame,
    /// once nothing may trace them, and frees their ranges and the last blocks
    /// they leave empty. Called after [`Tracer::wait`]: its fence covers all
    /// work submitted before the last traced frame's, so only evictions on
    /// untraced frames need the mask and water passes waited for too.
    fn bury(&mut self) -> Res<()> {
        if self.dead.is_empty() {
            return Ok(());
        }
        if std::mem::take(&mut self.dead_untraced) {
            settle_tracing(&self.device)?;
        }
        for (structure, block, range, leaf) in self.dead.drain(..) {
            unsafe { self.accel.destroy_acceleration_structure(structure, None) };
            self.blocks[block].free.free_range(range);
            if let Some((block, range)) = leaf {
                self.leaf_blocks[block].free.free_range(range);
            }
        }
        // A block left with nothing in it is freed, from the last one down,
        // as the meshes name their blocks by index. What was in it is what
        // was just destroyed, or destroyed before.
        for blocks in [&mut self.blocks, &mut self.leaf_blocks] {
            while let Some(block) = blocks.pop_if(|block| block.free.is_empty()) {
                unsafe { block.buffer.destroy(&self.device) };
            }
        }
        Ok(())
    }

    /// The traced images for a target of `width` x `height`, made again
    /// when the size or the occlusion's share of it changes, with the
    /// occlusion's once `occluded`.
    fn ensure_output(&mut self, target: &ID3D11Texture2D, width: u32, height: u32, occluded: bool) -> Res<&Output> {
        let scale = if THIRD.load(Relaxed) { 3 } else { 2 };
        let same = self.output.as_ref().is_some_and(|o| (o.width, o.height, o.scale) == (width, height, scale));
        if same && self.output.as_ref().is_some_and(|o| o.occlusion.is_some() || !occluded) {
            return Ok(self.output.as_ref().unwrap());
        }
        // The new images hold no average of the last frame.
        self.previous = None;
        if !same && self.output.is_some() {
            water::settle(&self.device)?;
        }
        if let Some(old) = self.output.take_if(|_| !same) {
            for image in old.images() {
                unsafe { self.device.destroy_image_view(image.view, None) };
            }
        }
        let device = unsafe { target.GetDevice() }.map_err(|e| format!("GetDevice: {e}"))?;
        let image = |width: u32, height: u32, format: DXGI_FORMAT, vk_format: vk::Format| -> Res<Image> {
            let desc = D3D11_TEXTURE2D_DESC {
                Width: width,
                Height: height,
                MipLevels: 1,
                ArraySize: 1,
                Format: format,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Usage: D3D11_USAGE_DEFAULT,
                BindFlags: (D3D11_BIND_UNORDERED_ACCESS.0 | D3D11_BIND_SHADER_RESOURCE.0) as u32,
                ..Default::default()
            };
            let mut texture = None;
            unsafe { device.CreateTexture2D(&desc, None, Some(&mut texture)) }.map_err(|e| format!("CreateTexture2D: {e}"))?;
            let texture = texture.ok_or_else(|| "CreateTexture2D gave no texture".to_string())?;
            let surface = unsafe { Surface::of(&texture) }?;
            let view = unsafe {
                self.device.create_image_view(
                    &vk::ImageViewCreateInfo::default()
                        .image(surface.image)
                        .view_type(vk::ImageViewType::TYPE_2D)
                        .format(vk_format)
                        .subresource_range(vk::ImageSubresourceRange::default().aspect_mask(vk::ImageAspectFlags::COLOR).level_count(1).layer_count(1)),
                    None,
                )
            }
            .map_err(err("image view"))?;
            Ok(Image { texture, surface, view })
        };
        let (small_width, small_height) = (width.div_ceil(scale), height.div_ceil(scale));
        let small = || image(small_width, small_height, DXGI_FORMAT_R16G16B16A16_FLOAT, vk::Format::R16G16B16A16_SFLOAT);
        let occlusion = if occluded { Some((small()?, [small()?, small()?])) } else { None };
        let full = || image(width, height, DXGI_FORMAT_R8G8B8A8_UNORM, vk::Format::R8G8B8A8_UNORM);
        let output = match self.output.take() {
            Some(output) => Output { occlusion, ..output },
            None => Output { colour: full()?, before: full()?, occlusion, width, height, scale },
        };
        let traced = if occluded { format!(", occlusion at {small_width}x{small_height}") } else { String::new() };
        log(&format!("rt: tracing {width}x{height} into the scene colour{traced}"));
        Ok(self.output.insert(output))
    }

    /// Copies `target`'s colour before HBAO+ darkens it, in a submission of
    /// its own ahead of HBAO+'s work.
    pub(super) fn save_colour(&mut self, vk_: &Interop, target: &ID3D11Texture2D) -> Res<()> {
        self.wait()?;
        let mut desc = D3D11_TEXTURE2D_DESC::default();
        unsafe { target.GetDesc(&mut desc) };
        let dest = unsafe { Surface::of(target) }?;
        let (before, image) = {
            let o = self.ensure_output(target, desc.Width, desc.Height, true)?;
            (o.before.surface.lent(), o.before.surface.image)
        };
        let (d, cmd, general) = (&self.device, self.before_cmd, vk::ImageLayout::GENERAL);
        let whole = vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1);
        let region = vk::ImageCopy { src_subresource: whole, dst_subresource: whole, extent: vk::Extent3D { width: desc.Width, height: desc.Height, depth: 1 }, ..Default::default() };
        let barrier = [vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
            .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)];
        let all = vk::PipelineStageFlags::ALL_COMMANDS;
        let lent = [dest.lent(), before];
        unsafe {
            d.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty()).map_err(err("reset"))?;
            d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))
                .map_err(err("begin"))?;
            if let Some(timing) = &mut self.timing {
                timing.begin_save(d, cmd);
            }
            d.cmd_pipeline_barrier(cmd, all, all, vk::DependencyFlags::empty(), &barrier, &[], &[]);
            Interop::relayout(d, cmd, &lent, false);
            d.cmd_copy_image(cmd, dest.image, general, image, general, &[region]);
            Interop::relayout(d, cmd, &lent, true);
            d.cmd_pipeline_barrier(cmd, all, all, vk::DependencyFlags::empty(), &barrier, &[], &[]);
            if let Some(timing) = &self.timing {
                timing.stamp(d, cmd, timing::SAVE_END);
            }
            d.end_command_buffer(cmd).map_err(err("end"))?;
        }
        let (submitted, synced) = vk_.submit_after_dxvk(d, cmd, vk::Fence::null(), &lent);
        if let Some(timing) = &mut self.timing {
            timing.sync(synced);
        }
        submitted.map_err(err("submit"))
    }

    /// Drops the cached meshes whose buffers the game has freed, and the kept
    /// instances of them: a buffer with no references beyond the cache's and
    /// the kept instances' is one the game has released.
    pub(super) fn evict_freed(&mut self) {
        let mut ours: HashMap<usize, u32> = HashMap::new();
        let held = self.kept.values().flat_map(|(draw, ..)| [&draw.vb, &draw.ib]).chain(self.meshes.values().flat_map(|m| &m.buffers));
        for buffer in held {
            *ours.entry(buffer.as_raw() as usize).or_default() += 1;
        }
        let dead = &mut self.dead;
        self.meshes.retain(|_, mesh| {
            let held = mesh.buffers.iter().all(|b| unsafe { references(b) } > ours[&(b.as_raw() as usize)]);
            if !held {
                dead.push((mesh.structure, mesh.block, mesh.range.clone(), mesh.leaf.as_ref().map(|leaf| (leaf.0, leaf.1.clone()))));
            }
            held
        });
        self.kept.retain(|_, (draw, ..)| self.meshes.contains_key(&draw.key()));
    }

    /// Merges the frame's `draws`, seen with `view` and `projection`, into the
    /// kept instances, and drops the kept ones the frame shows are gone: those
    /// with a part inside the view that the game did not draw, the old poses
    /// of a mesh the game drew close by this frame and not the one before,
    /// those it has not drawn for [`KEEP_MOVING`] of camera motion, those
    /// whose mesh is not cached, all of them after a camera cut or a map
    /// change, and past [`MAX_INSTANCES`] the least recently drawn. A group
    /// object's draw is dropped unless the frame drew it.
    fn keep(&mut self, frame: u32, draws: Vec<Draw>, view: &[f32; 16], projection: &[f32; 16]) {
        let wide = |m: &[f32]| -> [f64; 16] { std::array::from_fn(|i| f64::from(m[i])) };
        let position = |view: &[f32; 16]| invert(&wide(view)).map(|v| [v[12], v[13], v[14]]);
        let now = Instant::now();
        let last = self.camera.replace((*view, now));
        self.projection = *projection;
        let cut = match (position(view), last.and_then(|(old, then)| Some((position(&old)?, then)))) {
            (Some(c), Some((old, then))) => {
                now - then > CUT_GAP || (0..3).map(|i| (c[i] - old[i]).powi(2)).sum::<f64>() > CUT_DISTANCE * CUT_DISTANCE
            }
            _ => true,
        };
        let new_map = MAP_CHANGED.swap(false, Relaxed);
        #[cfg(feature = "autotest")]
        if new_map {
            log(&format!("rt: map change: {} kept instances, camera cut {cut}", self.kept.len()));
            for (draw, ..) in self.kept.values().take(8) {
                let bounds = self.meshes.get(&draw.key()).and_then(|m| m.bounds);
                log(&format!("rt: kept at the map change: {} indices at {:?}, bounds {bounds:?}, skinned {}", draw.indices, &draw.matrices[12..15], draw.bones.is_some()));
            }
        }
        let cut = cut || new_map;
        #[cfg(feature = "autotest")]
        let mut hidden = lock(&TEST_HIDDEN);
        if cut {
            #[cfg(feature = "autotest")]
            hidden.clear();
            self.kept.clear();
            // A map change frees the group objects' buffers; the game writes
            // the records again before each draw.
            lock(&GROUPS).clear();
            self.cuts = self.cuts.wrapping_add(1);
        } else if let Some((old, then)) = last
            && old != *view
        {
            self.moving += now - then;
        }
        // Where the frame drew each mesh at a pose the frame before did not,
        // so a mesh that moves leaves no trail of its earlier poses. A pose
        // drawn in both frames is no move: a copy of the mesh that stays in
        // view would else take the copy beside it out of the scene once the
        // game culls that one.
        let mut drawn: Vec<(MeshKey, [f64; 3])> = Vec::with_capacity(draws.len());
        for draw in draws {
            let at = (draw.key(), std::array::from_fn(|i| f64::from(draw.matrices[12 + i])));
            let grouped = draw.group.is_some();
            #[cfg(feature = "autotest")]
            if let Some(at) = hidden.remove(&draw.instance()) {
                LAST_LATE[2].fetch_add(1, Relaxed);
                LAST_LATE[3].fetch_add(u32::from(frame.wrapping_sub(at) < 120), Relaxed);
            }
            let before = self.kept.insert(draw.instance(), (draw, frame, self.moving));
            if !grouped && before.is_none_or(|(_, last, _)| frame.wrapping_sub(last) > 1) {
                drawn.push(at);
            }
        }
        drawn.sort_unstable_by_key(|&(key, _)| key);
        let to_clip = multiply(&wide(view), &wide(projection));
        let meshes = &self.meshes;
        let moving = self.moving;
        self.kept.retain(|_instance, (draw, last, moved)| {
            if *last == frame {
                return true;
            }
            if moving - *moved > KEEP_MOVING || draw.group.is_some() {
                return false;
            }
            match meshes.get(&draw.key()) {
                Some(Mesh { bounds: Some(bounds), .. }) => {
                    let world = wide(&draw.matrices[..16]);
                    let key = draw.key();
                    let poses = &drawn[drawn.partition_point(|&(drawn, _)| drawn < key)..];
                    let moved = poses.iter().take_while(|&&(drawn, _)| drawn == key).any(|(_, at)| near(bounds, &world, at));
                    let out = outside(bounds, &multiply(&world, &to_clip));
                    #[cfg(feature = "autotest")]
                    if !moved && !out {
                        hidden.insert(*_instance, frame);
                    }
                    !moved && out
                }
                Some(_) => true,
                None => false,
            }
        });
        let excess = self.kept.len().saturating_sub(MAX_INSTANCES as usize);
        if excess > 0 {
            let mut oldest: Vec<_> =
                self.kept.iter().filter(|(_, (_, last, _))| *last != frame).map(|(instance, (_, last, _))| (frame.wrapping_sub(*last), *instance)).collect();
            oldest.sort_unstable_by_key(|&(age, _)| std::cmp::Reverse(age));
            for (_, instance) in oldest.into_iter().take(excess) {
                self.kept.remove(&instance);
            }
        }
    }

    /// Builds the frame's scene from `draws`, seen with `camera_view`, and
    /// the instances kept from earlier frames, and traces `work` into `target`.
    #[allow(clippy::too_many_arguments)]
    fn frame(
        &mut self,
        vk_: &Interop,
        frame: u32,
        draws: Vec<Draw>,
        camera_view: Option<[f32; 16]>,
        projection: &[f32; 16],
        target: &ID3D11Texture2D,
        work: &Pass,
    ) -> Res<()> {
        self.wait()?;
        self.bury()?;
        // After the wait: the last frame's build copies read the buffers.
        self.evict_freed();
        let mut desc = D3D11_TEXTURE2D_DESC::default();
        unsafe { target.GetDesc(&mut desc) };
        if desc.SampleDesc.Count != 1 {
            return Err(format!("the target has {} samples; ray tracing needs one", desc.SampleDesc.Count));
        }
        let dest = unsafe { Surface::of(target) }?;
        if !dest.usage.contains(vk::ImageUsageFlags::TRANSFER_DST) {
            return Err("the target's image cannot be copied into".into());
        }
        // The occlusion reads the depth buffer, the normals target and the
        // colour it darkens.
        let inputs = match work {
            Pass::View | Pass::Scene => None,
            Pass::Occlusion { depth: texture, normals, .. } => {
                let depth = unsafe { Surface::of(texture) }?;
                let normals = unsafe { Surface::of(normals) }?;
                if !(dest.usage & depth.usage & normals.usage).contains(vk::ImageUsageFlags::SAMPLED) {
                    return Err("the target, depth or normals image cannot be sampled".into());
                }
                static LOGGED: AtomicBool = AtomicBool::new(false);
                if !LOGGED.swap(true, Relaxed) {
                    let mut size = D3D11_TEXTURE2D_DESC::default();
                    unsafe { texture.GetDesc(&mut size) };
                    log(&format!(
                        "rt: occlusion into a {}x{} target (Vulkan format {}), depth {}x{} (format {})",
                        desc.Width,
                        desc.Height,
                        dest.format.as_raw(),
                        size.Width,
                        size.Height,
                        depth.format.as_raw()
                    ));
                }
                Some((depth, normals))
            }
        };
        self.held.push(target.clone());
        if let Pass::Occlusion { depth, normals, .. } = work {
            self.held.extend([depth.clone(), normals.clone()]);
        }
        let (width, height) = (desc.Width, desc.Height);
        let parity = (frame & 1) as usize;
        let (view, out_image, before, traced, last, accumulated, ours, scale) = {
            let o = self.ensure_output(target, width, height, matches!(work, Pass::Occlusion { .. }))?;
            if !o.colour.surface.usage.contains(vk::ImageUsageFlags::TRANSFER_SRC) {
                return Err("the traced image cannot be copied from".into());
            }
            let ours: Vec<_> = o.images().map(|i| i.surface.lent()).collect();
            // Only the occlusion binds its images.
            let [traced, last, accumulated] =
                o.occlusion.as_ref().map_or([vk::ImageView::null(); 3], |(traced, history)| [traced.view, history[parity ^ 1].view, history[parity].view]);
            (o.colour.view, o.colour.surface.image, o.before.view, traced, last, accumulated, ours, o.scale)
        };
        let d = self.device.clone();
        let accel = self.accel.clone();
        // Skinned draws are skinned and built anew each frame, and never kept.
        let (skinned, draws): (Vec<Draw>, Vec<Draw>) = draws.into_iter().partition(|d| d.bones.is_some());

        // Meshes seen for the first time: DXVK's vertex and index buffers are
        // copied into one host-visible input buffer, built from it, and the
        // copy is freed once built, after the host reads the vertices' bounds.
        let mut fresh: Vec<Fresh> = Vec::new();
        let mut input_size = 0u64;
        // Water meshes too, which the water pass places, never this scene.
        let water_draws = water::to_build();
        let starved = self.starved.is_some_and(|at| at.elapsed() < Duration::from_secs(1));
        for draw in draws.iter().chain(&water_draws).filter(|_| !starved) {
            let key = draw.key();
            if self.meshes.contains_key(&key) || fresh.iter().any(|f| f.key == key) {
                continue;
            }
            let (Some((vb, vb_offset)), Some((ib, ib_offset))) = (unsafe { vulkan_buffer(&draw.vb) }, unsafe { vulkan_buffer(&draw.ib) }) else {
                continue;
            };
            let mut buffer_desc = D3D11_BUFFER_DESC::default();
            unsafe { draw.vb.GetDesc(&mut buffer_desc) };
            let vb_size = u64::from(buffer_desc.ByteWidth);
            // A copy of no bytes is invalid, and so is a build that reads vertex 0 of none.
            if vb_size < u64::from(draw.stride) {
                continue;
            }
            let ib_size = u64::from(draw.indices) * 4;
            let vb_at = input_size;
            let ib_at = (vb_at + vb_size).next_multiple_of(256);
            input_size = (ib_at + ib_size).next_multiple_of(256);
            fresh.push(Fresh {
                key,
                buffers: [draw.vb.clone(), draw.ib.clone()],
                stride: draw.stride,
                copies: [
                    (vb, vk::BufferCopy { src_offset: vb_offset, dst_offset: vb_at, size: vb_size }),
                    (ib, vk::BufferCopy { src_offset: ib_offset, dst_offset: ib_at, size: ib_size }),
                ],
                vertices: vb_size / u64::from(draw.stride),
                structure: vk::AccelerationStructureKHR::null(),
                block: 0,
                range: 0..0,
                address: 0,
                scratch_at: 0,
            });
        }
        let transfer_input = vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR;
        // A refused allocation leaves the meshes it was for unbuilt, not the
        // scene untraced: none of them is cached, so their next draws find
        // them new again.
        let mut input = if fresh.is_empty() { None } else { Buffer::new(&d, &self.memory, input_size, transfer_input, true).map_err(|e| log_starved(&e)).ok() };
        if input.is_none() && !fresh.is_empty() {
            self.starved = Some(Instant::now());
            fresh.clear();
        }
        let input_address = input.as_ref().map_or(0, |b| b.address);
        let input_mapped = input.as_ref().map_or(0, |b| b.mapped);
        let mut pending: Vec<_> =
            fresh.iter().map(|f| (f.key, input_mapped + f.copies[0].1.dst_offset as usize, f.stride, f.vertices)).collect();
        let geometries: Vec<_> = fresh
            .iter()
            .map(|f| {
                let triangles = vk::AccelerationStructureGeometryTrianglesDataKHR::default()
                    .vertex_format(vk::Format::R32G32B32_SFLOAT)
                    .vertex_data(vk::DeviceOrHostAddressConstKHR { device_address: input_address + f.copies[0].1.dst_offset })
                    .vertex_stride(u64::from(f.stride))
                    .max_vertex(f.vertices.saturating_sub(1) as u32)
                    .index_type(vk::IndexType::UINT32)
                    .index_data(vk::DeviceOrHostAddressConstKHR { device_address: input_address + f.copies[1].1.dst_offset });
                vk::AccelerationStructureGeometryKHR::default()
                    .geometry_type(vk::GeometryTypeKHR::TRIANGLES)
                    .geometry(vk::AccelerationStructureGeometryDataKHR { triangles })
                    .flags(vk::GeometryFlagsKHR::OPAQUE)
            })
            .collect();
        let mut infos = Vec::with_capacity(fresh.len());
        let mut scratch_size = 0u64;
        for (f, geometry) in fresh.iter_mut().zip(&geometries) {
            let info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
                .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL)
                .flags(vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE | vk::BuildAccelerationStructureFlagsKHR::ALLOW_DATA_ACCESS)
                .geometries(std::slice::from_ref(geometry));
            let mut sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
            unsafe { accel.get_acceleration_structure_build_sizes(vk::AccelerationStructureBuildTypeKHR::DEVICE, &info, &[f.key.2 / 3], &mut sizes) };
            let storage = vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR;
            let (block, range) = match room(&mut self.blocks, &d, &self.memory, sizes.acceleration_structure_size, storage, 64 << 20) {
                Ok(room) => room,
                Err(e) => {
                    log_starved(&e);
                    break;
                }
            };
            let buffer = self.blocks[block].buffer.buffer;
            let offset = range.start;
            let created = unsafe {
                accel.create_acceleration_structure(
                    &vk::AccelerationStructureCreateInfoKHR::default()
                        .buffer(buffer)
                        .offset(offset)
                        .size(sizes.acceleration_structure_size)
                        .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL),
                    None,
                )
            };
            // The call fails only for want of memory, as a refused block does.
            f.structure = match created {
                Ok(structure) => structure,
                Err(e) => {
                    self.blocks[block].free.free_range(range);
                    log_starved(&err("create bottom level")(e));
                    break;
                }
            };
            (f.block, f.range) = (block, range);
            f.address = unsafe {
                accel.get_acceleration_structure_device_address(
                    &vk::AccelerationStructureDeviceAddressInfoKHR::default().acceleration_structure(f.structure),
                )
            };
            f.scratch_at = scratch_size;
            scratch_size = (scratch_size + sizes.build_scratch_size).next_multiple_of(256);
            infos.push(info);
        }
        // The meshes from the one a block was refused for wait.
        if infos.len() < fresh.len() {
            self.starved = Some(Instant::now());
            fresh.truncate(infos.len());
            pending.truncate(infos.len());
        }
        let scratch = if fresh.is_empty() {
            None
        } else {
            Buffer::new(&d, &self.memory, scratch_size + 256, vk::BufferUsageFlags::STORAGE_BUFFER, false).map_err(|e| log_starved(&e)).ok()
        };
        // Without the scratch none is built: their bottom levels go.
        if scratch.is_none() && !fresh.is_empty() {
            self.starved = Some(Instant::now());
            for f in fresh.drain(..) {
                unsafe { accel.destroy_acceleration_structure(f.structure, None) };
                self.blocks[f.block].free.free_range(f.range);
            }
            infos.clear();
            pending.clear();
        }
        // Nothing reads the input then; it is freed with the last frame's.
        if fresh.is_empty() {
            self.temp.extend(input.take());
        }
        let scratch_base = scratch.as_ref().map_or(0, |b| b.address.next_multiple_of(256));
        for (info, f) in infos.iter_mut().zip(&fresh) {
            info.dst_acceleration_structure = f.structure;
            info.scratch_data = vk::DeviceOrHostAddressKHR { device_address: scratch_base + f.scratch_at };
        }
        for f in &fresh {
            let index = self.meshes.len() as u32;
            self.meshes.insert(f.key, Mesh { index, structure: f.structure, block: f.block, range: f.range.clone(), address: f.address, bounds: None, buffers: f.buffers.clone(), leaf: None });
        }
        // A mesh first drawn as a leaf: its vertices and indices are copied
        // from DXVK's buffers into device memory, where they stay for the
        // rays to read the texture coordinates of the triangles they cross.
        // shortcut: the whole 88-byte vertices, three cache lines per triangle read; copy the coordinates and alpha alone if the trace's time needs it.
        let mut leaf_copies: Vec<(vk::Buffer, vk::Buffer, vk::BufferCopy)> = Vec::new();
        for draw in draws.iter().filter(|d| d.leaf.is_some() && !starved) {
            let Some(mesh) = self.meshes.get_mut(&draw.key()).filter(|m| m.leaf.is_none()) else { continue };
            let (Some((vb, vb_offset)), Some((ib, ib_offset))) = (unsafe { vulkan_buffer(&draw.vb) }, unsafe { vulkan_buffer(&draw.ib) }) else {
                continue;
            };
            let mut buffer_desc = D3D11_BUFFER_DESC::default();
            unsafe { draw.vb.GetDesc(&mut buffer_desc) };
            let vb_size = u64::from(buffer_desc.ByteWidth);
            let ib_at = vb_size.next_multiple_of(4);
            let ib_size = u64::from(draw.indices) * 4;
            let usage = vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::STORAGE_BUFFER;
            // Without its copy the leaf is left out, and tried again at a later draw.
            let Ok((block, range)) = room(&mut self.leaf_blocks, &d, &self.memory, ib_at + ib_size, usage, 16 << 20).map_err(|e| log_starved(&e)) else {
                self.starved = Some(Instant::now());
                continue;
            };
            let (to, offset) = (&self.leaf_blocks[block].buffer, range.start);
            leaf_copies.push((vb, to.buffer, vk::BufferCopy { src_offset: vb_offset, dst_offset: offset, size: vb_size }));
            leaf_copies.push((ib, to.buffer, vk::BufferCopy { src_offset: ib_offset, dst_offset: offset + ib_at, size: ib_size }));
            mesh.leaf = Some((block, range, to.address + offset, to.address + offset + ib_at));
        }
        match &camera_view {
            Some(view) => self.keep(frame, draws, view, projection),
            None => self.kept.clear(),
        }

        // One instance per kept draw, placed in view space by its world matrix
        // and the frame's view matrix, where the GPU drew it. The game's
        // matrices are row-vector (translation in row 3); Vulkan's 3x4 acts on
        // column vectors, so it is the transpose without its last row.
        // Vulkan judges a triangle's facing in its mesh's own space, so an
        // instance whose matrix mirrors, as the game's view matrix does (its
        // world is right-handed, its view space left-handed), has its facing
        // flipped back to the game's, and flipped once more where the draw
        // takes counter-clockwise triangles as front faces: a ray that culls
        // back faces then passes the faces the game's rasterizer culls. The
        // game's cull setter 0x14002c8f0 culls back faces with clockwise
        // fronts (mode 0) or counter-clockwise ones (mode 2, which the draw
        // queue's flush 0x14037e720 sets for models of render type 2), or
        // culls nothing (mode 1). Two-sided draws are left out when captured,
        // but for leaves; a leaf's instances, like the skinned one, cull no
        // face, and keep the facing for the sun's rays, which pass the
        // front of a one-sided leaf.
        let out = self.instances.mapped as *mut vk::AccelerationStructureInstanceKHR;
        let mut count = 0u32;
        // The skinned meshes, already in view space; without a view there are no
        // draws. Two-sided, as some of them, such as cloth, show both faces.
        if let Some(address) = self.skins.prepare(&d, &accel, &self.memory, skinned, &camera_view.unwrap_or_default())? {
            let instance = vk::AccelerationStructureInstanceKHR {
                transform: vk::TransformMatrixKHR { matrix: [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0] },
                instance_custom_index_and_mask: vk::Packed24_8::new(SKINNED_INDEX, SKINNED_MASK),
                instance_shader_binding_table_record_offset_and_flags: vk::Packed24_8::new(
                    0,
                    vk::GeometryInstanceFlagsKHR::TRIANGLE_FACING_CULL_DISABLE.as_raw() as u8,
                ),
                acceleration_structure_reference: vk::AccelerationStructureReferenceKHR { device_handle: address },
            };
            unsafe { out.write(instance) };
            count = 1;
        }
        #[cfg(feature = "autotest")]
        let mut kept = 0u32;
        let wide_view = camera_view.map(|v| v.map(f64::from)).unwrap_or_default();
        let mut records: Vec<LeafRecord> = Vec::new();
        let leaves = leaves_traced();
        // The group objects' instances, with their squared distance from the eye.
        let mut grouped: Vec<(f64, vk::AccelerationStructureInstanceKHR)> = Vec::new();
        for (draw, last, _) in self.kept.values() {
            #[cfg(not(feature = "autotest"))]
            let _ = last;
            let Some(mesh) = self.meshes.get(&draw.key()) else { continue };
            if count == MAX_INSTANCES {
                break;
            }
            // A leaf's triangles are candidates the ray's shader tests by
            // the texture's alpha; rays that test nothing leave its mask bit out.
            let facing = vk::GeometryInstanceFlagsKHR::TRIANGLE_FACING_CULL_DISABLE;
            let (index, mask, flags) = match (&draw.leaf, mesh.leaf.clone()) {
                (None, _) => (mesh.index, STATIC_MASK, vk::GeometryInstanceFlagsKHR::empty()),
                // A leaf kept from before the last pass that traces leaves went off.
                (Some(_), _) if !leaves => continue,
                (Some(leaf), Some((_, _, vertices, indices))) => {
                    // Its alpha entry went to another texture: it waits for its next draw.
                    let Some(alpha) = self.cutouts.alpha(leaf) else { continue };
                    records.push(LeafRecord { vertices, indices, alpha, size: leaf.size, one_sided: u32::from(!draw.two_sided) });
                    (records.len() as u32 - 1, LEAF_MASK, facing | vk::GeometryInstanceFlagsKHR::FORCE_NO_OPAQUE)
                }
                // Its vertices could not be copied.
                (Some(_), None) => continue,
            };
            #[cfg(feature = "autotest")]
            if *last != frame {
                if TEST_NO_KEPT.load(Relaxed) {
                    continue;
                }
                kept += 1;
            }
            // A group object's instances share its leaf record.
            let single = [std::array::from_fn(|i| draw.matrices[i])];
            for world in draw.group.as_deref().unwrap_or(&single) {
                let w = multiply(&world.map(f64::from), &wide_view);
                let t = w.map(|x| x as f32);
                let flags = if flips_facing(&t, draw.front_ccw) { flags | vk::GeometryInstanceFlagsKHR::TRIANGLE_FLIP_FACING } else { flags };
                let instance = vk::AccelerationStructureInstanceKHR {
                    transform: instance_transform(&t),
                    instance_custom_index_and_mask: vk::Packed24_8::new(index, mask),
                    instance_shader_binding_table_record_offset_and_flags: vk::Packed24_8::new(0, flags.as_raw() as u8),
                    acceleration_structure_reference: vk::AccelerationStructureReferenceKHR { device_handle: mesh.address },
                };
                if draw.group.is_some() {
                    grouped.push((w[12] * w[12] + w[13] * w[13] + w[14] * w[14], instance));
                } else {
                    unsafe { out.add(count as usize).write(instance) };
                    count += 1;
                }
            }
        }
        // The group objects' instances take the room the others leave, up to
        // MAX_GROUPED, nearest the eye first, so the cut is the same each
        // frame and drops the farthest.
        let room = ((MAX_INSTANCES - count) as usize).min(MAX_GROUPED);
        if grouped.len() > room {
            grouped.select_nth_unstable_by(room, |a, b| a.0.total_cmp(&b.0));
            grouped.truncate(room);
            static LOGGED: AtomicBool = AtomicBool::new(false);
            if !LOGGED.swap(true, Relaxed) {
                log(&format!("rt: the frame's group objects have more than {room} instances; the farthest are left out"));
            }
        }
        #[cfg(feature = "autotest")]
        LAST_GROUPED.store(grouped.len() as u32, Relaxed);
        for (_, instance) in grouped {
            unsafe { out.add(count as usize).write(instance) };
            count += 1;
        }

        #[cfg(feature = "autotest")]
        {
            LAST_INSTANCES.store(count, Relaxed);
            LAST_KEPT.store(kept, Relaxed);
            let pool = [
                self.meshes.len() as u64,
                self.meshes.values().map(|m| m.range.end - m.range.start).sum(),
                self.blocks.len() as u64,
                self.blocks.iter().map(|b| b.free.initial_range().end).sum(),
                self.blocks.iter().map(|b| b.free.initial_range().end - b.free.total_available()).sum(),
                self.dead.len() as u64,
            ];
            for (stat, value) in LAST_POOL.iter().zip(pool) {
                stat.store(value, Relaxed);
            }
            LAST_LEAVES.store(records.len() as u32, Relaxed);
        }
        let tlases = [self.tlas];
        let mut scene = vk::WriteDescriptorSetAccelerationStructureKHR::default().acceleration_structures(&tlases);
        let general = vk::ImageLayout::GENERAL;
        let image = [vk::DescriptorImageInfo { sampler: vk::Sampler::null(), image_view: view, image_layout: general }];
        let mut sampled = Vec::new();
        if let Some((depth, normals)) = &inputs {
            let depth_view = self.view_of(depth, vk::ImageAspectFlags::DEPTH)?;
            let normals_view = self.view_of(normals, vk::ImageAspectFlags::COLOR)?;
            let colour_view = self.view_of(&dest, vk::ImageAspectFlags::COLOR)?;
            use vk::DescriptorType as T;
            let read = T::COMBINED_IMAGE_SAMPLER;
            // Bindings 2 to 10, in order.
            for (ty, image_view) in [
                (read, depth_view),
                (read, colour_view),
                (T::STORAGE_IMAGE, traced),
                (read, traced),
                (read, last),
                (T::STORAGE_IMAGE, accumulated),
                (read, accumulated),
                (read, before),
                (read, normals_view),
            ] {
                sampled.push((ty, [vk::DescriptorImageInfo { sampler: self.sampler, image_view, image_layout: general }]));
            }
        }
        let mut writes = vec![
            vk::WriteDescriptorSet::default()
                .dst_set(self.set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR)
                .descriptor_count(1)
                .push_next(&mut scene),
            vk::WriteDescriptorSet::default().dst_set(self.set).dst_binding(1).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&image),
        ];
        for (binding, (ty, info)) in (2..).zip(&sampled) {
            writes.push(vk::WriteDescriptorSet::default().dst_set(self.set).dst_binding(binding).descriptor_type(*ty).image_info(info));
        }
        unsafe { d.update_descriptor_sets(&writes, &[]) };

        // Record: copy, build the new bottom levels, build the top level, trace.
        let cmd = self.cmd;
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
        let build = Stage::ACCELERATION_STRUCTURE_BUILD_KHR;
        let stamp = |query| {
            if let Some(timing) = &self.timing {
                timing.stamp(&d, cmd, query);
            }
        };
        unsafe {
            d.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty()).map_err(err("reset"))?;
            d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))
                .map_err(err("begin"))?;
        }
        if let Some(timing) = &self.timing {
            timing.begin_frame(&d, cmd);
        }
        // The images of DXVK's that the passes below use, the target also
        // when no pass writes it, are in GENERAL from here to the frame's
        // last barrier.
        let mut lent = ours;
        lent.push(dest.lent());
        if let Some((depth, normals)) = &inputs {
            lent.extend([depth.lent(), normals.lent()]);
        }
        Interop::relayout(&d, cmd, &lent, false);
        self.cutouts.record(&d, cmd, self.sampler)?;
        stamp(timing::MEASURE);
        if let Some(input) = &input {
            barrier(Stage::ALL_COMMANDS, Stage::TRANSFER);
            for f in &fresh {
                for (source, region) in &f.copies {
                    unsafe { d.cmd_copy_buffer(cmd, *source, input.buffer, std::slice::from_ref(region)) };
                }
            }
            // The host reads the vertices back once the frame is done.
            barrier(Stage::TRANSFER, build | Stage::HOST);
            let ranges: Vec<_> = fresh.iter().map(|f| [vk::AccelerationStructureBuildRangeInfoKHR::default().primitive_count(f.key.2 / 3)]).collect();
            let ranges: Vec<&[_]> = ranges.iter().map(|r| &r[..]).collect();
            unsafe { accel.cmd_build_acceleration_structures(cmd, &infos, &ranges) };
            barrier(build, build);
        }
        self.skins.record(&d, &accel, cmd, &barrier);
        stamp(timing::BLAS);
        // The leaves' vertices and the scene's leaf records, after the passes
        // that trace the last scene and read the last records; the top
        // level's barriers let the passes after it read these.
        let rerecord = records != self.recorded;
        if !leaf_copies.is_empty() || rerecord {
            barrier(Stage::ALL_COMMANDS, Stage::TRANSFER);
            for (from, to, region) in &leaf_copies {
                unsafe { d.cmd_copy_buffer(cmd, *from, *to, std::slice::from_ref(region)) };
            }
            if rerecord {
                let bytes = unsafe { std::slice::from_raw_parts(records.as_ptr().cast::<u8>(), size_of_val(&records[..])) };
                // vkCmdUpdateBuffer takes at most 65536 bytes.
                for (i, chunk) in bytes.chunks(65536).enumerate() {
                    unsafe { d.cmd_update_buffer(cmd, self.records.buffer, i as u64 * 65536, chunk) };
                }
            }
        }
        let geometry = [instances_geometry(self.instances.address)];
        let tlas_build = vk::AccelerationStructureBuildGeometryInfoKHR::default()
            .ty(vk::AccelerationStructureTypeKHR::TOP_LEVEL)
            .flags(vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE)
            .geometries(&geometry)
            .dst_acceleration_structure(self.tlas)
            .scratch_data(vk::DeviceOrHostAddressKHR { device_address: self.tlas_scratch.address.next_multiple_of(256) });
        let range = [vk::AccelerationStructureBuildRangeInfoKHR::default().primitive_count(count)];
        // After every trace of the last top level (shadow mask, reflections)
        // submitted before this build.
        barrier(Stage::ALL_COMMANDS, build);
        unsafe { accel.cmd_build_acceleration_structures(cmd, &[tlas_build], &[&range]) };
        barrier(Stage::ALL_COMMANDS, Stage::COMPUTE_SHADER);
        stamp(timing::TLAS);
        let (strength, reproject) = match work {
            Pass::View | Pass::Scene => (0.0, None),
            Pass::Occlusion { strength, .. } => {
                // The last frame's average is only of use if it is of the frame just before.
                let now = camera_view.map(|view| (frame, view, *projection));
                let reproject = match (now, std::mem::replace(&mut self.previous, now)) {
                    (Some((_, view, projection)), Some((then, old_view, old_projection))) if then.wrapping_add(1) == frame => {
                        reprojection(&view, &projection, &old_view, &old_projection)
                    }
                    _ => None,
                };
                (*strength, reproject)
            }
        };
        let params = Params {
            projection: *projection,
            unproject: invert(&projection.map(f64::from)).unwrap_or_default().map(|x| x as f32),
            reproject: reproject.unwrap_or_default(),
            radius: AO_RADIUS,
            strength,
            history: u32::from(reproject.is_some()),
            show: harness_views().0,
            frame,
            hbao: u32::from(HBAO_KEPT.load(Relaxed)),
            full: harness_views().1,
            scale,
            fog: u32::from(fog_in_normals()),
            unused: 0,
            records: [self.records.address as u32, (self.records.address >> 32) as u32],
        };
        let params = unsafe { std::slice::from_raw_parts(&params as *const Params as *const u8, size_of::<Params>()) };
        let dispatch = |pipeline, width: u32, height: u32| unsafe {
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
            d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, self.layout, 0, &[self.set], &[]);
            d.cmd_push_constants(cmd, self.layout, vk::ShaderStageFlags::COMPUTE, 0, params);
            d.cmd_dispatch(cmd, width.div_ceil(8), height.div_ceil(8), 1);
        };
        // The debug view's trace counts as ao; its filter and composite are empty.
        match work {
            Pass::View => {
                dispatch(self.pipelines[0], width, height);
                stamp(timing::AO);
                stamp(timing::FILTER);
            }
            Pass::Occlusion { .. } => {
                let (small_width, small_height) = (width.div_ceil(scale), height.div_ceil(scale));
                dispatch(self.pipelines[1], small_width, small_height);
                barrier(Stage::COMPUTE_SHADER, Stage::COMPUTE_SHADER);
                stamp(timing::AO);
                dispatch(self.pipelines[2], small_width, small_height);
                barrier(Stage::COMPUTE_SHADER, Stage::COMPUTE_SHADER);
                stamp(timing::FILTER);
                dispatch(self.pipelines[3], width, height);
            }
            Pass::Scene => {
                // No occlusion: its stamps mark nothing, so the frame's are all written.
                stamp(timing::AO);
                stamp(timing::FILTER);
            }
        }
        // A blit, unlike a copy, converts to the target's format.
        if !matches!(work, Pass::Scene) {
            barrier(Stage::COMPUTE_SHADER, Stage::TRANSFER);
            let whole = vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1);
            let corners = [vk::Offset3D::default(), vk::Offset3D { x: width as i32, y: height as i32, z: 1 }];
            let blit = vk::ImageBlit { src_subresource: whole, src_offsets: corners, dst_subresource: whole, dst_offsets: corners };
            unsafe { d.cmd_blit_image(cmd, out_image, general, dest.image, general, &[blit], vk::Filter::NEAREST) };
        }
        Interop::relayout(&d, cmd, &lent, true);
        barrier(Stage::TRANSFER, Stage::ALL_COMMANDS);
        stamp(timing::COMPOSITE);
        unsafe { d.end_command_buffer(cmd) }.map_err(err("end"))?;

        // DXVK submits its pending work first, with every image in its
        // default layout, so ours runs after it on the same queue; its later
        // work runs after ours.
        let (submitted, synced) = vk_.submit_after_dxvk(&d, cmd, self.fence, &lent);
        if let Some(timing) = &mut self.timing {
            timing.sync(synced);
        }
        submitted.map_err(err("submit"))?;
        self.in_flight = true;
        self.temp.extend(input);
        self.temp.extend(scratch);
        self.pending = pending;
        self.recorded = records;
        if !fresh.is_empty() {
            log(&format!("rt: built {} meshes ({} in the scene), {count} instances", fresh.len(), self.meshes.len()));
        }
        Ok(())
    }
}

/// Hooks the game's command recording so that each frame's model draws are
/// captured into the traced scene while any traced effect is on: the vertex
/// constants as the game records them, the draws as it replays them, and the
/// instance records of the grass shaders' group objects. Then installs the
/// other hooks the traced effects need: the bone palettes ([`skin`]), the
/// water ([`water`]), the fog in the normals target ([`fog_into_normals`]),
/// the game's occlusion option ([`follow_switches_over_ao_option`]) and the
/// sun shadows ([`shadow`]).
///
/// # How it was found
///
/// Model draws are command type 0 of the game's command stream, run by
/// `Cmd00_DrawIndexed` (0x1400173a0, `RCX` the renderer, `[RDX+8]` the
/// payload: index count +0, primitive byte +4, vertex stride +8, vertex offset
/// +0xc, `ID3D11Buffer*` index buffer +0x10 and vertex buffer +0x18). Indices
/// are 32-bit triangle lists from index 0; positions are three floats at the
/// start of each vertex. The vertex shader's cb0 starts with the world, view
/// and projection matrices (row-vector, translation in row 3); map meshes have
/// an identity world matrix. The game writes cb0 into a mapped ring buffer and
/// records the binding with `Gfx_RecordSetCB` (0x14001e8d0, `(R, stage, slot,
/// firstConst, size)`), which reads the bound buffer from `g_CBForNextRecord`
/// (0x1406a0ad0); `Gfx_AllocCB` (0x140023140) hands out `g_CurCBMapped`
/// (0x14069f128) + offset. The ring is unmapped before the commands run. The
/// bound vertex shader is entry `R+0x1ec8` of the shader table `**(R+0x4098)`
/// (0x48 bytes per entry, file name first). The main pass draws into an MRT
/// whose target 0 is the scene colour (R8G8B8A8) and target 1 the normals; by
/// the HBAO command a linear-depth pass has bound other targets, and other
/// passes before it bind one target of other sizes, so the scene colour is
/// target 0 of captured draws that bind two. All of it was checked against
/// RenderDoc captures: the matrices applied to the vertex buffers reproduce
/// the vertex shaders' clip positions. Within one frame the draws' cb0 copies
/// hold more than one view matrix, so no single one of them is the frame's
/// camera.
///
/// The grass shaders' vertex shaders read a per-instance 4x3 from stream 1
/// (`45_vv`: TEXCOORD5..7 times the vertex, then the world matrix); the
/// replayed draw binds `R+0x648f0` (buffer), `+0x648f8` (stride, 0x34) and
/// `+0x648fc` (instance count) for it, and map nodes bind
/// `g_IdentityInstanceVB` 0x1406cb620 there. Each 0x34-byte record holds three
/// float4 columns of a 4x3 placement and an alpha that fades the instance out
/// with distance. The records reach the buffer through
/// `GpuBuffer_UpdateHolder` 0x14002faa0 (RDX the holder, whose first field is
/// the buffer, R8 the records, R9D their size), whose three callers pass the
/// identity stream's one record and the group objects' batches of at most 300
/// records (`GroupObj_DrawMap` 0x1404a83d0, right before it binds each
/// holder).
///
/// # Why it works
///
/// The matrices are copied when the game records them, keyed by buffer and
/// first constant, and found again at draw time through the context's bound
/// cb0. Each mesh is built once into a bottom-level acceleration structure
/// from copies of DXVK's buffers, so DXVK's own buffers are never changed;
/// each frame's top level places one instance per draw in view space, by that
/// draw's own world matrix and the frame's view matrix, so each mesh lies
/// where it was drawn; draws of the late passes after HBAO+ land in the next
/// frame's list with the camera of the frame before, so the frame's view is
/// the most common view matrix of its draws; a static draw recorded with
/// another lies where its world matrix puts it all the same, and a skinned
/// one, holding the pose of the frame before, is left out. The game draws only
/// what its view frustum holds, so the instances, by mesh and world matrix,
/// are kept after their last draw and placed by the current view: an occluder
/// just outside the view still darkens the points near it as the camera turns.
/// The host reads each new mesh's vertex bounds from the build input once the
/// build is done. A kept instance is dropped when its bounds do not lie wholly
/// outside the frustum and the game did not draw it, as the game's frustum
/// test passes every mesh with a part in view, so it is hidden, gone or moved;
/// when the game drew its mesh this frame, at a pose it did not draw the frame
/// before, within half the mesh's diagonal of it, as the same object moved, so
/// a door or lift leaves no trail of poses; when the camera has moved for a
/// minute in all since its last draw, as a still camera sees nothing kept
/// again; when its mesh leaves the cache, which holds each mesh's buffers, so
/// their addresses stay its own, and lets the mesh go once the game has
/// released them; and, all of them, when the camera jumps 50 m, the traced
/// frames pause for two seconds or the map changes. Past the top level's 16384
/// instances the least recently drawn go first. Skinned meshes, such as
/// characters, join the scene from their bone palettes (see [`skin`]), never
/// kept past the frame that drew them.
///
/// The scene takes the static, skinned and grass shaders' draws; shadow and 2D
/// shaders, and instanced shaders other than the grass ones (below), are
/// skipped. Water draws go to a scene of their own, for the reflections
/// ([`water`]). Other draws that write no depth, and two-sided static ones
/// that are not leaves, are left out (a character's two-sided parts, cloth and
/// some skin, are in it), and so are draws whose colour texture cuts their
/// surface away and that are not leaves ([`cutout`]): points on them, as on
/// grass, get no traced occlusion, only HBAO+'s where it is kept.
///
/// The grass shaders always draw instanced: a map node with the one-instance
/// identity stream ([`grass_shadows::identity_buffer`]), which is one leaf,
/// and a group object (grass clumps, blades, palms) with a stream of its own.
/// The hook on `GpuBuffer_UpdateHolder` keeps a copy of each buffer's records,
/// since the buffer itself is write-only; the copy is taken at the write the
/// draw reads, so an instance's box in the scene is where its triangles are
/// drawn. A group draw of `45` then becomes one instance per record whose
/// alpha is at least a half, each the record's placement times the draw's
/// world matrix, all sharing the draw's mesh, bottom level and leaf record; at
/// most 4096 a frame, in the room the other instances leave, the nearest the
/// eye first. Group draws are captured only while the game draws grass into
/// its shadow map ([`grass_shadows::casting`]), and `45r`'s never, as the game
/// casts no shadow from them otherwise.
pub fn capture_scene(module: &ModuleInfo) {
    const RECORD_CB_SIG: &str = "48 89 5C 24 08    48 89 74 24 10    48 89 7C 24 18    41 56    48 83 EC 40    44 8B 54 24 70    \
         4C 8B D9    41 81 C2 FF 00 00 00    80 3D ?? ?? ?? ?? 00    74 0E    41 8B C2    25 00 FF FF FF    01 05 ?? ?? ?? ??    \
         48 63 89 D8 44 06 00    48 8B 05 ?? ?? ?? ??";
    const ALLOC_CB_SIG: &str = "48 89 5C 24 08    57    48 83 EC 40    80 3D ?? ?? ?? ?? 00    49 8B D8    8B FA    0F 85 ?? ?? ?? ??    \
         3B 15 ?? ?? ?? ??    77 2C    E8 ?? ?? ?? ??    48 8B 05 ?? ?? ?? ??    33 FF    48 89 05 ?? ?? ?? ??    89 3B    \
         48 8B 05 ?? ?? ?? ??";
    const DRAW_SIG: &str = "48 89 5C 24 18    48 89 74 24 20    57    48 83 EC 60    48 8B 72 08    48 8B D9    0F B6 4E 04    \
         85 C9    74 ??    83 E9 01    74 ??    83 E9 03    74 ??";
    const UPDATE_HOLDER_SIG: &str = "48 8B 02    48 85 C0    74 15    83 7A 08 00    7E 0F    48 81 C1 A0 40 00 00    48 8B D0    E9";
    fn sig(tag: &'static str, signature: &'static str) -> SignatureHook {
        SignatureHook { tag, signature, offset: 0 }
    }
    fn not_applied() {
        log_error("rt: scene capture not applied, ray tracing off -- see the lines above");
    }
    let (Some(record), Some(alloc), Some(draw)) = (
        find(module, &sig("rt (constant record)", RECORD_CB_SIG)),
        find(module, &sig("rt (constant allocation)", ALLOC_CB_SIG)),
        find(module, &sig("rt (draw)", DRAW_SIG)),
    ) else {
        return not_applied();
    };
    // MOV RAX,[g_CurCBMapped] at +0x3b; MOV RAX,[g_CBForNextRecord] at +0x42.
    let mapped = rip_target(alloc + 0x3b, 3, 7);
    let next = rip_target(record + 0x42, 3, 7);
    let hooked = hook_at(module, "rt (constant record)", record, move |ctx| unsafe { record_constants(ctx, mapped, next) })
        && hook_at(module, "rt (draw)", draw, |ctx| {
            if tracing() {
                unsafe { capture(ctx.rcx as usize, ctx.rdx as usize) };
            }
        });
    CAPTURING.store(hooked, Relaxed);
    if !hooked {
        // The constant hook may be in without the draw hook: with every
        // effect off it copies nothing.
        switch_on(false, false, false);
        return not_applied();
    }
    // Without both, the grass shaders' draws stay out of the scene.
    if grass_shadows::find_identity(module)
        && let Some(update) = find(module, &sig("rt (instance records)", UPDATE_HOLDER_SIG))
    {
        hook_at(module, "rt (instance records)", update, |ctx| {
            if tracing() && groups_traced() {
                unsafe { record_group(ctx) };
            }
        });
    }
    // Without the palette hook, static meshes still trace and skinned draws find no palette.
    skin::hook(module);
    water::install(module);
    fog_into_normals(module);
    follow_switches_over_ao_option(module);
    shadow::install(module);
    log("rt: scene capture applied");
}

#[cfg(test)]
mod tests {
    use super::{invert, multiply, near, outside, vanishing};

    #[test]
    fn ao_stand_ins_hold_their_option() {
        for (option, block) in super::AO_STAND_INS.iter().enumerate() {
            assert_eq!(unsafe { crate::utils::read::<u32>(block.as_ptr() as usize + 0x4c) }, option as u32);
        }
    }

    #[test]
    fn mesh_scaled_to_nothing() {
        let scaled = |s: f32| [s, 0., 0., 0., 0., 0., s, 0., 0., -s, 0., 0., 100., -1370., 11., 1.];
        assert!(vanishing(&scaled(1e-12)));
        assert!(vanishing(&scaled(0.0)));
        // A model in millimetres, drawn in meters.
        assert!(!vanishing(&scaled(0.001)));
        assert!(!vanishing(&scaled(1.0)));
    }

    #[test]
    fn pose_near_drawn_pose() {
        // A 2 m box, scaled by 3 and placed at x = 10: half its diagonal is 3 * sqrt(3).
        let bounds = [-1., -1., -1., 1., 1., 1.];
        let world = [3., 0., 0., 0., 0., 3., 0., 0., 0., 0., 3., 0., 10., 0., 0., 1.];
        assert!(near(&bounds, &world, &[10., 0., 0.]));
        assert!(near(&bounds, &world, &[15., 0., 0.]));
        assert!(!near(&bounds, &world, &[16., 0., 0.]));
    }

    #[test]
    fn box_outside_frustum() {
        // Row-vector projection: x and y over z, D3D depth from near 1 to far 100.
        let (near, far) = (1.0, 100.0);
        let q = far / (far - near);
        let projection = [1., 0., 0., 0., 0., 1., 0., 0., 0., 0., q, 1., 0., 0., -q * near, 0.];
        // In view, straddling the right edge, straddling the far plane.
        assert!(!outside(&[-1., -1., 5., 1., 1., 6.], &projection));
        assert!(!outside(&[4., -1., 5., 6., 1., 6.], &projection));
        assert!(!outside(&[-1., -1., 50., 1., 1., 150.], &projection));
        // Behind the eye, right of the view, past the far plane.
        assert!(outside(&[-1., -1., -6., 1., 1., -5.], &projection));
        assert!(outside(&[7., -1., 5., 9., 1., 6.], &projection));
        assert!(outside(&[-1., -1., 120., 1., 1., 150.], &projection));
    }

    #[test]
    fn world_then_view() {
        // Row-vector: translate by (1, 2, 3), then rotate 90 degrees about z and translate by (10, 0, 0).
        let world = [1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., 1., 2., 3., 1.];
        let view = [0., 1., 0., 0., -1., 0., 0., 0., 0., 0., 1., 0., 10., 0., 0., 1.];
        let m = multiply(&world, &view);
        // The origin goes to (1, 2, 3), then to (-2 + 10, 1, 3).
        assert_eq!(&m[12..], &[8., 1., 3., 1.]);
        assert_eq!(&m[..12], &view[..12]);
    }

    #[test]
    fn inverse_undoes() {
        let m = [2., 0., 0., 0., 0., 0., 3., 0., 0., 1., 0., 0., 5., 6., 7., 1.];
        let product = multiply(&m, &invert(&m).unwrap());
        for (i, x) in product.iter().enumerate() {
            assert!((x - if i % 5 == 0 { 1.0 } else { 0.0 }).abs() < 1e-12, "{product:?}");
        }
        assert!(invert(&[0.0; 16]).is_none());
    }

    #[test]
    fn group_instances_are_placed_and_faded() {
        use super::{GROUP_RECORD, GROUPS, group_worlds, lock};
        // Columns of a placement that moves by (5, 6, 7), then the fade.
        let record = |fade: f32| [1., 0., 0., 5., 0., 1., 0., 6., 0., 0., 1., 7., fade].iter().flat_map(|f: &f32| f.to_le_bytes()).collect::<Vec<u8>>();
        assert_eq!(record(1.0).len(), GROUP_RECORD);
        lock(&GROUPS).insert(usize::MAX, [record(1.0), record(0.2)].concat());
        let world = [2., 0., 0., 0., 0., 2., 0., 0., 0., 0., 2., 0., 10., 20., 30., 1.];
        let worlds = group_worlds(usize::MAX, 2, &world).unwrap();
        assert_eq!(worlds, vec![[2., 0., 0., 0., 0., 2., 0., 0., 0., 0., 2., 0., 20., 32., 44., 1.]]);
        assert!(group_worlds(usize::MAX, 3, &world).is_none());
        assert!(group_worlds(usize::MAX - 1, 1, &world).is_none());
    }
}
