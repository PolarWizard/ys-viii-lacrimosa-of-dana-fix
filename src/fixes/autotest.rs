//! Test-only remote control, built with the `autotest` cargo feature and never
//! shipped. Lines appended to `%TEMP%\ys8-autotest\autotest.in` drive a virtual
//! pad and keys, the ray-traced modes and screenshots, one command at a time;
//! each is logged as `autotest: #n` before and `autotest: #n done` after. Once
//! it is installed the game never saves: `Game_SaveData` (0x1401c01d0) returns
//! at once, every write ys8.exe makes under the save folders through its own
//! imports is refused, and settings.ini is not written either. This DLL's own
//! files (shots, shadow maps, dumps) go only into `%TEMP%\ys8-autotest`. A
//! build that cannot put the save guard in place ends the process before the
//! game starts; one the harness did not start installs nothing and ends the
//! process when its message box is closed.
//!
//! Commands:
//! - `press <buttons> [ms]`, `hold <buttons>`, `stick <lx> <ly> <rx> <ry>`:
//!   the virtual pad in XInput slot 0. Buttons are XInput masks (A 0x1000,
//!   B 0x2000, X 0x4000, Y 0x8000, Start 0x10, Back 0x20, d-pad 1/2/4/8).
//! - `key <vk> [ms]`: holds a virtual key; `wait <ms>`.
//! - `pos <x> <y> <z>`: moves Adol within the map.
//! - `yaw <degrees>`, `pitch <degrees>`: the field camera's goals;
//!   `pan <degrees per frame>` turns the yaw goal every frame.
//!   `turn [yaw pitch] [yaw0 pitch0]`: the drawn camera turned about its eye,
//!   right and up, by `yaw0 pitch0` degrees, and a `shot` burst's frame k by
//!   k times `yaw pitch` more; the step's camera stays, so it pans with the
//!   scene `freeze`d. Without values it turns back.
//! - `warp list`: the fast-travel table, each row marked when this save has
//!   touched its crystal. `warp <id>`: fast travel to a touched crystal, on
//!   any map; returns once the party stands there. `warp <id> <map path> x y
//!   z [yaw]`: the same travel, landing on the given map and spot. Only
//!   ground up to 1.5 below z catches the party; from higher it falls, and a
//!   long fall kills it.
//! - `camp`, `map`, `worldmap`: ask the field to open the camp menu, the area
//!   map or the world map; `key 0x1b 50` closes each. `fish`: asks the field to start fishing;
//!   `fish rays <alpha per step>` fades the fishing speed lines in or out.
//! - `shot <name> [frames] [x y w h]`: bitmaps of the back buffer;
//!   `shadowmap <name> [side]`: the shadow map's 24-bit depth around Adol;
//!   `dump <name>`: a minidump of every thread. Names are bare file names.
//! - `times <name>`: from then on notes each frame, until `times` alone
//!   writes them to `<name>.txt`: the milliseconds since the start, since
//!   the frame before and in the map plants' draws, and the leaning meshes
//!   traced, their triangles and the bottom levels built for them.
//! - `state`: the scene state, Adol, the map, the camera's eye, look and
//!   projection scales, and the ray tracer's last
//!   counts and times. `mem`: GPU heap use and budget, private bytes and
//!   working set, the fix's Vulkan buffers, the bottom-level pool at the
//!   last traced frame.
//! - `filter 0|1|2`: Shadow Filtering in memory (PC-system +0x110).
//!   `casters 0|1|2`: Shadow Casters in memory (PC-system +0x10c; 0 off).
//!   `aoopt 0|1|2`: the Ambient Occlusion option in memory (PC-system
//!   +0x124: off, SSAO, HBAO+). `aostr [strength]`: the current area's
//!   ambient occlusion strength in memory, written again every frame and
//!   after every map change; without a value it stops and puts back the
//!   area's own.
//! - `viewshow 0|1|2|3`, in the debug view: 0 each mesh in a tint of its
//!   own; 1, 2, 3 each hit's kept vertices against
//!   the bottom level's (green the same, magenta not, grey no copy, yellow
//!   the characters), its vertex colour, its texture coordinates' fraction;
//!   `viewshow 4`: its colour from the colour table before any light (grey
//!   no copy or no table, magenta no entry for its texture, blue the back
//!   of a face the game culls); `viewshow 5`: what shades it (green the
//!   plain family, red the three-material ones, plus blue where its
//!   texture coordinates scroll, at half without the shadow map's term,
//!   black no family).
//! - `lights <show> [name]`: the point lights per pixel, from the frame's
//!   upload list against the traced scene, while anything traces:
//!   `show` 0 paints nothing, 1 the lights in range, 2 those facing, 3
//!   those a traced ray reaches, 4 the facing ones blocked near the light
//!   (red), reached (green) and blocked elsewhere (blue), 5 the scene in
//!   grey, each with the lights in view marked; 6 and 7 trace with and
//!   without the light rays but count nothing, for timing; with a name, the
//!   next traced frame's counts and the projection's inverse go to that
//!   file (`rt::view::lights`).
//! - `hitcheck <show> [name]`: the colour the hit shading gives the surface
//!   each pixel shows against the game's, while anything traces and
//!   `hitshade` is on; `aoopt 0` or `1` first, as HBAO+ darkens the game's
//!   colour and leaves no fog's share to compare: `show` 0 paints nothing, 1 the game's colour, 2
//!   the hit's colour where the eye's ray met the pixel's surface and
//!   shaded it, 3 how far the two are apart there, 4 what each ray met
//!   (green shaded, yellow not, red another depth, blue a character); with
//!   a name, the next traced frame's samples go to that file
//!   (`rt::view::hitcheck`).
//!   `pscensus <name>`: the samples each pixel shader draws in the next
//!   main pass, per draw, into that file.
//!   `plight 0|1|2|3|4`: the point lights' traced shadows: off, traced,
//!   traced with the fills untraced, only the light the trace takes away,
//!   every light whole (`rt::view::point`). `ptune [size] [soft] [reach]
//!   [turned] [least] [flags] [off] [ramp] [floor] [refine] [grid] [leaf]`: the
//!   lights' radius their penumbrae spread by, the mask filter's deviation
//!   in metres on the surface, how far from the light nothing blocks it, the cosine
//!   down to which a facet turned from a light is traced, the least share
//!   traced, flags (1 leaves the foliage the game's, 2 traces no leaf's or
//!   character's own surface and leaves those the game's, 4 casts every ray
//!   whatever the pass before found, 8 gives each of the lights at one place
//!   its own slot, 512 traces only the eye's rays, 1024 finds every ray's
//!   nearest blocker, 2048 casts an eye ray for every pixel refined, 4096
//!   one for every 2 x 2 block, 8192 traces no leaf's own surface, 16384
//!   traces the leaves with the surfaces' rules and blur, a leaf passing
//!   its own mesh and a texel beside a leaf's whose ray passes the leaves
//!   reading the surface behind, 65536 traces the sun again only at a pixel
//!   whose texels toward it differ from its own, 131072 keeps every slot's
//!   pipelines with the sun alone or only the last slots in use, 262144
//!   traces the leaves' own surfaces with no point light in a slot, 524288
//!   patches a draw none of whose lights takes a slot, 1048576
//!   traces no sun before the frame's first receiver gives its inputs,
//!   2097152 has the foliage read its own texel of its mask, not bilinear
//!   among the four round it), how far
//!   off the traced surface a foliage pixel takes the mask whole and over
//!   how much more the game's light comes back, the filter's least
//!   deviation in pixels, the deviation in pixels below which a pixel at a
//!   shadow's edge is traced again (0 never), and the deviation in pixels a
//!   hard edge already shows, taken off the filter's in quadrature, and how
//!   far from a leaf no leaf blocks it; none, or a word that
//!   is not a number, keeps the built-in one.
//!   `precords [x y]`: the next mask pass logs a 16 x 9 grid of its
//!   samples' lights and blockers, over the target or every 12 pixels around
//!   (x, y), and what each light's probe met.
//! - `shsoft <degrees>`: the sun's radius for the traced shadows' penumbrae.
//!   `shrows 1|4`: 1 forces one shadow mask texel row per pixel row, 4
//!   keeps the default. `nogroups 0|1`: 1 leaves the group objects' draws
//!   out of the scene.
//! - `waterleaves 0|1`: whether the reflections' rays test the leaves.
//!   `hitshade 0|1`: whether the static meshes' vertices, colours and
//!   materials are kept for the reflections' hits; send it before the
//!   first warp. `watershade 0|1`: 0 leaves the hits unshaded while
//!   `hitshade` is on. `watershow <bits>`: 1 mirrors only the hits' own
//!   shaded colour, 2 writes it in place of the water's pixel, magenta
//!   where a hit has none, 4 stops the rays at the backs of culled faces.
//! - `nokept 1|0`: 1 leaves the instances the game did not draw this frame
//!   out of the traced scene. `late`: logs the next frame's static draws
//!   that only the late passes recorded.
//! - `grass mode 0|2`: the grass shadows' mode (0 the game's picture, 2
//!   cast). `grass filter|push|recv <value>`: the cast shadows' filter
//!   value, push and receiver values.
//!   `grasshold 0|1`: 1 holds the grass as it leans. `leantrace 0|1`: 0
//!   leaves the plants of the map's meshes upright in the traced scene.
//!   `leans`: logs what of them leaned there since the last `leans`.
//! - `shchars 0|1`: 0 leaves the characters on the game's shadow map.
//!   `skins`: logs the next frame's skinned draws with their groups.
//!   `actors`: lists the character objects; `actors <i> x y z` moves one,
//!   and with `pin [vx vy]` holds it there every frame, the spot moving at
//!   that speed, until the next `actors`. `cap <fps>`: the frame cap, 0 none.
//!   `freeze 0|1`: 1 runs no game step, so every frame draws the same moment.
//! - `act <action> 0|1`: holds one of the game's input actions down, as its
//!   bound key would; `binds` logs the actions' binding codes. `mask <bits>`:
//!   button bits added to the pad merger's.
//! - `tick <frames>`: frozen, lets the next frame's plan take that much
//!   time, in 60 FPS frames, once: 1 runs one step.
//! - `swing <name> <ticks> <frames> [x y w h]`: frozen, `ticks` times: one
//!   `tick`, then the frame that draws it, traced as in play from the scene
//!   of the frame before, three times over with that scene held: as the
//!   build draws it (`_a`), with `shchars 0` (`_b`) and with the traced
//!   shadows off (`_c`); then the same moment once the scene has caught up
//!   (`_d`). Each `_a` logs how many of its skinned draws the characters'
//!   trace does not hold, and how many static draws the scene holds
//!   elsewhere. Gives up after 120 s.
//! - `moved <name> <frames> <actor> <dx> <dy> <dz> <times> [x y w h]`:
//!   frozen, the drawn pose of an actor of `actors`' list, and of what is
//!   attached to it, moved by that much before each of the next `times`
//!   frames, and a `shot` burst whose frame 0 is the first of them. Each
//!   frame logs how much of the traced scene lags it, as `swing` does. The
//!   next step poses the actor where it stands.
//! - `leasttime <ms>`: the least time of a loading screen without a tip, 300
//!   in the game. `tips <0|1>`: the game's "Loading Screen Tips" option.
//! - `log <text>`: only logged. `quit`: ends the process at once.

use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::Duration;

use windows::Win32::Foundation::{SetLastError, WIN32_ERROR};
use windows::Win32::Graphics::Direct3D11::{
    D3D11_BOX, D3D11_CPU_ACCESS_READ, D3D11_MAP_READ, D3D11_MAPPED_SUBRESOURCE, D3D11_TEXTURE2D_DESC,
    D3D11_USAGE_STAGING, ID3D11Texture2D,
};
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_FORMAT_B8G8R8A8_UNORM_SRGB, DXGI_FORMAT_B8G8R8X8_UNORM,
    DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, DXGI_FORMAT_R10G10B10A2_UNORM,
};
use windows::Win32::Graphics::Dxgi::IDXGISwapChain;
use windows::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS, PROCESS_MEMORY_COUNTERS_EX};
use windows::Win32::System::Threading::{GetCurrentProcess, TerminateProcess};
use windows::Win32::UI::WindowsAndMessaging::{MB_ICONWARNING, MB_OK, MB_SETFOREGROUND, MB_TOPMOST, MessageBoxW};
use windows::core::w;
use windows::core::Interface;

use crate::fixes::commands::{CGAME, GAME_MAIN, MAP_MODE};
use crate::utils::{ModuleInfo, SignatureHook, find, find_import, log, log_error, read, rip_target, write, write_code};

/// `XINPUT_STATE`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Pad {
    packet: u32,
    buttons: u16,
    left_trigger: u8,
    right_trigger: u8,
    sticks: [i16; 4],
}

static PAD: Mutex<Pad> = Mutex::new(Pad { packet: 0, buttons: 0, left_trigger: 0, right_trigger: 0, sticks: [0; 4] });
static KEYS: [AtomicBool; 256] = [const { AtomicBool::new(false) }; 256];
/// The field camera's yaw goal turn per frame, in degrees, as `f32` bits.
static PAN: AtomicU32 = AtomicU32::new(0);
/// `turn`'s yaw and pitch per burst frame and at the start, in degrees.
static TURN: Mutex<([f32; 2], [f32; 2])> = Mutex::new(([0.0; 2], [0.0; 2]));
static CGLOBAL: AtomicUsize = AtomicUsize::new(0);
/// A game write the command thread hands to the main thread, made with CGlobal.
type Change = Box<dyn FnOnce(usize) + Send>;
/// The changes the next [`frame`] makes, between two of the game's updates.
static ON_MAIN: Mutex<Vec<Change>> = Mutex::new(Vec::new());
/// An actor, by its index in the object list, where every [`frame`] puts
/// it, and how fast that spot moves along x and y, in metres a second,
/// since when.
static PINNED: Mutex<Option<Pin>> = Mutex::new(None);
/// The input actions held down, and the button bits added to the pad
/// merger's.
static ACTIONS: [AtomicBool; 64] = [const { AtomicBool::new(false) }; 64];
static BUTTONS: AtomicU32 = AtomicU32::new(0);
/// The input object in CGlobal, and its actions' binding codes.
const INPUT: usize = 0x16b2d0;
const BINDINGS: usize = 0x114;
type Pin = (usize, [f32; 3], [f32; 2], std::time::Instant);

/// `[CGlobal+0x172178]` is CGame; its scene state at +0x251bf0 is 0x20 in
/// gameplay, and GameMain is at +0x251bf8. The field camera is GameMain+0x1e18;
/// `Camera_UpdateManualFollow` (0x140202790) eases its yaw toward the goal at
/// +0xb7c (degrees), and its pitch toward the goal at +0xb80, which it eases
/// back only while Adol moves. Adol is the actor at CGame+0x2e61f8, placed at
/// +0x400.
const SCENE_STATE: usize = 0x251bf0;
/// GameMain's field camera: projection +0x0, eye +0x180, look +0x190.
const CAMERA: usize = 0x1e18;
const YAW_GOAL: usize = CAMERA + 0xb7c;
const PITCH_GOAL: usize = CAMERA + 0xb80;
const LEADER: usize = 0x2e61f8;
/// GameMain's open requests, which the field update (`GameMain_Update`,
/// 0x140288610) takes like the bound key and then clears: the camp menu,
/// the area map and the world map.
const CAMP_REQUEST: usize = 0x1815fc;
const AREA_MAP_REQUEST: usize = 0x181600;
const WORLD_MAP_REQUEST: usize = 0x181610;
/// GameMain's fishing request, taken like the fishing key when fishing can
/// start, and cleared, by the same update.
const FISHING_REQUEST: usize = 0x181614;
/// GameMain's fast-travel request (the `"warpinfo"` block) and the path of
/// the map loaded now.
const WARP_INFO: usize = 0x19a410;
const MAP_PATH: usize = 0x22920;
/// Flag 0x196, SF_ENTRY (`CGame+0x2c6a10 + 4 * 0x196`): 0 in play, 0x65 and
/// 0x66 during fast travel, 1 to 3 during a door's map change.
const SF_ENTRY: usize = 0x2c7068;
/// The fishing manager at CGame+0x2ec588: its state at +0x2958 (0 idle,
/// 2 aiming, 8 to 0xb waiting for and striking a bite, 0xe to 0x11 the
/// fight), the code `Fishing_GetStartBlocker` (0x1401542f0) stores at
/// +0x25bc every frame (0xd: fishing can start), and the speed lines'
/// vertex count at +0x3268 and their alpha's change per step at +0x3270
/// (`FishMgr_BuildSpeedLines` 0x1401525e0 adds it to the alpha +0x326c).
const FISHING: usize = 0x2ec588;
/// GameMain's current area index (`i32`) and its areas of 0x1ce0 bytes,
/// each with the ambient occlusion strength at +0x2d0 and the area's own at
/// +0x2dc, as the map's `[SSAO]` blend sets both (`Arg_RunChunks`
/// 0x140426500, chunk 0x401e).
const AREA_INDEX: usize = 0x1df4;
const AREA_SIZE: usize = 0x1ce0;
const AO_STRENGTH: usize = 0x2d0;
const AREA_AO_STRENGTH: usize = 0x2dc;

/// The strength `aostr` holds every area at, as `f32` bits; NaN holds none.
static HELD_AO_STRENGTH: AtomicU32 = AtomicU32::new(u32::MAX);

/// `Mem_AllocNamed(size, tag, mode, hint, 1, 0)`.
type AllocNamed = unsafe extern "system" fn(usize, *const u8, i32, usize, i32, usize) -> usize;

/// The game's fast-travel table and allocator, found by [`install`].
struct Warps {
    alloc: AllocNamed,
    /// The globals holding the row count (`i32`), the rows and the string pool.
    count: usize,
    rows: usize,
    pool: usize,
}

/// One fast-travel destination: a 0x50-byte row of the table loaded from
/// `text/mapwarp.csv`. `[0]` is the warp id, `[5..8]` x, y, z, `[9]` the yaw
/// in radians, and `[10]` and `[11]` the pool offsets of the display name and
/// the map path (`map/mp1105/mp1105.arg`).
#[derive(Clone)]
struct Row {
    id: i32,
    place: [f32; 4],
    name: String,
    path: String,
}

static WARPS: OnceLock<Warps> = OnceLock::new();
/// The destination the next frame starts fast travel to, once the game allows it.
static WARP_TO: Mutex<Option<Row>> = Mutex::new(None);
/// What the pending fast travel waits for, as last logged.
static WARP_WAITS: Mutex<&str> = Mutex::new("");
/// Whether the last request got its block from the game's allocator.
static WARP_STARTED: AtomicBool = AtomicBool::new(false);

fn warp_rows() -> Vec<Row> {
    let Some(w) = WARPS.get() else { return Vec::new() };
    let (count, rows, pool) = unsafe { (read::<i32>(w.count), read::<usize>(w.rows), read::<usize>(w.pool)) };
    if rows == 0 || pool == 0 {
        return Vec::new();
    }
    let text = |offset: i32| narrow(pool.wrapping_add_signed(offset as isize) as *const u8);
    (0..count.max(0) as usize)
        .map(|i| {
            let r = unsafe { read::<[i32; 20]>(rows + i * 0x50) };
            Row { id: r[0], place: [5, 6, 7, 9].map(|j| f32::from_bits(r[j] as u32)), name: text(r[10]), path: text(r[11]) }
        })
        .collect()
}

/// The warp ids of the crystals this save has touched. GameMain+0x22f84
/// holds 0x640 map icons of 0x24 bytes: the kind (`i16`) at +0, the warp id
/// at +0x20. Kind 0xd, SMI_CHECKED_WARPPT, is a touched crystal, and the
/// warp menu offers fast travel only from such icons.
fn touched_crystals(game_main: usize) -> Vec<i32> {
    (0..0x640)
        .map(|i| game_main + 0x22f84 + i * 0x24)
        .filter(|&icon| unsafe { read::<i16>(icon) } == 0xd)
        .map(|icon| unsafe { read::<i32>(icon + 0x20) })
        .collect()
}

/// Why fast travel to `id` cannot start now, or `None`.
///
/// How it was found: `GameMain_Update` (0x140288610) runs the fast-travel
/// steps only inside `CGame+0x2c7070 == 0`, no menu at GameMain+0x1e10,
/// `CGame+0x2c7100 != 1`, GameMain+0x185768 and +0x18576c both 0 with stop
/// flags `CGame+0x2ebbb0 & 0x208` clear, and GameMain+0x19a9c1 and +0x19a9c5
/// both 0. The warp menu (`WarpMenu_RequestWarpToIcon`, 0x140310cb0) refuses
/// when SF_CANUSE_MAPWARP (CGame+0x2c726c) is below 0, and
/// `Warp_IsDestinationDisabled` (0x1402ef8c0) when SF_WARP_DISABLED
/// (CGame+0x2c7274) or SF_CANTSAVE (+0x2c7080) is set or the id is in the
/// 0xff-ended list of 0x80 signed bytes at GameMain+0x19afa8. The loading
/// and saving flags are CGame+0x2c7064 and +0x2c705c; the queued events run
/// from read index CGame+0x2ebba8 to write index +0x2ebbac.
fn warp_blocker(cgame: usize, game_main: usize, id: i32) -> Option<&'static str> {
    let int = |at: usize| unsafe { read::<i32>(at) };
    let byte = |at: usize| unsafe { read::<u8>(at) };
    let ptr = |at: usize| unsafe { read::<usize>(at) };
    let disabled = (0..0x80).map(|i| byte(game_main + 0x19afa8 + i) as i8).take_while(|&v| v != -1).any(|v| v as i32 == id);
    [
        ("no leader", ptr(cgame + LEADER) == 0),
        ("a map change runs", int(cgame + SF_ENTRY) != 0 || ptr(game_main + WARP_INFO) != 0),
        ("loading", int(cgame + 0x2c7064) != 0),
        ("saving", int(cgame + 0x2c705c) != 0),
        ("a menu is open", ptr(game_main + 0x1e10) != 0),
        ("CGame+0x2c7070 is set", int(cgame + 0x2c7070) != 0),
        ("CGame+0x2c7100 is 1", int(cgame + MAP_MODE) == 1),
        ("GameMain+0x185768 or +0x18576c is set", int(game_main + 0x185768) != 0 || int(game_main + 0x18576c) != 0),
        ("GameMain+0x19a9c1 or +0x19a9c5 is set", byte(game_main + 0x19a9c1) != 0 || byte(game_main + 0x19a9c5) != 0),
        ("stop flags 0x208 are set", int(cgame + 0x2ebbb0) & 0x208 != 0),
        ("events are queued", int(cgame + 0x2ebba8) != int(cgame + 0x2ebbac)),
        ("fast travel is off (SF_CANUSE_MAPWARP)", int(cgame + 0x2c726c) < 0),
        ("fast travel is disabled (SF_WARP_DISABLED or SF_CANTSAVE)", int(cgame + 0x2c7274) != 0 || int(cgame + 0x2c7080) != 0),
        ("this destination is disabled", disabled),
    ]
    .into_iter()
    .find_map(|(why, blocked)| blocked.then_some(why))
}

/// Starts fast travel to `row` the way the warp menu does after its Yes.
///
/// How it was found: `WarpMenu_RequestWarpToIcon` (0x140310cb0) allocates
/// `Mem_AllocNamed(0x118, "warpinfo", 0, 0, 1, 0)` into GameMain+0x19a410,
/// copies the row's map path to +0, sets x, y, z and yaw at +0x104 with
/// `Vec4_Set` (0x140403790), zeroes the step count at +0x114, then sets
/// SF_ENTRY to 0x65 and CGame+0x2c6a5c to the warp id.
/// `GameMain_Update` (0x140288610) then counts +0x114 each step: in 0x65 it
/// fades out, copies the path to GameMain+0x22920, queues the map load
/// (`Deferred_Push(0xc)`) and moves to 0x66; in 0x66 the first step casts a
/// segment 1.5 straight down from the row's position
/// (`Collision_Segment` 0x1402c0030, called at 0x14028c699) and places the
/// leader on its hit, or at the position itself when it hits nothing, from
/// where he falls; it turns him to the row's yaw, the party behind him, and
/// snaps the camera; step 5 fades in and step 0xf frees the block with
/// `Mem_Free` (0x1403c6700) and clears GameMain+0x19a410, after which the next
/// step sets SF_ENTRY back to 0.
///
/// Why it works: these are the menu's own writes, made on the main thread
/// between two frames, into a block from the allocator `Mem_Free` takes back.
/// The menu also drops the queued events under the event lock; starting only
/// with no events queued leaves that lock alone.
fn start_warp(cgame: usize, game_main: usize, row: &Row) -> bool {
    let w = WARPS.get().unwrap();
    let block = unsafe { (w.alloc)(0x118, c"warpinfo".as_ptr() as *const u8, 0, 0, 1, 0) };
    if block == 0 {
        return false;
    }
    unsafe {
        std::ptr::copy_nonoverlapping(row.path.as_ptr(), block as *mut u8, row.path.len());
        write(block + row.path.len(), 0u8);
        write(block + 0x104, row.place);
        write(block + 0x114, 0i32);
        write(game_main + WARP_INFO, block);
        write(cgame + 0x2c6a5c, row.id);
        write(cgame + SF_ENTRY, 0x65i32);
    }
    true
}

/// The current area of `game_main`.
fn area(game_main: usize) -> usize {
    game_main.wrapping_add_signed(unsafe { read::<i32>(game_main + AREA_INDEX) } as isize * AREA_SIZE as isize)
}

/// CGame and GameMain while in gameplay; none before the first frame
/// publishes CGlobal.
fn in_game(cglobal: usize) -> Option<(usize, usize)> {
    if cglobal == 0 {
        return None;
    }
    let cgame = unsafe { read::<usize>(cglobal + CGAME) };
    if cgame == 0 || unsafe { read::<i32>(cgame + SCENE_STATE) } != 0x20 {
        return None;
    }
    let game_main = unsafe { read::<usize>(cgame + GAME_MAIN) };
    (game_main != 0).then_some((cgame, game_main))
}

/// On the main thread before every frame: makes the writes the command
/// thread handed over, starts a requested fast travel once the game allows
/// it, holds the area's ambient occlusion strength, turns the camera by the
/// pan.
pub fn frame(cglobal: usize) {
    CGLOBAL.store(cglobal, Relaxed);
    for change in ON_MAIN.lock().unwrap().drain(..) {
        change(cglobal);
    }
    if let Some(m) = MOVE.lock().unwrap().as_mut()
        && m.left > 0
    {
        m.left -= 1;
        super::fixed_step::shift(cglobal, m.actor, m.by);
    }
    if let Some((index, to, speed, since)) = *PINNED.lock().unwrap()
        && let Some(&object) = super::fixed_step::objects(cglobal).get(index)
    {
        let t = since.elapsed().as_secs_f32();
        unsafe { write(object + 0x400, [to[0] + speed[0] * t, to[1] + speed[1] * t, to[2]]) };
    }
    let mut warp_to = WARP_TO.lock().unwrap();
    if let Some(row) = warp_to.as_ref() {
        let why = match in_game(cglobal) {
            None => Some("not in gameplay"),
            Some((cgame, game_main)) => {
                let why = warp_blocker(cgame, game_main, row.id);
                if why.is_none() {
                    WARP_STARTED.store(start_warp(cgame, game_main, row), Relaxed);
                    *warp_to = None;
                }
                why
            }
        };
        let mut waits = WARP_WAITS.lock().unwrap();
        if let Some(why) = why
            && *waits != why
        {
            log(&format!("autotest: warp waits: {why}"));
        }
        *waits = why.unwrap_or("");
    }
    drop(warp_to);
    let strength = f32::from_bits(HELD_AO_STRENGTH.load(Relaxed));
    if !strength.is_nan() && let Some((_, game_main)) = in_game(cglobal) {
        unsafe { write(area(game_main) + AO_STRENGTH, strength) };
    }
    let pan = f32::from_bits(PAN.load(Relaxed));
    if pan != 0.0 && let Some((_, game_main)) = in_game(cglobal) {
        let goal = game_main + YAW_GOAL;
        unsafe { write(goal, read::<f32>(goal) + pan) };
    }
}
static ORIGINALS: OnceLock<[usize; 8]> = OnceLock::new();

/// A pending screenshot burst, filled one frame per `Present`.
struct Burst {
    prefix: PathBuf,
    frames: usize,
    region: Option<[u32; 4]>,
    staged: Vec<ID3D11Texture2D>,
}

static BURST: Mutex<Option<Burst>> = Mutex::new(None);
static WRITTEN: Mutex<Vec<(PathBuf, Vec<u8>)>> = Mutex::new(Vec::new());
/// A pending shadow-map dump: the file and the side of the square around Adol.
static SHADOW_DUMP: Mutex<Option<(PathBuf, u32)>> = Mutex::new(None);

/// Whether the harness holds the input action `action` down.
pub fn action_down(action: i32) -> bool {
    ACTIONS.get(action as usize).is_some_and(|a| a.load(Relaxed))
}

/// The button bits the harness adds to the pad merger's.
pub fn buttons() -> u32 {
    BUTTONS.load(Relaxed)
}

/// A pending `swing`: the ticks left, each tick's length, where the current
/// tick stands (0 the next Present starts one, 1 to 3 it shoots `_a`, `_b`,
/// `_c`, 4 the scene catches up, 5 it shoots `_d`), and whether the traced
/// shadows were on before `_c` switched them off.
struct Swing {
    prefix: PathBuf,
    region: Option<[u32; 4]>,
    ticks: u32,
    frames: f32,
    done: u32,
    phase: u8,
    traced: bool,
}

static SWING: Mutex<Option<Swing>> = Mutex::new(None);

/// The drawn field camera's turn about its eye, yaw right then pitch up in
/// degrees: `turn`'s start, plus its step for each frame a pending `shot`
/// burst has copied, so a burst's frame k lies k steps from the start
/// whenever the burst began.
pub fn camera_turn() -> [f32; 2] {
    let (step, start) = *TURN.lock().unwrap();
    let copied = BURST.lock().unwrap().as_ref().map_or(0, |b| b.staged.len()) as f32;
    [0, 1].map(|i| start[i] + step[i] * copied)
}

/// A pending `moved`: the actor, its move before each frame, and the frames
/// still to move it before. It stays until its burst is copied.
struct Move {
    actor: usize,
    by: [f32; 3],
    left: u32,
}

static MOVE: Mutex<Option<Move>> = Mutex::new(None);

/// Whether a `swing` or a `moved` is pending, whose shots log the scene's
/// lag.
pub fn swinging() -> bool {
    SWING.lock().unwrap().is_some() || MOVE.lock().unwrap().is_some()
}

/// Whether the virtual keyboard holds `key` down.
pub fn key_down(key: i32) -> bool {
    KEYS.get(key as usize).is_some_and(|k| k.load(Relaxed))
}

/// What import slot `i` held before [`install`] hooked it.
///
/// # Safety
///
/// `T` must be that import's function pointer type.
unsafe fn original<T>(i: usize) -> T {
    unsafe { std::mem::transmute_copy(&ORIGINALS.get().unwrap()[i]) }
}

unsafe extern "system" fn xinput_get_state(index: u32, state: *mut Pad) -> u32 {
    if index == 0 {
        unsafe { *state = *PAD.lock().unwrap() };
        return 0;
    }
    unsafe { original::<unsafe extern "system" fn(u32, *mut Pad) -> u32>(0)(index, state) }
}

fn wide(p: *const u16) -> String {
    if p.is_null() {
        return String::new();
    }
    let len = (0..32768).take_while(|&i| unsafe { *p.add(i) } != 0).count();
    String::from_utf16_lossy(unsafe { std::slice::from_raw_parts(p, len) })
}

fn narrow(p: *const u8) -> String {
    if p.is_null() {
        return String::new();
    }
    unsafe { std::ffi::CStr::from_ptr(p as *const std::ffi::c_char) }.to_string_lossy().into_owned()
}

fn is_save(path: &str) -> bool {
    let path = path.to_ascii_lowercase();
    path.contains("savedata") || path.contains("savefile")
}

fn refuse(op: &str, path: &str) {
    log(&format!("autotest: refused {op} {path}"));
    unsafe { SetLastError(WIN32_ERROR(5)) };
}

/// Any access but reading, or any disposition but opening an existing file.
fn writes(access: u32, disposition: u32) -> bool {
    const READ_ONLY: u32 = 0x8000_0000 | 0x1 | 0x8 | 0x80 | 0x2_0000 | 0x10_0000;
    access & !READ_ONLY != 0 || disposition != 3
}

type CreateFileW = unsafe extern "system" fn(*const u16, u32, u32, *const c_void, u32, u32, isize) -> isize;
type CreateFileA = unsafe extern "system" fn(*const u8, u32, u32, *const c_void, u32, u32, isize) -> isize;

unsafe extern "system" fn create_file_w(
    p: *const u16, access: u32, share: u32, sa: *const c_void, disposition: u32, flags: u32, template: isize,
) -> isize {
    let path = wide(p);
    if is_save(&path) && writes(access, disposition) {
        refuse("CreateFileW", &path);
        return -1;
    }
    unsafe { original::<CreateFileW>(1)(p, access, share, sa, disposition, flags, template) }
}

unsafe extern "system" fn create_file_a(
    p: *const u8, access: u32, share: u32, sa: *const c_void, disposition: u32, flags: u32, template: isize,
) -> isize {
    let path = narrow(p);
    if is_save(&path) && writes(access, disposition) {
        refuse("CreateFileA", &path);
        return -1;
    }
    unsafe { original::<CreateFileA>(2)(p, access, share, sa, disposition, flags, template) }
}

unsafe extern "system" fn move_file_ex_w(from: *const u16, to: *const u16, flags: u32) -> i32 {
    if is_save(&wide(from)) || is_save(&wide(to)) {
        refuse("MoveFileExW", &format!("{} -> {}", wide(from), wide(to)));
        return 0;
    }
    unsafe { original::<unsafe extern "system" fn(*const u16, *const u16, u32) -> i32>(3)(from, to, flags) }
}

unsafe extern "system" fn copy_file_w(from: *const u16, to: *const u16, fail: i32) -> i32 {
    if is_save(&wide(to)) {
        refuse("CopyFileW", &wide(to));
        return 0;
    }
    unsafe { original::<unsafe extern "system" fn(*const u16, *const u16, i32) -> i32>(4)(from, to, fail) }
}

unsafe extern "system" fn delete_file_w(p: *const u16) -> i32 {
    if is_save(&wide(p)) {
        refuse("DeleteFileW", &wide(p));
        return 0;
    }
    unsafe { original::<unsafe extern "system" fn(*const u16) -> i32>(5)(p) }
}

unsafe extern "system" fn remove_directory_w(p: *const u16) -> i32 {
    if is_save(&wide(p)) {
        refuse("RemoveDirectoryW", &wide(p));
        return 0;
    }
    unsafe { original::<unsafe extern "system" fn(*const u16) -> i32>(6)(p) }
}

unsafe extern "system" fn set_file_attributes_w(p: *const u16, attributes: u32) -> i32 {
    if is_save(&wide(p)) {
        refuse("SetFileAttributesW", &wide(p));
        return 0;
    }
    unsafe { original::<unsafe extern "system" fn(*const u16, u32) -> i32>(7)(p, attributes) }
}

/// Refuses a start the harness did not make, and returns whether it did.
///
/// The harness writes `%TEMP%\ys8-autotest\armed` just before it starts
/// ys8.exe. A start that finds no such file written in the last 120 s is a
/// test build left in the game folder: it would play on with no saves and
/// the first controller replaced by the virtual pad. It says so in a message
/// box and ends the process when the box is closed. The box runs on a thread
/// of its own, which starts once `DllMain` returns: a window made under the
/// loader lock can deadlock on a DLL that the box or an overlay's window
/// hook loads. Nothing of the fix is installed, so until the box is closed
/// the game runs as it does without it. 120 s also covers the second ys8.exe
/// Steam starts when the exe is run directly, a few seconds after the first.
pub fn refuse_outside_harness() -> bool {
    let armed = std::fs::metadata(std::env::temp_dir().join("ys8-autotest").join("armed")).and_then(|m| m.modified());
    if armed.is_ok_and(|at| at.elapsed().is_ok_and(|age| age < Duration::from_secs(120))) {
        return false;
    }
    log_error("autotest: started outside the harness; this test build never saves, install the release build");
    std::thread::spawn(|| unsafe {
        MessageBoxW(
            None,
            w!("This is a test build of the fix, started outside its test harness. It never saves and takes over the first controller, so the game will close.\n\nInstall the release build of the fix before playing."),
            w!("Ys VIII fix: test build"),
            MB_OK | MB_ICONWARNING | MB_SETFOREGROUND | MB_TOPMOST,
        );
        let _ = TerminateProcess(GetCurrentProcess(), 1);
    });
    true
}

/// Puts the virtual pad and the save guard in the game's import table, makes
/// `Game_SaveData` return at once, finds the fast-travel table and starts
/// reading commands from `%TEMP%\ys8-autotest\autotest.in`, emptied first;
/// screenshots go beside it. Fails, leaving nothing hooked, unless every
/// signature and guarded import is found and the command file could be
/// emptied.
///
/// # Saves
///
/// How it was found: `Game_SaveData` (0x1401c01d0) writes every save, the
/// autosave `SaveSystem_Tick` (0x1401b6920) makes after a map load and the
/// save menu's. It builds the file image and starts the save worker; both
/// callers ignore its result. Its prologue, through the moves of its
/// arguments, is unique.
///
/// Why it works: a `RET` over the first byte starts no save worker, so the
/// save-in-progress flag CGame+0x2c705c stays 0 and no file is opened.
/// `SaveSystem_Tick` still clears the autosave request and its timer. The
/// hooks in ys8.exe's import table refuse any other write it makes under
/// the save folders; other modules' calls do not pass through that table.
///
/// # Fast-travel table
///
/// How it was found: the table loader (0x140323c90, called from
/// `CGame_InitSystems` 0x1401ba150) reads `text/mapwarp.csv` once at startup
/// and stores the row count, the rows and the string pool in three globals with
/// three adjacent moves; the signature is the `ADD` before them and the moves.
/// `Mem_AllocNamed` (0x1403c9110) has a unique prologue through its `CMP` of
/// the allocator's lock state.
pub fn install(module: &ModuleInfo) -> bool {
    let tag = "autotest";
    let dir = std::env::temp_dir().join("ys8-autotest");
    const SAVE_SIG: &str = "48 89 5C 24 10 55 57 41 56 48 83 EC 40 41 0F B6 F9 41 8B E8 4C 8B F2";
    const TABLE_SIG: &str = "48 03 D0 89 0D ?? ?? ?? ?? 48 89 05 ?? ?? ?? ?? 48 89 15 ?? ?? ?? ??";
    const ALLOC_SIG: &str = "48 89 5C 24 08 48 89 74 24 10 57 48 83 EC 20 83 3D ?? ?? ?? ?? 00 49 8B F1";
    let site = |signature| find(module, &SignatureHook { tag, signature, offset: 0 });
    let (Some(save), Some(table), Some(alloc)) = (site(SAVE_SIG), site(TABLE_SIG), site(ALLOC_SIG)) else {
        return false;
    };
    let hooks: [(&str, &str, usize); 8] = [
        ("XINPUT9_1_0.dll", "XInputGetState", xinput_get_state as *const () as usize),
        ("KERNEL32.dll", "CreateFileW", create_file_w as *const () as usize),
        ("KERNEL32.dll", "CreateFileA", create_file_a as *const () as usize),
        ("KERNEL32.dll", "MoveFileExW", move_file_ex_w as *const () as usize),
        ("KERNEL32.dll", "CopyFileW", copy_file_w as *const () as usize),
        ("KERNEL32.dll", "DeleteFileW", delete_file_w as *const () as usize),
        ("KERNEL32.dll", "RemoveDirectoryW", remove_directory_w as *const () as usize),
        ("KERNEL32.dll", "SetFileAttributesW", set_file_attributes_w as *const () as usize),
    ];
    let mut slots = [0; 8];
    for (slot, (dll, name, _)) in slots.iter_mut().zip(hooks) {
        let Some(at) = find_import(module, tag, dll, name) else { return false };
        *slot = at;
    }
    let _ = std::fs::create_dir_all(&dir);
    let commands = dir.join("autotest.in");
    if let Err(e) = std::fs::write(&commands, "") {
        log_error(&format!("autotest: cannot empty {}: {e}", commands.display()));
        return false;
    }
    let _ = ORIGINALS.set(slots.map(|slot| unsafe { read::<usize>(slot) }));
    for (slot, (_, name, hook)) in slots.into_iter().zip(hooks) {
        write_code(slot, &hook.to_le_bytes());
        log(&format!("{tag}: Hooked import {name} @ {}+{:x}", module.name, module.rva(slot)));
    }
    write_code(save, &[0xC3]);
    log(&format!("{tag}: Game_SaveData returns at once @ {}+{:x}", module.name, module.rva(save)));
    let _ = WARPS.set(Warps {
        alloc: unsafe { std::mem::transmute::<usize, AllocNamed>(alloc) },
        count: rip_target(table + 3, 2, 6),
        rows: rip_target(table + 9, 3, 7),
        pool: rip_target(table + 0x10, 3, 7),
    });
    std::thread::spawn(move || run(&commands, &dir));
    true
}

fn number(s: Option<&str>, default: i64) -> i64 {
    let Some(s) = s else { return default };
    let parsed = match s.strip_prefix("0x") {
        Some(hex) => i64::from_str_radix(hex, 16),
        None => s.parse(),
    };
    parsed.unwrap_or(default)
}

fn set_pad(change: impl FnOnce(&mut Pad)) {
    let mut pad = PAD.lock().unwrap();
    change(&mut pad);
    pad.packet = pad.packet.wrapping_add(1);
}

fn sleep(ms: i64) {
    std::thread::sleep(Duration::from_millis(ms.max(0) as u64));
}

/// Hands `change` to the main thread, whose updates read and write the same
/// fields, and waits up to 2 s for the next frame to make it, so a command
/// is done once the game can see its write.
fn on_main(change: impl FnOnce(usize) + Send + 'static) {
    ON_MAIN.lock().unwrap().push(Box::new(change));
    for _ in 0..200 {
        if ON_MAIN.lock().unwrap().is_empty() {
            return;
        }
        sleep(10);
    }
}

fn run(commands: &Path, shots: &Path) {
    let mut done = 0;
    loop {
        sleep(30);
        let Ok(text) = std::fs::read_to_string(commands) else { continue };
        // Only lines ended by a newline are complete.
        let lines: Vec<&str> = text.split_inclusive('\n').filter(|l| l.ends_with('\n')).map(str::trim).collect();
        done = done.min(lines.len());
        for line in &lines[done..] {
            done += 1;
            log(&format!("autotest: #{done} {line}"));
            execute(line, shots);
            log(&format!("autotest: #{done} done"));
        }
    }
}

/// `name` in the shots folder, or `None`, logged, unless it is a bare file
/// name: this DLL's own files pass the save guard, which watches only
/// ys8.exe's imports, and a joined absolute or `..` path would leave the
/// folder.
fn in_shots(shots: &Path, name: &str) -> Option<PathBuf> {
    if Path::new(name).file_name() == Some(std::ffi::OsStr::new(name)) {
        return Some(shots.join(name));
    }
    log_error(&format!("autotest: not a bare file name: {name}"));
    None
}

/// Waits until the pending burst's last frame is copied, and writes it.
fn write_burst() {
    for _ in 0..1000 {
        sleep(20);
        if BURST.lock().unwrap().is_none() {
            break;
        }
    }
    for (path, bytes) in WRITTEN.lock().unwrap().drain(..) {
        if let Err(e) = std::fs::write(&path, bytes) {
            log_error(&format!("autotest: cannot write {}: {e}", path.display()));
        }
    }
}

fn execute(line: &str, shots: &Path) {
    let mut words = line.split_whitespace();
    let command = words.next().unwrap_or("");
    let args: Vec<&str> = words.collect();
    let arg = |i: usize, default: i64| number(args.get(i).copied(), default);
    match command {
        "press" => {
            set_pad(|p| p.buttons = arg(0, 0) as u16);
            sleep(arg(1, 120));
            set_pad(|p| p.buttons = 0);
            sleep(120);
        }
        "hold" => set_pad(|p| p.buttons = arg(0, 0) as u16),
        "stick" => set_pad(|p| p.sticks = [0, 1, 2, 3].map(|i| arg(i, 0).clamp(-32768, 32767) as i16)),
        "key" => {
            let key = (arg(0, 0) as usize).min(255);
            KEYS[key].store(true, Relaxed);
            sleep(arg(1, 120));
            KEYS[key].store(false, Relaxed);
            sleep(120);
        }
        "wait" => sleep(arg(0, 0)),
        "act" => ACTIONS[(arg(0, 0) as usize).min(63)].store(arg(1, 1) == 1, Relaxed),
        "mask" => BUTTONS.store(arg(0, 0) as u32, Relaxed),
        "binds" => {
            let codes: [i32; 48] = match CGLOBAL.load(Relaxed) {
                0 => return,
                cglobal => unsafe { read(cglobal + INPUT + BINDINGS) },
            };
            log(&format!("autotest: binding codes by action: {codes:x?}"));
        }
        "tick" => {
            let frames = args.first().and_then(|x| x.parse::<f32>().ok()).unwrap_or(1.0);
            super::fixed_step::TICK.store(frames.to_bits(), Relaxed);
            sleep(100);
        }
        "times" => {
            let ended = TIMES.lock().unwrap().take();
            if let Some(times) = ended
                && let Err(e) = std::fs::write(&times.path, times.lines)
            {
                log_error(&format!("autotest: times: {e}"));
            }
            if let Some(path) = args.first().and_then(|name| in_shots(shots, name)) {
                let start = std::time::Instant::now();
                *TIMES.lock().unwrap() = Some(Times { path: path.with_extension("txt"), start, last: (start, plant_totals()), lines: String::new() });
            }
        }
        "swing" => {
            let region = (args.len() >= 7).then(|| [3, 4, 5, 6].map(|i| arg(i, 0) as u32));
            let frames = args.get(2).and_then(|x| x.parse::<f32>().ok()).unwrap_or(1.0);
            let Some(prefix) = in_shots(shots, args.first().copied().unwrap_or("swing")) else { return };
            *SWING.lock().unwrap() = Some(Swing { prefix, region, ticks: arg(1, 1).clamp(1, 64) as u32, frames, done: 0, phase: 0, traced: true });
            for _ in 0..6000 {
                sleep(20);
                if SWING.lock().unwrap().is_none() {
                    return;
                }
            }
            // Frames stopped coming: the commands after it must not run
            // with the scene held.
            if let Some(s) = SWING.lock().unwrap().take() {
                use super::rt::view::{TEST_HOLD_SCENE, shadow};
                TEST_HOLD_SCENE.store(false, Relaxed);
                shadow::TEST_NO_CHARACTERS.store(false, Relaxed);
                if s.phase == 3 {
                    shadow::test_switch(s.traced);
                }
                log_error(&format!("autotest: swing gave up at tick {} phase {}", s.done, s.phase));
            }
        }
        "shadowmap" => {
            let Some(path) = in_shots(shots, args.first().copied().unwrap_or("shadow")) else { return };
            let path = path.with_extension("raw");
            *SHADOW_DUMP.lock().unwrap() = Some((path, arg(1, 1024).clamp(16, 8192) as u32));
            for _ in 0..500 {
                sleep(20);
                if SHADOW_DUMP.lock().unwrap().is_none() {
                    break;
                }
            }
        }
        "filter" | "casters" | "aoopt" => {
            let field = match command {
                "filter" => 0x110,
                "casters" => 0x10c,
                _ => 0x124,
            };
            let value = arg(0, 2) as i32;
            on_main(move |_| match super::settings::pc_system() {
                Some(pc) => unsafe { write(pc + field, value) },
                None => log_error("autotest: no PC system"),
            });
        }
        "aostr" => match args.first().and_then(|x| x.parse::<f32>().ok()) {
            Some(strength) => HELD_AO_STRENGTH.store(strength.to_bits(), Relaxed),
            None => on_main(|cglobal| {
                HELD_AO_STRENGTH.store(u32::MAX, Relaxed);
                if let Some((_, game_main)) = in_game(cglobal) {
                    let area = area(game_main);
                    unsafe { write(area + AO_STRENGTH, read::<f32>(area + AREA_AO_STRENGTH)) };
                }
            }),
        },
        "shsoft" => match args.first().and_then(|x| x.parse::<f32>().ok()) {
            Some(radius) => super::rt::view::shadow::TEST_SUN_RADIUS.store(radius.to_bits(), Relaxed),
            None => log_error("autotest: shsoft <sun radius in degrees>"),
        },
        "shrows" => super::rt::view::shadow::TEST_ONE_ROW.store(arg(0, 4) == 1, Relaxed),
        "shchars" => super::rt::view::shadow::TEST_NO_CHARACTERS.store(arg(0, 1) == 0, Relaxed),
        "skins" => super::rt::view::skin::TEST_LOG_GROUPS.store(2, Relaxed),
        // Logs, then empties, how the skinned bottom levels were made and
        // how many skinned receivers read the mask; with a count, the next
        // that many shadow-pass layout changes and receivers that miss a
        // mesh traced nearly where they are log their details.
        "skinstats" => {
            use super::rt::view::{shadow::TEST_LOG_MATCH, shadow::TEST_MATCH, skin::TEST_BUILDS, skin::TEST_LOG_CHANGES};
            if let Some(n) = args.first().and_then(|x| x.parse::<u32>().ok()) {
                TEST_LOG_CHANGES.store(n, Relaxed);
                TEST_LOG_MATCH.store(n, Relaxed);
                return;
            }
            let builds = TEST_BUILDS.each_ref().map(|b| b.each_ref().map(|n| n.swap(0, Relaxed)));
            let m = TEST_MATCH.each_ref().map(|n| n.swap(0, Relaxed));
            let line = |b: [u32; 7]| format!("{} updated, built: {} first, {} order, {} draws, {} periodic, {} grown; {} empty", b[0], b[1], b[2], b[3], b[4], b[5], b[6]);
            log(&format!(
                "autotest: skin stats: main pass {}; shadow pass {}; over {} main passes {} skinned receivers: {} read the mask, {} mesh traced within 0.1 (largest difference {}), {} mesh not traced that near, {} mask not for them",
                line(builds[0]),
                line(builds[1]),
                m[0],
                m[5],
                m[1],
                m[2],
                f32::from_bits(m[6]),
                m[3],
                m[4]
            ));
        }
        "cap" => super::fixed_step::set_cap(arg(0, 0) as u32),
        "freeze" => super::fixed_step::FROZEN.store(arg(0, 1) == 1, Relaxed),
        "grasshold" => super::grass_sway::TEST_HOLD.store(arg(0, 1) == 1, Relaxed),
        "leantrace" => super::rt::view::lean::TEST_UPRIGHT.store(arg(0, 1) == 0, Relaxed),
        "leans" => {
            let [frames, meshes, triangles, vertices, built, most, bytes, ns, left] = super::rt::view::lean::TALLY.each_ref().map(|n| n.swap(0, Relaxed));
            let mean = |n: u64| n as f64 / frames.max(1) as f64;
            log(&format!(
                "autotest: leans {frames} frames, a frame {:.1} meshes, {:.0} triangles, {:.0} vertices, {:.1} us; {built} built; most {most} triangles, {bytes} bytes; {left} left upright",
                mean(meshes),
                mean(triangles),
                mean(vertices),
                mean(ns) / 1e3
            ));
        }
        "nogroups" => super::rt::view::TEST_NO_GROUPS.store(arg(0, 0) == 1, Relaxed),
        "nokept" => super::rt::view::TEST_NO_KEPT.store(arg(0, 1) == 1, Relaxed),
        "late" => super::rt::view::TEST_LOG_LATE.store(true, Relaxed),
        "waterleaves" => super::rt::view::water::TEST_NO_LEAVES.store(arg(0, 1) == 0, Relaxed),
        "hitshade" => super::rt::view::water::SHADE_HITS.store(arg(0, 1) == 1, Relaxed),
        "watershade" => super::rt::view::water::TEST_NO_SHADE.store(arg(0, 1) == 0, Relaxed),
        "watershow" => super::rt::view::water::TEST_SHOW.store(arg(0, 0) as u32, Relaxed),
        "grass" => {
            use super::grass_shadows as g;
            let value = args.get(1).and_then(|x| x.parse::<f32>().ok()).unwrap_or(0.0);
            match args.first().copied() {
                Some("mode") => g::TEST_MODE.store(arg(1, 2) as u8, Relaxed),
                Some("filter") => g::TEST[0].store(value.to_bits(), Relaxed),
                Some("push") => g::TEST[1].store(value.to_bits(), Relaxed),
                Some("recv") => g::TEST[2].store(value.to_bits(), Relaxed),
                _ => log_error("autotest: grass mode|filter|push|recv <value>"),
            }
        }
        "viewshow" => super::rt::view::SHOW_HITS.store(arg(0, 0) as u32, Relaxed),
        "lights" => {
            use super::rt::view::lights;
            lights::SHOW.store(arg(0, 0) as u32, Relaxed);
            let Some(name) = args.get(1) else { return };
            let Some(path) = in_shots(shots, name) else { return };
            *lights::DUMP.lock().unwrap() = Some(path);
            for _ in 0..500 {
                sleep(20);
                if lights::DUMP.lock().unwrap().is_none() {
                    return;
                }
            }
            lights::DUMP.lock().unwrap().take();
            log_error("autotest: lights: no traced frame took the dump");
        }
        "hitcheck" => {
            use super::rt::view::hitcheck;
            hitcheck::SHOW.store(arg(0, 0) as u32, Relaxed);
            let Some(name) = args.get(1) else { return };
            let Some(path) = in_shots(shots, name) else { return };
            *hitcheck::DUMP.lock().unwrap() = Some(path);
            for _ in 0..500 {
                sleep(20);
                if hitcheck::DUMP.lock().unwrap().is_none() {
                    return;
                }
            }
            hitcheck::DUMP.lock().unwrap().take();
            log_error("autotest: hitcheck: no traced frame took the dump");
        }
        "pscensus" => {
            use super::rt::view::lights;
            let Some(path) = in_shots(shots, args.first().copied().unwrap_or("census.tsv")) else { return };
            lights::arm(path);
            for _ in 0..1000 {
                sleep(20);
                if lights::CENSUS.lock().unwrap().is_none() {
                    return;
                }
            }
            lights::CENSUS.lock().unwrap().take();
            log_error("autotest: pscensus: no result in 20 s");
        }
        "mats" => {
            use super::rt::view::mats;
            mats::MATS.lock().unwrap().take();
            mats::ARMED.store(true, Relaxed);
            sleep(arg(0, 2000));
            mats::ARMED.store(false, Relaxed);
            match mats::MATS.lock().unwrap().take() {
                Some(m) => mats::log_all(&m),
                None => log_error("autotest: mats: no static draw while armed"),
            }
        }
        "plight" => super::rt::view::point::MODE.store(arg(0, 0).clamp(0, 4) as u8, Relaxed),
        "ptune" => {
            for (i, test) in super::rt::view::point::TEST_TUNE.iter().enumerate() {
                test.store(args.get(i).and_then(|s| s.parse::<f32>().ok()).map_or(u32::MAX, f32::to_bits), Relaxed);
            }
        }
        "precords" => {
            for (i, at) in super::rt::view::point::TEST_RECORDS_AT.iter().enumerate() {
                at.store(args.get(i).and_then(|s| s.parse::<u32>().ok()).map_or(0, |v| v + 1), Relaxed);
            }
            super::rt::view::point::TEST_RECORDS.store(true, Relaxed);
        }
        "shot" => {
            let region = (args.len() >= 6).then(|| [2, 3, 4, 5].map(|i| arg(i, 0) as u32));
            let frames = arg(1, 1).clamp(1, 64) as usize;
            let Some(prefix) = in_shots(shots, args.first().copied().unwrap_or("shot")) else { return };
            *BURST.lock().unwrap() = Some(Burst { prefix, frames, region, staged: Vec::new() });
            write_burst();
        }
        "moved" => {
            let float = |i: usize| args.get(i).and_then(|s| s.parse::<f32>().ok()).unwrap_or(0.0);
            let region = (args.len() >= 11).then(|| [7, 8, 9, 10].map(|i| arg(i, 0) as u32));
            let (frames, actor, by, left) = (arg(1, 1).clamp(1, 64) as usize, arg(2, 0) as usize, [3, 4, 5].map(float), arg(6, 1) as u32);
            let Some(prefix) = in_shots(shots, args.first().copied().unwrap_or("moved")) else { return };
            // Set between two frames, so the burst starts with the first one moved.
            on_main(move |_| {
                *MOVE.lock().unwrap() = Some(Move { actor, by, left });
                *BURST.lock().unwrap() = Some(Burst { prefix, frames, region, staged: Vec::new() });
            });
            write_burst();
            *MOVE.lock().unwrap() = None;
        }
        "turn" => {
            let at = |i: usize| args.get(i).and_then(|s| s.parse::<f32>().ok()).unwrap_or(0.0);
            *TURN.lock().unwrap() = ([at(0), at(1)], [at(2), at(3)]);
        }
        "pan" => PAN.store(args.first().and_then(|s| s.parse::<f32>().ok()).unwrap_or(0.0).to_bits(), Relaxed),
        "pos" => {
            let at = [0, 1, 2].map(|i| args.get(i).and_then(|s| s.parse::<f32>().ok()));
            if let [Some(x), Some(y), Some(z)] = at {
                on_main(move |cglobal| {
                    let leader = in_game(cglobal).map_or(0, |(cgame, _)| unsafe { read::<usize>(cgame + LEADER) });
                    if leader != 0 {
                        unsafe { write(leader + 0x400, [x, y, z]) };
                    }
                });
            }
        }
        // The characters in the object list, those whose type byte +0x78 is
        // set, with their index, id +0x18 and place +0x400; with an index
        // and a place, puts that one there.
        "actors" => {
            let to = [1, 2, 3].map(|i| args.get(i).and_then(|s| s.parse::<f32>().ok()));
            let index = args.first().and_then(|s| s.parse::<usize>().ok());
            *PINNED.lock().unwrap() = match (index, to, args.get(4).copied()) {
                (Some(index), [Some(x), Some(y), Some(z)], Some("pin")) => {
                    let speed = [5, 6].map(|i| args.get(i).and_then(|s| s.parse::<f32>().ok()).unwrap_or(0.0));
                    Some((index, [x, y, z], speed, std::time::Instant::now()))
                }
                _ => None,
            };
            on_main(move |cglobal| {
                for (i, object) in super::fixed_step::objects(cglobal).into_iter().enumerate() {
                    let kind = unsafe { read::<u32>(object + 0x78) };
                    if kind & 0xff == 0 {
                        continue;
                    }
                    match (index, to) {
                        (Some(index), [Some(x), Some(y), Some(z)]) if index == i => unsafe { write(object + 0x400, [x, y, z]) },
                        (Some(_), _) => {}
                        (None, _) => {
                            let id: String = unsafe { read::<[u8; 0x20]>(object + 0x18) }.iter().take_while(|&&c| c != 0).map(|&c| if c.is_ascii_graphic() { c as char } else { '?' }).collect();
                            let (shown, at) = unsafe { (read::<u8>(object + 0x19c), read::<[f32; 3]>(object + 0x400)) };
                            // A party member's or monster's shadow offset, +0x8f8, which
                            // ArgBase_DrawAllObjects (0x1402745b9) hands the shadow matrix.
                            let offset = if kind & 0x5 != 0 { format!(", shadow offset {}", unsafe { read::<f32>(object + 0x8f8) }) } else { String::new() };
                            log(&format!("autotest: actor {i} {id} kind {kind:#x} shown {shown} at {at:?}{offset}"));
                        }
                    }
                }
            });
        }
        "warp" => warp(&args),
        "camp" | "map" | "worldmap" => {
            let request = match command {
                "camp" => CAMP_REQUEST,
                "map" => AREA_MAP_REQUEST,
                _ => WORLD_MAP_REQUEST,
            };
            on_main(move |cglobal| match in_game(cglobal) {
                Some((_, game_main)) => unsafe { write(game_main + request, 1i32) },
                None => log_error("autotest: not in gameplay"),
            });
        }
        "fish" => {
            let rate = match (args.as_slice(), args.get(1).and_then(|x| x.parse::<f32>().ok())) {
                ([], _) => None,
                (["rays", _], Some(rate)) => Some(rate),
                _ => return log_error("autotest: fish [rays <alpha per step>]"),
            };
            on_main(move |cglobal| match (in_game(cglobal), rate) {
                (Some((_, game_main)), None) => unsafe { write(game_main + FISHING_REQUEST, 1i32) },
                (Some((cgame, _)), Some(rate)) => unsafe { write(cgame + FISHING + 0x3270, rate) },
                (None, _) => log_error("autotest: not in gameplay"),
            });
        }
        "yaw" | "pitch" => {
            let (goal, degrees) = (if command == "yaw" { YAW_GOAL } else { PITCH_GOAL }, arg(0, 0) as f32);
            on_main(move |cglobal| {
                if let Some((_, game_main)) = in_game(cglobal) {
                    unsafe { write(game_main + goal, degrees) };
                }
            });
        }
        "state" => {
            let cglobal = CGLOBAL.load(Relaxed);
            let cgame = if cglobal == 0 { 0 } else { unsafe { read::<usize>(cglobal + CGAME) } };
            let state = if cgame == 0 { -1 } else { unsafe { read::<i32>(cgame + SCENE_STATE) } };
            let mut line = format!("autotest: scene state {state:#x}");
            if let Some((cgame, game_main)) = in_game(cglobal) {
                let leader = unsafe { read::<usize>(cgame + LEADER) };
                if leader != 0 {
                    let at = unsafe { read::<[f32; 3]>(leader + 0x400) };
                    line += &format!(", Adol at {at:?}");
                }
                line += &format!(
                    ", map {}, SF_ENTRY {:#x}, yaw goal {}, pitch goal {}, AO strength {}",
                    narrow((game_main + MAP_PATH) as *const u8),
                    unsafe { read::<i32>(cgame + SF_ENTRY) },
                    unsafe { read::<f32>(game_main + YAW_GOAL) },
                    unsafe { read::<f32>(game_main + PITCH_GOAL) },
                    unsafe { read::<f32>(area(game_main) + AO_STRENGTH) }
                );
                let camera = unsafe { read::<[f32; 16]>(game_main + CAMERA) };
                line += &format!(
                    ", eye {:?}, look {:?}, projection x/y scale {} {}",
                    unsafe { read::<[f32; 3]>(game_main + CAMERA + 0x180) },
                    unsafe { read::<[f32; 3]>(game_main + CAMERA + 0x190) },
                    camera[0],
                    camera[5]
                );
                let fishing = cgame + FISHING;
                line += &format!(
                    ", fishing state {:#x} (start code {:#x}, {} ray vertices)",
                    unsafe { read::<i32>(fishing + 0x2958) },
                    unsafe { read::<i32>(fishing + 0x25bc) },
                    unsafe { read::<i32>(fishing + 0x3268) }
                );
                let view = &super::rt::view::LAST_MAX_DEPTH;
                line += &format!(
                    ", AO max depth {}, {} instances ({} kept undrawn), {} late skinned draws left out, {} cut-out draws left out, {} leaves ({} group instances)",
                    f32::from_bits(view.load(Relaxed)),
                    super::rt::view::LAST_INSTANCES.load(Relaxed),
                    super::rt::view::LAST_KEPT.load(Relaxed),
                    super::rt::view::LAST_DROPPED.load(Relaxed),
                    super::rt::view::LAST_CUT_OUT.load(Relaxed),
                    super::rt::view::LAST_LEAVES.load(Relaxed),
                    super::rt::view::LAST_GROUPED.load(Relaxed)
                );
                let [used, copies, uncoloured, frames, layer] = super::rt::view::LAST_COLOURS.each_ref().map(|n| n.load(Relaxed));
                line += &format!(", {used} colour entries ({copies} copies), {uncoloured} uncoloured instances, layer reads {layer} us in {frames} frames");
                let [late, only, back, soon] = super::rt::view::LAST_LATE.each_ref().map(|n| n.load(Relaxed));
                line += &format!(", {late} late static draws ({only} late only), {back} instances dropped in view drawn again ({soon} within 120 frames)");
                let [measure, blas, tlas, view, cpu, sync, wait] = super::rt::timing::LAST_MS.each_ref().map(|t| f32::from_bits(t.load(Relaxed)));
                line += &format!(
                    ", rt gpu ms: measure {measure:.3} blas {blas:.3} tlas {tlas:.3} view {view:.3}, rt cpu {cpu:.3} ms (GPU wait {wait:.3}, DXVK sync {sync:.3})"
                );
                use super::rt::view::skin;
                line += &format!(
                    ", {} bone palettes (largest {} B), {} skinned draws ({} vertices), {} skinned draws skipped",
                    skin::LAST_PALETTES.load(Relaxed),
                    skin::LAST_PALETTE_BYTES.load(Relaxed),
                    skin::LAST_SKINNED.load(Relaxed),
                    skin::LAST_SKIN_VERTICES.load(Relaxed),
                    skin::LAST_SKIN_SKIPPED.load(Relaxed)
                );
                use super::rt::view::water as w;
                // The pixel counts and the time are the last pass's, kept
                // through frames and maps that run none.
                let passes = w::LAST_WATER_PASSES.load(Relaxed);
                let of_pass = |n: &AtomicU32| if passes == 0 { 0 } else { n.load(Relaxed) };
                line += &format!(
                    ", water: {} draws ({} placed, {} unbuilt, {} stale), {passes} passes ({:.3} ms gpu), {} pixels, {} hits ({} off screen), {} sky, {} shaded, {} unshaded",
                    w::LAST_WATER_DRAWS.load(Relaxed),
                    w::LAST_WATER_PLACED.load(Relaxed),
                    w::LAST_WATER_UNBUILT.load(Relaxed),
                    w::LAST_WATER_STALE.load(Relaxed),
                    f32::from_bits(of_pass(&super::rt::timing::LAST_WATER_MS)),
                    of_pass(&w::LAST_WATER_PIXELS),
                    of_pass(&w::LAST_WATER_HITS),
                    of_pass(&w::LAST_WATER_OFFSCREEN),
                    of_pass(&w::LAST_WATER_MISSES),
                    of_pass(&w::LAST_WATER_SHADED),
                    of_pass(&w::LAST_WATER_UNSHADED)
                );
                use super::rt::view::shadow as s;
                let mask = s::LAST_SHADOW_MASK.load(Relaxed);
                line += &format!(
                    ", shadows: {} swapped ({} at t2), {} vanilla, mask {}x{}, {} mask passes, submit {}us, gpu {}us",
                    s::LAST_SHADOW_SUBSTITUTED.load(Relaxed),
                    s::LAST_SHADOW_AT_T2.load(Relaxed),
                    s::LAST_SHADOW_VANILLA.load(Relaxed),
                    mask >> 16,
                    mask & 0xffff,
                    s::LAST_SHADOW_PASSES.load(Relaxed),
                    s::LAST_SHADOW_SUBMIT_US.load(Relaxed),
                    s::LAST_SHADOW_GPU_US.load(Relaxed)
                );
            }
            log(&line);
        }
        "mem" => {
            let mb = |bytes: u64| bytes as f64 / (1 << 20) as f64;
            let mut process = PROCESS_MEMORY_COUNTERS_EX::default();
            let size = size_of::<PROCESS_MEMORY_COUNTERS_EX>() as u32;
            let _ = unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut process as *mut _ as *mut PROCESS_MEMORY_COUNTERS, size) };
            let vram = super::rt::vram().map_or("n/a".into(), |(used, budget)| format!("{:.1} MB of {:.1}", mb(used), mb(budget)));
            let buffers = super::rt::LIVE.each_ref().map(|v| v.load(Relaxed));
            let [meshes, blas, blocks, block_bytes, block_used, dead, copy_bytes, copy_used] = super::rt::view::LAST_POOL.each_ref().map(|v| v.load(Relaxed));
            let map = in_game(CGLOBAL.load(Relaxed)).map(|(_, game_main)| narrow((game_main + MAP_PATH) as *const u8)).unwrap_or_default();
            let [vertices, layouts, drawn, reading, surveyor] = super::grass_sway::plants::HELD_BYTES.each_ref().map(|v| mb(v.load(Relaxed)));
            log(&format!(
                "autotest: plants hold vertices {vertices:.1} MB, layouts {layouts:.1} MB, drawn copies {drawn:.1} MB, buffers being read {reading:.1} MB, the surveyor {surveyor:.1} MB"
            ));
            log(&format!(
                "autotest: mem map {map}, vram {vram}, private {:.1} MB, working set {:.1} MB, rt buffers {} ({:.1} MB), \
                 bottom levels {meshes} ({:.1} MB), blocks {blocks} ({:.1} MB, {:.1} MB handed out), dead {dead}, kept vertices {:.1} MB ({:.1} MB handed out)",
                mb(process.PrivateUsage as u64),
                mb(process.WorkingSetSize as u64),
                buffers[0],
                mb(buffers[1]),
                mb(blas),
                mb(block_bytes),
                mb(block_used),
                mb(copy_bytes),
                mb(copy_used)
            ));
        }
        "dump" => {
            let Some(path) = in_shots(shots, &format!("{}.dmp", args.first().copied().unwrap_or("hang"))) else { return };
            match super::diagnostics::write_dump(&path) {
                Ok(()) => log(&format!("autotest: wrote {}", path.display())),
                Err(e) => log_error(&format!("autotest: dump failed: {e}")),
            }
        }
        "leasttime" => super::loading::probe::set_least_time(arg(0, 0) as u32),
        "tips" => {
            if let Some((cgame, _)) = in_game(CGLOBAL.load(Relaxed)) {
                unsafe { write::<u8>(cgame + 0x250168, (arg(0, 0) == 1) as u8) };
            }
        }
        "log" => {}
        "quit" => unsafe {
            let _ = TerminateProcess(GetCurrentProcess(), 0);
        },
        _ => log_error(&format!("autotest: unknown command {line}")),
    }
}

/// `warp list` logs the fast-travel table. `warp <id>` travels to a crystal
/// this save has touched and returns once the party stands there and
/// SF_ENTRY is back to 0, or after 90 s of waiting for the warp to start or
/// 90 s of waiting for it to finish. `warp <id> <map path> x y z [yaw]`
/// travels as to that crystal but lands on the given map and spot instead;
/// the game catches the party only on ground up to 1.5 below z, so from
/// higher it falls, and a long fall ends in a game over.
fn warp(args: &[&str]) {
    let arg = args.first().copied().unwrap_or("list");
    let Some((_, game_main)) = in_game(CGLOBAL.load(Relaxed)) else {
        return log_error("autotest: warp: not in gameplay");
    };
    let rows = warp_rows();
    let touched = touched_crystals(game_main);
    if arg == "list" {
        let here = narrow((game_main + MAP_PATH) as *const u8);
        for (i, r) in rows.iter().enumerate() {
            let marks = [(touched.contains(&r.id), ", touched"), (r.path == here, ", here")].map(|(on, mark)| if on { mark } else { "" });
            log(&format!("autotest: warp row {i} id {} {} \"{}\" at {:?}{}{}", r.id, r.path, r.name, r.place, marks[0], marks[1]));
        }
        return;
    }
    let id = number(Some(arg), -1) as i32;
    let Some(mut row) = rows.into_iter().find(|r| r.id == id) else {
        return log_error(&format!("autotest: warp: no row has id {arg}"));
    };
    if let [_, path, place @ ..] = args
        && let [Some(x), Some(y), Some(z)] = [0, 1, 2].map(|i| place.get(i).and_then(|s| s.parse::<f32>().ok()))
    {
        row.path = path.to_string();
        row.place = [x, y, z, place.get(3).and_then(|s| s.parse().ok()).unwrap_or(0.0)];
    }
    // The path and its NUL fill the warp block up to the place at +0x104.
    if row.path.len() >= 0x104 {
        return log_error("autotest: warp: map path too long");
    }
    if !touched.contains(&id) {
        return log_error(&format!("autotest: warp {id}: this save has not touched that crystal"));
    }
    let start = std::time::Instant::now();
    let late = |since: std::time::Instant| since.elapsed() > Duration::from_secs(90);
    WARP_STARTED.store(false, Relaxed);
    *WARP_TO.lock().unwrap() = Some(row.clone());
    while WARP_TO.lock().unwrap().is_some() {
        if late(start) && WARP_TO.lock().unwrap().take().is_some() {
            return log_error(&format!("autotest: warp {id} never started: {}", WARP_WAITS.lock().unwrap()));
        }
        sleep(20);
    }
    if !WARP_STARTED.load(Relaxed) {
        return log_error(&format!("autotest: warp {id}: the game's allocator returned nothing"));
    }
    let begun = std::time::Instant::now();
    let arrived = loop {
        sleep(20);
        if let Some((cgame, game_main)) = in_game(CGLOBAL.load(Relaxed))
            && unsafe { read::<usize>(game_main + WARP_INFO) == 0 && read::<i32>(cgame + SF_ENTRY) == 0 }
        {
            break Some((cgame, game_main));
        }
        if late(begun) {
            break None;
        }
    };
    let Some((cgame, game_main)) = arrived else {
        let cgame = in_game(CGLOBAL.load(Relaxed)).map_or(0, |(cgame, _)| cgame);
        let entry = if cgame == 0 { -1 } else { unsafe { read::<i32>(cgame + SF_ENTRY) } };
        return log_error(&format!("autotest: warp {id} did not finish in 90 s (SF_ENTRY {entry:#x})"));
    };
    let leader = unsafe { read::<usize>(cgame + LEADER) };
    let at = if leader == 0 { [f32::NAN; 3] } else { unsafe { read::<[f32; 3]>(leader + 0x400) } };
    log(&format!(
        "autotest: warp {id} done in {} ms: map {}, Adol at {at:?}, row at {:?}",
        start.elapsed().as_millis(),
        narrow((game_main + MAP_PATH) as *const u8),
        &row.place[..3]
    ));
}

/// The frames noted by `times`: when it started, the last frame and its totals,
/// and a line for each.
struct Times {
    path: PathBuf,
    start: std::time::Instant,
    last: (std::time::Instant, [u64; 4]),
    lines: String,
}

static TIMES: Mutex<Option<Times>> = Mutex::new(None);

/// The totals of the plants' draws' nanoseconds, the leaning meshes, their
/// triangles and the bottom levels built.
fn plant_totals() -> [u64; 4] {
    let tally = |i: usize| super::rt::view::lean::TALLY[i].load(Relaxed);
    [super::grass_sway::plants::SPENT_IN_ALL.load(Relaxed), tally(1), tally(2), tally(4)]
}

/// Notes the frame for `times`.
fn note_time() {
    use std::fmt::Write;
    if let Some(times) = TIMES.lock().unwrap().as_mut() {
        let (now, totals) = (std::time::Instant::now(), plant_totals());
        let [spent, meshes, triangles, built]: [u64; 4] = std::array::from_fn(|i| totals[i].saturating_sub(times.last.1[i]));
        let ms = |from| now.duration_since(from).as_secs_f64() * 1e3;
        let _ = writeln!(times.lines, "{:.3} {:.3} {:.4} {meshes} {triangles} {built}", ms(times.start), ms(times.last.0), spent as f64 / 1e6);
        times.last = (now, totals);
    }
}

/// Before `IDXGISwapChain::Present`: copies the back buffer for a pending
/// burst, and once it has every frame, maps them into bitmaps.
pub fn present(chain: *mut c_void) {
    note_time();
    if let Some((path, side)) = SHADOW_DUMP.lock().unwrap().take() {
        match dump_shadow_map(&path, side) {
            Ok(line) => log(&format!("autotest: {line}")),
            Err(e) => log_error(&format!("autotest: shadow map dump failed: {e}")),
        }
    }
    let Some(chain) = (unsafe { IDXGISwapChain::from_raw_borrowed(&chain) }) else { return };
    swing(chain);
    let mut burst = BURST.lock().unwrap();
    let Some(b) = burst.as_mut() else { return };
    if MOVE.lock().unwrap().is_some() {
        let [skinned, posed, moved] = super::rt::view::LAST_LAG.each_ref().map(|n| n.load(Relaxed));
        log(&format!(
            "autotest: moved {} frame {}: {posed} of {skinned} skinned draws not among the characters traced, {moved} static draws moved",
            b.prefix.file_name().unwrap_or_default().to_string_lossy(),
            b.staged.len()
        ));
    }
    let result: windows::core::Result<()> = (|| {
        b.staged.push(staged(chain, b.region)?);
        if b.staged.len() < b.frames {
            return Ok(());
        }
        let mut written = WRITTEN.lock().unwrap();
        for (i, staged) in b.staged.iter().enumerate() {
            let name = format!("{}_{i:02}.bmp", b.prefix.display());
            if let Some(bitmap) = bitmap(staged)? {
                written.push((PathBuf::from(name), bitmap));
            }
        }
        Ok(())
    })();
    if let Err(e) = result {
        log_error(&format!("autotest: screenshot failed: {e}"));
        *burst = None;
    } else if burst.as_ref().is_some_and(|b| b.staged.len() >= b.frames) {
        *burst = None;
    }
}

/// A CPU-readable copy of `region` of the back buffer, or of all of it.
fn staged(chain: &IDXGISwapChain, region: Option<[u32; 4]>) -> windows::core::Result<ID3D11Texture2D> {
    unsafe {
        let buffer: ID3D11Texture2D = chain.GetBuffer(0)?;
        let device = buffer.GetDevice()?;
        let context = device.GetImmediateContext()?;
        let mut desc = D3D11_TEXTURE2D_DESC::default();
        buffer.GetDesc(&mut desc);
        let [x, y, w, h] = region.unwrap_or([0, 0, desc.Width, desc.Height]);
        let (w, h) = (w.min(desc.Width.saturating_sub(x)), h.min(desc.Height.saturating_sub(y)));
        let staging_desc = D3D11_TEXTURE2D_DESC {
            Width: w,
            Height: h,
            MipLevels: 1,
            ArraySize: 1,
            Usage: D3D11_USAGE_STAGING,
            BindFlags: 0,
            CPUAccessFlags: D3D11_CPU_ACCESS_READ.0 as u32,
            MiscFlags: 0,
            ..desc
        };
        let mut staging = None;
        device.CreateTexture2D(&staging_desc, None, Some(&mut staging))?;
        let staging = staging.unwrap();
        let region = D3D11_BOX { left: x, top: y, front: 0, right: x + w, bottom: y + h, back: 1 };
        context.CopySubresourceRegion(&staging, 0, 0, 0, 0, &buffer, 0, Some(&region));
        Ok(staging)
    }
}

/// The bitmap file of a [`staged`] copy; `None`, logged, for a format
/// [`bmp`] does not know.
fn bitmap(staged: &ID3D11Texture2D) -> windows::core::Result<Option<Vec<u8>>> {
    unsafe {
        let context = staged.GetDevice()?.GetImmediateContext()?;
        let mut desc = D3D11_TEXTURE2D_DESC::default();
        staged.GetDesc(&mut desc);
        let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
        context.Map(staged, 0, D3D11_MAP_READ, 0, Some(&mut mapped))?;
        let rows = std::slice::from_raw_parts(mapped.pData as *const u8, (mapped.RowPitch * desc.Height) as usize);
        let bitmap = bmp(rows, mapped.RowPitch as usize, desc.Width as usize, desc.Height as usize, desc.Format);
        context.Unmap(staged, 0);
        if bitmap.is_none() {
            log_error(&format!("autotest: back buffer format {:?} not supported", desc.Format));
        }
        Ok(bitmap)
    }
}

/// One Present of a pending `swing`. The frame just drawn is the one the
/// last Present's settings asked for: a tick stored here is planned right
/// after this Present and drawn by the next frame, whose scene build the
/// hold stored with it skips, so that frame and the two after it trace the
/// scene of the frame before the tick.
fn swing(chain: &IDXGISwapChain) {
    use super::rt::view::{LAST_LAG, TEST_HOLD_SCENE, shadow};
    let mut pending = SWING.lock().unwrap();
    let Some(s) = pending.as_mut() else { return };
    let shoot = |s: &Swing, mode: &str| {
        let path = PathBuf::from(format!("{}_{:02}_{mode}.bmp", s.prefix.display(), s.done));
        match staged(chain, s.region).and_then(|copy| bitmap(&copy)) {
            Ok(Some(bytes)) => {
                if let Err(e) = std::fs::write(&path, bytes) {
                    log_error(&format!("autotest: cannot write {}: {e}", path.display()));
                }
            }
            Ok(None) => {}
            Err(e) => log_error(&format!("autotest: screenshot failed: {e}")),
        }
    };
    match s.phase {
        0 => {
            if s.done == s.ticks {
                *pending = None;
                return;
            }
            super::fixed_step::TICK.store(s.frames.to_bits(), Relaxed);
            TEST_HOLD_SCENE.store(true, Relaxed);
        }
        1 => {
            shoot(s, "a");
            let [skinned, posed, moved] = LAST_LAG.each_ref().map(|n| n.load(Relaxed));
            log(&format!(
                "autotest: swing {} tick {}: {posed} of {skinned} skinned draws not among the characters traced, {moved} static draws moved",
                s.prefix.file_name().unwrap_or_default().to_string_lossy(),
                s.done
            ));
            shadow::TEST_NO_CHARACTERS.store(true, Relaxed);
        }
        2 => {
            shoot(s, "b");
            shadow::TEST_NO_CHARACTERS.store(false, Relaxed);
            s.traced = shadow::test_switch(false);
        }
        3 => {
            shoot(s, "c");
            shadow::test_switch(s.traced);
            TEST_HOLD_SCENE.store(false, Relaxed);
        }
        4 => {}
        _ => {
            shoot(s, "d");
            let [skinned, posed, moved] = LAST_LAG.each_ref().map(|n| n.load(Relaxed));
            if posed + moved != 0 {
                log(&format!("autotest: swing tick {}: the scene has not caught up: {posed} of {skinned} skinned, {moved} static", s.done));
            }
            s.done += 1;
        }
    }
    s.phase = (s.phase + 1) % 6;
}

/// Writes the 24-bit depth of the shadow map, one little-endian `u32` per
/// texel, in a `side` x `side` square centred on Adol's shadow-map texel.
/// The shadow map is CGame+0x251bb8's render target; its depth buffer is
/// record+0x10 and that buffer's view +0x20. The light's view and projection
/// are GameMain+0x1da94 and +0x1dad4 (row-vector).
fn dump_shadow_map(path: &Path, side: u32) -> Result<String, String> {
    let (cgame, game_main) = in_game(CGLOBAL.load(Relaxed)).ok_or("not in gameplay")?;
    unsafe {
        let record = read::<usize>(cgame + 0x251bb8);
        let depth = if record == 0 { 0 } else { read::<usize>(record + 0x10) };
        let view = if depth == 0 { 0 } else { read::<usize>(depth + 0x20) } as *mut c_void;
        let view = windows::Win32::Graphics::Direct3D11::ID3D11DepthStencilView::from_raw_borrowed(&view).ok_or("no shadow map")?;
        let texture: ID3D11Texture2D = view.GetResource().and_then(|r| r.cast()).map_err(|e| e.to_string())?;
        let mut desc = D3D11_TEXTURE2D_DESC::default();
        texture.GetDesc(&mut desc);
        let leader = read::<usize>(cgame + LEADER);
        let at = if leader == 0 { [0.0; 3] } else { read::<[f32; 3]>(leader + 0x400) };
        let lv = read::<[f32; 16]>(game_main + 0x1da94);
        let lp = read::<[f32; 16]>(game_main + 0x1dad4);
        let mul = |v: [f32; 4], m: &[f32; 16]| -> [f32; 4] { std::array::from_fn(|c| (0..4).map(|r| v[r] * m[r * 4 + c]).sum()) };
        let clip = mul(mul([at[0], at[1], at[2], 1.0], &lv), &lp);
        let (u, v, z) = (clip[0] / clip[3] * 0.5 + 0.5, 0.5 - clip[1] / clip[3] * 0.5, clip[2] / clip[3]);
        let side = side.min(desc.Width).min(desc.Height);
        let cx = ((u * desc.Width as f32) as i64 - side as i64 / 2).clamp(0, (desc.Width - side) as i64) as u32;
        let cy = ((v * desc.Height as f32) as i64 - side as i64 / 2).clamp(0, (desc.Height - side) as i64) as u32;
        let device = texture.GetDevice().map_err(|e| e.to_string())?;
        let context = device.GetImmediateContext().map_err(|e| e.to_string())?;
        let staging_desc = D3D11_TEXTURE2D_DESC {
            Usage: D3D11_USAGE_STAGING,
            BindFlags: 0,
            CPUAccessFlags: D3D11_CPU_ACCESS_READ.0 as u32,
            MiscFlags: 0,
            ..desc
        };
        let mut staging = None;
        device.CreateTexture2D(&staging_desc, None, Some(&mut staging)).map_err(|e| e.to_string())?;
        let staging = staging.ok_or("no staging texture")?;
        context.CopyResource(&staging, &texture);
        let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
        context.Map(&staging, 0, D3D11_MAP_READ, 0, Some(&mut mapped)).map_err(|e| e.to_string())?;
        let mut out = Vec::with_capacity((side * side * 4) as usize);
        for y in cy..cy + side {
            let row = (mapped.pData as *const u8).add(y as usize * mapped.RowPitch as usize) as *const u32;
            for x in cx..cx + side {
                out.extend_from_slice(&(*row.add(x as usize) & 0xff_ffff).to_le_bytes());
            }
        }
        context.Unmap(&staging, 0);
        std::fs::write(path, out).map_err(|e| e.to_string())?;
        Ok(format!(
            "shadow map {}x{} {:?}: {side}x{side} at ({cx}, {cy}) -> {}; Adol {at:?} at uv ({u}, {v}) depth {z}; light view {lv:?} proj {lp:?}",
            desc.Width, desc.Height, desc.Format, path.display()
        ))
    }
}

/// A top-down 32-bit BMP of `w` x `h` pixels in `format`, from rows `pitch`
/// bytes apart.
fn bmp(rows: &[u8], pitch: usize, w: usize, h: usize, format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT) -> Option<Vec<u8>> {
    let size = 54 + w * h * 4;
    let mut out = Vec::with_capacity(size);
    out.extend_from_slice(b"BM");
    out.extend_from_slice(&(size as u32).to_le_bytes());
    out.extend_from_slice(&[0; 4]);
    out.extend_from_slice(&54u32.to_le_bytes());
    out.extend_from_slice(&40u32.to_le_bytes());
    out.extend_from_slice(&(w as i32).to_le_bytes());
    out.extend_from_slice(&(-(h as i32)).to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&32u16.to_le_bytes());
    out.extend_from_slice(&[0; 24]);
    for y in 0..h {
        let row = &rows[y * pitch..y * pitch + w * 4];
        for px in row.as_chunks::<4>().0 {
            let bgra = match format {
                DXGI_FORMAT_R8G8B8A8_UNORM | DXGI_FORMAT_R8G8B8A8_UNORM_SRGB => [px[2], px[1], px[0], 255],
                DXGI_FORMAT_B8G8R8A8_UNORM | DXGI_FORMAT_B8G8R8A8_UNORM_SRGB | DXGI_FORMAT_B8G8R8X8_UNORM => {
                    [px[0], px[1], px[2], 255]
                }
                DXGI_FORMAT_R10G10B10A2_UNORM => {
                    let v = u32::from_le_bytes([px[0], px[1], px[2], px[3]]);
                    let c = |shift: u32| ((v >> shift & 0x3ff) >> 2) as u8;
                    [c(20), c(10), c(0), 255]
                }
                _ => return None,
            };
            out.extend_from_slice(&bgra);
        }
    }
    Some(out)
}
