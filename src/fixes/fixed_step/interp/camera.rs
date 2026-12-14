//! The camera channel: the field camera, the shadow camera fitted to it, the
//! point lights and the directional light it puts in view space, and the
//! projection the battle popups cache from it.

use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use super::{Channel, Tally, distance, game_main, lerp, mix};
use crate::utils::{ModuleInfo, SignatureHook, detour_at, find, lock, log, read, write};

// GameMain fields.
const CAMERA: usize = 0x1e18;
const LIGHTS: usize = 0x14508; // the packed point lights, 0x20 bytes each, view-space xyz first
const LIGHT_COUNT: usize = 0x1bf08; // i32, LIGHTS+0x7a00
const LIGHT_SIZE: usize = 0x20;
const MAX_LIGHTS: i32 = 0x40;
const LIGHT_DIR: usize = 0x1dba4; // the directional light, world space
const LIGHT_DIR_VIEW: usize = 0x1dbb4; // minus LIGHT_DIR in view space, then w

// Camera fields.
const VIEW: usize = 0x80;
const EYE_LOOK: usize = 0x180; // eye +0x180, look +0x190
const SHADOW: usize = 0x620; // the shadow fit's matrices, to +0x6df
const SHADOW_LEN: usize = 0xc0;
const TARGET_EYE: usize = 0x6e0; // target +0x6e0, final eye +0x6f0
const NEAR_FAR: usize = 0x744;
const ASPECT: usize = 0x830;
const SPLITS: usize = 0x874; // the shadow fit's distances, to +0x87f
const SPLITS_LEN: usize = 12;
const OWNER: usize = 0x8d8; // GameMain, once the camera is set up
const PRESCAM: usize = 0x938;
const PRESCAM_STATE: usize = 0x9d0;
const PRESCAM_FRAMES: usize = 0x28; // in the PreSCam state: updates its ease has left

/// CGlobal+0xdc, the look target the map draw culls by.
const LOOK_TARGET: usize = 0xdc;
// `ProjectToRect`'s cached matrix, and its key: the Present count it was built at.
const PROJECTION: usize = 0x16bb38;
const PROJECTION_KEY: usize = 0x172110;
const PRESENTS: usize = 0x6450c; // R+0x644fc, u32, +1 per Present

/// An eye or target move above this share of the eye-to-look distance, and
/// above `MIN_JUMP`, is a cut.
const JUMP: f32 = 0.5;
const MIN_JUMP: f32 = 1.0;
/// Such a move is a cut only above this many times the same point's move
/// over the step before: a fast but steady sweep is motion.
const SURGE: f32 = 2.0;
/// An FOV change above this ratio is a cut.
const FOV_JUMP: f32 = 1.5;
/// Cuts logged per summary period; the rest are only counted.
const LOGGED_CUTS: u32 = 10;

/// `Camera_GetFov(camera)`.
type GetFovFn = unsafe extern "system" fn(usize) -> f32;
/// `Camera_FitShadowCamera(camera, cascades)`.
type FitShadowFn = unsafe extern "system" fn(usize, i32);

static GET_FOV: OnceLock<GetFovFn> = OnceLock::new();
/// The camera whose FOV the window holds, 0 outside A..B, and that FOV's bits.
static FOV_CAMERA: AtomicUsize = AtomicUsize::new(0);
static FOV: AtomicU32 = AtomicU32::new(0);

/// The cuts since the last summary or since interpolation switched on. A
/// takes it while it holds the window's lock.
static CUTS: Mutex<Cuts> = Mutex::new(Cuts::NEW);

struct Cuts {
    count: u32,
    by_what: Tally,
}

impl Cuts {
    const NEW: Self = Self { count: 0, by_what: Tally::NEW };
}

/// The camera's discontinuity between `prev` and `cur`.
struct Cut {
    what: &'static str,
    detail: String,
}

/// Counts a cut, and logs the first `LOGGED_CUTS` of a period.
fn count(cut: &Cut) {
    let mut c = lock(&CUTS);
    c.count += 1;
    c.by_what.add(cut.what);
    if c.count <= LOGGED_CUTS {
        log(&format!("fixed step: camera cut, {}", cut.detail));
    }
}

/// The cuts since the last call, for the fixed step's summary.
pub(super) fn take_summary() -> String {
    let c = std::mem::replace(&mut *lock(&CUTS), Cuts::NEW);
    format!("{} camera cuts{}", c.count, c.by_what)
}

/// `Camera_GetFov` 0x140205cf0: the window's FOV for its camera while A..B is
/// open.
unsafe extern "system" fn get_fov(camera: usize) -> f32 {
    if camera == FOV_CAMERA.load(Relaxed) {
        return f32::from_bits(FOV.load(Relaxed));
    }
    unsafe { GET_FOV.get().unwrap()(camera) }
}

/// The camera fields the draw reads.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Shot {
    /// Projection +0x0, the second projection +0x40, view +0x80 and
    /// view-projection +0xc0.
    matrices: [f32; 64],
    eye_look: [f32; 8],
    target_eye: [f32; 8],
    near_far: [f32; 2],
    aspect: f32,
    look_target: [f32; 4],
    /// The result of `Camera_GetFov` 0x140205cf0.
    fov: f32,
    /// The PreSCam mode and the updates its ease has left, while
    /// `Camera_GetFov` 0x140205cf0 uses the PreSCam formula.
    prescam: Option<(i32, i32)>,
}

impl Shot {
    /// # Safety
    ///
    /// `camera` is GameMain's camera, and `Camera_GetFov` 0x140205cf0 is
    /// detoured.
    unsafe fn read(cglobal: usize, camera: usize) -> Self {
        unsafe {
            let mode = read::<i32>(camera + PRESCAM);
            let state = read::<usize>(camera + PRESCAM_STATE);
            Self {
                matrices: read(camera),
                eye_look: read(camera + EYE_LOOK),
                target_eye: read(camera + TARGET_EYE),
                near_far: read(camera + NEAR_FAR),
                aspect: read(camera + ASPECT),
                look_target: read(cglobal + LOOK_TARGET),
                fov: GET_FOV.get().unwrap()(camera),
                prescam: (mode > 0 && state != 0).then(|| (mode, read::<i32>(state + PRESCAM_FRAMES))),
            }
        }
    }

    /// # Safety
    ///
    /// `camera` is GameMain's camera.
    unsafe fn write(&self, cglobal: usize, camera: usize) {
        unsafe {
            write(camera, self.matrices);
            write(camera + EYE_LOOK, self.eye_look);
            write(camera + TARGET_EYE, self.target_eye);
            write(camera + NEAR_FAR, self.near_far);
            write(camera + ASPECT, self.aspect);
            write(cglobal + LOOK_TARGET, self.look_target);
        }
    }

    fn blend(&self, cur: &Self, t: f32) -> Self {
        Self {
            matrices: mix(self.matrices, cur.matrices, t),
            eye_look: mix(self.eye_look, cur.eye_look, t),
            target_eye: mix(self.target_eye, cur.target_eye, t),
            near_far: mix(self.near_far, cur.near_far, t),
            aspect: lerp(self.aspect, cur.aspect, t),
            look_target: mix(self.look_target, cur.look_target, t),
            fov: lerp(self.fov, cur.fov, t),
            prescam: cur.prescam,
        }
    }

    fn view(&self) -> [f32; 16] {
        std::array::from_fn(|i| self.matrices[VIEW / 4 + i])
    }

    fn eye(&self) -> [f32; 3] {
        [self.eye_look[0], self.eye_look[1], self.eye_look[2]]
    }

    fn look(&self) -> [f32; 3] {
        [self.eye_look[4], self.eye_look[5], self.eye_look[6]]
    }

    fn target(&self) -> [f32; 3] {
        [self.target_eye[0], self.target_eye[1], self.target_eye[2]]
    }

    fn final_eye(&self) -> [f32; 3] {
        [self.target_eye[4], self.target_eye[5], self.target_eye[6]]
    }
}

/// How far the eye and the target moved from `prev` to `cur`, each the larger
/// of its two copies.
fn motion(prev: &Shot, cur: &Shot) -> (f32, f32) {
    (
        distance(prev.eye(), cur.eye()).max(distance(prev.final_eye(), cur.final_eye())),
        distance(prev.look(), cur.look()).max(distance(prev.target(), cur.target())),
    )
}

/// Why the camera jumped from `prev` to `cur` in one step instead of moving,
/// if it did; `before` is the eye and target motion of the step before.
fn cut(prev: &Shot, cur: &Shot, before: (f32, f32)) -> Option<Cut> {
    match (prev.prescam, cur.prescam) {
        (Some(_), None) => return Some(Cut { what: "prescam", detail: "PreSCam released".into() }),
        (was, Some((mode, frames))) if was.map(|(m, _)| m) != Some(mode) && frames <= 0 => {
            return Some(Cut { what: "prescam", detail: format!("PreSCam {mode} started without an ease") });
        }
        _ => {}
    }
    let reach = [prev, cur]
        .iter()
        .flat_map(|s| [distance(s.eye(), s.look()), distance(s.final_eye(), s.target())])
        .fold(0.0, f32::max);
    let limit = (JUMP * reach).max(MIN_JUMP);
    let (eye, target) = motion(prev, cur);
    for (what, moved, before) in [("eye", eye, before.0), ("target", target, before.1)] {
        if moved > limit && moved > SURGE * before {
            return Some(Cut { what, detail: format!("{what} moved {moved:.2} after {before:.2}, limit {limit:.2}") });
        }
    }
    let ratio = prev.fov.max(cur.fov) / prev.fov.min(cur.fov);
    (ratio > FOV_JUMP).then(|| Cut {
        what: "fov",
        detail: format!("fov {:.4} to {:.4}, x{ratio:.2}, limit x{FOV_JUMP}", prev.fov, cur.fov),
    })
}

/// `d` times the 3x3 part of the row-vector matrix `m`, as a direction.
fn rotate(d: [f32; 3], m: &[f32; 16]) -> [f32; 3] {
    std::array::from_fn(|j| d[0] * m[j] + d[1] * m[4 + j] + d[2] * m[8 + j])
}

/// `p` times the row-vector matrix `m` (row-major, translation in row 3), as
/// a point.
fn transform(p: [f32; 3], m: &[f32; 16]) -> [f32; 3] {
    let r = rotate(p, m);
    std::array::from_fn(|j| r[j] + m[12 + j])
}

/// The inverse of an affine row-vector matrix (last column 0, 0, 0, 1), or
/// `None` if it is singular.
fn invert(m: &[f32; 16]) -> Option<[f32; 16]> {
    let a = |r: usize, c: usize| m[r * 4 + c];
    let cofactor = [
        [a(1, 1) * a(2, 2) - a(1, 2) * a(2, 1), a(1, 2) * a(2, 0) - a(1, 0) * a(2, 2), a(1, 0) * a(2, 1) - a(1, 1) * a(2, 0)],
        [a(0, 2) * a(2, 1) - a(0, 1) * a(2, 2), a(0, 0) * a(2, 2) - a(0, 2) * a(2, 0), a(0, 1) * a(2, 0) - a(0, 0) * a(2, 1)],
        [a(0, 1) * a(1, 2) - a(0, 2) * a(1, 1), a(0, 2) * a(1, 0) - a(0, 0) * a(1, 2), a(0, 0) * a(1, 1) - a(0, 1) * a(1, 0)],
    ];
    let det = a(0, 0) * cofactor[0][0] + a(0, 1) * cofactor[0][1] + a(0, 2) * cofactor[0][2];
    if !det.is_normal() {
        return None;
    }
    let mut inv = [0.0; 16];
    for r in 0..3 {
        for c in 0..3 {
            inv[r * 4 + c] = cofactor[c][r] / det;
        }
    }
    for c in 0..3 {
        inv[12 + c] = -(a(3, 0) * inv[c] + a(3, 1) * inv[4 + c] + a(3, 2) * inv[8 + c]);
    }
    inv[15] = 1.0;
    Some(inv)
}

/// Moves the packed lights' view-space positions from the view `from` to
/// `to`, and returns the positions it replaced.
///
/// # Safety
///
/// `gm` is GameMain.
unsafe fn move_lights(gm: usize, from: &[f32; 16], to: &[f32; 16]) -> Vec<[f32; 3]> {
    let Some(back) = invert(from) else {
        return Vec::new();
    };
    let count = unsafe { read::<i32>(gm + LIGHT_COUNT) }.clamp(0, MAX_LIGHTS) as usize;
    (0..count)
        .map(|i| {
            let at = gm + LIGHTS + i * LIGHT_SIZE;
            let p = unsafe { read::<[f32; 3]>(at) };
            unsafe { write(at, transform(transform(p, &back), to)) };
            p
        })
        .collect()
}

/// What A wrote over, for B.
struct Open {
    gm: usize,
    cur: Shot,
    shadow: Option<([u8; SHADOW_LEN], [u8; SPLITS_LEN])>,
    lights: Vec<[f32; 3]>,
    light_dir: [f32; 3],
    /// The projection cache's key and matrix.
    projection: (u32, [f32; 16]),
}

pub(super) struct Camera {
    fit_shadow: FitShadowFn,
    /// GameMain and its camera before the last step, or `cur` once A snapped.
    prev: Option<(usize, Shot)>,
    /// GameMain and its camera as the last D found it, and the eye and target
    /// motion from the D before to that one: the step before the last's.
    at_step: Option<(usize, Shot)>,
    before: (f32, f32),
    /// GameMain and its view at the end of the last step: the light upload's.
    upload_view: Option<(usize, [f32; 16])>,
    open: Option<Open>,
}

impl Channel for Camera {
    fn snapshot(&mut self, cglobal: usize) {
        let gm = game_main(cglobal);
        let now = (gm != 0).then(|| (gm, unsafe { Shot::read(cglobal, gm + CAMERA) }));
        self.before = match (self.at_step, now) {
            (Some((owner, then)), Some((gm, now))) if owner == gm => motion(&then, &now),
            _ => (0.0, 0.0),
        };
        self.at_step = now;
        self.prev = now;
    }

    fn step_end(&mut self, cglobal: usize) {
        let gm = game_main(cglobal);
        self.upload_view = (gm != 0).then(|| (gm, unsafe { read(gm + CAMERA + VIEW) }));
    }

    fn open(&mut self, cglobal: usize, alpha: f32, snap: bool) {
        let gm = game_main(cglobal);
        if gm == 0 {
            return;
        }
        let camera = gm + CAMERA;
        let cur = unsafe { Shot::read(cglobal, camera) };
        let prev = match self.prev {
            Some((owner, prev)) if owner == gm && !snap => match cut(&prev, &cur, self.before) {
                Some(jump) => {
                    count(&jump);
                    cur
                }
                None => prev,
            },
            _ => cur,
        };
        self.prev = Some((gm, prev));
        let shot = prev.blend(&cur, alpha);
        unsafe { shot.write(cglobal, camera) };
        FOV.store(shot.fov.to_bits(), Relaxed);
        FOV_CAMERA.store(camera, Relaxed);
        let shadow = (unsafe { read::<usize>(camera + OWNER) } == gm).then(|| unsafe {
            let saved = (read(camera + SHADOW), read(camera + SPLITS));
            (self.fit_shadow)(camera, 1);
            saved
        });
        let lights = match self.upload_view {
            Some((owner, view)) if owner == gm => unsafe { move_lights(gm, &view, &shot.view()) },
            _ => Vec::new(),
        };
        let light_dir = unsafe {
            let saved = read(gm + LIGHT_DIR_VIEW);
            write(gm + LIGHT_DIR_VIEW, rotate(read(gm + LIGHT_DIR), &shot.view()).map(|v| -v));
            saved
        };
        let projection = unsafe {
            let saved = (read(cglobal + PROJECTION_KEY), read(cglobal + PROJECTION));
            write(cglobal + PROJECTION_KEY, !read::<u32>(cglobal + PRESENTS));
            saved
        };
        self.open = Some(Open { gm, cur, shadow, lights, light_dir, projection });
    }

    fn close(&mut self, cglobal: usize) {
        let Some(open) = self.open.take() else {
            return;
        };
        FOV_CAMERA.store(0, Relaxed);
        let camera = open.gm + CAMERA;
        unsafe {
            write(cglobal + PROJECTION_KEY, open.projection.0);
            write(cglobal + PROJECTION, open.projection.1);
            write(open.gm + LIGHT_DIR_VIEW, open.light_dir);
            for (i, &p) in open.lights.iter().enumerate() {
                write(open.gm + LIGHTS + i * LIGHT_SIZE, p);
            }
            if let Some((shadow, splits)) = open.shadow {
                write(camera + SHADOW, shadow);
                write(camera + SPLITS, splits);
            }
            open.cur.write(cglobal, camera);
        }
    }

    fn forget(&mut self) {
        self.prev = None;
        self.at_step = None;
        self.upload_view = None;
        *lock(&CUTS) = Cuts::NEW;
    }
}

/// Blends the field camera GameMain+0x1e18 between the last two steps
/// inside the draw window, with its FOV, the shadow camera fitted to it, the
/// map's visible-group target, the point lights and the directional light
/// in view space, and the battle popups' cached projection; a cut shows the
/// last step.
///
/// # How it was found
///
/// - The draw reads the camera through `Camera_SelectActive` 0x140208e20
///   (camera, 0): the matrices +0x0..+0xff (projection, the second
///   projection, view +0x80, view-projection +0xc0), eye and look
///   +0x180..+0x19f, near and far +0x744/+0x748, the aspect +0x830 and
///   `Camera_GetFov` (0x140208e8c, 0x140209212). `Gradation_Draw` 0x140282000
///   calls `Camera_GetFov` too (0x14028241b).
/// - `Camera_GetFov` 0x140205cf0 is a leaf: `(+0x840 * +0x73c * +0x918 +
///   +0x820) * +0x828`, or with a PreSCam (+0x938 > 0 and the state +0x9d0
///   set) `state+0x20 * +0x840 * +0x918`. Each input eases per update and
///   each has writers that snap it, and `Camera_ReleasePreSCam` 0x140207e20
///   switches the formula. Its callers (0x1401fafbc, 0x1401ffe85,
///   0x140208e8c, 0x140209212, 0x14028241b, 0x14028d74e, 0x1402a4f85) keep
///   only non-volatile registers live across the call.
/// - `Camera_FitShadowCamera` 0x1401ffaa0 runs in the step from
///   `Field_UpdateLightDirection` 0x14027be00 with (camera, 1). It reads the
///   near plane, the projection's +0x28 and +0x38, the final eye +0x6f0, the
///   target +0x6e0, `Camera_GetFov`, the eye and look under a PreSCam, and
///   the light direction and shadow settings, which the draw leaves alone.
///   It writes only +0x874..+0x87f and the shadow matrices +0x620..+0x6df,
///   which `Camera_PublishShadowMatrices` 0x1402097e0 copies out at draw. It
///   reaches GameMain through +0x8d8.
/// - `Node_WriteVisibleGroups` 0x1403737d0 picks the visible map groups at
///   draw from R+0xcc = CGlobal+0xdc (0x140373829), the look target that
///   the matrix builds write next to the eye (0x1401ff9c6, 0x1401fbeb8).
/// - `GameMain_Update` 0x140288610 packs the point lights at 0x14028d78e:
///   `Light_CullSortUpload` 0x1401f3120 (GameMain+0x14508, view
///   GameMain+0x1e98, FOV from 0x14028d74e) writes up to 0x40 entries of 0x20
///   bytes, view-space xyz at +0x0, then radius, colour and falloff, and the
///   count at +0x7a00. It animates the lights per call, so it cannot run
///   again. `Mesh_BuildDrawConstants` 0x1403040b0, the list's only reader,
///   copies it into the constant buffers as the draw records a mesh.
/// - `Field_UpdateLightDirection` 0x14027be00, the only writer of
///   GameMain+0x1dbb4, runs in the step while GameMain+0x185768 is 0
///   (`Field_UpdateEnvironment` 0x1402794a0 tests it at 0x14027969e). It copies
///   the light direction into +0x1dba4 (0x14027c19c), transforms it by the 3x3
///   part of the view +0x1e98 (`Vec3_TransformNormal` at 0x14027c19f, w = 1)
///   and stores it times -1 at +0x1dbb4 (0x14027c1cd..0x14027c1de).
///   `SceneConstants_Copy` 0x14030ab30 and
///   `SceneConstants_SetShadowFlag` 0x14030b070 copy +0x1dbb4 into the scene
///   constants at 0x1406cb670. The draw calls them
///   (`Game_Draw3DPass` 0x14028e7d5, 0x14028e7e1,
///   `Camera_SelectActive` 0x140209419), and
///   `Mesh_BuildDrawConstants` (0x1403040d3) reads the block as it records.
/// - `ProjectToRect` 0x1401cfed0 with its last argument 1 reuses the matrix
///   at CGlobal+0x16bb38 while CGlobal+0x172110 equals R+0x644fc, which
///   each Present adds 1 to (0x14002f2f1). Otherwise it builds the matrix
///   and stores both. Steps store it after the Present
///   (`BtlParticles_SpawnFromWorld` 0x140260777, `Actor_UpdateFollowHeight`
///   0x140231e22), and the next draw's battle popups reuse it
///   (`CBattlePopup_DrawAll` 0x1403468f8 and 0x14034693d, with the camera
///   GameMain+0x1e18). `MMapPopup_Project` 0x14033ad20 guards its own call:
///   it saves the key and the matrix, sets the key to 0, and puts both back.
/// - Cuts: `Camera_UpdateFrame` 0x1401f9670 with R8D = 1 and about 15 snap
///   functions (`Camera_SnapToLeader` 0x140207950,
///   `Camera_ApplyImmediate` 0x140205980, `Camera_CommitGoal` 0x140205580 with
///   1, `Camera_SetOrbitView` 0x1402047c0 with 0 frames, ...) from the step,
///   the script queues in the post slot and the deferred work; the talk-zoom
///   snap of +0x840 (0x140289947, 0x140289ae7) changes only the FOV.
///   `Camera_BeginPreSCam` 0x140207010 seeds the PreSCam FOV from the current
///   one, and `Camera_UpdateFraming` 0x1401fd170 eases eye, target and FOV from
///   the last output over state+0x28 updates, counting it down. The eases a cut
///   test must pass: the follow resume after an event (0.35 of the gap per
///   update), +0x828 and +0x840 (0.25), actor zooms (10 updates or more).
///
/// Both signatures match once in `.text`. The `Camera_GetFov` detour
/// replaces its first instruction, the 7-byte `CMP`, which no branch
/// targets.
///
/// # Why it works
///
/// - A writes prev + (cur - prev) alpha over the fields above and
///   CGlobal+0xdc, and B writes cur back. Between two steps without a cut
///   the camera turns a few degrees at most, so the component-wise blend of
///   the matrices is a view between the two. Shake and sway are in the
///   matrices and blend with them. The blend of two rotations an angle
///   apart is shorter across the turn axis than a rotation, by up to the
///   cosine of half the angle, so what turns the drawn view back into world
///   space must invert its 3x3, not transpose it.
/// - FOV: `Camera_GetFov`'s result is taken through the original at D and
///   A, and the blend is returned for this camera from A to B; outside the
///   window, and for every other camera, the original runs.
/// - Shadows: A calls `Camera_FitShadowCamera(camera, 1)` after the blend,
///   so the shadow camera follows the drawn one; B puts its outputs back.
///   A skips it while +0x8d8 is not the camera's GameMain.
/// - Point lights: E keeps the view after each step, the one the upload
///   used. A moves every packed position from that view to the blended one
///   (world = p V_E^-1, p' = world V_blend; row vectors, affine views) and B
///   puts them back, so a frame without a step moves the step's list again.
///   Lights anchored to the camera keep the step's world position and trail
///   the blended camera by up to one step. When the upload skips a step
///   (GameMain+0x185768, +0x18576c or stop flags 0x208), the list is older
///   than E's view, as in vanilla, where it is drawn under a newer camera.
/// - Directional light: A writes -(+0x1dba4 times the blended view's 3x3)
///   over the xyz of +0x1dbb4, the step's own formula, and B puts the
///   step's value back. The draw's copies then light the scene with the
///   view it is drawn with. While +0x185768 is set the step skips the
///   update, and vanilla draws an older value under a newer camera; A
///   computes it from the drawn view.
/// - Battle popups: A writes the bitwise NOT of R+0x644fc as the cache key,
///   so the draw's first cached projection builds from the blended camera.
///   B puts the key and the matrix back, so the steps and the code after B
///   read the cache as they would without the window.
/// - Cuts: a cut is an eye or target move above half the eye-to-look distance
///   (at least 1 unit; 3.5 at the default follow distance of 7) and above twice
///   that point's move over the step before, an FOV ratio above 1.5, a PreSCam
///   release, or a PreSCam start whose ease has no updates left. A close camera
///   sweeping fast moves about as far every step, so only a jump stands out
///   from the step before; the motion is measured between the Ds, so a cut's
///   own snap never hides it. Eye and target are each compared on their own, so
///   a cut that keeps one of them is still seen, and the FOV on its own catches
///   the talk-zoom snap. A step's walking, turning and shake move the camera
///   far less; the follow resume would pass the eye limit only from more than
///   10 units away, and +0x840 easing up from 0.4 changes the FOV by x1.375. A
///   cut sets prev = cur, so the draw shows the last step until the next step
///   blends from there, and logs the values that crossed.
/// - A GameMain different from prev's, or no prev since interpolation
///   switched on, shows cur, and the lights move only with a view E kept for
///   this GameMain.
pub(super) fn install(module: &ModuleInfo, tag: &'static str) -> Option<Camera> {
    const GET_FOV_SIG: &str = "83 B9 38 09 00 00 00    7E ??    48 8B 81 D0 09 00 00    48 85 C0    74 ??    F3 0F 10 40 20";
    const FIT_SHADOW_SIG: &str = "48 8B C4    89 50 10    55 53 56 57 41 54 41 55 41 56 41 57    48 8D A8 ?? ?? ?? ??    \
         48 81 EC ?? ?? ?? ??";

    let site = |signature| find(module, &SignatureHook { tag, signature, offset: 0 });
    let (Some(fov_at), Some(fit_shadow)) = (site(GET_FOV_SIG), site(FIT_SHADOW_SIG)) else {
        return None;
    };
    let original = detour_at(module, tag, fov_at, get_fov as *const u8)?;
    let _ = GET_FOV.set(unsafe { std::mem::transmute::<usize, GetFovFn>(original) });
    Some(Camera {
        fit_shadow: unsafe { std::mem::transmute::<usize, FitShadowFn>(fit_shadow) },
        prev: None,
        at_step: None,
        before: (0.0, 0.0),
        upload_view: None,
        open: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A camera 7 units behind `look` on -y, FOV 0.8.
    fn shot(look: [f32; 3]) -> Shot {
        shot_at(look, 7.0)
    }

    /// A camera `back` units behind `look` on -y, FOV 0.8.
    fn shot_at(look: [f32; 3], back: f32) -> Shot {
        let eye = [look[0], look[1] - back, look[2]];
        Shot {
            matrices: [0.0; 64],
            eye_look: [eye[0], eye[1], eye[2], 1.0, look[0], look[1], look[2], 1.0],
            target_eye: [look[0], look[1], look[2], 1.0, eye[0], eye[1], eye[2], 1.0],
            near_far: [0.1, 1000.0],
            aspect: 16.0 / 9.0,
            look_target: [look[0], look[1], look[2], 1.0],
            fov: 0.8,
            prescam: None,
        }
    }

    fn what(prev: &Shot, cur: &Shot) -> Option<&'static str> {
        cut(prev, cur, (0.0, 0.0)).map(|c| c.what)
    }

    #[test]
    fn a_steady_sweep_is_not_a_cut() {
        // A close camera (reach 3, limit 1.5) moving 2 units a step.
        let (a, b) = (shot_at([0.0; 3], 3.0), shot_at([2.0, 0.0, 0.0], 3.0));
        assert_eq!(what(&a, &b), Some("eye"));
        assert_eq!(cut(&a, &b, (1.9, 1.9)).map(|c| c.what), None);
        // A jump in the middle of the sweep is still a cut.
        let far = shot_at([6.0, 0.0, 0.0], 3.0);
        assert_eq!(cut(&a, &far, (2.0, 2.0)).map(|c| c.what), Some("eye"));
    }

    #[test]
    fn steps_of_motion_are_not_cuts() {
        let prev = shot([0.0, 0.0, 0.0]);
        // A sprint step, and a fast follow resume from 9 units away (0.35 of the gap).
        assert_eq!(what(&prev, &shot([0.0, 0.2, 0.0])), None);
        assert_eq!(what(&prev, &shot([0.35 * 9.0, 0.0, 0.0])), None);
        // The talk zoom easing back out from 0.4: 0.4 -> 0.55.
        let (mut zoomed, mut easing) = (prev, prev);
        (zoomed.fov, easing.fov) = (0.8 * 0.4, 0.8 * 0.55);
        assert_eq!(what(&zoomed, &easing), None);
        // A PreSCam that starts with an ease, and one that keeps running.
        let mut start = prev;
        start.prescam = Some((1, 30));
        assert_eq!(what(&prev, &start), None);
        let mut done = start;
        done.prescam = Some((1, 0));
        assert_eq!(what(&start, &done), None);
    }

    #[test]
    fn jumps_are_cuts() {
        let prev = shot([0.0, 0.0, 0.0]);
        assert_eq!(what(&prev, &shot([4.0, 0.0, 0.0])), Some("eye"));
        // The look target alone jumps: the eye stays.
        let mut turned = prev;
        turned.eye_look[4] = 5.0;
        turned.target_eye[0] = 5.0;
        assert_eq!(what(&prev, &turned), Some("target"));
        // The talk-zoom snap: the FOV alone.
        let mut snapped = prev;
        snapped.fov = 0.8 * 0.4;
        assert_eq!(what(&prev, &snapped), Some("fov"));
        // A PreSCam released, and one started with no ease.
        let mut on = prev;
        on.prescam = Some((2, 0));
        assert_eq!(what(&on, &prev), Some("prescam"));
        assert_eq!(what(&prev, &on), Some("prescam"));
    }

    #[test]
    fn lights_move_from_one_view_to_another() {
        // Yaw 30 degrees, a translation, and a uniform scale of 2.
        let (s, c) = 30f32.to_radians().sin_cos();
        let view = |x: f32| [2.0 * c, 0.0, 2.0 * s, 0.0, 0.0, 2.0, 0.0, 0.0, -2.0 * s, 0.0, 2.0 * c, 0.0, x, -3.0, 5.0, 1.0];
        let (from, to) = (view(1.0), view(1.5));
        let world = [3.0, -2.0, 8.0];
        let back = invert(&from).unwrap();
        let moved = transform(transform(transform(world, &from), &back), &to);
        let direct = transform(world, &to);
        for i in 0..3 {
            assert!((moved[i] - direct[i]).abs() < 1e-4, "{moved:?} != {direct:?}");
        }
        assert!(invert(&[0.0; 16]).is_none());
    }
}
