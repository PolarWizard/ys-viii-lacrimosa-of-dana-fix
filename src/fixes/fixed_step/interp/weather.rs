//! The weather channel: the four corners of every rain, snow and spore quad.

use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError};

use super::{Channel, Cut, mix};
use crate::utils::{ModuleInfo, SignatureHook, find, read, rip_target, write};

// Particle fields.
const KIND: usize = 0x00; // i32
const AGE: usize = 0x04; // f32
const CORNERS: usize = 0x48 + 0xc; // x y z of the first of four vertices (u, v, colour, x y z)
const CORNER_SIZE: usize = 0x18;

/// A corner that moves further than this in one step is drawn as the step
/// left it.
const MAX_MOVE: f32 = 8.0;

/// What `install` found: the list's array and count, and the vertex builder.
struct Layout {
    array: usize,
    count: usize,
    build: unsafe extern "system" fn(),
}

static LAYOUT: OnceLock<Layout> = OnceLock::new();
/// Interpolation on and F4 not off, set before each frame.
static ENABLED: AtomicBool = AtomicBool::new(false);
/// A sets it and B clears it.
static IN_DRAW: AtomicBool = AtomicBool::new(false);

/// No other thread takes it. A and B take it while they hold the window's.
static WEATHER: Mutex<State> = Mutex::new(State::NEW);

fn weather() -> MutexGuard<'static, State> {
    WEATHER.lock().unwrap_or_else(PoisonError::into_inner)
}

type Corners = [[f32; 3]; 4];

/// A particle as D saw it.
#[derive(Clone, Copy)]
struct Snap {
    kind: i32,
    age: f32,
    corners: Corners,
}

#[derive(Default)]
struct Stats {
    blended: u32,
    new: u32,
    far: u32,
}

struct State {
    /// Each particle at the last D, by address (at most 0x200: a scan is cheap).
    prev: Vec<(usize, Snap)>,
    /// The particles A wrote over, with their corners as the step left them.
    open: Vec<(usize, Corners)>,
    stats: Stats,
}

/// The particle's corners.
///
/// # Safety
///
/// `at` is an entry of the particle list.
unsafe fn corners(at: usize) -> Corners {
    unsafe { std::array::from_fn(|i| read(at + CORNERS + i * CORNER_SIZE)) }
}

/// # Safety
///
/// `at` is an entry of the particle list.
unsafe fn set_corners(at: usize, corners: &Corners) {
    unsafe { corners.iter().enumerate().for_each(|(i, c)| write(at + CORNERS + i * CORNER_SIZE, *c)) }
}

/// The corners `t` of the way from `prev` to `cur`, or `None` when one moves
/// further than `MAX_MOVE` (or is not a number).
fn blend(prev: &Corners, cur: &Corners, t: f32) -> Option<Corners> {
    let far = prev.iter().zip(cur).any(|(a, b)| {
        let d: f32 = (0..3).map(|i| (a[i] - b[i]).powi(2)).sum();
        d.sqrt().is_nan() || d.sqrt() > MAX_MOVE
    });
    (!far).then(|| std::array::from_fn(|i| mix(prev[i], cur[i], t)))
}

/// Every entry of the list, as the game holds them now.
///
/// # Safety
///
/// `l` is the list's layout.
unsafe fn entries(l: &Layout) -> Vec<usize> {
    unsafe {
        let array = read::<usize>(l.array);
        let count = read::<i32>(l.count).max(0) as usize;
        (0..count).map(|i| read::<usize>(array + i * 8)).collect()
    }
}

impl State {
    const NEW: Self = Self { prev: Vec::new(), open: Vec::new(), stats: Stats { blended: 0, new: 0, far: 0 } };

    /// A: writes the blend over every particle that D saw with the same kind
    /// and an age that has not gone back, and rebuilds the vertices.
    fn open(&mut self, l: &Layout, alpha: f32) {
        self.stats = Stats::default();
        for at in unsafe { entries(l) } {
            let (kind, age, cur) = unsafe { (read::<i32>(at + KIND), read::<f32>(at + AGE), corners(at)) };
            let Some(prev) = self.prev.iter().find(|(a, _)| *a == at).map(|(_, p)| p).filter(|p| p.kind == kind && p.age <= age) else {
                self.stats.new += 1;
                continue;
            };
            let Some(mixed) = blend(&prev.corners, &cur, alpha) else {
                self.stats.far += 1;
                continue;
            };
            unsafe { set_corners(at, &mixed) };
            self.open.push((at, cur));
            self.stats.blended += 1;
        }
        if !self.open.is_empty() {
            unsafe { (l.build)() };
        }
    }

    /// B: writes back what A wrote over and rebuilds the vertices.
    fn close(&mut self, l: &Layout) {
        if self.open.is_empty() {
            return;
        }
        for (at, cur) in self.open.drain(..) {
            unsafe { set_corners(at, &cur) };
        }
        unsafe { (l.build)() };
    }
}

/// Called before every frame with F4's value while interpolation runs.
pub(super) fn enable(on: bool) {
    ENABLED.store(on, Relaxed);
}

/// The counts of the last draw, for the fixed step's summary.
pub(super) fn take_summary() -> String {
    let s = std::mem::take(&mut weather().stats);
    format!("{} weather quads blended in the last draw ({} new, {} far)", s.blended, s.new, s.far)
}

pub(super) struct Weather;

impl Channel for Weather {
    fn snapshot(&mut self, _cglobal: usize) {
        let mut w = weather();
        w.prev.clear();
        let Some(l) = LAYOUT.get().filter(|_| ENABLED.load(Relaxed)) else {
            return;
        };
        for at in unsafe { entries(l) } {
            let snap = unsafe { Snap { kind: read(at + KIND), age: read(at + AGE), corners: corners(at) } };
            w.prev.push((at, snap));
        }
    }

    fn open(&mut self, _cglobal: usize, alpha: f32, snap: bool) -> Option<Cut> {
        if let Some(l) = LAYOUT.get().filter(|_| ENABLED.load(Relaxed)) {
            IN_DRAW.store(true, Relaxed);
            let mut w = weather();
            if snap {
                w.prev.clear();
            }
            w.open(l, alpha);
        }
        None
    }

    fn close(&mut self, _cglobal: usize) {
        if let Some(l) = LAYOUT.get().filter(|_| IN_DRAW.swap(false, Relaxed)) {
            weather().close(l);
        }
    }

    fn forget(&mut self) {
        let mut w = weather();
        w.prev.clear();
        w.stats = Stats::default();
    }
}

/// Blends the four corners of every weather particle between the last two
/// steps inside the draw window, so rain, snow and spores move at the
/// display rate. In builds with developer keys, F4 switches it with the
/// effects while interpolation runs, and every F8 switch-on turns it on. A
/// particle's fade keeps the last step's value.
///
/// # How it was found
///
/// - `WeatherParticles_Update` 0x1402678c0 (`GameMain_Update` 0x14028cca5)
///   spawns particles into the list `g_CPSystemList` 0x1406cb200 (array
///   pointer +0x08, count +0x10, at most 0x200 entries of 0xa8 bytes), and
///   runs `WeatherParticle_Step` 0x140261ba0 on each (0x140267ea8). The step
///   adds the elapsed time to the age +0x04, moves the position +0x38, and
///   writes four world-space vertices at +0x48, +0x60, +0x78 and +0x90
///   (`Vtx3D_Set` 0x1401cc290 stores u at +0x00, v at +0x04, the colour
///   bytes at +0x08..+0x0b, and x, y, z at +0x0c, +0x10, +0x14).
/// - `WeatherParticles_BuildVertices` 0x140268ac0 (0x14028ccaf, no
///   arguments) copies, per kind 0..4, the four vertices of each entry whose
///   kind +0x00 matches and whose age is under its life +0x08 into the
///   buffer `DAT_1406cae50` as two triangles, and counts them per kind. It
///   calls no function, uses no random numbers, and reads only the list and
///   those fields.
/// - `WeatherParticles_Draw` 0x140268220 (`Game_Draw3DPass` 0x14028f554)
///   draws that buffer with an identity world matrix and reads nothing else
///   of the particles.
/// - The list and the builder are found from the builder's own prologue: its
///   loads of the array (`MOV R14,[rip+..]` at +0x18) and the count
///   (`MOVSXD RBP,[rip+..]` at +0x26). The kind of list (+0x14) selects a
///   lock that only other threads of the game use; the particle code runs
///   on the main thread.
///
/// # Why it works
///
/// - D copies kind, age and corners of every entry by address. A reads the
///   entries as cur, and writes prev + (cur - prev) alpha over the corners
///   of each entry whose kind is the same and whose age has not gone back;
///   then it calls the builder, which copies the blended corners into the
///   buffer. B writes cur back and calls it again, so the buffer and the
///   particles are as the step left them for every draw outside the window.
/// - A purged particle's address can be reused by a spawn: the new one has
///   an age below the old one's (or another kind), so it is drawn as the
///   step left it, as is any entry that D did not see. A corner that moves
///   more than 8 units (a teleport, a camera cut) leaves its particle
///   unblended.
/// - The builder writes six vertices per live entry. Only the update
///   spawns (0x140267c21), and after its spawns it grows `DAT_1406cae50` to
///   six vertices per entry; the purge only removes, and
///   `WeatherParticles_Reset` and `WeatherParticles_Set` empty the list. So
///   the buffer holds what the builder writes at A and B, as at the step's
///   own call.
/// - Nothing frees, spawns or moves a particle inside the window: the list
///   changes only in the step, the purge and the script commands, so B
///   writes to the entries A wrote to.
/// - A snapped draw drops prev, so it and every draw until the next D show
///   cur. With the step, the interpolation or the effects off, D keeps
///   nothing and A and B return at once.
pub(super) fn install(module: &ModuleInfo, tag: &'static str) -> Option<Weather> {
    const BUILD_SIG: &str = "48 89 5C 24 08    48 89 6C 24 10    48 89 74 24 18    48 89 7C 24 20    41 56    41 57    \
         4C 8B 35 ?? ?? ?? ??    48 8D 1D ?? ?? ?? ??    48 63 2D ?? ?? ?? ??    4C 8D 3D";
    let build = find(module, &SignatureHook { tag, signature: BUILD_SIG, offset: 0 })?;
    let l = Layout {
        array: rip_target(build + 0x18, 3, 7),
        count: rip_target(build + 0x26, 3, 7),
        build: unsafe { std::mem::transmute::<usize, unsafe extern "system" fn()>(build) },
    };
    LAYOUT.set(l).ok()?;
    Some(Weather)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blend_moves_each_corner_and_refuses_a_jump() {
        let prev = [[0.0; 3], [1.0; 3], [2.0; 3], [3.0; 3]];
        let cur = [[1.0, 0.0, 0.0], [1.0; 3], [2.0; 3], [3.0; 3]];
        assert_eq!(blend(&prev, &cur, 0.5).unwrap()[0], [0.5, 0.0, 0.0]);
        assert_eq!(blend(&prev, &cur, 0.0), Some(prev));
        let far = [[100.0, 0.0, 0.0], [1.0; 3], [2.0; 3], [3.0; 3]];
        assert_eq!(blend(&prev, &far, 0.5), None);
        let nan = [[f32::NAN; 3], [1.0; 3], [2.0; 3], [3.0; 3]];
        assert_eq!(blend(&prev, &nan, 0.5), None);
    }
}
