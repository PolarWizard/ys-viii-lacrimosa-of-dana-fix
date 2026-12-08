//! The effect channel: the place and the drawn size of every effect element
//! and projectile.

use std::sync::{Mutex, MutexGuard, PoisonError};

use super::super::CGAME;
use super::{Channel, Cut, mix};
use crate::utils::{read, write};

// CGame fields.
const ENTRIES: usize = 0x190 + 0x245d00; // the effect manager's entries, 0x20 bytes each
const ENTRY_COUNT: usize = 0x400;
const ENTRY_SIZE: usize = 0x20;
const ENTRY_INSTANCE: usize = 0x18;

// Instance fields.
const ORIGIN: usize = 0x30; // the translation row of the final matrix +0x000
const SIZE: usize = 0x110; // the keyed size, 4 floats
const POSITION: usize = 0x1a0;
const GROUP: usize = 0x28c; // i32, -1 in a free instance
const HANDLE: usize = 0x290; // i32, new on every spawn

/// An element that moves further than this in one step is drawn as the step
/// left it.
const MAX_MOVE: f32 = 8.0;
/// The steps a discontinuity holds every element for: the one it came in
/// and the next, in which the elements catch up with what moved.
const HOLD_STEPS: u8 = 2;

/// No other thread takes it. A and B take it while they hold the window's,
/// never the other way round.
static EFFECTS: Mutex<State> = Mutex::new(State::NEW);

fn effects() -> MutexGuard<'static, State> {
    EFFECTS.lock().unwrap_or_else(PoisonError::into_inner)
}

/// What the channel blends of one instance, with the handle that names it.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Pose {
    handle: i32,
    origin: [f32; 3],
    position: [f32; 3],
    size: [f32; 4],
}

impl Pose {
    /// `None` for an entry without an instance and for a free instance.
    ///
    /// # Safety
    ///
    /// `inst` is 0 or an instance of the effect manager.
    unsafe fn read(inst: usize) -> Option<Self> {
        unsafe {
            let handle = if inst == 0 || read::<i32>(inst + GROUP) < 0 { -1 } else { read::<i32>(inst + HANDLE) };
            (handle >= 0).then(|| Self {
                handle,
                origin: read(inst + ORIGIN),
                position: read(inst + POSITION),
                size: read(inst + SIZE),
            })
        }
    }

    /// # Safety
    ///
    /// `inst` is an instance of the effect manager.
    unsafe fn write(&self, inst: usize) {
        unsafe {
            write(inst + ORIGIN, self.origin);
            write(inst + POSITION, self.position);
            write(inst + SIZE, self.size);
        }
    }

    fn mix(&self, to: &Self, t: f32) -> Self {
        Self {
            handle: to.handle,
            origin: mix(self.origin, to.origin, t),
            position: mix(self.position, to.position, t),
            size: mix(self.size, to.size, t),
        }
    }

    /// The larger of the two moves from `self` to `to`.
    fn moved(&self, to: &Self) -> f32 {
        let distance = |a: [f32; 3], b: [f32; 3]| (0..3).map(|i| (a[i] - b[i]).powi(2)).sum::<f32>().sqrt();
        distance(self.origin, to.origin).max(distance(self.position, to.position))
    }
}

#[derive(Default)]
struct Stats {
    /// The last draw's blended elements.
    blended: u32,
    /// Element-draws left as the step had them: spawned since the last D,
    /// and past `MAX_MOVE`.
    new: u32,
    far: u32,
    max_move: f32,
}

struct State {
    /// F4's value, set before each frame.
    enabled: bool,
    /// A sets it and B clears it.
    in_draw: bool,
    /// The steps left in which nothing is blended.
    hold: u8,
    /// Each entry's pose at the last D.
    prev: Vec<Option<Pose>>,
    /// The entries A wrote over, each with its pose as the step left it.
    open: Vec<(usize, Pose)>,
    /// The instance of each entry, read again at every D, A and B.
    instances: Vec<usize>,
    stats: Stats,
}

impl State {
    const NEW: Self = Self {
        enabled: false,
        in_draw: false,
        hold: 0,
        prev: Vec::new(),
        open: Vec::new(),
        instances: Vec::new(),
        stats: Stats { blended: 0, new: 0, far: 0, max_move: 0.0 },
    };

    /// D: counts the step and takes every live instance's pose as `prev`.
    ///
    /// # Safety
    ///
    /// Each of `instances` is 0 or an instance of the effect manager.
    unsafe fn step(&mut self, instances: &[usize]) {
        self.hold = self.hold.saturating_sub(1);
        self.prev.clear();
        self.prev.extend(instances.iter().map(|&inst| unsafe { Pose::read(inst) }));
    }

    /// A: writes the blend over every instance that kept its handle since
    /// the last D and changed within the move limit.
    ///
    /// # Safety
    ///
    /// Each of `instances` is 0 or an instance of the effect manager.
    unsafe fn blend(&mut self, instances: &[usize], alpha: f32) {
        self.stats.blended = 0;
        if self.hold > 0 {
            return;
        }
        for (entry, &inst) in instances.iter().enumerate() {
            let Some(cur) = (unsafe { Pose::read(inst) }) else {
                continue;
            };
            let Some(prev) = self.prev.get(entry).copied().flatten().filter(|prev| prev.handle == cur.handle) else {
                self.stats.new += 1;
                continue;
            };
            if prev == cur {
                continue;
            }
            let moved = prev.moved(&cur);
            // Written this way, a NaN is not blended either.
            if !(moved <= MAX_MOVE) {
                self.stats.far += 1;
                continue;
            }
            self.stats.max_move = self.stats.max_move.max(moved);
            unsafe { prev.mix(&cur, alpha).write(inst) };
            self.open.push((entry, cur));
            self.stats.blended += 1;
        }
    }

    /// B: writes back what A wrote over, to each instance that still has
    /// the handle A saw.
    ///
    /// # Safety
    ///
    /// Each of `instances` is 0 or an instance of the effect manager.
    unsafe fn restore(&mut self, instances: &[usize]) {
        for (entry, cur) in self.open.drain(..) {
            let inst = instances.get(entry).copied().unwrap_or(0);
            if inst != 0 && unsafe { read::<i32>(inst + HANDLE) } == cur.handle {
                unsafe { cur.write(inst) };
            }
        }
    }

    /// Runs `f` with the instance of every entry, as the manager holds them
    /// now.
    fn with_instances(&mut self, cglobal: usize, f: impl FnOnce(&mut Self, &[usize])) {
        let mut instances = std::mem::take(&mut self.instances);
        instances.clear();
        let cgame = unsafe { read::<usize>(cglobal + CGAME) };
        if cgame != 0 {
            let at = |entry| cgame + ENTRIES + entry * ENTRY_SIZE + ENTRY_INSTANCE;
            instances.extend((0..ENTRY_COUNT).map(|entry| unsafe { read::<usize>(at(entry)) }));
        }
        f(self, &instances);
        self.instances = instances;
    }
}

/// Called before every frame with F4's value while interpolation runs.
pub(super) fn enable(on: bool) {
    effects().enabled = on;
}

/// A discontinuity for every element: a party placement or a pose that
/// jumps. One that arrives inside the draw window belongs to the draw.
pub(super) fn jump() {
    let mut e = effects();
    if !e.in_draw {
        e.hold = HOLD_STEPS;
    }
}

/// The counts since the last call, for the fixed step's summary.
pub(super) fn take_summary() -> String {
    let s = std::mem::take(&mut effects().stats);
    let snaps = s.new + s.far;
    let what = if snaps == 0 { String::new() } else { format!(" (new {}, far {})", s.new, s.far) };
    format!(
        "{} effects blended in the last draw, {snaps} effect snaps{what}, largest effect move {:.3}",
        s.blended, s.max_move
    )
}

pub(super) struct Effects;

impl Channel for Effects {
    fn snapshot(&mut self, cglobal: usize) {
        let mut e = effects();
        if e.enabled {
            e.with_instances(cglobal, |e, instances| unsafe { e.step(instances) });
        } else {
            e.prev.clear();
        }
    }

    fn open(&mut self, cglobal: usize, alpha: f32, snap: bool) -> Option<Cut> {
        let mut e = effects();
        if e.enabled {
            if snap {
                e.hold = HOLD_STEPS;
            }
            e.with_instances(cglobal, |e, instances| unsafe { e.blend(instances, alpha) });
            e.in_draw = true;
        }
        None
    }

    fn close(&mut self, cglobal: usize) {
        let mut e = effects();
        if std::mem::take(&mut e.in_draw) {
            e.with_instances(cglobal, |e, instances| unsafe { e.restore(instances) });
        }
    }

    fn forget(&mut self) {
        let mut e = effects();
        e.prev.clear();
        e.hold = 0;
        e.stats = Stats::default();
    }
}

/// Blends every effect element between the last two steps inside the draw
/// window: the translation of its final matrix, its position, and its keyed
/// size. Sprites, meshes, projectiles and hit sparks then move at the
/// display rate. F4 switches it off and on while interpolation runs, and
/// every F8 switch-on turns it on. Trail ribbons and an element's rotation,
/// colour and gravity drop keep the last step's values.
///
/// # How it was found
///
/// - The effect manager is CGame+0x190 (`LEA RCX,[RAX+0x190]` 0x1401c6ac8,
///   RAX = `[CGlobal+0x172178]`). It holds 0x400 entries of 0x20 bytes at
///   +0x245d00: the definition +0x00, the layer list links +0x08, the live
///   list links +0x10 and the instance +0x18.
/// - `EfxMgr_Init` 0x1403d9f00 allocates all 0x400 instances as one block of
///   0xd8000 bytes (0x1403da00c), 0x360 apart (0x1403da05d), and gives each
///   entry its instance. Only `EfxMgr_Destroy` 0x1403dd860 frees the block,
///   and its callers are `App_Shutdown` (0x1401c7681) and `EfxMgr_Init`
///   itself (0x1403d9f35). `EfxMgr_ClearInstances` 0x1403e0600 binds the
///   same block again (0x1403e07b1).
/// - `Efx_SpawnInstance` 0x1403cd6c0 takes the next entry whose instance has
///   -1 at +0x28c (0x1403cd775), zeroes the 0x350-byte instance, and stores a
///   new serial at +0x290 (0x1403ce8d1). The serial counts up to 0x3ffffffe
///   before it starts again at 0. The spawn then runs one update with a step
///   of 0 (0x1403cede8), which poses the element where it starts.
/// - `Efx_UpdateInstance` 0x1403cff50 frees an ended instance in place: it
///   unlinks the entry, zeroes the instance (0x1403d05fe) and stores -1 at
///   +0x28c and +0x290 (0x1403d0636, 0x1403d0644). `EfxMgr_ClearInstances`
///   stores the same (0x1403e072b, 0x1403e07eb).
/// - The same update builds the final matrix +0x000 (0x1403d2275) and copies
///   its translation to +0x1a0 (0x1403d22d7). It evaluates the keyed size
///   into +0x110..+0x11c from the instance time alone (default 0x1403d1b0c).
/// - `libEfxDraw_DrawLayer` 0x1403d53b0 draws an instance while its byte
///   +0x349 is set (0x1403d5752). A sprite is placed at +0x1a0 (0x1403d5c1e,
///   0x1403d6719) with the draw's own billboard. A cylinder or sphere
///   multiplies the matrix +0x000 with the view (0x1403d5bb8). Width,
///   height and radii come from +0x110.. (0x1403d5b7a, 0x1403d608c).
/// - A model element is drawn by `Node_Draw` 0x14037d060 from its node's
///   matrices. The instance pointer that the draw passes as the second
///   argument is not read. `Model_UpdateWorldMatrices` poses those nodes in
///   the update, where the model channel registers them.
/// - A trail (definition types 5 and 6) is drawn by `Locus_DrawRibbon`
///   0x1403d5110 from its ring of world-space samples alone. The update
///   pushes one sample each time the instance time passes a whole number,
///   at the element's position after that update.
/// - `Efx_StopByDefId` 0x1403e0e30 and `EfxMgr_UnloadFile` 0x1403dd4f0
///   update instances after the step, and the script effect commands spawn
///   from the post slot. One spawn runs inside the draw: the co-op partner
///   change (`Efx_SpawnAtTransform` at 0x1401b62ab).
///
/// # Why it works
///
/// - D reads the instance of each of the 0x400 entries and copies handle,
///   translation, position and size of every live one as prev. A reads them
///   again as cur. An entry is blended when both hold the same handle, the
///   values differ, and neither the translation nor the position moved more
///   than 8 units. A writes prev + (cur - prev) alpha over the three fields
///   and keeps cur. B writes cur back.
/// - New elements: a spawn inside the step, in the post slot, in a forced
///   update or in the draw gives a handle that prev does not hold for that
///   entry, so the element is drawn as the spawn or the step left it. It is
///   blended from the step after the next D.
/// - Freed and reused entries: every address that D, A and B read or write
///   comes from an entry of the manager at that moment, and lies in the one
///   block that lives until shutdown, so no access leaves it. B writes an
///   instance only while +0x290 still holds the handle A saw. A free stores
///   -1 there and a spawn stores a new serial, so an entry freed or spawned
///   inside the window is left as the game wrote it.
/// - The step reads +0x1b0, +0x288, the hit volume +0x25c..+0x264, +0x27c,
///   +0x294, +0x29c and the spawn payload +0x2d8..+0x347 for trail edges,
///   homing, hits and the free test. The channel writes none of them, and
///   B's restore leaves the step the values it wrote in the three fields.
/// - Rotation and scale of the matrix +0x000 stay those of the last step:
///   only the translation row is written.
/// - A model element moves with its nodes, which the model channel blends.
///   Nothing drawn reads the instance fields of such an element, so its
///   model is not moved twice.
/// - Trails are not blended. The newest sample of a ring lies at the
///   element's place after the last step, ahead of the blended place, so a
///   ribbon leads its element by up to one step of motion.
/// - Discontinuities: a snapped draw of the window, `Party_SwitchLeader`,
///   `Party_PlaceBehindLeader`, `Actors_ResetByFlags` and
///   `Node_ResetIkHistory_Recurse` outside the window each hold every
///   element for two steps: the step they came in, and the next, in which
///   the elements attached to a moved actor follow it. `Map_Load` snaps the
///   window, and `EfxMgr_ClearInstances` leaves no handle to match.
/// - With F4, F5 or F8 off, D keeps no prev and A and B return at once.
pub(super) fn channel() -> Effects {
    Effects
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Instances in memory of their own.
    struct Pool(Vec<Box<[u64]>>);

    impl Pool {
        fn new(count: usize) -> Self {
            let pool = Self((0..count).map(|_| vec![0u64; 0x350 / 8].into_boxed_slice()).collect());
            pool.instances().into_iter().for_each(free);
            pool
        }

        fn instances(&self) -> Vec<usize> {
            self.0.iter().map(|block| block.as_ptr() as usize).collect()
        }
    }

    fn free(inst: usize) {
        unsafe {
            write(inst + GROUP, -1i32);
            write(inst + HANDLE, -1i32);
        }
    }

    /// Spawns or moves: the handle, and x in all three fields.
    fn set(inst: usize, handle: i32, x: f32) {
        unsafe {
            write(inst + GROUP, 0i32);
            write(inst + HANDLE, handle);
            write(inst + ORIGIN, [x, 0.0, 0.0]);
            write(inst + POSITION, [x, 0.0, 0.0]);
            write(inst + SIZE, [x; 4]);
        }
    }

    fn x(inst: usize) -> [f32; 3] {
        unsafe { [read(inst + ORIGIN), read(inst + POSITION), read(inst + SIZE)] }
    }

    fn drawn(e: &mut State, instances: &[usize], alpha: f32) -> Vec<f32> {
        unsafe { e.blend(instances, alpha) };
        let seen = instances.iter().map(|&inst| x(inst)[1]).collect();
        unsafe { e.restore(instances) };
        seen
    }

    #[test]
    fn an_element_blends_from_its_second_step() {
        let pool = Pool::new(2);
        let instances = pool.instances();
        let mut e = State::NEW;
        unsafe { e.step(&instances) };
        set(instances[0], 7, 1.0);
        // Spawned in the step: drawn where the step left it.
        assert_eq!(drawn(&mut e, &instances, 0.5)[0], 1.0);
        unsafe { e.step(&instances) };
        set(instances[0], 7, 2.0);
        unsafe { e.blend(&instances, 0.25) };
        assert_eq!(x(instances[0]), [1.25; 3]);
        assert_eq!(e.stats.blended, 1);
        unsafe { e.restore(&instances) };
        assert_eq!(x(instances[0]), [2.0; 3]);
        // A frame without a step blends further along.
        assert_eq!(drawn(&mut e, &instances, 0.75)[0], 1.75);
        // An element that did not change is not written.
        unsafe { e.step(&instances) };
        unsafe { e.blend(&instances, 0.5) };
        assert!(e.open.is_empty());
    }

    #[test]
    fn a_new_handle_or_a_long_move_is_not_blended() {
        let pool = Pool::new(1);
        let instances = pool.instances();
        let mut e = State::NEW;
        set(instances[0], 7, 1.0);
        unsafe { e.step(&instances) };
        // The entry is spawned again at another place.
        set(instances[0], 8, 2.0);
        assert_eq!(drawn(&mut e, &instances, 0.5)[0], 2.0);
        unsafe { e.step(&instances) };
        set(instances[0], 8, 2.0 + MAX_MOVE + 1.0);
        assert_eq!(drawn(&mut e, &instances, 0.5)[0], 3.0 + MAX_MOVE);
        unsafe { e.step(&instances) };
        set(instances[0], 8, f32::NAN);
        assert!(drawn(&mut e, &instances, 0.5)[0].is_nan());
        assert!(e.open.is_empty());
        assert_eq!((e.stats.new, e.stats.far), (1, 2));
    }

    #[test]
    fn the_restore_skips_freed_and_reused_entries() {
        let pool = Pool::new(3);
        let instances = pool.instances();
        let mut e = State::NEW;
        (0..3).for_each(|i| set(instances[i], i as i32, 1.0));
        unsafe { e.step(&instances) };
        (0..3).for_each(|i| set(instances[i], i as i32, 2.0));
        unsafe { e.blend(&instances, 0.5) };
        assert_eq!(e.open.len(), 3);
        // Inside the window, one entry is freed and one spawned again.
        unsafe { write(instances[0] + ORIGIN, [0.0f32; 3]) };
        free(instances[0]);
        set(instances[1], 9, 5.0);
        unsafe { e.restore(&instances) };
        assert_eq!(unsafe { read::<[f32; 3]>(instances[0] + ORIGIN) }, [0.0; 3]);
        assert_eq!(x(instances[1]), [5.0; 3]);
        assert_eq!(x(instances[2]), [2.0; 3]);
        assert!(e.open.is_empty());
    }

    #[test]
    fn a_hold_lasts_two_steps() {
        let pool = Pool::new(1);
        let instances = pool.instances();
        let mut e = State::NEW;
        let mut step = |e: &mut State, to: f32| {
            unsafe { e.step(&instances) };
            set(instances[0], 7, to);
            drawn(e, &instances, 0.5)[0]
        };
        step(&mut e, 1.0);
        assert_eq!(step(&mut e, 2.0), 1.5);
        e.hold = HOLD_STEPS;
        assert_eq!(step(&mut e, 3.0), 3.0);
        assert_eq!(step(&mut e, 4.0), 3.5);
    }
}
