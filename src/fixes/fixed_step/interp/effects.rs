//! The effect channel: the place, the drawn size and the keyed look of every
//! effect element and projectile.

use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Mutex, MutexGuard, PoisonError};

use super::super::CGAME;
use super::{Channel, Cut, lerp, mix, models};
use crate::utils::{read, write};

// CGame fields.
const ENTRIES: usize = 0x190 + 0x245d00; // the effect manager's entries, 0x20 bytes each
const ENTRY_COUNT: usize = 0x400;
const ENTRY_SIZE: usize = 0x20;
const ENTRY_INSTANCE: usize = 0x18; // the definition is at +0x00

// Definition fields.
const DEF_FLAGS: usize = 0x24; // u8
const SCREEN: u8 = 0x8; // placed in the 480x270 canvas, not in the world

// Instance fields.
const ORIGIN: usize = 0x30; // the translation row of the final matrix +0x000
const SIZE: usize = 0x110; // the keyed size, 4 floats
const SPIN: usize = 0x100; // the sprite's rotation in degrees, not wrapped
const COLOUR: usize = 0x120; // multiplier and add, 8 floats
const UV: usize = 0x180; // scroll and rectangle, 8 floats
const GLOW: usize = 0x268;
const ROWS: [usize; 3] = [0x00, 0x10, 0x20]; // the rotation rows of the final matrix, 3 floats each
const POSITION: usize = 0x1a0;
const ATTACH: usize = 0x240; // two matrix pointers, the owner's
const GROUP: usize = 0x28c; // i32, -1 in a free instance
const HANDLE: usize = 0x290; // i32, new on every spawn

/// A world element that moves further than this in one step is drawn as the
/// step left it.
const MAX_MOVE: f32 = 8.0;
/// The steps a discontinuity holds every element for: the one it came in
/// and the next, in which the elements catch up with what moved.
const HOLD_STEPS: u8 = 2;

/// A look group that changes more than this in one step in any component is
/// drawn as the step left it: a flipbook cell, a restarted key or a wrapped
/// angle, not a scroll or a turn. The rotation limit is on matrix elements
/// (about 20 degrees), the spin limit in degrees.
const MAX_UV: f32 = 0.1;
const MAX_AXES: f32 = 0.35;
const MAX_SPIN: f32 = 90.0;

/// F4's value, set before each frame.
static ENABLED: AtomicBool = AtomicBool::new(false);
/// A sets it and B clears it.
static IN_DRAW: AtomicBool = AtomicBool::new(false);

/// No other thread takes it. A and B take it while they hold the window's,
/// never the other way round, and A takes the model registry's while it
/// holds this one.
static EFFECTS: Mutex<State> = Mutex::new(State::NEW);

fn effects() -> MutexGuard<'static, State> {
    EFFECTS.lock().unwrap_or_else(PoisonError::into_inner)
}

/// An entry of the effect manager: its definition and its instance.
#[derive(Clone, Copy)]
struct Entry {
    def: usize,
    inst: usize,
}

/// The keyed look of an instance: what its draw reads besides the place.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Look {
    spin: f32,
    colour: [f32; 8],
    uv: [f32; 8],
    glow: f32,
    axes: [[f32; 3]; 3],
}

/// The blend, or `to` when any component moved more than `max` (or is NaN).
fn mix_near<const N: usize>(from: [f32; N], to: [f32; N], t: f32, max: f32) -> [f32; N] {
    if (0..N).all(|i| (to[i] - from[i]).abs() <= max) { mix(from, to, t) } else { to }
}

impl Look {
    /// # Safety
    ///
    /// `inst` is an instance of the effect manager.
    unsafe fn read(inst: usize) -> Self {
        unsafe {
            Self {
                spin: read(inst + SPIN),
                colour: read(inst + COLOUR),
                uv: read(inst + UV),
                glow: read(inst + GLOW),
                axes: ROWS.map(|row| read(inst + row)),
            }
        }
    }

    /// # Safety
    ///
    /// `inst` is an instance of the effect manager.
    unsafe fn write(&self, inst: usize) {
        unsafe {
            write(inst + SPIN, self.spin);
            write(inst + COLOUR, self.colour);
            write(inst + UV, self.uv);
            write(inst + GLOW, self.glow);
            ROWS.iter().zip(self.axes).for_each(|(&row, axis)| write(inst + row, axis));
        }
    }

    fn mix(&self, to: &Self, t: f32) -> Self {
        let flat = |axes: [[f32; 3]; 3]| -> [f32; 9] { std::array::from_fn(|i| axes[i / 3][i % 3]) };
        let a = mix_near(flat(self.axes), flat(to.axes), t, MAX_AXES);
        Self {
            spin: mix_near([self.spin], [to.spin], t, MAX_SPIN)[0],
            colour: mix(self.colour, to.colour, t),
            uv: mix_near(self.uv, to.uv, t, MAX_UV),
            glow: lerp(self.glow, to.glow, t),
            axes: std::array::from_fn(|i| std::array::from_fn(|j| a[i * 3 + j])),
        }
    }
}

/// What the channel blends of one instance, with the handle that names it.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Pose {
    handle: i32,
    /// Placed in the canvas: `position` is in canvas units.
    screen: bool,
    origin: [f32; 3],
    position: [f32; 3],
    size: [f32; 4],
    look: Look,
}

impl Pose {
    /// `None` for a free instance.
    ///
    /// # Safety
    ///
    /// `entry` is an entry of the effect manager.
    unsafe fn read(entry: Entry) -> Option<Self> {
        unsafe {
            let inst = entry.inst;
            let handle = if read::<i32>(inst + GROUP) < 0 { -1 } else { read::<i32>(inst + HANDLE) };
            (handle >= 0).then(|| Self {
                handle,
                screen: read::<u8>(entry.def + DEF_FLAGS) & SCREEN != 0,
                origin: read(inst + ORIGIN),
                position: read(inst + POSITION),
                size: read(inst + SIZE),
                look: Look::read(inst),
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
            self.look.write(inst);
        }
    }

    fn mix(&self, to: &Self, t: f32) -> Self {
        Self {
            handle: to.handle,
            screen: to.screen,
            origin: mix(self.origin, to.origin, t),
            position: mix(self.position, to.position, t),
            size: mix(self.size, to.size, t),
            look: self.look.mix(&to.look, t),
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
    /// world elements past `MAX_MOVE`, and elements on a held owner.
    new: u32,
    far: u32,
    owner: u32,
    /// The last draw's blended elements whose look changed.
    looked: u32,
    /// The largest move of a blended world element.
    max_move: f32,
}

struct State {
    /// The steps left in which nothing is blended.
    hold: u8,
    /// Each entry's pose at the last D.
    prev: Vec<Option<Pose>>,
    /// The entries A wrote over, each with its pose as the step left it.
    open: Vec<(usize, Pose)>,
    /// The manager's entries, read again at every D, A and B.
    entries: Vec<Entry>,
    stats: Stats,
}

impl State {
    const NEW: Self = Self {
        hold: 0,
        prev: Vec::new(),
        open: Vec::new(),
        entries: Vec::new(),
        stats: Stats { blended: 0, new: 0, far: 0, owner: 0, looked: 0, max_move: 0.0 },
    };

    /// D: counts the step and takes every live instance's pose as `prev`.
    ///
    /// # Safety
    ///
    /// `entries` are entries of the effect manager.
    unsafe fn step(&mut self, entries: &[Entry]) {
        self.hold = self.hold.saturating_sub(1);
        self.prev.clear();
        self.prev.extend(entries.iter().map(|&entry| unsafe { Pose::read(entry) }));
    }

    /// A: writes the blend over every instance that kept its handle since
    /// the last D, changed within the move limit, and does not point at an
    /// owner that `keep_held` keeps.
    ///
    /// # Safety
    ///
    /// `entries` are entries of the effect manager.
    unsafe fn blend(&mut self, entries: &[Entry], alpha: f32, keep_held: impl FnOnce(&mut Vec<usize>)) {
        self.stats.blended = 0;
        self.stats.looked = 0;
        if self.hold > 0 {
            return;
        }
        let attach = |entry: &Entry| unsafe { read::<[usize; 2]>(entry.inst + ATTACH) };
        let mut held: Vec<usize> = entries.iter().flat_map(attach).filter(|&at| at != 0).collect();
        keep_held(&mut held);
        for (index, entry) in entries.iter().enumerate() {
            let Some(cur) = (unsafe { Pose::read(*entry) }) else {
                continue;
            };
            let Some(prev) = self.prev.get(index).copied().flatten().filter(|prev| prev.handle == cur.handle) else {
                self.stats.new += 1;
                continue;
            };
            if prev == cur {
                continue;
            }
            if attach(entry).iter().any(|at| held.contains(at)) {
                self.stats.owner += 1;
                continue;
            }
            let moved = prev.moved(&cur);
            if cur.screen {
                // Canvas units: the limit and the largest move are world units.
                if moved.is_nan() {
                    continue;
                }
            } else {
                if moved.is_nan() || moved > MAX_MOVE {
                    self.stats.far += 1;
                    continue;
                }
                self.stats.max_move = self.stats.max_move.max(moved);
            }
            let blend = prev.mix(&cur, alpha);
            unsafe { blend.write(entry.inst) };
            self.stats.looked += (blend.look != cur.look) as u32;
            self.open.push((index, cur));
            self.stats.blended += 1;
        }
    }

    /// B: writes back what A wrote over, to each instance that still has
    /// the handle A saw.
    ///
    /// # Safety
    ///
    /// `entries` are the entries of the effect manager that A saw.
    unsafe fn restore(&mut self, entries: &[Entry]) {
        for (index, cur) in self.open.drain(..) {
            let inst = entries[index].inst;
            if unsafe { read::<i32>(inst + HANDLE) } == cur.handle {
                unsafe { cur.write(inst) };
            }
        }
    }

    /// Runs `f` with every entry, as the manager holds them now.
    fn with_entries(&mut self, cglobal: usize, f: impl FnOnce(&mut Self, &[Entry])) {
        let mut entries = std::mem::take(&mut self.entries);
        entries.clear();
        let first = unsafe { read::<usize>(cglobal + CGAME) } + ENTRIES;
        entries.extend((0..ENTRY_COUNT).map(|i| unsafe {
            let at = first + i * ENTRY_SIZE;
            Entry { def: read(at), inst: read(at + ENTRY_INSTANCE) }
        }));
        f(self, &entries);
        self.entries = entries;
    }
}

/// Called before every frame with F4's value while interpolation runs.
pub(super) fn enable(on: bool) {
    ENABLED.store(on, Relaxed);
}

/// A discontinuity for every element: a party placement or a pose that
/// jumps. One that arrives inside the draw window belongs to the draw.
pub(super) fn jump() {
    if ENABLED.load(Relaxed) && !IN_DRAW.load(Relaxed) {
        effects().hold = HOLD_STEPS;
    }
}

/// The counts since the last call, for the fixed step's summary.
pub(super) fn take_summary() -> String {
    let s = std::mem::take(&mut effects().stats);
    let snaps = s.new + s.far + s.owner;
    let what = if snaps == 0 { String::new() } else { format!(" (new {}, far {}, owner {})", s.new, s.far, s.owner) };
    format!(
        "{} effects blended in the last draw ({} with a keyed look), {snaps} effect snaps{what}, largest effect move {:.3}",
        s.blended, s.looked, s.max_move
    )
}

pub(super) struct Effects;

impl Channel for Effects {
    fn snapshot(&mut self, cglobal: usize) {
        let mut e = effects();
        if ENABLED.load(Relaxed) {
            e.with_entries(cglobal, |e, entries| unsafe { e.step(entries) });
        } else {
            e.prev.clear();
        }
    }

    fn open(&mut self, cglobal: usize, alpha: f32, snap: bool) -> Option<Cut> {
        if ENABLED.load(Relaxed) {
            let mut e = effects();
            if snap {
                e.hold = HOLD_STEPS;
            }
            e.with_entries(cglobal, |e, entries| unsafe { e.blend(entries, alpha, models::keep_held) });
            IN_DRAW.store(true, Relaxed);
        }
        None
    }

    fn close(&mut self, cglobal: usize) {
        if IN_DRAW.swap(false, Relaxed) {
            effects().with_entries(cglobal, |e, entries| unsafe { e.restore(entries) });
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
/// window: the translation and the rotation of its final matrix, its position,
/// its keyed size, and its keyed look: sprite spin, colour multiplier and add,
/// UV scroll and rectangle, and glow. Sprites, meshes, projectiles and hit
/// sparks then move, spin, fade and scroll at the display rate. F4 switches it
/// off and on while interpolation runs, and every F8 switch-on turns it on.
/// Trail ribbons and gravity drop keep the last step's values.
///
/// # How it was found
///
/// - The effect manager is CGame+0x190 (`LEA RCX,[RAX+0x190]` 0x1401c6ac8,
///   RAX = `[CGlobal+0x172178]`). It holds 0x400 entries of 0x20 bytes at
///   +0x245d00: the definition +0x00, the layer list links +0x08, the live
///   list links +0x10 and the instance +0x18.
/// - `EfxMgr_Init` 0x1403d9f00 allocates all 0x400 instances as one block of
///   0xd8000 bytes (0x1403da00c), 0x360 apart (0x1403da05d), and gives each
///   entry its instance. `App_Run` 0x1401c4910 runs it through
///   `App_Setup_CreateGame` and `CGame_InitSystems` (0x1401c492d,
///   0x1401c5db0, 0x1401bb8d8) before its frame loop, which calls
///   `CGlobal_RunFrame` (0x1401c4a03). Only `EfxMgr_Destroy` 0x1403dd860
///   frees the block. Its callers are `App_Shutdown` (0x1401c7681), which
///   `App_Run` calls after the loop, `EfxMgr_Init` itself (0x1403d9f35), and
///   `Efx_ValidateIteFiles` 0x1403dfc90 (0x1403dfcfa) on a manager that it
///   allocates and initialises for itself (0x1403dfccf). No call, jump or
///   address in the exe names `Efx_ValidateIteFiles` outside `.pdata`.
///   `EfxMgr_ClearInstances` 0x1403e0600 binds the same block again
///   (0x1403e07b1).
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
/// - Owners: when bit 0 of the definition's +0x28 is set and +0x240 is not
///   0, the update multiplies the element's local matrix by the matrix that
///   +0x240 points at (0x1403d153b..0x1403d1553); bit 1 does the same with
///   +0x248 (0x1403d1585..0x1403d159d). The spawn stores those pointers.
///   `Coop_UpdatePartner` passes an actor's +0x3d0 (0x1401b62ab),
///   `CEfxCont_UpdateAll` a node's world matrix +0x40 (0x14026a9a6), and
///   `EffectBullet_Create` the bullet's own +0x00 and +0x40 (0x1401493d3,
///   0x1401493d7; `Efx_SpawnOnActor` at 0x1401494cc).
/// - `libEfxDraw_DrawLayer` 0x1403d53b0 takes each entry's definition from
///   +0x00 (0x1403d56a6) and draws its instance while the byte +0x349 is set
///   (0x1403d5752). A sprite (definition types 1 and 3) is placed at +0x1a0
///   (0x1403d90f9..0x1403d911d) with the draw's own billboard. A cylinder or
///   sphere (types 7 and 8) builds its matrix from +0x000 (`Mat44_Mul` at
///   0x1403d6bd2). Width, height and radii come from +0x110..
///   (0x1403d7efa, 0x1403d608c).
/// - An element whose definition has bit 3 of +0x24 set is drawn in a
///   480x270 canvas instead: the draw places it at +0x1a0 times 1/240 and
///   +0x1a4 times 1/135 (0x1403d8660..0x1403d8689).
/// - A model element (type 4) is drawn by `Node_Draw` 0x14037d060 from its
///   node's matrices (0x1403d5d18). The instance pointer that the draw passes
///   as the second argument is not read. `Model_UpdateWorldMatrices` poses
///   those nodes in the update, where the model channel registers them. A
///   screen-space one is drawn with a matrix that the draw builds from +0x110,
///   +0x114, +0x1a0 and +0x1a4 (0x1403d5b6e..0x1403d5c30, `Node_Draw` at
///   0x1403d5cc3). Its update poses the nodes from the rotation of +0x000
///   alone (`Mtx44_RotationOnly` at 0x1403d28c1, `Model_Update` at
///   0x1403d291f).
/// - The same update evaluates the look from the instance time alone, each
///   as a `KeyAnime_Eval` of its key track or a fixed default: the sprite
///   rotation +0x100 (0x1403d1b97, then +0x208 times 57.29578 is added for a
///   definition whose byte +0x08 is 1, 0x1403d1c07), the colour multiplier
///   +0x120..+0x12c (0x1403d1c51) and add +0x130..+0x13c (0x1403d1d45), the UV
///   rectangle +0x190..+0x19c (0x1403d1e1d) and scroll +0x180/+0x184
///   (0x1403d1fa9), and the glow +0x268 (0x1403d201c). Each write replaces
///   the field, so none accumulates. The spin accumulators +0x200..+0x218
///   grow without a wrap. The matrix +0x000 is built from those rotations,
///   the scale and the owner's matrix by `Mat44_Mul` calls whose order
///   `g_EfxAltRotationOrder` picks. `libEfxDraw_DrawLayer` reads the look and
///   the matrix.
/// - A trail (definition types 5 and 6) is drawn by `Locus_DrawRibbon`
///   0x1403d5110 from its ring of world-space samples alone. The update
///   pushes one sample each time the instance time passes a whole number,
///   at the element's position after that update.
/// - `Efx_StopByDefId` 0x1403e0e30 and `EfxMgr_UnloadFile` 0x1403dd4f0
///   update instances outside the update walk: monster, fishing and party
///   code, `Map_Load` and the script commands, all outside the draw window.
///   The script effect commands spawn from the post slot. One spawn runs
///   inside the draw: the co-op partner change (`Efx_SpawnAtTransform` at
///   0x1401b62ab).
///
/// # Why it works
///
/// - D reads the instance of each of the 0x400 entries and copies handle,
///   translation, position, size and look of every live one as prev. A
///   reads them again as cur. An entry is blended when both hold the same
///   handle, the values differ, its owner is not held, and neither the
///   translation nor the position of a world element moved more than 8
///   units. A writes prev + (cur - prev) alpha over those fields and keeps
///   cur. B writes cur back.
/// - New elements: a spawn inside the step, in the post slot, in a forced
///   update or in the draw gives a handle that prev does not hold for that
///   entry, so the element is drawn as the spawn or the step left it. It is
///   blended from the step after the next D.
/// - Freed and reused entries: every address that D, A and B read or write
///   comes from an entry of the manager at that moment, and lies in the one
///   block that each entry holds from before the first frame until
///   shutdown, so no access leaves it. B writes an instance only while
///   +0x290 still holds the handle A saw. A free stores -1 there and a spawn
///   stores a new serial, so an entry freed or spawned inside the window is
///   left as the game wrote it.
/// - The step reads +0x1b0, +0x288, the hit volume +0x25c..+0x264, +0x27c,
///   +0x294, +0x29c and the spawn payload +0x2d8..+0x347 for trail edges,
///   homing, hits and the free test. The channel writes none of them, and
///   B's restore leaves the step the values it wrote in the blended fields.
/// - The look fields are pure functions of the instance time, so their
///   blend is the value at the time between the two steps. A also writes
///   the 3x3 of +0x000 element-wise, which keeps a rotation of a few degrees
///   per step orthonormal to within 1 part in 1000 and also blends scale and
///   an owner's turn. A group is left as the step had it when any component
///   moves more than a limit in the step: 0.1 for the UV group (a flipbook
///   cell or a restarted key), 0.35 for a matrix element (about 20 degrees,
///   where the element-wise blend would shrink the axes), 90 for the spin
///   angle. The spin is an unwrapped degree sum, so it is blended without a
///   wrap; a jump past the limit shows the new angle. Colour and glow have no
///   limit. A rebuild of the rotation from the blended angles is not done:
///   the order, the owner and the billboard variants make the matrix more than
///   a function of the spin angles. B writes every field back from cur.
/// - Owners: an element follows its owner's matrix at every update, so it
///   stays on the owner only if both are drawn at the same point between
///   the steps. A asks the model channel which of the two pointers of each
///   element name a matrix that it left as the step had them: a node world
///   matrix under a root that the last step posed and that A did not blend
///   (a move above 3 units, a turn above 45 degrees, a pose outside the
///   step, a changed tree or parent), or an actor's +0x3d0 that A did not
///   blend. An element that points at one of them is drawn as the step left
///   it, with its owner. A bullet's matrices are never held, so projectiles
///   blend. With F9 off nothing is held.
/// - A screen-space element's +0x1a0 is in canvas units, where 8 units would
///   stop fast HUD motion, so it has no move limit. A spawn places it as a
///   new handle. It counts neither as `far` nor in the largest move, which
///   measure world motion.
/// - A 3D model element moves with its nodes, which the model channel
///   blends, and `Node_Draw` does not read its instance. A screen-space one
///   is placed and sized by the draw from +0x1a0 and +0x110, which this
///   channel blends, while its nodes carry rotation alone. Either way its
///   model moves once.
/// - Trails are not blended. The newest sample of a ring lies at the
///   element's place after the last step, ahead of the blended place, so a
///   ribbon leads its element by up to one step of motion.
/// - Discontinuities: a snapped draw of the window, `Party_SwitchLeader`,
///   `Party_PlaceBehindLeader`, `Actors_ResetByFlags` and
///   `Node_ResetIkHistory_Recurse` outside the window each hold every
///   element for two steps: the step they came in, and the next, in which
///   the elements attached to a moved actor follow it. `Map_Load` snaps the
///   window, and `EfxMgr_ClearInstances` leaves no handle to match.
/// - With F4, F5 or F8 off, D keeps no prev, A and B return at once, and so
///   does every discontinuity hook.
pub(super) fn channel() -> Effects {
    Effects
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A definition and instances in memory of their own.
    struct Pool(Vec<Box<[u64]>>);

    impl Pool {
        fn new(count: usize) -> Self {
            let pool = Self((0..=count).map(|_| vec![0u64; 0x350 / 8].into_boxed_slice()).collect());
            pool.entries().into_iter().for_each(free);
            pool
        }

        /// Every instance has the first block as its definition.
        fn entries(&self) -> Vec<Entry> {
            let def = self.0[0].as_ptr() as usize;
            self.0[1..].iter().map(|block| Entry { def, inst: block.as_ptr() as usize }).collect()
        }
    }

    fn free(entry: Entry) {
        unsafe {
            write(entry.inst + GROUP, -1i32);
            write(entry.inst + HANDLE, -1i32);
        }
    }

    /// Spawns or moves: the handle, and x in all three fields.
    fn set(entry: Entry, handle: i32, x: f32) {
        unsafe {
            write(entry.inst + GROUP, 0i32);
            write(entry.inst + HANDLE, handle);
            write(entry.inst + ORIGIN, [x, 0.0, 0.0]);
            write(entry.inst + POSITION, [x, 0.0, 0.0]);
            write(entry.inst + SIZE, [x; 4]);
        }
    }

    fn x(entry: Entry) -> [f32; 3] {
        unsafe { [read(entry.inst + ORIGIN), read(entry.inst + POSITION), read(entry.inst + SIZE)] }
    }

    /// A draw in which no owner is held.
    fn drawn(e: &mut State, entries: &[Entry], alpha: f32) -> Vec<f32> {
        unsafe { e.blend(entries, alpha, Vec::clear) };
        let seen = entries.iter().map(|&entry| x(entry)[1]).collect();
        unsafe { e.restore(entries) };
        seen
    }

    #[test]
    fn an_element_blends_from_its_second_step() {
        let pool = Pool::new(2);
        let entries = pool.entries();
        let mut e = State::NEW;
        unsafe { e.step(&entries) };
        set(entries[0], 7, 1.0);
        // Spawned in the step: drawn where the step left it.
        assert_eq!(drawn(&mut e, &entries, 0.5)[0], 1.0);
        unsafe { e.step(&entries) };
        set(entries[0], 7, 2.0);
        unsafe { e.blend(&entries, 0.25, Vec::clear) };
        assert_eq!(x(entries[0]), [1.25; 3]);
        assert_eq!(e.stats.blended, 1);
        unsafe { e.restore(&entries) };
        assert_eq!(x(entries[0]), [2.0; 3]);
        // A frame without a step blends further along.
        assert_eq!(drawn(&mut e, &entries, 0.75)[0], 1.75);
        // An element that did not change is not written.
        unsafe { e.step(&entries) };
        unsafe { e.blend(&entries, 0.5, Vec::clear) };
        assert!(e.open.is_empty());
    }

    #[test]
    fn a_new_handle_or_a_long_move_is_not_blended() {
        let pool = Pool::new(1);
        let entries = pool.entries();
        let mut e = State::NEW;
        set(entries[0], 7, 1.0);
        unsafe { e.step(&entries) };
        // The entry is spawned again at another place.
        set(entries[0], 8, 2.0);
        assert_eq!(drawn(&mut e, &entries, 0.5)[0], 2.0);
        unsafe { e.step(&entries) };
        set(entries[0], 8, 2.0 + MAX_MOVE + 1.0);
        assert_eq!(drawn(&mut e, &entries, 0.5)[0], 3.0 + MAX_MOVE);
        unsafe { e.step(&entries) };
        set(entries[0], 8, f32::NAN);
        assert!(drawn(&mut e, &entries, 0.5)[0].is_nan());
        assert!(e.open.is_empty());
        assert_eq!((e.stats.new, e.stats.far), (1, 2));
    }

    #[test]
    fn a_screen_space_element_has_no_move_limit() {
        let pool = Pool::new(1);
        let entries = pool.entries();
        unsafe { write(entries[0].def + DEF_FLAGS, SCREEN) };
        let mut e = State::NEW;
        set(entries[0], 7, 0.0);
        unsafe { e.step(&entries) };
        set(entries[0], 7, 10.0 * MAX_MOVE);
        assert_eq!(drawn(&mut e, &entries, 0.5)[0], 5.0 * MAX_MOVE);
        assert_eq!((e.stats.far, e.stats.max_move), (0, 0.0));
    }

    #[test]
    fn an_element_on_a_held_owner_is_not_blended() {
        let pool = Pool::new(2);
        let entries = pool.entries();
        let mut e = State::NEW;
        (0..2).for_each(|i| set(entries[i], i as i32, 1.0));
        // The first follows the matrix 0x1000 through +0x248, the second 0x2000.
        unsafe {
            write(entries[0].inst + ATTACH, [0usize, 0x1000]);
            write(entries[1].inst + ATTACH, [0x2000usize, 0]);
            e.step(&entries);
        }
        (0..2).for_each(|i| set(entries[i], i as i32, 2.0));
        let mut asked = Vec::new();
        unsafe {
            e.blend(&entries, 0.5, |held| {
                asked = held.clone();
                held.retain(|&at| at == 0x1000);
            })
        };
        assert_eq!(asked, [0x1000, 0x2000]);
        assert_eq!([x(entries[0])[1], x(entries[1])[1]], [2.0, 1.5]);
        assert_eq!(e.stats.owner, 1);
        unsafe { e.restore(&entries) };
    }

    #[test]
    fn the_restore_skips_freed_and_reused_entries() {
        let pool = Pool::new(3);
        let entries = pool.entries();
        let mut e = State::NEW;
        (0..3).for_each(|i| set(entries[i], i as i32, 1.0));
        unsafe { e.step(&entries) };
        (0..3).for_each(|i| set(entries[i], i as i32, 2.0));
        unsafe { e.blend(&entries, 0.5, Vec::clear) };
        assert_eq!(e.open.len(), 3);
        // Inside the window, one entry is freed and one spawned again.
        unsafe { write(entries[0].inst + ORIGIN, [0.0f32; 3]) };
        free(entries[0]);
        set(entries[1], 9, 5.0);
        unsafe { e.restore(&entries) };
        assert_eq!(unsafe { read::<[f32; 3]>(entries[0].inst + ORIGIN) }, [0.0; 3]);
        assert_eq!(x(entries[1]), [5.0; 3]);
        assert_eq!(x(entries[2]), [2.0; 3]);
        assert!(e.open.is_empty());
    }

    #[test]
    fn the_look_blends_unless_a_group_jumps() {
        let id = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let a = Look { spin: 10.0, colour: [0.0; 8], uv: [0.0; 8], glow: 0.0, axes: id };
        let mut b = Look { spin: 20.0, colour: [1.0; 8], uv: [0.05; 8], glow: 1.0, axes: id };
        b.axes[0] = [0.9, 0.3, 0.0];
        let m = a.mix(&b, 0.5);
        assert_eq!((m.spin, m.colour[3], m.uv[7], m.glow), (15.0, 0.5, 0.025, 0.5));
        assert_eq!(m.axes[0], [0.95, 0.15, 0.0]);
        // A flipbook cell, a wrapped angle and a quarter turn are not blended.
        b.uv[0] = 0.25;
        b.spin = 350.0;
        b.axes[1] = [-1.0, 0.0, 0.0];
        let m = a.mix(&b, 0.5);
        assert_eq!((m.uv, m.spin, m.axes), (b.uv, 350.0, b.axes));
        assert_eq!(m.colour[0], 0.5);
    }

    #[test]
    fn a_hold_lasts_two_steps() {
        let pool = Pool::new(1);
        let entries = pool.entries();
        let mut e = State::NEW;
        let mut step = |e: &mut State, to: f32| {
            unsafe { e.step(&entries) };
            set(entries[0], 7, to);
            drawn(e, &entries, 0.5)[0]
        };
        step(&mut e, 1.0);
        assert_eq!(step(&mut e, 2.0), 1.5);
        e.hold = HOLD_STEPS;
        assert_eq!(step(&mut e, 3.0), 3.0);
        assert_eq!(step(&mut e, 4.0), 3.5);
    }
}
