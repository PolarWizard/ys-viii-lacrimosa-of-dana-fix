//! The HUD channel: what the step projects, places or times for the draw
//! besides the camera, the models and the effects. The skill and EXP
//! popups, the billboard matrix, the debris, the damage numbers, the map
//! clock, the speech bubble tails, the Flash menu tweens and the 2D orbs.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};
use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError};

use super::super::CGAME;
use super::{Channel, Cut, game_main, lerp, mix, models, pointers};
use crate::utils::{ModuleInfo, SignatureHook, find, hook_at, read, rip_target, write};

// GameMain fields.
const CAMERA: usize = 0x1e18; // the projection; the view is +0x80
const VIEW: usize = 0x1e98;
const NUMBERS: usize = 0x2a40; // the damage numbers, 0x68 bytes each
const NUMBER_COUNT: usize = 0x80;
const NUMBER_SIZE: usize = 0x68;
const WINDOWS: usize = 0x5ea0; // the message windows, 0xc30 bytes each
const WINDOW_COUNT: usize = 10;
const WINDOW_SIZE: usize = 0xc30;
const CLOCK: usize = 0x185730; // f32, the map clock
const BASIS: usize = 0x1857dc; // the billboard matrix

/// CGame+0x2e61f8, the party leader.
const LEADER: usize = 0x2e61f8;

// Popup fields; the screen position is the Vec4 at +0x00.
const POPUP_OFFSET: usize = 0x10; // Vec4 added to the anchor
const POPUP_ANCHOR: usize = 0x20; // the owner's position, or 0
const POPUP_TYPE: usize = 0x30; // i32
const POPUP_UPDATES: usize = 0x38; // i32, counted up by each update
const POPUP_COLOUR: usize = 0x3c; // u32, 0 in a popup being removed
const POPUP_SCALE: usize = 0x40;
const POPUP_LENGTH: usize = 0x48; // i32, the text's characters
const POPUP_LIVE: usize = 0x18c; // u8
const MAX_POPUPS: i32 = 0x40;
/// Half a character's width at scale 1, the float at 0x1405b2490.
const HALF_CHARACTER: f32 = 6.0;

// Damage number fields.
const NUMBER_ALPHA: usize = 0x30;
const NUMBER_XY: usize = 0x4c;
const NUMBER_SCALE: usize = 0x60;
const NUMBER_AGE: usize = 0x64;
/// A number's x is below this until its first update places it.
const UNPLACED: f32 = -9.999e6;

// Message window fields.
const WINDOW_TYPE: usize = 0x28; // i32
const WINDOW_OWNER: usize = 0x40;
const WINDOW_BOX: usize = 0xc00; // x and y
const WINDOW_TAIL: usize = 0xc08; // the tail's x
/// The types whose tail follows the owner.
const TAILED: [i32; 4] = [4, 5, 6, 9];

// Debris fields.
const DEBRIS_FLAGS: usize = 0x78; // u32
const DEBRIS_POSITION: usize = 0x1d0;
const DEBRIS_GROUND: usize = 0x1e0;
const DEBRIS_AGE: usize = 0x210;
/// A debris that moves further than this in one step is drawn as the step
/// left it.
const MAX_MOVE: f32 = 3.0;

// Orb fields; the screen position is x at +0x00 and y at +0x04.
const ORB_KIND: usize = 0x10; // i32, -1 in a dead orb
const ORB_SIZE: usize = 0x14;
const ORB_ALPHA: usize = 0x18;
const ORB_AGE: usize = 0x24;
/// A spawn adds an orb while the count is 0x3ff or less (0x1402603a0), so
/// the list, an array of 0x401 pointers, holds at most 0x400.
const MAX_ORBS: i32 = 0x400;
/// An orb that moves further than this (virtual pixels) in one step is
/// drawn as the step left it; the fastest travel about 60.
const ORB_MAX_MOVE: f32 = 200.0;

// Flash fields.
const VM_ACTION: usize = 0xd860; // the running action, in the VM context
const ACTION_TIME: usize = 0xcc;
const INSTANCE_SIZE: usize = 0x228;
const ARRAY_COUNT: usize = 0x10; // u32, this far below an instance array
const MOVIE_VARIABLE: u64 = 0x8000; // in a track's flags: the target is no instance property

/// `Project_WorldToVirtual(position, out, projection, view)`.
type ProjectFn = unsafe extern "system" fn(usize, usize, usize, usize);

/// Interpolation on and F3 not off, set before each frame.
static ENABLED: AtomicBool = AtomicBool::new(false);
/// `g_CStrPopupList` and its count.
static POPUP_LIST: AtomicUsize = AtomicUsize::new(0);
static POPUP_COUNT: AtomicUsize = AtomicUsize::new(0);
/// `g_HudOrbList` and `g_HudOrbCount`.
static ORB_LIST: AtomicUsize = AtomicUsize::new(0);
static ORB_COUNT: AtomicUsize = AtomicUsize::new(0);
static PROJECT: OnceLock<ProjectFn> = OnceLock::new();

/// The Flash hooks take it alone. A and B take it while they hold the
/// window's, never the other way round.
static HUD: Mutex<State> = Mutex::new(State::NEW);

fn hud() -> MutexGuard<'static, State> {
    HUD.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The view's 3x3 part transposed, as the step builds the billboard matrix.
fn basis(view: &[f32; 16]) -> [f32; 16] {
    let mut b = [0.0; 16];
    for r in 0..3 {
        for c in 0..3 {
            b[r * 4 + c] = view[c * 4 + r];
        }
    }
    b[15] = 1.0;
    b
}

/// The live popups.
fn popups() -> Vec<usize> {
    unsafe { pointers(POPUP_LIST.load(Relaxed), POPUP_COUNT.load(Relaxed), MAX_POPUPS) }
}

/// What the channel blends of one damage number: alpha, x, y and scale.
#[derive(Clone, Copy)]
struct Number {
    kind: i32,
    age: f32,
    shown: [f32; 4],
}

impl Number {
    const AT: [usize; 4] = [NUMBER_ALPHA, NUMBER_XY, NUMBER_XY + 4, NUMBER_SCALE];

    /// # Safety
    ///
    /// `slot` is a slot of GameMain's pool.
    unsafe fn read(slot: usize) -> Self {
        unsafe { Self { kind: read(slot), age: read(slot + NUMBER_AGE), shown: Self::AT.map(|at| read(slot + at)) } }
    }

    /// Whether `self` is the number `prev`, one update or more later.
    fn follows(&self, prev: &Self) -> bool {
        self.kind != 0 && self.kind == prev.kind && self.age > prev.age && prev.shown[1] > UNPLACED
    }
}

/// A message window's tail and what places it.
#[derive(Clone, Copy, PartialEq)]
struct Tail {
    kind: i32,
    owner: usize,
    box_at: [f32; 2],
    x: f32,
}

impl Tail {
    /// # Safety
    ///
    /// `window` is one of GameMain's message windows.
    unsafe fn read(window: usize) -> Self {
        unsafe {
            Self {
                kind: read(window + WINDOW_TYPE),
                owner: read(window + WINDOW_OWNER),
                box_at: read(window + WINDOW_BOX),
                x: read(window + WINDOW_TAIL),
            }
        }
    }

    /// Whether `self` is the tail `prev` of the same bubble, eased on.
    fn follows(&self, prev: &Self) -> bool {
        TAILED.contains(&self.kind) && self.owner != 0 && *self == Self { x: self.x, ..*prev } && self.x != prev.x
    }
}

/// An SP or EXP orb or hit spark of `g_HudOrbList`: what the draw reads of
/// it, and the type and age that name it.
#[derive(Clone, Copy)]
struct Orb {
    object: usize,
    kind: i32,
    age: f32,
    /// x, y, size, alpha.
    shown: [f32; 4],
}

impl Orb {
    const AT: [usize; 4] = [0, 4, ORB_SIZE, ORB_ALPHA];

    /// # Safety
    ///
    /// `object` is an entry of the orb list.
    unsafe fn read(object: usize) -> Self {
        unsafe {
            Self {
                object,
                kind: read(object + ORB_KIND),
                age: read(object + ORB_AGE),
                shown: Self::AT.map(|at| read(object + at)),
            }
        }
    }

    /// Whether `self` is the orb `prev` one step on, moved within the
    /// limit. Written so that a NaN is not blended.
    fn follows(&self, prev: &Self) -> bool {
        self.object == prev.object
            && self.kind != -1
            && self.kind == prev.kind
            && self.age > prev.age
            && (0..2).map(|i| (self.shown[i] - prev.shown[i]).powi(2)).sum::<f32>() <= ORB_MAX_MOVE * ORB_MAX_MOVE
    }
}

/// The orbs of the list.
fn orbs() -> Vec<usize> {
    unsafe { pointers(ORB_LIST.load(Relaxed), ORB_COUNT.load(Relaxed), MAX_ORBS) }
}

/// A debris object: its place, and the vftable and age that name it.
#[derive(Clone, Copy)]
struct Debris {
    object: usize,
    vftable: usize,
    age: f32,
    position: [f32; 3],
    ground: [f32; 3],
}

impl Debris {
    /// `None` for an object of the list that is not debris.
    ///
    /// # Safety
    ///
    /// `object` is in the game's object list.
    unsafe fn read(object: usize) -> Option<Self> {
        unsafe {
            let flags = read::<u32>(object + DEBRIS_FLAGS);
            (flags & 0xff == 0 && flags & 0xf0000 != 0).then(|| Self {
                object,
                vftable: read(object),
                age: read(object + DEBRIS_AGE),
                position: read(object + DEBRIS_POSITION),
                ground: read(object + DEBRIS_GROUND),
            })
        }
    }

    /// Whether `self` is the debris `prev` one step on, moved within the
    /// limit. Written so that a NaN is not blended.
    fn follows(&self, prev: &Self) -> bool {
        self.object == prev.object
            && self.vftable == prev.vftable
            && self.age >= prev.age
            && (self.position, self.ground) != (prev.position, prev.ground)
            && (0..3).map(|i| (self.position[i] - prev.position[i]).powi(2)).sum::<f32>() <= MAX_MOVE * MAX_MOVE
    }
}

/// One float a track stored in a Flash slot.
#[derive(Clone, Copy)]
struct Sample {
    bits: u32,
    /// The action that ran the track, and its time.
    action: usize,
    time: f32,
    step: u32,
}

/// The last store into a slot, and the last store of an earlier step.
struct Tween {
    prev: Option<Sample>,
    cur: Sample,
}

/// The Flash slots that tracks stored floats in during the last two steps.
#[derive(Default)]
struct Tweens {
    /// The steps run, counted at D.
    step: u32,
    slots: HashMap<usize, Tween>,
    /// The slots A wrote over: what A wrote, and what the step left.
    open: Vec<(usize, u32, u32)>,
}

impl Tweens {
    /// The store hook: the last store of a step replaces that step's.
    fn store(&mut self, slot: usize, bits: u32, action: usize, time: f32) {
        let cur = Sample { bits, action, time, step: self.step };
        match self.slots.get_mut(&slot) {
            Some(tween) => {
                if tween.cur.step != cur.step {
                    tween.prev = Some(tween.cur);
                }
                tween.cur = cur;
            }
            None => {
                self.slots.insert(slot, Tween { prev: None, cur });
            }
        }
    }

    /// A: writes the blend over every slot that one action stored in during
    /// both of the last two steps, at a later time, and that still holds
    /// what the last step stored.
    ///
    /// # Safety
    ///
    /// No kept slot was freed.
    unsafe fn blend(&mut self, alpha: f32) {
        let step = self.step;
        self.slots.retain(|_, tween| step.wrapping_sub(tween.cur.step) < 2);
        for (&slot, tween) in &self.slots {
            let cur = tween.cur;
            let Some(prev) = tween.prev.filter(|prev| {
                cur.step == step
                    && prev.step == step.wrapping_sub(1)
                    && prev.action == cur.action
                    && prev.time < cur.time
            }) else {
                continue;
            };
            let (from, to) = (f32::from_bits(prev.bits), f32::from_bits(cur.bits));
            if from == to || !from.is_finite() || !to.is_finite() || unsafe { read::<u32>(slot) } != cur.bits {
                continue;
            }
            let shown = lerp(from, to, alpha).to_bits();
            unsafe { write(slot, shown) };
            self.open.push((slot, shown, cur.bits));
        }
    }

    /// B: writes the step's value back where the slot holds what A wrote.
    ///
    /// # Safety
    ///
    /// No kept slot was freed.
    unsafe fn restore(&mut self) {
        for (slot, shown, cur) in self.open.drain(..) {
            if unsafe { read::<u32>(slot) } == shown {
                unsafe { write(slot, cur) };
            }
        }
    }

    /// The free hook: forgets every slot in the `len` bytes at `from`.
    fn free(&mut self, from: usize, len: usize) {
        let freed = |slot: usize| slot.wrapping_sub(from) < len;
        self.slots.retain(|&slot, _| !freed(slot));
        self.open.retain(|&(slot, ..)| !freed(slot));
    }

    fn clear(&mut self) {
        self.slots.clear();
        self.open.clear();
    }
}

/// GameMain's state at the last D.
#[derive(Default)]
struct Prev {
    gm: usize,
    /// Each popup's update count.
    popups: Vec<(usize, i32)>,
    numbers: Vec<Number>,
    tails: Vec<Tail>,
    /// The debris and the orbs, sorted by address.
    debris: Vec<Debris>,
    orbs: Vec<Orb>,
    clock: f32,
}

/// The last draw's counts.
#[derive(Default)]
struct Stats {
    popups: usize,
    tails: usize,
    debris: usize,
    numbers: usize,
    tweens: usize,
    orbs: usize,
}

struct State {
    prev: Option<Prev>,
    /// A discontinuity of the window: nothing is blended until the next D.
    hold: bool,
    /// What A wrote over: GameMain with the floats in it, the popups'
    /// positions, and the debris as the step left it.
    open_gm: usize,
    open_floats: Vec<(usize, f32)>,
    open_popups: Vec<(usize, [f32; 4])>,
    open_debris: Vec<Debris>,
    open_orbs: Vec<Orb>,
    tweens: Option<Tweens>,
    stats: Stats,
}

impl State {
    const NEW: Self = Self {
        prev: None,
        hold: false,
        open_gm: 0,
        open_floats: Vec::new(),
        open_popups: Vec::new(),
        open_debris: Vec::new(),
        open_orbs: Vec::new(),
        tweens: None,
        stats: Stats { popups: 0, tails: 0, debris: 0, numbers: 0, tweens: 0, orbs: 0 },
    };

    fn tweens(&mut self) -> &mut Tweens {
        self.tweens.get_or_insert_with(Tweens::default)
    }

    /// Writes `value` over the float at `at`, an address inside GameMain,
    /// and keeps the float for B.
    ///
    /// # Safety
    ///
    /// `at` is a float in GameMain.
    unsafe fn put(&mut self, at: usize, value: f32) {
        self.open_floats.push((at, unsafe { read(at) }));
        unsafe { write(at, value) };
    }

    /// D.
    ///
    /// # Safety
    ///
    /// `gm` is GameMain, and `objects` the game's object list.
    unsafe fn step(&mut self, gm: usize, popups: &[usize], objects: &[usize]) {
        let tweens = self.tweens();
        tweens.step = tweens.step.wrapping_add(1);
        self.hold = false;
        let mut prev = self.prev.take().unwrap_or_default();
        prev.gm = gm;
        prev.popups.clear();
        prev.numbers.clear();
        prev.tails.clear();
        prev.debris.clear();
        prev.orbs.clear();
        unsafe {
            prev.popups.extend(popups.iter().map(|&popup| (popup, read(popup + POPUP_UPDATES))));
            prev.numbers.extend((0..NUMBER_COUNT).map(|i| Number::read(gm + NUMBERS + i * NUMBER_SIZE)));
            prev.tails.extend((0..WINDOW_COUNT).map(|i| Tail::read(gm + WINDOWS + i * WINDOW_SIZE)));
            prev.debris.extend(objects.iter().filter_map(|&object| Debris::read(object)));
            prev.orbs.extend(orbs().into_iter().map(|orb| Orb::read(orb)));
            prev.clock = read(gm + CLOCK);
        }
        prev.debris.sort_unstable_by_key(|debris| debris.object);
        prev.orbs.sort_unstable_by_key(|orb| orb.object);
        self.prev = Some(prev);
    }

    /// A, after the camera and the models opened.
    ///
    /// # Safety
    ///
    /// `gm` is GameMain, `popups` the live popups and `objects` the game's
    /// object list. `leader`: the step builds the billboard matrix.
    unsafe fn blend(&mut self, gm: usize, leader: bool, popups: &[usize], objects: &[usize], alpha: f32, snap: bool) {
        self.stats = Stats::default();
        self.open_gm = gm;
        if snap {
            self.hold = true;
            self.tweens().clear();
        }
        if leader {
            let matrix = basis(&unsafe { read(gm + VIEW) });
            for (i, value) in matrix.into_iter().enumerate() {
                unsafe { self.put(gm + BASIS + i * 4, value) };
            }
        }
        let Some(prev) = self.prev.take().filter(|prev| prev.gm == gm) else {
            return;
        };
        for &popup in popups {
            let seen = prev.popups.iter().find(|&&(at, _)| at == popup).map_or(0, |&(_, updates)| updates);
            unsafe {
                let anchor = read::<usize>(popup + POPUP_ANCHOR);
                if read::<u8>(popup + POPUP_LIVE) == 0
                    || read::<u32>(popup + POPUP_COLOUR) == 0
                    || !(0..2).contains(&read::<i32>(popup + POPUP_TYPE))
                    || anchor == 0
                    || read::<i32>(popup + POPUP_UPDATES) == seen
                {
                    continue;
                }
                self.open_popups.push((popup, read(popup)));
                let (at, offset) = (read::<[f32; 4]>(anchor), read::<[f32; 4]>(popup + POPUP_OFFSET));
                let world: [f32; 4] = std::array::from_fn(|i| at[i] + offset[i]);
                PROJECT.get().unwrap()(world.as_ptr() as usize, popup, gm + CAMERA, gm + VIEW);
                let half_width =
                    read::<i32>(popup + POPUP_LENGTH) as f32 * HALF_CHARACTER * read::<f32>(popup + POPUP_SCALE);
                write(popup, read::<f32>(popup) - half_width);
            }
        }
        self.stats.popups = self.open_popups.len();
        if !self.hold {
            unsafe { self.blend_steps(gm, &prev, objects, alpha) };
        }
        self.prev = Some(prev);
    }

    /// The part of A that needs the state one step back.
    ///
    /// # Safety
    ///
    /// As `blend`, and `prev` is of this GameMain.
    unsafe fn blend_steps(&mut self, gm: usize, prev: &Prev, objects: &[usize], alpha: f32) {
        for (i, was) in prev.numbers.iter().enumerate() {
            let slot = gm + NUMBERS + i * NUMBER_SIZE;
            let cur = unsafe { Number::read(slot) };
            if cur.follows(was) {
                for (j, at) in Number::AT.into_iter().enumerate() {
                    unsafe { self.put(slot + at, lerp(was.shown[j], cur.shown[j], alpha)) };
                }
                self.stats.numbers += 1;
            }
        }
        for (i, was) in prev.tails.iter().enumerate() {
            let window = gm + WINDOWS + i * WINDOW_SIZE;
            let cur = unsafe { Tail::read(window) };
            if cur.follows(was) {
                unsafe { self.put(window + WINDOW_TAIL, lerp(was.x, cur.x, alpha)) };
                self.stats.tails += 1;
            }
        }
        let clock = unsafe { read::<f32>(gm + CLOCK) };
        if clock > prev.clock {
            unsafe { self.put(gm + CLOCK, lerp(prev.clock, clock, alpha)) };
        }
        for cur in objects.iter().filter_map(|&object| unsafe { Debris::read(object) }) {
            let was = prev.debris.binary_search_by_key(&cur.object, |was| was.object).ok().map(|i| &prev.debris[i]);
            if let Some(was) = was.filter(|was| cur.follows(was)) {
                unsafe {
                    write(cur.object + DEBRIS_POSITION, mix(was.position, cur.position, alpha));
                    write(cur.object + DEBRIS_GROUND, mix(was.ground, cur.ground, alpha));
                }
                self.open_debris.push(cur);
            }
        }
        self.stats.debris = self.open_debris.len();
        for orb in orbs() {
            let cur = unsafe { Orb::read(orb) };
            let was = prev.orbs.binary_search_by_key(&orb, |was| was.object).ok().map(|i| &prev.orbs[i]);
            if let Some(was) = was.filter(|was| cur.follows(was)) {
                for (j, at) in Orb::AT.into_iter().enumerate() {
                    unsafe { write(orb + at, lerp(was.shown[j], cur.shown[j], alpha)) };
                }
                self.open_orbs.push(cur);
            }
        }
        self.stats.orbs = self.open_orbs.len();
        let tweens = self.tweens();
        unsafe { tweens.blend(alpha) };
        self.stats.tweens = tweens.open.len();
    }

    /// B: writes back what A wrote over, to GameMain if it is still `gm`,
    /// to the popups and debris still in their lists, and to the orbs (the
    /// draw frees none).
    ///
    /// # Safety
    ///
    /// `popups` are the live popups and `objects` the game's object list,
    /// sorted.
    unsafe fn restore(&mut self, gm: usize, popups: &[usize], objects: &[usize]) {
        unsafe { self.tweens().restore() };
        for cur in self.open_orbs.drain(..) {
            for (j, at) in Orb::AT.into_iter().enumerate() {
                unsafe { write(cur.object + at, cur.shown[j]) };
            }
        }
        for cur in self.open_debris.drain(..) {
            if objects.binary_search(&cur.object).is_ok() && unsafe { read::<usize>(cur.object) } == cur.vftable {
                unsafe {
                    write(cur.object + DEBRIS_POSITION, cur.position);
                    write(cur.object + DEBRIS_GROUND, cur.ground);
                }
            }
        }
        for (popup, at) in self.open_popups.drain(..) {
            if popups.contains(&popup) {
                unsafe { write(popup, at) };
            }
        }
        // In reverse: a float put twice ends as the step left it.
        for (at, value) in self.open_floats.drain(..).rev() {
            if gm == self.open_gm {
                unsafe { write(at, value) };
            }
        }
    }

    fn forget(&mut self) {
        self.prev = None;
        self.hold = false;
        self.open_orbs.clear();
        self.tweens().clear();
        self.stats = Stats::default();
    }
}

/// The float store of `Rsf_EvalTracks` (RAX = slot, XMM5 = value, RDX = the
/// VM context, R15D = the track's flags).
fn at_track_store(slot: usize, bits: u32, vm: usize, flags: u64) {
    if !ENABLED.load(Relaxed) || flags & MOVIE_VARIABLE != 0 {
        return;
    }
    let action = unsafe { read::<usize>(vm + VM_ACTION) };
    hud().tweens().store(slot, bits, action, unsafe { read(action + ACTION_TIME) });
}

/// Called before every frame with F3's value while interpolation runs.
pub(super) fn enable(on: bool) {
    if ENABLED.swap(on, Relaxed) && !on {
        hud().forget();
    }
}

/// The last draw's counts, for the fixed step's summary.
pub(super) fn take_summary() -> String {
    let s = std::mem::take(&mut hud().stats);
    format!(
        "hud {} popups, {} tails, {} debris, {} numbers, {} tweens, {} orbs",
        s.popups, s.tails, s.debris, s.numbers, s.tweens, s.orbs
    )
}

pub(super) struct Hud;

impl Channel for Hud {
    fn snapshot(&mut self, cglobal: usize) {
        let gm = game_main(cglobal);
        if ENABLED.load(Relaxed) && gm != 0 {
            unsafe { hud().step(gm, &popups(), &models::objects(cglobal)) };
        }
    }

    fn open(&mut self, cglobal: usize, alpha: f32, snap: bool) -> Option<Cut> {
        let gm = game_main(cglobal);
        if ENABLED.load(Relaxed) && gm != 0 {
            let leader = unsafe { read::<usize>(read::<usize>(cglobal + CGAME) + LEADER) } != 0;
            unsafe { hud().blend(gm, leader, &popups(), &models::objects(cglobal), alpha, snap) };
        }
        None
    }

    fn close(&mut self, cglobal: usize) {
        let mut h = hud();
        if !(h.open_floats.is_empty() && h.open_popups.is_empty() && h.open_debris.is_empty() && h.open_orbs.is_empty())
            || h.tweens.as_ref().is_some_and(|t| !t.open.is_empty())
        {
            // The lists only for what A wrote: the billboard matrix opens every field frame.
            let popups = if h.open_popups.is_empty() { Vec::new() } else { popups() };
            let mut objects = if h.open_debris.is_empty() { Vec::new() } else { models::objects(cglobal) };
            objects.sort_unstable();
            unsafe { h.restore(game_main(cglobal), &popups, &objects) };
        }
    }

    fn forget(&mut self) {
        hud().forget();
    }
}

/// Shows at the display rate what the step projects, places or times for
/// the draw: the skill and EXP popups follow their actor, item sprites and
/// ripples face the drawn camera, debris, damage numbers, speech bubble
/// tails, Flash menu tweens and the SP and EXP orbs move between the last
/// two steps, and water and swaying plants run on a blended map clock. In
/// builds with developer keys, F3 switches it off and on while
/// interpolation runs, and every F8 switch-on turns it on.
///
/// # How it was found
///
/// - Popups: `CStrPopup_UpdatePositions` 0x1403581b0 runs in the step
///   (`GameMain_Update` 0x14028ce5c). It walks `g_CStrPopupList`
///   0x1406cba08, an array of at most 0x40 popup pointers, with its count at
///   0x1406cba10. For a popup with the byte +0x18c and the colour +0x3c set
///   it adds the offset +0x10 to the Vec4 that +0x20 points at
///   (0x140358295..0x1403582af). For types 0 and 1 (+0x30) it calls
///   `Project_WorldToVirtual` 0x1401ccbc0 with the popup as output and the
///   camera GameMain+0x1e18 and +0x1e98 (0x140358317), then subtracts the
///   length +0x48 times 6.0 times the scale +0x40 from x (0x14035833c). Each
///   update adds +0x44 to +0x38 (0x140358346). `CStrPopup_DrawType`
///   0x140358a50 draws from +0x00. `Project_WorldToVirtual` passes 0 as
///   `ProjectToRect`'s cache argument, so it builds its matrix on the stack.
/// - Popup owners: every creator passes the owner's vftable slot 18 result
///   as the anchor, and that is `CCharMgr::GetPosition` 0x1400560f0, the
///   actor's +0x400. `CCharMgr::~CCharMgr` 0x14020df50 calls
///   `Actor_DetachAll` first (0x14020df71), which calls
///   `StrPopupList_QueueRemoveByOwner` 0x1403589c0 (0x14023f15c). That zeroes
///   +0x3c and +0x20 of the owner's popups. `Deferred_Dispatch` 0x140275180
///   case 0x1c frees a popup, after the post slot.
/// - Billboards: `GameMain_Update` writes the 0x40 bytes at
///   GameMain+0x1857dc while CGame+0x2e61f8 is set: `Mtx44_Transpose3x3` of
///   the view +0x1e98 (0x140289047), zeroes in the last row and column, and
///   1.0 at +0x185818. Only `Debris2D_DrawBillboard` 0x1402dcad0 and
///   `CRipple_DrawWorld` 0x140266800 read them, at draw.
/// - Debris: the objects of the list `[CGame+0x2e61e0]` whose dword +0x78
///   has a zero low byte and a bit of 0xf0000 (`Actors_RunJob` 0x140274f15,
///   0x140274fd6). The step moves the position +0x1d0 and the ground point
///   +0x1e0 and adds to the age +0x210 (0x14021e841). The billboard draw
///   reads +0x1d0, and `CDebris2D::DrawShadow` 0x140241810 reads +0x1d8 and
///   +0x1e0..+0x1e8. Spawns and deletes are deferred work.
/// - Damage numbers: 0x80 slots of 0x68 bytes at GameMain+0x2a40.
///   `DmgNum_UpdateProject` 0x14026ae50 (step, 0x14028ce1d) writes the alpha
///   +0x30, the drawn x and y +0x4c and +0x50, and the depth scale +0x60,
///   adds to the age +0x64 (0x14026b13a) and frees a slot by zeroing the kind
///   +0x00 (0x14026b12d). `DamageNum_DrawAll` 0x14026b6b0 only reads.
/// - Map clock: `Field_UpdateEnvironment` 0x1402794a0 adds
///   GameMain+0x185734 to +0x185730 per step (0x1402797d0). `Map_Load` and
///   `GameMain_Init` store 0. The draw reads it in
///   `Material_SetShaderConstants` (0x140309ca5), `Post_Copy2FullScreen`
///   (0x14027d1ae) and `MapEntry_DrawExitStrips` (0x1402dd9e5).
/// - Bubble tails: 10 windows of 0xc30 bytes at GameMain+0x5ea0.
///   `MsgWin_Update` 0x14033b260 eases the tail's x +0xc08 toward the
///   projected owner +0x40 for types 4, 5, 6 and 9 (+0x28; store
///   0x14033b5bc). The box +0xc00 and +0xc04 is written at setup.
///   `MsgWin_Draw` 0x14033f220 reads +0xc08 (0x14033f6aa).
/// - Flash tweens: `Rsf_EvalTracks` 0x14009eb70 runs only in the step
///   (`Rsf_PlayAction`, `CRsf_Update` 0x14009eac0, `MainMenuEx_Update`,
///   `GameMain_Update` 0x140289297). Per track it loads the flags into R15D
///   (0x14009ec35) and pushes the target slot. With bit 15 clear the slot is
///   property p of an instance, instance + 0x40 + 8p (0x14009ed53). With
///   bit 15 set it is a movie variable, which scripts read (0x14009ec8e).
///   When the slot's type is 2, the float in XMM5 is stored through RAX at
///   0x14009ee13. Other types take the integer store at 0x14009eff2. The
///   running action is at `[RDX+0xd860]`, and its time is the float +0xcc.
///   Script writes (`RsfOp0f_Assign` 0x1400b6fe0) do not pass 0x14009ee13.
/// - Flash instances are arrays of 0x228-byte objects, with the count 0x10
///   bytes below the array. `RsfObjectArray_Free` 0x1400b13c0 (RDX = array)
///   is the only function that releases one (0x1400b1420). Its callers run
///   in the step, the post slot and `Map_Load`.
/// - Orbs: `BtlParticles_Update` 0x140260b50 (`GameMain_Update` 0x14028ce57)
///   walks `g_HudOrbList` 0x1406cae98, an array of `g_HudOrbCount`
///   0x1406caea0 pointers to 0x28-byte orbs, and adds velocity (+0x08,
///   +0x0c) times the step to the position (+0x00, +0x04), the step to the
///   age +0x24, and scales the size +0x14 and fades the alpha +0x18.
///   `BtlParticles_Draw` 0x140263850 builds an axis-aligned quad per orb
///   with a type (+0x10) other than -1 from x, y, size and alpha only
///   (0x140263a00..); it reads both globals at 0x1402638b9 and 0x1402638c4,
///   which the signature finds. No code is hooked for this. Besides the
///   spawns in the step, orbs leave the list only in
///   `HudOrbList_PurgeFinished` 0x1402622c0 and the deferred executor
///   `Deferred_Dispatch` 0x140275180, both run by `DeferredRelease_Tick`
///   0x1401c16d0 from `CGlobal_RunFrame` after B (0x1401c6aa2) and from the
///   post slot.
///
/// All five signatures match once in `.text`. No branch lands inside the
/// bytes that the two hooks replace: the two `MOVSS` stores, 12 bytes at
/// 0x14009ee13, and `PUSH RBX; SUB RSP,0x20` at 0x1400b13c9, after the null
/// test of RDX. `RsfActionArray_Free` 0x1400b1290 starts with the same
/// bytes, and the signature tells the two apart by the 0x228 stride.
///
/// # Why it works
///
/// - This channel opens after the camera and the models, so A reads the
///   blended view and the blended actor positions, and it closes before
///   them.
/// - Popups: D notes +0x38 of every popup. A projects again, with the
///   game's function and the step's formula, each live popup of type 0 or 1
///   with an anchor whose +0x38 differs from D's (0 for a popup D did not
///   see): the popups that the last step placed. A popup that the step left
///   alone stays where it is. B writes the 16 bytes back to the popups
///   still in the list. An anchor that is not 0 beside a colour that is not
///   0 names a live actor, because the actor's destructor zeroes both
///   before its memory goes.
/// - Billboards: A writes the transposed 3x3 of the blended view over the
///   matrix while there is a leader, and B writes the step's back.
/// - Debris: D copies vftable, age, position and ground point of every
///   debris. A blends the last two for a debris that D saw at the same
///   address with the same vftable, an age not below D's, and a position
///   3 units or less from D's. A new object at a freed address starts with
///   a lower age. B writes back to the objects still in the list with that
///   vftable. Kept pointers are only compared. A 3D debris's model blends
///   in the model channel. Here it gets its shadow's place.
/// - Damage numbers: D copies kind, age and the four floats of every slot.
///   A blends the four for a slot with the same kind, not 0, an age above
///   D's, and a D x above -9.999e6, which a number has once its first
///   update placed it. A slot used again for a new number has a lower age,
///   and a paused pool has the same age. The colour multipliers +0x34..+0x3c
///   flash per update and keep the step's values.
/// - Map clock: A writes the blend when the clock is above D's. A reset
///   gives a lower clock, which is drawn as it is. B writes the step's
///   value back, so the map animation that the step computes from it does
///   not change.
/// - Bubble tails: A blends +0xc08 when the type, the owner and the box
///   equal D's. The owner is only compared.
/// - Flash tweens: the store hook keeps, per slot, the float of the last
///   store of this step and of the step before, each with its action and
///   the action's time. A blends a slot when both stores came from the same
///   action, the time went up, and the slot still holds the last step's
///   float. B writes that float back where the slot holds what A wrote. A
///   track's first step, a restarted action, another action and a slot that
///   a script wrote after the track are drawn as the step left them.
///   Integer slots, text arguments, packed colours and movie variables
///   never reach the kept slots: the first three take the integer store,
///   and the hook skips bit 15. The free hook drops every kept slot inside
///   the array before its memory is released, so A and B never write
///   through a freed slot. Slots without a store for two steps are dropped
///   at A. Script reads of a node's place (`RsfNative_MouseInNodeRect`
///   0x1400e0020, ops 0x68 and 0x69, through CRsf slot 45 0x1400c9740) get
///   the translation +0x30 and +0x34 that `CRsf_CalcNodeTransform`
///   0x1400b8000 composed at the last draw. For a node mid-tween that is a
///   blended place, up to one step behind the step's, so a sliding panel's
///   mouse hover area trails it by that much.
/// - Orbs: D keeps each orb's four floats, type and age. A blends an orb
///   that has the same address and type, a later age, and moved at most
///   200 pixels since D. A new orb, a recycled address (the age goes down),
///   a dead one (type -1) and a jump are drawn as the step left them. B
///   writes the step's four floats back; nothing in the window frees an orb.
/// - A snapped draw of the window holds every blend until the next D and
///   drops the kept Flash slots. The popups and the billboard matrix are
///   still rebuilt, from the camera and actors as that draw shows them.
/// - With the step, the interpolation or this channel off, D keeps nothing,
///   A and B return at once, and the store hook returns before it reads
///   anything.
pub(super) fn install(module: &ModuleInfo, tag: &'static str) -> Option<Hud> {
    const POPUP_UPDATE_SIG: &str = "48 8B C4    55    41 56    48 81 EC C8 00 00 00    48 63 2D ?? ?? ?? ??    \
         4C 8B 35 ?? ?? ?? ??    48 85 ED    0F 8E";
    const PROJECT_SIG: &str = "48 89 5C 24 08    48 89 6C 24 10    48 89 74 24 18    57    48 83 EC 50    \
         48 8B F1    49 8B D9    48 8D 4C 24 40    49 8B F8    48 8B EA    E8";
    const TRACK_STORE_SIG: &str = "48 8B 55 08    83 BA 70 D8 00 00 02    48 8B 82 D8 CB 00 00    0F 85 ?? ?? ?? ??    \
         F3 0F 11 28    F3 0F 11 AA E0 CB 00 00";
    const ARRAY_FREE_SIG: &str = "48 85 D2    0F 84 ?? ?? ?? ??    53    48 83 EC 20    48 89 74 24 30    48 8B DA    \
         48 89 7C 24 38    48 8D 72 D0    33 FF    4C 89 74 24 40    39 7E 20    76 ??    0F 1F 44 00 00    \
         48 8B CB    E8 ?? ?? ?? ??    48 81 C3 28 02 00 00";

    // `BtlParticles_Draw` 0x140263850, 0x1402638b9: MOV RBX,[g_HudOrbList] ... MOVSXD RDI,[g_HudOrbCount].
    const ORB_DRAW_SIG: &str = "48 8B 1D ?? ?? ?? ??    48 89 5D E0    48 63 3D ?? ?? ?? ??    45 33 F6    44 89 74 24 20";

    let site = |signature, offset| find(module, &SignatureHook { tag, signature, offset });
    let orb_draw = site(ORB_DRAW_SIG, 0)?;
    ORB_LIST.store(rip_target(orb_draw, 3, 7), Relaxed);
    ORB_COUNT.store(rip_target(orb_draw + 0x0b, 3, 7), Relaxed);
    let (Some(popup_update), Some(project), Some(track_store), Some(array_free)) =
        (site(POPUP_UPDATE_SIG, 0), site(PROJECT_SIG, 0), site(TRACK_STORE_SIG, 0x18), site(ARRAY_FREE_SIG, 9))
    else {
        return None;
    };
    POPUP_COUNT.store(rip_target(popup_update + 0x0d, 3, 7), Relaxed);
    POPUP_LIST.store(rip_target(popup_update + 0x14, 3, 7), Relaxed);
    let _ = PROJECT.set(unsafe { std::mem::transmute::<usize, ProjectFn>(project) });
    (hook_at(module, tag, array_free, |ctx| {
        let array = ctx.rdx as usize;
        let count = unsafe { read::<u32>(array - ARRAY_COUNT) } as usize;
        hud().tweens().free(array, count * INSTANCE_SIZE);
    }) && hook_at(module, tag, track_store, |ctx| {
        at_track_store(ctx.rax as usize, ctx.xmm5.u32()[0], ctx.rdx as usize, ctx.r15);
    }))
    .then_some(Hud)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_orb_follows_only_itself_one_step_on() {
        let was = Orb { object: 1, kind: 0, age: 2.0, shown: [100.0, 100.0, 1.0, 1.0] };
        let on = Orb { age: 3.0, shown: [130.0, 100.0, 0.9, 1.0], ..was };
        assert!(on.follows(&was));
        assert!(!Orb { age: 0.5, ..on }.follows(&was));
        assert!(!Orb { kind: -1, ..on }.follows(&was));
        assert!(!Orb { object: 2, ..on }.follows(&was));
        assert!(!Orb { shown: [900.0, 100.0, 1.0, 1.0], ..on }.follows(&was));
        assert!(!Orb { shown: [f32::NAN, 100.0, 1.0, 1.0], ..on }.follows(&was));
    }

    #[test]
    fn the_basis_is_the_views_rotation_transposed() {
        let view: [f32; 16] = std::array::from_fn(|i| i as f32);
        assert_eq!(basis(&view), [0.0, 4.0, 8.0, 0.0, 1.0, 5.0, 9.0, 0.0, 2.0, 6.0, 10.0, 0.0, 0.0, 0.0, 0.0, 1.0]);
    }

    #[test]
    fn a_number_blends_only_as_the_same_number_one_update_on() {
        let prev = Number { kind: 2, age: 3.0, shown: [1.0, 100.0, 50.0, 1.0] };
        assert!(Number { age: 4.0, ..prev }.follows(&prev));
        // A paused pool, a slot used again, a freed slot, and a number not placed yet.
        assert!(!prev.follows(&prev));
        assert!(!Number { age: 1.0, ..prev }.follows(&prev));
        assert!(!Number { kind: 0, age: 4.0, ..prev }.follows(&prev));
        assert!(!Number { kind: 3, age: 4.0, ..prev }.follows(&prev));
        let unplaced = Number { shown: [1.0, -1.0e7, 50.0, 1.0], ..prev };
        assert!(!Number { age: 4.0, ..prev }.follows(&unplaced));
    }

    #[test]
    fn a_tail_blends_only_on_the_same_bubble() {
        let prev = Tail { kind: 4, owner: 0x1000, box_at: [300.0, 200.0], x: 400.0 };
        assert!(Tail { x: 410.0, ..prev }.follows(&prev));
        assert!(!prev.follows(&prev));
        assert!(!Tail { x: 410.0, owner: 0x2000, ..prev }.follows(&prev));
        assert!(!Tail { x: 410.0, box_at: [-1.0, -1.0], ..prev }.follows(&prev));
        assert!(!Tail { x: 410.0, kind: 3, ..prev }.follows(&Tail { kind: 3, ..prev }));
    }

    #[test]
    fn a_debris_blends_only_as_the_same_object_within_the_limit() {
        let prev = Debris { object: 0x1000, vftable: 0x2000, age: 10.0, position: [0.0; 3], ground: [0.0; 3] };
        let moved = Debris { age: 11.0, position: [1.0, 0.0, 0.0], ..prev };
        assert!(moved.follows(&prev));
        assert!(!prev.follows(&prev));
        // A new object at the address, another class, and a jump.
        assert!(!Debris { age: 0.0, ..moved }.follows(&prev));
        assert!(!Debris { vftable: 0x3000, ..moved }.follows(&prev));
        assert!(!Debris { position: [MAX_MOVE + 1.0, 0.0, 0.0], ..moved }.follows(&prev));
        assert!(!Debris { position: [f32::NAN, 0.0, 0.0], ..moved }.follows(&prev));
    }

    /// Floats in memory of their own, read and written only by address.
    fn slots(count: usize) -> usize {
        Box::leak(vec![0.0f32; count].into_boxed_slice()).as_mut_ptr() as usize
    }

    fn get(slot: usize) -> f32 {
        unsafe { read(slot) }
    }

    fn set(slot: usize, value: f32) {
        unsafe { write(slot, value) };
    }

    /// A step in which the action `action`, at `time`, stores `value`.
    fn step(t: &mut Tweens, slot: usize, value: f32, action: usize, time: f32) {
        t.step += 1;
        set(slot, value);
        t.store(slot, value.to_bits(), action, time);
    }

    fn drawn(t: &mut Tweens, slot: usize, alpha: f32) -> f32 {
        unsafe { t.blend(alpha) };
        let seen = get(slot);
        unsafe { t.restore() };
        seen
    }

    #[test]
    fn a_tween_blends_from_its_second_step() {
        let (mut t, slot) = (Tweens::default(), slots(1));
        step(&mut t, slot, 1.0, 7, 1.0);
        assert_eq!(drawn(&mut t, slot, 0.5), 1.0);
        step(&mut t, slot, 2.0, 7, 2.0);
        // Two stores in one step: the last one is the step's.
        t.store(slot, 3.0f32.to_bits(), 7, 2.0);
        set(slot, 3.0);
        assert_eq!(drawn(&mut t, slot, 0.25), 1.5);
        assert_eq!(get(slot), 3.0);
        // A frame without a step blends further along.
        assert_eq!(drawn(&mut t, slot, 0.75), 2.5);
        // Two steps without a store: the slot is dropped.
        t.step += 2;
        assert_eq!(drawn(&mut t, slot, 0.5), 3.0);
        assert!(t.slots.is_empty());
    }

    #[test]
    fn a_restart_another_action_or_a_script_write_is_not_blended() {
        let (mut t, slot) = (Tweens::default(), slots(1));
        step(&mut t, slot, 1.0, 7, 5.0);
        step(&mut t, slot, 2.0, 7, 0.0);
        assert_eq!(drawn(&mut t, slot, 0.5), 2.0);
        step(&mut t, slot, 3.0, 8, 1.0);
        assert_eq!(drawn(&mut t, slot, 0.5), 3.0);
        step(&mut t, slot, 4.0, 8, 2.0);
        set(slot, 9.0);
        assert_eq!(drawn(&mut t, slot, 0.5), 9.0);
        // A write inside the draw is kept by B.
        set(slot, 4.0);
        unsafe { t.blend(0.5) };
        assert_eq!(get(slot), 3.5);
        set(slot, 6.0);
        unsafe { t.restore() };
        assert_eq!(get(slot), 6.0);
    }

    #[test]
    fn a_free_drops_the_slots_in_the_array() {
        let (mut t, at) = (Tweens::default(), slots(4));
        for value in [1.0f32, 2.0] {
            t.step += 1;
            (0..4).for_each(|i| step_same(&mut t, at + i * 4, value));
        }
        unsafe { t.blend(0.5) };
        assert_eq!(t.open.len(), 4);
        t.free(at + 4, 8);
        assert_eq!((t.slots.len(), t.open.len()), (2, 2));
        (0..4).for_each(|i| set(at + i * 4, 5.0));
        unsafe { t.restore() };
        assert!((0..4).all(|i| get(at + i * 4) == 5.0));
    }

    /// A store in the step that is running.
    fn step_same(t: &mut Tweens, slot: usize, value: f32) {
        set(slot, value);
        t.store(slot, value.to_bits(), 7, value);
    }
}
