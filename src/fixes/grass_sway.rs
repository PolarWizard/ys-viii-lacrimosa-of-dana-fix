//! Grass leans away from characters who walk through it, land in it or
//! attack over it, and swings back.

pub(crate) mod plants;

use std::collections::HashMap;
use std::sync::Mutex;
#[cfg(feature = "dev-keys")]
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
use std::time::{Duration, Instant};

use windows::Win32::UI::Input::KeyboardAndMouse::VK_NUMPAD7;

use crate::fixes::fixed_step;
use crate::fixes::window::DevSwitch;
#[cfg(feature = "dev-keys")]
use crate::utils::log;
use crate::utils::{ModuleInfo, SignatureHook, inject_hook, lock, read, write};

/// Whether the grass reacts. In builds with developer keys, Numpad 7
/// switches it.
static REACTS: DevSwitch<true> = DevSwitch::new(VK_NUMPAD7);

/// The field's cells a side, a power of two, and a cell's size in metres.
const SIDE: i32 = 128;
const CELL: f32 = 0.5;
/// Nothing further than this from the party leader moves the grass, so the
/// cells in use never share a slot.
const REACH: f32 = 28.0;
/// Grass further than this above or below what moved a cell stays still.
const LEVEL: f32 = 3.0;

/// The spring: its angular frequency, a second, and its damping ratio.
const FREQUENCY: f32 = 9.0;
const DAMPING: f32 = 0.22;
/// The longest step the spring is moved by, in seconds.
const MAX_STEP: f32 = 1.0 / 120.0;
/// The most a clump leans, metres sideways per metre of height.
const MAX_LEAN: f32 = 1.3;

/// A character's reach, in metres, and the lean it holds: away from it, and
/// along its way at a run.
const BODY: f32 = 1.7;
const PART: f32 = 0.75;
const DRAG: f32 = 0.45;
/// The speed of a run, in metres a second.
const RUN: f32 = 7.0;

/// A landing's ring: how far and fast it runs, and its kick, in lean a second.
const RING: f32 = 4.0;
const RING_SPEED: f32 = 9.0;
const RING_KICK: f32 = 9.0;
/// The time in the air, in seconds, that makes a landing, and a full one.
const AIR: [f32; 2] = [0.15, 0.6];

/// An attack's kick, in lean a second, and the least and most of its radius.
const HIT_KICK: f32 = 11.0;
const HIT_RADIUS: [f32; 2] = [1.8, 6.0];

/// A tremble's reach, in metres, the time it dies down in and the time it
/// builds up in, in seconds, how fast it runs out, in metres a second, and how
/// far it moves a leaf's end, in metres.
const TREMBLE: f32 = 12.0;
const TREMBLE_FADE: f32 = 0.3;
const TREMBLE_RISE: f32 = 0.05;
const TREMBLE_SPEED: f32 = 25.0;
const TREMBLE_SIZE: f32 = 0.12;
/// The strength of a landing that starts one, and the most of them at once.
const HEAVY: f32 = 0.8;
const TREMBLES: usize = 6;

/// One cell: which it is, the height of what moved it, its lean and the
/// lean's speed.
#[derive(Clone, Copy)]
struct Cell {
    at: [i32; 2],
    z: f32,
    lean: [f32; 2],
    speed: [f32; 2],
}

const REST: Cell = Cell { at: [i32::MIN; 2], z: 0.0, lean: [0.0; 2], speed: [0.0; 2] };

/// For the test harness: the grass stays as it leans, and nothing moves it.
#[cfg(feature = "autotest")]
pub static TEST_HOLD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

struct Ring {
    centre: [f32; 3],
    radius: f32,
    strength: f32,
}

/// What an attack or a heavy landing leaves in the leaves around it.
struct Tremble {
    centre: [f32; 3],
    strength: f32,
    age: f32,
}

/// A character as last seen to move: where, its velocity in runs and when.
struct Body {
    at: [f32; 3],
    speed: [f32; 2],
    seen: Instant,
    /// Its time in the air, in seconds of game time, the game's own count of
    /// it and when that last went up.
    air: f32,
    aloft: f32,
    rose: Instant,
}

struct Field {
    cells: Vec<Cell>,
    rings: Vec<Ring>,
    trembles: Vec<Tremble>,
    bodies: Vec<([f32; 3], [f32; 2])>,
    /// By address and id, as a new object may be made at a freed one's address.
    known: HashMap<(usize, i32), Body>,
    leader: Option<[f32; 3]>,
    /// The box round the cells in motion, in metres.
    moving: Option<([f32; 3], [f32; 3])>,
    last: Option<Instant>,
    /// The start of the map's path.
    map: [u8; 32],
}

static FIELD: Mutex<Option<Field>> = Mutex::new(None);

/// Per ten seconds: attack tests, landings and clumps leaned.
#[cfg(feature = "dev-keys")]
static COUNTS: [AtomicU32; 3] = [const { AtomicU32::new(0) }; 3];

fn slot(at: [i32; 2]) -> usize {
    ((at[1] & (SIDE - 1)) * SIDE + (at[0] & (SIDE - 1))) as usize
}

fn flat_distance(a: [f32; 3], b: [f32; 3]) -> f32 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

impl Field {
    fn new() -> Self {
        Self {
            cells: vec![REST; (SIDE * SIDE) as usize],
            rings: Vec::new(),
            trembles: Vec::new(),
            bodies: Vec::new(),
            known: HashMap::new(),
            leader: None,
            moving: None,
            last: None,
            map: [0; 32],
        }
    }

    /// Runs `f` on each cell within `radius` of `centre`, with the way from
    /// the centre to it in metres.
    fn around(&mut self, centre: [f32; 3], radius: f32, mut f: impl FnMut(&mut Cell, [f32; 2], f32)) {
        if !centre.iter().all(|c| c.is_finite()) || self.leader.is_none_or(|leader| flat_distance(leader, centre) > REACH - radius) {
            return;
        }
        let [low, high] = [-radius, radius].map(|r| [((centre[0] + r) / CELL).floor() as i32, ((centre[1] + r) / CELL).floor() as i32]);
        for y in low[1]..=high[1] {
            for x in low[0]..=high[0] {
                let way = [x as f32 * CELL - centre[0], y as f32 * CELL - centre[1]];
                let distance = way[0].hypot(way[1]);
                if distance < radius {
                    let cell = &mut self.cells[slot([x, y])];
                    if cell.at != [x, y] {
                        *cell = Cell { at: [x, y], ..REST };
                    }
                    cell.z = centre[2];
                    f(cell, way, distance);
                }
            }
        }
    }

    /// Reads the characters in `objects`: where each is and how it moves,
    /// and starts a ring where one lands.
    fn watch(&mut self, objects: &[usize], now: Instant) {
        // Object fields: the kind's bits, the id, the position, the time in the
        // air in steps of 1/30 s, the on-ground flag, the flags with the one for
        // under water and, a party member's, whether it climbs.
        const KIND: usize = 0x78;
        const ID: usize = 0xf0;
        const ALOFT: usize = 0x778;
        const FLAGS: usize = 0x9b8;
        const UNDER_WATER: u32 = 0x400_0000;
        const CLIMBS: usize = 0x373d;
        const PARTY: u32 = 1;
        const CHARACTER: u32 = 1 | 2 | 4;
        const POSITION: usize = 0x400;
        const GROUNDED: usize = 0xef4;

        let mut heavy = Vec::new();
        self.bodies.clear();
        for &object in objects {
            let kind = unsafe { read::<u32>(object + KIND) };
            if kind & CHARACTER == 0 {
                continue;
            }
            let at = unsafe { read::<[f32; 3]>(object + POSITION) };
            if !at.iter().all(|c| c.is_finite()) {
                continue;
            }
            let grounded = unsafe { read::<u8>(object + GROUNDED) } != 0;
            let (id, aloft) = unsafe { (read::<i32>(object + ID), read::<f32>(object + ALOFT)) };
            let body = self.known.entry((object, id)).or_insert(Body { at, speed: [0.0; 2], seen: now, air: 0.0, aloft, rose: now });
            let step = [at[0] - body.at[0], at[1] - body.at[1]];
            // The position moves once a game step, not every frame.
            let elapsed = now.duration_since(body.seen).as_secs_f32();
            if step != [0.0; 2] || elapsed > 0.1 {
                let length = step[0].hypot(step[1]);
                // A longer step is a warp.
                let warped = length >= 3.0;
                let speed = if elapsed > 0.0 && !warped { step.map(|s| s / elapsed / RUN) } else { [0.0; 2] };
                if warped {
                    body.air = 0.0;
                }
                let over = speed[0].hypot(speed[1]).max(1.0);
                body.speed = speed.map(|s| s / over);
                body.at = at;
                body.seen = now;
            }
            if grounded {
                if body.air > AIR[0] {
                    let strength = ((body.air - AIR[0]) / (AIR[1] - AIR[0])).clamp(0.35, 1.0);
                    self.rings.push(Ring { centre: at, radius: 0.0, strength });
                    if strength >= HEAVY {
                        heavy.push((at, 0.7 * strength));
                    }
                    #[cfg(feature = "dev-keys")]
                    COUNTS[1].fetch_add(1, Relaxed);
                }
                body.air = 0.0;
                self.bodies.push((at, body.speed));
            } else if unsafe { read::<u32>(object + FLAGS) } & UNDER_WATER != 0 || kind & PARTY != 0 && unsafe { read::<u8>(object + CLIMBS) } != 0 {
                body.air = 0.0;
            } else if aloft > body.aloft {
                // The count starts at 5 with a jump, so no more than went by, to
                // the step.
                body.air += ((aloft - body.aloft) / 30.0).min(now.duration_since(body.rose).as_secs_f32() + 1.0 / 60.0);
            }
            if grounded || aloft != body.aloft {
                (body.aloft, body.rose) = (aloft, now);
            }
        }
        heavy.into_iter().for_each(|(at, strength)| self.tremble(at, strength));
        self.known.retain(|_, body| now.duration_since(body.seen).as_secs_f32() < 1.0);
    }

    /// Starts a tremble at `centre`, unless one just did beside it.
    fn tremble(&mut self, centre: [f32; 3], strength: f32) {
        let near = |t: &Tremble| t.age < 0.25 && flat_distance(t.centre, centre) < 2.0;
        if self.trembles.len() < TREMBLES && !self.trembles.iter().any(near) {
            self.trembles.push(Tremble { centre, strength, age: 0.0 });
        }
    }

    /// How far a leaf's end at `at` trembles off its place, in metres, each
    /// tremble taken by the `share` of its height.
    fn trembling(&self, at: [f32; 3], share: impl Fn(f32) -> f32) -> [f32; 3] {
        let mut off = [0.0; 3];
        for tremble in &self.trembles {
            let way: [f32; 3] = std::array::from_fn(|i| at[i] - tremble.centre[i]);
            let distance = way.iter().map(|w| w * w).sum::<f32>().sqrt();
            let age = tremble.age - distance / TREMBLE_SPEED;
            if distance >= TREMBLE || age <= 0.0 {
                continue;
            }
            let size = TREMBLE_SIZE * tremble.strength * share(tremble.centre[2]) * (1.0 - distance / TREMBLE) * (1.0 - (-age / TREMBLE_RISE).exp()) * (-age / TREMBLE_FADE).exp();
            // Leaves apart are out of step, each axis with the others.
            let phase = 1.9 * at[0] + 2.3 * at[1] + 1.4 * at[2];
            off = std::array::from_fn(|i| off[i] + size * ([31.0, 27.0, 37.0][i] * age + phase + 2.0 * i as f32).sin());
        }
        off
    }

    /// Whether anything in the box from `low` to `high`, which may be empty,
    /// may move.
    fn touches(&self, low: [f32; 3], high: [f32; 3]) -> bool {
        let moving = self.moving.is_some_and(|(from, to)| (0..3).all(|i| low[i] <= to[i] + [0.0, 0.0, LEVEL][i] && high[i] >= from[i] - [0.0, 0.0, LEVEL][i]));
        moving || self.trembles.iter().any(|t| (0..3).map(|i| (t.centre[i] - t.centre[i].max(low[i]).min(high[i])).powi(2)).sum::<f32>() < TREMBLE * TREMBLE)
    }

    /// Moves the rings, the trembles and the springs by `dt` seconds.
    fn advance(&mut self, dt: f32) {
        self.trembles.iter_mut().for_each(|t| t.age += dt);
        self.trembles.retain(|t| t.age < 6.0 * TREMBLE_FADE);
        let mut rings = std::mem::take(&mut self.rings);
        rings.retain_mut(|ring| {
            let front = ring.radius + RING_SPEED * dt;
            self.around(ring.centre, front.min(RING), |cell, way, distance| {
                if distance >= ring.radius {
                    let kick = RING_KICK * ring.strength * (1.0 - distance / RING) / distance.max(CELL);
                    cell.speed = [0, 1].map(|i| cell.speed[i] + way[i] * kick);
                }
            });
            ring.radius = front;
            front < RING
        });
        self.rings = rings;

        // What the characters hold the grass at, for as long as they stand in it.
        let bodies = std::mem::take(&mut self.bodies);
        for &(at, speed) in &bodies {
            self.around(at, BODY, |cell, way, distance| {
                let near = 1.0 - (distance / BODY).powi(2);
                let part = PART * near / distance.max(CELL);
                for i in 0..2 {
                    let held = way[i] * part + speed[i] * DRAG * near;
                    cell.speed[i] += FREQUENCY * FREQUENCY * held * dt;
                }
            });
        }
        self.bodies = bodies;

        let steps = (dt / MAX_STEP).ceil().max(1.0);
        let h = dt / steps;
        self.moving = None;
        for cell in self.cells.iter_mut().filter(|c| c.lean != [0.0; 2] || c.speed != [0.0; 2]) {
            for _ in 0..steps as u32 {
                for i in 0..2 {
                    cell.speed[i] -= (FREQUENCY * FREQUENCY * cell.lean[i] + 2.0 * DAMPING * FREQUENCY * cell.speed[i]) * h;
                    cell.lean[i] += cell.speed[i] * h;
                }
            }
            if cell.lean.iter().chain(&cell.speed).all(|v| v.abs() < 0.002) {
                (cell.lean, cell.speed) = ([0.0; 2], [0.0; 2]);
            }
            let (low, high) = self.moving.get_or_insert(([f32::MAX; 3], [f32::MIN; 3]));
            for i in 0..2 {
                low[i] = low[i].min((cell.at[i] - 1) as f32 * CELL);
                high[i] = high[i].max((cell.at[i] + 1) as f32 * CELL);
            }
            (low[2], high[2]) = (low[2].min(cell.z), high[2].max(cell.z));
        }
    }

    /// The lean at a point, blended from the four cells around it, each
    /// taken by the `share` of the height of what moved it.
    fn lean(&self, at: [f32; 2], share: impl Fn(f32) -> f32) -> [f32; 2] {
        let (x, y) = (at[0] / CELL, at[1] / CELL);
        let (fx, fy) = (x - x.floor(), y - y.floor());
        let mut lean = [0.0; 2];
        for (dx, dy, weight) in [(0, 0, (1.0 - fx) * (1.0 - fy)), (1, 0, fx * (1.0 - fy)), (0, 1, (1.0 - fx) * fy), (1, 1, fx * fy)] {
            let key = [x.floor() as i32 + dx, y.floor() as i32 + dy];
            let cell = &self.cells[slot(key)];
            if cell.at == key {
                let weight = weight * share(cell.z);
                lean = [0, 1].map(|i| lean[i] + cell.lean[i] * weight);
            }
        }
        let length = lean[0].hypot(lean[1]);
        if length > MAX_LEAN { lean.map(|l| l * MAX_LEAN / length) } else { lean }
    }
}

/// Once a drawn frame, before its steps: reads the characters and moves the
/// field on.
pub fn frame(cglobal: usize) {
    use crate::fixes::commands::{CGAME, GAME_MAIN};
    const LEADER: usize = 0x2e61f8;
    const POSITION: usize = 0x400;
    /// GameMain's path of the map's `.arg` file.
    const MAP_PATH: usize = 0x22920;

    let mut field = lock(&FIELD);
    let Some(field) = field.as_mut() else { return };
    #[cfg(feature = "dev-keys")]
    {
        if let Some(on) = REACTS.poll() {
            log(&format!("grass sway: {} (Numpad 7)", if on { "on" } else { "off" }));
        }
        static LOGGED: Mutex<Option<Instant>> = Mutex::new(None);
        let mut logged = lock(&LOGGED);
        if logged.get_or_insert_with(Instant::now).elapsed().as_secs() >= 10 {
            *logged = Some(Instant::now());
            let [hits, landings, clumps] = [0, 1, 2].map(|i| COUNTS[i].swap(0, Relaxed));
            if hits + landings + clumps > 0 {
                log(&format!("grass sway: {hits} attack tests, {landings} landings, {clumps} clumps leaned in 10 s"));
            }
            let [read, leaned, meshes, written] = [0, 1, 2, 3].map(|i| plants::COUNTS[i].swap(0, Relaxed));
            let [all, most] = [0, 1].map(|i| plants::SPENT[i].swap(0, Relaxed) as f64 / 1e6);
            if read + meshes > 0 {
                log(&format!("grass sway: map meshes: {read} read, {leaned} plants leaned in {meshes} copies of {written} bytes, {all:.2} ms in 10 s, {most:.3} ms the longest draw"));
            }
        }
    }
    let now = Instant::now();
    let since = field.last.replace(now).map_or(Duration::ZERO, |last| now.duration_since(last));
    let cgame = unsafe { read::<usize>(cglobal + CGAME) };
    let game_main = if cgame == 0 { 0 } else { unsafe { read::<usize>(cgame + GAME_MAIN) } };
    let map = if game_main == 0 { [0; 32] } else { unsafe { read::<[u8; 32]>(game_main + MAP_PATH) } };
    // No frame comes here during a load, which may be of the same map again.
    plants::begin(now, std::mem::replace(&mut field.map, map) != map || since > plants::KEEP_AT_CHANGE);
    #[cfg(feature = "autotest")]
    if TEST_HOLD.load(Relaxed) {
        return;
    }
    let dt = since.as_secs_f32().min(0.05);
    let leader = if cgame == 0 { 0 } else { unsafe { read::<usize>(cgame + LEADER) } };
    if leader == 0 {
        *field = Field { last: field.last, map: field.map, ..Field::new() };
        return;
    }
    let at = unsafe { read::<[f32; 3]>(leader + POSITION) };
    field.leader = Some(at);
    field.watch(&fixed_step::objects(cglobal), now);
    field.advance(dt);
}

/// Leans the `count` instance records at `records` by the field.
unsafe fn bend(records: usize, count: usize) {
    const RECORD: usize = 0x34;
    if !REACTS.on() {
        return;
    }
    let field = lock(&FIELD);
    let Some(field) = field.as_ref() else { return };
    for record in (0..count).map(|i| records + i * RECORD) {
        let mut rows = unsafe { read::<[[f32; 4]; 3]>(record) };
        let lean = field.lean([rows[0][3], rows[1][3]], |z| f32::from((z - rows[2][3]).abs() < LEVEL));
        if lean == [0.0; 2] {
            continue;
        }
        // A blade keeps its length: its top goes down as it goes sideways.
        let upright = 1.0 / (1.0 + lean[0] * lean[0] + lean[1] * lean[1]).sqrt();
        for i in 0..3 {
            let height = rows[2][i] * upright;
            rows[0][i] += lean[0] * height;
            rows[1][i] += lean[1] * height;
            rows[2][i] = height;
        }
        unsafe { write(record, rows) };
        #[cfg(feature = "dev-keys")]
        COUNTS[2].fetch_add(1, Relaxed);
    }
}

/// Kicks the grass in an attack's reach away from the attacker: `instance`
/// is the effect that carries the hit volume.
unsafe fn strike(instance: usize, radius: f32) {
    const POSITION: usize = 0x1a0;
    const OWNER: usize = 0x320;
    const OWNER_POSITION: usize = 0x400;
    if instance == 0 || !radius.is_finite() || radius < 0.001 {
        return;
    }
    let centre = unsafe { read::<[f32; 3]>(instance + POSITION) };
    let owner = unsafe { read::<usize>(instance + OWNER) };
    let from = if owner == 0 { centre } else { unsafe { read::<[f32; 3]>(owner + OWNER_POSITION) } };
    if !centre.iter().chain(&from).all(|c| c.is_finite()) {
        return;
    }
    let radius = (radius * 1.5).clamp(HIT_RADIUS[0], HIT_RADIUS[1]);
    #[cfg(feature = "dev-keys")]
    COUNTS[0].fetch_add(1, Relaxed);
    if let Some(field) = lock(&FIELD).as_mut() {
        if field.leader.is_some_and(|leader| flat_distance(leader, centre) < REACH) {
            field.tremble(centre, 1.0);
        }
        field.around(centre, radius, |cell, way, distance| {
            let out = [way[0] + centre[0] - from[0], way[1] + centre[1] - from[1]];
            let length = out[0].hypot(out[1]).max(CELL);
            let goal = HIT_KICK * (1.0 - (distance / radius).powi(2));
            for i in 0..2 {
                // Tests repeat for as long as the attack lasts: each brings
                // the cell half the way to the kick, never past it.
                let kick = out[i] / length * goal;
                cell.speed[i] += (kick - cell.speed[i]) * 0.5 * (goal / HIT_KICK);
            }
        });
    }
}

/// Leans each clump of grass by a field of damped springs around the party,
/// which characters part, landings ripple and attacks throw outward.
///
/// # How it was found
///
/// All of the maps' `GROUPOBJ` records are grass, drawn instanced by
/// `GroupObj_DrawMap` (0x1404a83d0). Every pass it copies each visible
/// clump's placement into the group's records at +0x180, 0x34 bytes each:
/// three rows of four floats, `world.x = dot(row0.xyz, local) + row0.w` and
/// so on, then the opacity. It uploads them in batches of up to 300, R8 the
/// records and R9D their size, from two places:
///
/// ```text
/// 1404a8ace  IMUL R9D,R13D,0x34           ; a full batch
/// 1404a8ad9  MOV  RDX,RBX                 <- hook
/// 1404a8adc  ADD  RCX,0x10
/// 1404a8ae7  CALL GpuBuffer_UpdateHolder  ; 0x14002faa0
/// ...
/// 1404a8c86  IMUL R9D,R14D,0x34           ; the last one
/// 1404a8c8a  ADD  RCX,0x10                <- hook
/// 1404a8c8e  MOV  RDX,RBX
/// 1404a8c98  CALL GpuBuffer_UpdateHolder
/// ```
///
/// An attack's hit volume belongs to an effect instance. While it is out,
/// `EfxHit_TestTargetsOrTerrain` (0x1402e00d0) runs for it each step, for
/// both sides, its seventh argument an entry whose +0x18 is the instance
/// (position +0x1a0, attacker +0x320) and its sixth the radius:
///
/// ```text
/// 1402e00e8  LEA  RBP,[RAX-0xb8]          ; RAX the stack pointer at entry
/// 1402e00f6  MOV  RDI,[RBP+0xf0]          <- hook; the entry; the radius is at RBP+0xe8
/// ```
///
/// # Why it works
///
/// A clump stands on its placement's origin, so adding a share of the z row
/// to the x and y rows leans it about its foot. The game writes the records
/// anew every pass, so nothing builds up, and the shadow map, the main pass
/// and the traced scene, which copies the records at the upload, all take
/// the leaned ones. The game's own wind is added in the shader before the
/// placement and goes on.
pub fn react(module: &ModuleInfo) -> bool {
    const FULL_SIG: &str = "48 8B D3    48 83 C1 10    C6 85 80 00 00 00 01    E8";
    const LAST_SIG: &str = "48 83 C1 10    48 8B D3    C6 85 80 00 00 00 01    E8";
    const HIT_SIG: &str = "48 8B BD F0 00 00 00    0F 28 CB    0F 29 70 C8    0F 28 E2";
    fn sig(tag: &'static str, signature: &'static str) -> SignatureHook {
        SignatureHook { tag, signature, offset: 0 }
    }
    let applied = inject_hook(module, &sig("grass sway (full batch)", FULL_SIG), |ctx| unsafe { bend(ctx.r8 as usize, ctx.r9 as u32 as usize / 0x34) })
        && inject_hook(module, &sig("grass sway (last batch)", LAST_SIG), |ctx| unsafe { bend(ctx.r8 as usize, ctx.r9 as u32 as usize / 0x34) })
        && inject_hook(module, &sig("grass sway (attacks)", HIT_SIG), |ctx| unsafe {
            let rbp = ctx.rbp as usize;
            let entry = read::<usize>(rbp + 0xf0);
            strike(read::<usize>(entry + 0x18), read::<f32>(rbp + 0xe8));
        });
    if applied {
        *lock(&FIELD) = Some(Field::new());
        plants::react(module);
    }
    applied
}
