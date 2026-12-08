//! The model channel: the node matrices and bone palettes of every model a
//! step poses, and the actors' world matrices and ground points.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};
use std::sync::{Mutex, MutexGuard, PoisonError};

use super::super::{CGAME, STOP_FLAGS, STOPFLAG_YESNO, draw_side};
use super::{Channel, Cut, mix};
use crate::utils::{ModuleInfo, SignatureHook, find, hook_at, read, rip_target, write};

// Node fields.
const WORLD: usize = 0x40;
const IS_BONE: usize = 0x11e; // u8: +0x448 is a bone part, not a bone set
const CHILD_COUNT: usize = 0x134; // i32, at most 0x40
const BONE_SET: usize = 0x448;
const NODE_PARENT: usize = 0x4a8;
const CHILDREN: usize = 0x4b0; // Node*[CHILD_COUNT]
const MAX_CHILDREN: i32 = 0x40;

// Bone set fields.
const PALETTE_SOURCE: usize = 0x68; // Node*: the draw uses that node's palette
const KIND: usize = 0x70; // u8, 0 for a set with a palette
const BONE_COUNT: usize = 0x78; // i16, the palette's matrices
const PALETTE: usize = 0xd8;

// Actor fields.
const ACTOR_WORLD: usize = 0x3d0; // matrix; the position is its last row, +0x400
const GROUND: usize = 0x5a0; // xyz under the actor, the blob shadow's place
const MODEL: usize = 0x790; // the actor's root node
const ACTOR_PARENT: usize = 0x8b0; // the parent actor, then its node at +0x8b8
const RESET_SLOT: usize = 0x68; // vftable slot 13

// CGame fields.
const ACTOR_LIST: usize = 0x2e61e0;
const MAX_ACTORS: i32 = 0x200;

/// A root node that moves further than this in one step is drawn as the
/// step left it, and so is an actor.
const MAX_MOVE: f32 = 3.0;
/// The same for a root node whose x or z axis turns by more than 45 degrees.
const MIN_TURN_COS: f32 = std::f32::consts::FRAC_1_SQRT_2;
/// A tree with more nodes than this is not blended.
const MAX_NODES: usize = 0x2000;

type Mtx = [f32; 16];

/// D sets it and E and the loop exit clear it.
static IN_STEP: AtomicBool = AtomicBool::new(false);
/// A sets it and B clears it.
static IN_DRAW: AtomicBool = AtomicBool::new(false);
/// F9's value, set before each frame.
static ENABLED: AtomicBool = AtomicBool::new(false);
static CGLOBAL: AtomicUsize = AtomicUsize::new(0);
/// `Actor_PerFrameFlagReset`, the slot-13 function of the actor classes.
static ACTOR_RESET: AtomicUsize = AtomicUsize::new(0);
/// `g_ActorListCount`.
static ACTOR_COUNT: AtomicUsize = AtomicUsize::new(0);

/// `Model_Free` runs on the loading thread too, so the hooks share the
/// registry through this lock. No hook calls into the game while it holds
/// it. A and B take it while they hold the window's, and the effect
/// channel's A while it holds the effect lock, never the other way round.
static REGISTRY: Mutex<Option<Registry>> = Mutex::new(None);

fn registry() -> MutexGuard<'static, Option<Registry>> {
    REGISTRY.lock().unwrap_or_else(PoisonError::into_inner)
}

fn with<R: Default>(f: impl FnOnce(&mut Registry) -> R) -> R {
    registry().as_mut().map(f).unwrap_or_default()
}

/// The bone set of a mesh node, as the walk found it.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Skin {
    set: usize,
    palette: usize,
    count: i16,
    source: usize,
}

impl Skin {
    /// The matrices of a palette the node owns; 0 for a node that draws
    /// another node's palette.
    fn owned(&self) -> usize {
        if self.source == 0 && self.palette != 0 { self.count.max(0) as usize } else { 0 }
    }
}

/// A tree's nodes, depth first through the child lists, and its bone sets.
/// The order only gives each matrix its place in `prev`.
#[derive(Debug, Default, PartialEq)]
struct Walk {
    nodes: Vec<usize>,
    skins: Vec<Skin>,
}

impl Walk {
    /// Walks the live tree under `root`. `false`, with nothing kept, for a
    /// tree above `MAX_NODES`.
    ///
    /// # Safety
    ///
    /// `root` is a live node, and nothing frees or links nodes meanwhile.
    unsafe fn read(&mut self, root: usize, stack: &mut Vec<usize>) -> bool {
        self.nodes.clear();
        self.skins.clear();
        stack.clear();
        stack.push(root);
        while let Some(node) = stack.pop() {
            if self.nodes.len() == MAX_NODES {
                self.nodes.clear();
                self.skins.clear();
                return false;
            }
            self.nodes.push(node);
            unsafe {
                let set = read::<usize>(node + BONE_SET);
                if set != 0 && read::<u8>(node + IS_BONE) == 0 && read::<u8>(set + KIND) == 0 {
                    self.skins.push(Skin {
                        set,
                        palette: read(set + PALETTE),
                        count: read(set + BONE_COUNT),
                        source: read(set + PALETTE_SOURCE),
                    });
                }
                let children = read::<usize>(node + CHILDREN);
                let count = if children == 0 { 0 } else { read::<i32>(node + CHILD_COUNT).clamp(0, MAX_CHILDREN) };
                for i in (0..count as usize).rev() {
                    let child = read::<usize>(children + i * 8);
                    if child != 0 {
                        stack.push(child);
                    }
                }
            }
        }
        true
    }

    /// The address of every matrix: each node's world, then each owned
    /// palette. It reads only this walk, never the tree.
    fn matrices(&self) -> impl Iterator<Item = usize> + '_ {
        let nodes = self.nodes.iter().map(|&node| node + WORLD);
        let palettes = self.skins.iter().flat_map(|skin| (0..skin.owned()).map(move |i| skin.palette + i * 0x40));
        nodes.chain(palettes)
    }

    /// # Safety
    ///
    /// The walk equals the live tree's.
    unsafe fn copy_to(&self, to: &mut Vec<Mtx>) {
        to.clear();
        to.extend(self.matrices().map(|at| unsafe { read::<Mtx>(at) }));
    }
}

/// A model root that a step posed.
#[derive(Default)]
struct Root {
    walk: Walk,
    /// The matrices before the last step that posed the root.
    prev: Vec<Mtx>,
    /// The matrices A wrote over.
    saved: Vec<Mtx>,
    /// The step that last posed the root.
    posed: Option<u32>,
    /// `prev` is the pose one step before the live one, of the same tree.
    valid: bool,
    /// A discontinuity since `prev`: not blended until a step after the
    /// next one poses the root.
    jump: bool,
    blended: bool,
}

/// An actor at the last D.
struct Actor {
    root: usize,
    /// +0x8b0 and +0x8b8.
    parent: [usize; 2],
    world: Mtx,
    ground: [f32; 3],
}

#[derive(Default)]
struct Stats {
    /// The last draw's blended roots, nodes and actors.
    roots: u32,
    nodes: u32,
    actors: u32,
    snaps: u32,
    by_what: Vec<(&'static str, u32)>,
    held: u32,
    off_step: u32,
    frees_in_draw: u32,
    max_move: f32,
}

impl Stats {
    fn snap(&mut self, what: &'static str) {
        self.snaps += 1;
        match self.by_what.iter_mut().find(|(w, _)| *w == what) {
            Some((_, n)) => *n += 1,
            None => self.by_what.push((what, 1)),
        }
    }
}

#[derive(Default)]
struct Registry {
    roots: HashMap<usize, Root>,
    /// The steps run, counted at D.
    epoch: u32,
    actors: HashMap<usize, Actor>,
    /// The map of the D before, kept for its memory.
    spare: HashMap<usize, Actor>,
    /// A's roots to blend, and the roots that only the move or turn limit holds.
    picked: HashSet<usize>,
    held: HashSet<usize>,
    /// The roots and the actors A wrote over, with the actors' own values.
    open: Vec<usize>,
    open_actors: Vec<(usize, usize, Mtx, [f32; 3])>,
    scratch: Walk,
    stack: Vec<usize>,
    stats: Stats,
}

fn position(m: &Mtx) -> [f32; 3] {
    [m[12], m[13], m[14]]
}

fn distance(a: [f32; 3], b: [f32; 3]) -> f32 {
    (0..3).map(|i| (a[i] - b[i]).powi(2)).sum::<f32>().sqrt()
}

/// Whether row `row` of the two matrices points more than 45 degrees apart.
/// A row of length 0 has no direction and never does.
fn turned(prev: &Mtx, cur: &Mtx, row: usize) -> bool {
    let (a, b) = (&prev[row * 4..row * 4 + 3], &cur[row * 4..row * 4 + 3]);
    let dot = |x: &[f32], y: &[f32]| (0..3).map(|i| x[i] * y[i]).sum::<f32>();
    let lengths = (dot(a, a) * dot(b, b)).sqrt();
    lengths > 0.0 && dot(a, b) < MIN_TURN_COS * lengths
}

/// Whether a root node went too far in one step for a blend to be a pose
/// between the two.
fn too_far(prev: &Mtx, cur: &Mtx) -> bool {
    distance(position(prev), position(cur)) > MAX_MOVE || turned(prev, cur, 0) || turned(prev, cur, 2)
}

/// Every object in the game's list: actors, debris, event and arrangement
/// objects.
pub(super) fn objects(cglobal: usize) -> Vec<usize> {
    unsafe {
        let list = read::<usize>(read::<usize>(cglobal + CGAME) + ACTOR_LIST);
        let count = if list == 0 { 0 } else { read::<i32>(ACTOR_COUNT.load(Relaxed)).clamp(0, MAX_ACTORS) };
        (0..count as usize).map(|i| read::<usize>(list + i * 8)).filter(|&object| object != 0).collect()
    }
}

/// The actors in the game's object list: the entries whose vftable slot 13
/// is `Actor_PerFrameFlagReset`.
fn actor_list() -> Vec<usize> {
    let key = ACTOR_RESET.load(Relaxed);
    let mut actors = objects(CGLOBAL.load(Relaxed));
    actors.retain(|&object| unsafe { read::<usize>(read::<usize>(object) + RESET_SLOT) } == key);
    actors
}

impl Registry {
    /// The funnel, outside the draw window, for a node without a parent.
    /// `in_step`: a step's own pose, not a yes/no box's.
    ///
    /// # Safety
    ///
    /// `root` is a live node.
    unsafe fn pose(&mut self, root: usize, in_step: bool) {
        if !in_step {
            if let Some(r) = self.roots.get_mut(&root) {
                r.jump = true;
                self.stats.off_step += 1;
            }
            return;
        }
        let Self { roots, scratch, stack, epoch, .. } = self;
        let r = roots.entry(root).or_default();
        if r.posed == Some(*epoch) {
            return;
        }
        let whole = unsafe { scratch.read(root, stack) };
        r.valid = whole && r.posed == Some(epoch.wrapping_sub(1)) && !r.jump && *scratch == r.walk;
        std::mem::swap(&mut r.walk, scratch);
        unsafe { r.walk.copy_to(&mut r.prev) };
        r.jump = false;
        r.posed = Some(*epoch);
    }

    /// A pose inside the draw window: a root that A left alone keeps that
    /// pose until the next step.
    fn pose_in_draw(&mut self, root: usize) {
        if let Some(r) = self.roots.get_mut(&root)
            && !r.blended
        {
            r.jump = true;
        }
    }

    fn jump(&mut self, root: usize, what: &'static str) {
        if let Some(r) = self.roots.get_mut(&root) {
            r.jump = true;
            self.stats.snap(what);
        }
    }

    fn jump_all(&mut self, what: &'static str) {
        if !self.roots.is_empty() {
            self.roots.values_mut().for_each(|r| r.jump = true);
            self.stats.snap(what);
        }
    }

    /// D: counts the step and takes the actors' fields as `prev`.
    ///
    /// # Safety
    ///
    /// `actors` are live actors.
    unsafe fn step(&mut self, actors: &[usize]) {
        self.epoch = self.epoch.wrapping_add(1);
        std::mem::swap(&mut self.actors, &mut self.spare);
        self.actors.clear();
        for &actor in actors {
            let now = unsafe {
                Actor {
                    root: read(actor + MODEL),
                    parent: read(actor + ACTOR_PARENT),
                    world: read(actor + ACTOR_WORLD),
                    ground: read(actor + GROUND),
                }
            };
            if self.spare.get(&actor).is_some_and(|was| was.root == now.root && was.parent != now.parent) {
                self.jump(now.root, "parent");
            }
            self.actors.insert(actor, now);
        }
    }

    /// A: writes the blend over every root and actor that has a pose one
    /// step back.
    ///
    /// # Safety
    ///
    /// Every registered root is a live node, and `live` are live actors.
    unsafe fn blend(&mut self, alpha: f32, live: &[usize]) {
        let Self { roots, scratch, stack, epoch, stats, actors, picked, held, open, open_actors, .. } = self;
        picked.clear();
        held.clear();
        for (&root, r) in roots.iter_mut() {
            if r.posed != Some(*epoch) || !r.valid || r.jump || unsafe { read::<usize>(root + NODE_PARENT) } != 0 {
                continue;
            }
            if !unsafe { scratch.read(root, stack) } || *scratch != r.walk {
                r.jump = true;
                stats.snap("tree");
                continue;
            }
            let cur = unsafe { read::<Mtx>(root + WORLD) };
            if too_far(&r.prev[0], &cur) {
                held.insert(root);
                continue;
            }
            stats.max_move = stats.max_move.max(distance(position(&r.prev[0]), position(&cur)));
            picked.insert(root);
        }
        let attachment =
            |actor: usize| unsafe { (read::<usize>(actor + MODEL), read::<[usize; 2]>(actor + ACTOR_PARENT)) };
        // An actor whose parent changed since D is drawn as the step left it.
        for &actor in live {
            let (root, parent) = attachment(actor);
            if actors.get(&actor).is_some_and(|was| was.root == root && was.parent != parent) {
                held.remove(&root);
                if picked.remove(&root) {
                    roots.get_mut(&root).unwrap().jump = true;
                    stats.snap("parent");
                }
            }
        }
        // An attached actor's root is its parent's node: blended with the
        // parent's root past the move and turn limit, and never without it.
        // Repeated until nothing changes, for chains of attachments.
        let mut again = true;
        while again {
            again = false;
            for &actor in live {
                let (root, parent) = attachment(actor);
                if parent[0] == 0 {
                    continue;
                }
                if !actors.get(&parent[0]).is_some_and(|p| picked.contains(&p.root)) {
                    again |= picked.remove(&root);
                } else if parent[1] != 0 && held.remove(&root) {
                    picked.insert(root);
                    again = true;
                }
            }
        }
        stats.held += held.len() as u32;

        // Every root is saved before any is written: a matrix that two walks
        // reach is then saved as the step left it both times.
        for root in picked.iter() {
            let r = roots.get_mut(root).unwrap();
            unsafe { r.walk.copy_to(&mut r.saved) };
        }
        stats.nodes = 0;
        for &root in picked.iter() {
            let r = roots.get_mut(&root).unwrap();
            for (i, at) in r.walk.matrices().enumerate() {
                unsafe { write(at, mix(r.prev[i], r.saved[i], alpha)) };
            }
            r.blended = true;
            stats.nodes += r.walk.nodes.len() as u32;
            open.push(root);
        }
        stats.roots = picked.len() as u32;
        for &actor in live {
            let Some(was) = actors.get(&actor) else {
                continue;
            };
            let (root, parent, world, ground) = unsafe {
                (
                    read::<usize>(actor + MODEL),
                    read::<[usize; 2]>(actor + ACTOR_PARENT),
                    read::<Mtx>(actor + ACTOR_WORLD),
                    read::<[f32; 3]>(actor + GROUND),
                )
            };
            if root != was.root
                || parent != was.parent
                || !picked.contains(&root)
                || distance(position(&was.world), position(&world)) > MAX_MOVE
            {
                continue;
            }
            unsafe {
                write(actor + ACTOR_WORLD, mix(was.world, world, alpha));
                write(actor + GROUND, mix(was.ground, ground, alpha));
            }
            open_actors.push((actor, root, world, ground));
        }
        stats.actors = open_actors.len() as u32;
    }

    /// B, and every free and map load that finds the window open: writes
    /// back what A wrote over.
    ///
    /// # Safety
    ///
    /// No node was freed since A, and `actors` are live actors.
    unsafe fn restore(&mut self, actors: &[usize]) {
        for root in self.open.drain(..) {
            if let Some(r) = self.roots.get_mut(&root) {
                for (i, at) in r.walk.matrices().enumerate() {
                    unsafe { write(at, r.saved[i]) };
                }
                r.blended = false;
            }
        }
        for (actor, root, world, ground) in self.open_actors.drain(..) {
            if actors.contains(&actor) && unsafe { read::<usize>(actor + MODEL) } == root {
                unsafe {
                    write(actor + ACTOR_WORLD, world);
                    write(actor + GROUND, ground);
                }
            }
        }
    }

    /// Keeps in `at` the matrices that the last A left as the step had them:
    /// the world matrix of a node under a root that the last step posed and
    /// A did not blend, and the world matrix of an actor that A did not
    /// blend. Every other address is dropped. Addresses are only compared.
    fn keep_held(&self, at: &mut Vec<usize>) {
        let left: Vec<&Walk> = self
            .roots
            .iter()
            .filter(|&(root, r)| r.posed == Some(self.epoch) && !self.picked.contains(root))
            .map(|(_, r)| &r.walk)
            .collect();
        at.retain(|&matrix| {
            if self.actors.contains_key(&matrix.wrapping_sub(ACTOR_WORLD)) {
                !self.open_actors.iter().any(|&(actor, ..)| actor + ACTOR_WORLD == matrix)
            } else {
                left.iter().any(|walk| walk.nodes.iter().any(|&node| node + WORLD == matrix))
            }
        });
    }

    fn restore_if_open(&mut self) -> bool {
        let open = !self.open.is_empty() || !self.open_actors.is_empty();
        if open {
            unsafe { self.restore(&actor_list()) };
        }
        open
    }

    fn clear(&mut self) {
        self.restore_if_open();
        self.roots.clear();
        self.actors.clear();
    }
}

/// `Model_UpdateWorldMatrices` (RCX = node).
fn at_pose(root: usize) {
    if !ENABLED.load(Relaxed) || !draw_side::on_main_thread() || unsafe { read::<usize>(root + NODE_PARENT) } != 0 {
        return;
    }
    if IN_DRAW.load(Relaxed) {
        return with(|m| m.pose_in_draw(root));
    }
    let in_step = IN_STEP.load(Relaxed)
        && unsafe { read::<u32>(read::<usize>(CGLOBAL.load(Relaxed) + CGAME) + STOP_FLAGS) } & STOPFLAG_YESNO == 0;
    with(|m| unsafe { m.pose(root, in_step) });
}

/// `Model_Free` (RCX = node), on any thread.
fn at_free(node: usize) {
    with(|m| {
        if m.restore_if_open() {
            m.stats.frees_in_draw += 1;
        }
        m.roots.remove(&node);
    });
}

/// `Node_ResetIkHistory_Recurse` (RCX = node).
fn at_ik_reset(node: usize) {
    super::effects::jump();
    if ENABLED.load(Relaxed) && !IN_DRAW.load(Relaxed) {
        with(|m| m.jump(node, "ik reset"));
    }
}

/// Called before every frame with F9's value while interpolation runs.
pub(super) fn enable(on: bool) {
    if ENABLED.swap(on, Relaxed) && !on {
        IN_STEP.store(false, Relaxed);
        with(Registry::clear);
    }
}

/// `Map_Load`: its frees and placements leave nothing to blend from.
pub(super) fn clear() {
    with(Registry::clear);
}

/// The effect channel's A: keeps in `at` the matrices that this draw shows
/// as the last step left them.
pub(super) fn keep_held(at: &mut Vec<usize>) {
    with(|m| m.keep_held(at));
}

/// The loop exit.
pub(super) fn end_steps() {
    IN_STEP.store(false, Relaxed);
}

/// The counts since the last call, for the fixed step's summary.
pub(super) fn take_summary() -> String {
    with(|m| {
        let s = std::mem::take(&mut m.stats);
        let what: Vec<String> = s.by_what.iter().map(|(what, n)| format!("{what} {n}")).collect();
        let what = if what.is_empty() { String::new() } else { format!(" ({})", what.join(", ")) };
        format!(
            "{} model roots, {} roots with {} nodes and {} actors blended in the last draw, {} actor snaps{what}, \
             {} held by the move or turn limit, {} off-step poses, {} frees in the draw window, \
             largest root move {:.3}",
            m.roots.len(),
            s.roots,
            s.nodes,
            s.actors,
            s.snaps,
            s.held,
            s.off_step,
            s.frees_in_draw,
            s.max_move,
        )
    })
}

pub(super) struct Models;

impl Channel for Models {
    fn snapshot(&mut self, cglobal: usize) {
        if !ENABLED.load(Relaxed) {
            return;
        }
        CGLOBAL.store(cglobal, Relaxed);
        with(|m| unsafe { m.step(&actor_list()) });
        IN_STEP.store(true, Relaxed);
    }

    fn step_end(&mut self, _cglobal: usize) {
        IN_STEP.store(false, Relaxed);
    }

    fn open(&mut self, cglobal: usize, alpha: f32, snap: bool) -> Option<Cut> {
        if ENABLED.load(Relaxed) {
            CGLOBAL.store(cglobal, Relaxed);
            with(|m| {
                if snap {
                    m.jump_all("window");
                }
                unsafe { m.blend(alpha, &actor_list()) };
            });
            IN_DRAW.store(true, Relaxed);
        }
        None
    }

    fn close(&mut self, _cglobal: usize) {
        if IN_DRAW.swap(false, Relaxed) {
            with(|m| unsafe { m.restore(&actor_list()) });
        }
    }

    fn forget(&mut self) {
        IN_STEP.store(false, Relaxed);
        with(Registry::clear);
    }
}

/// Blends every model a step poses, and the actors that own them, between
/// the last two steps inside the draw window: each node's world matrix,
/// each bone palette, and the actor's world matrix and ground point. F9
/// switches it off and on while interpolation runs, and every F8 switch-on
/// turns it on.
///
/// # How it was found
///
/// - Every pose goes through `Model_UpdateWorldMatrices` 0x140397da0 (RCX =
///   node): `Model_Update`, `Model_UpdateIntTime` for the `CSubAtari` parts,
///   and the effects' model elements call it. It recurses from the root
///   through `Node_UpdateWorldMatrix_Recurse` 0x140397250, which writes each
///   node's world matrix at +0x40 (children `Node*[+0x134]` at +0x4b0, the
///   parent at +0x4a8). A root with the byte +0x11c set and a flat list at
///   +0x4d0 (count +0x140) instead poses each listed node without recursing,
///   then runs `Node_UpdateSpringBone` on each. `Node_UpdateBonePalette`
///   0x1403934d0 fills the bone palettes and calls the funnel again on the
///   same root (0x14039365d). A `CSubAtari` root passes twice per step.
/// - A mesh node's bone set is at +0x448 while the byte +0x11e is 0. The
///   palette update needs the set's byte +0x70 to be 0 and its int16 count
///   +0x78 above 0 (0x14039354a, 0x140393554), and writes count matrices of
///   0x40 bytes at `[set+0xd8]` (0x14039390a). A set whose +0x68 names
///   another node draws that node's palette (`Node_Draw` 0x14037d060,
///   `DrawQueue_Flush` 0x14037e720): `Model_LinkSharedBonePalettes`
///   0x1403a45a0 points it at an earlier mesh node of the same model.
/// - The draw copies what it reads as it records: `MeshSet_SetBoneMatrices`
///   0x14002b540 copies the palette (calls at 0x14037d86b, 0x14037e0af) and
///   `Mesh_RecordDraw` uploads the world matrix (0x14037da95, 0x14037e2a2).
/// - `Model_Free` 0x140397fa0 (RCX = node) releases a node's buffers and
///   bone set, passes each child through `Model_Free` and then frees it, and
///   resets the node in place (`Node_ctor`, the parent +0x4a8 kept). Its
///   caller frees or reuses the node. Every node passes the entry before any
///   of its memory is released. `Node_RemoveChild` 0x14037c570 calls it on
///   the sub-tree it unlinks.
/// - The draw reaches `Model_Free` through the co-op partner. The draw2
///   slot `Game_Draw2DPass` calls `BtlIF_DrawHUD` (0x14028defb), whose
///   `BtlIF_DrawSkillRing` calls `Player_HasSkillPoints` (0x1402adbc4).
///   That calls `Coop_UpdatePartner` (0x14023d282), which with the partner
///   byte 0x1406c15d4 set can spawn an effect, and the effect spawn frees
///   models (`Efx_UpdateInstance` 0x1403d05c1, `Model_LoadIt3`
///   0x14038bbfe).
/// - `Node_ResetIkHistory_Recurse` 0x1403991a0 (RCX = node) follows a pose
///   that jumps: `ScrCmd_SetChrPos` (0x1404488a7, 0x1404488ea) and the party
///   model refresh (0x1400cac5a, 0x1400cac74). The menu character's draw
///   calls it too (0x1400bc494, 0x1400bc4cd), inside the window.
/// - `Party_SwitchLeader` 0x14029f110, `Party_PlaceBehindLeader`
///   0x1402c6590 and `Actors_ResetByFlags` 0x1402c5f00 move actors at once.
///   The pose follows only at the next model pass.
/// - The object list is `[CGame+0x2e61e0]`, and its count is the int32 that
///   `Actors_ResetFrameFlags` loads at 0x140274aaa, at most 0x200. The list
///   also holds debris, event and arrangement objects, which end before
///   +0x3d0. Their vftable slot 13 (+0x68) is 0x140250e50. The slot of every
///   actor class (162 vftables) is `Actor_PerFrameFlagReset` 0x140250e60.
/// - An actor's root node is +0x790. `Actor_ModelPass` 0x14024e160 builds it
///   from the world matrix +0x3d0, and for an attached actor from the
///   parent actor +0x8b0 and its node +0x8b8, parent first. For an actor
///   with both set, `Actor_BuildWorldMatrix` 0x14022c740 copies that node's
///   world matrix +0x40 as the root's matrix and does not write +0x3d0.
///   The draw reads the position +0x400 (`CCharMgr::Draw`,
///   `Minimap_DrawHUD`) and with the ground point +0x5a0 places the blob
///   shadow (`Actor_DrawBlobShadow` 0x140241150: 0x1402411e8, 0x1402414dc).
///   The HP gauge reads the world matrix of the node at +0x290, a node of
///   the actor's own tree (0x1402b074d).
/// - The menu character (`Rsf_DrawModel` 0x1400bbaa0), the fishing catch and
///   the title scene pose their roots from the draw. A yes/no box runs the
///   draw and the update from inside a step, the play-time call or the post
///   slot, with bit 0x200 of CGame+0x2ebbb0 set.
///
/// Every signature below matches once in `.text`. Each hook replaces whole
/// instructions at a function's entry, and no branch lands inside them.
///
/// # Why it works
///
/// - Registry: the funnel's entry registers a node that has no parent, on
///   the main thread, while a step runs and bit 0x200 is clear. The first
///   such call of a step walks the tree depth first through +0x4b0 and
///   copies every node's world matrix and every owned palette as prev: B
///   restored them, so they are what the step before left. Later calls of
///   the same step return. A palette that another node owns is blended
///   through its owner, which the same walk holds. A node that only a flat
///   list holds is drawn as the step left it.
/// - prev is a pose one step back only if the step before posed the root
///   too, no discontinuity came since, and the walk equals the one kept:
///   the same nodes in the same order, with the same bone set, palette,
///   count and +0x68 on each mesh node. A new root, a root back from being
///   culled, a changed tree (equipment) and a rebuilt bone set fail one of
///   these and are drawn as the step left them until the next step.
/// - A walks each such root again and compares. Kept node pointers are only
///   compared: every address A reads or writes comes from the live tree of
///   a registered root, or from an actor in the live list. A root that
///   moved more than 3 units, or whose x or z axis turned more than 45
///   degrees, is left alone for this draw. A saves every picked root and
///   then writes prev + (cur - prev) alpha over each matrix. B writes the
///   saved values back through the walk A compared.
/// - Frees: `Model_Free`'s entry drops the node from the registry before
///   any of its memory is released, under the lock that A and B hold, so A
///   never walks a freed root. A reset root registers again at its next pose
///   as a new root. If a free or a map load finds the window open (the
///   co-op partner's effect spawn), it writes every saved value back first.
///   The rest of that draw shows the last step, and B finds nothing to
///   write.
/// - Discontinuities set a flag on the root. The next step's first pose
///   clears it but does not trust prev, so the root is blended again from
///   the step after: the pose may catch up with a moved actor only then.
///   The flag is set by an IK reset outside the window, a pose outside a
///   step (the post slot, the prelude, a yes/no box's frames, the 2D-only
///   draw), a draw-time pose of a root that A left alone, a changed walk at
///   A, and a changed parent pair. The three party functions, and every
///   discontinuity of the window, set it on all roots. A map load empties
///   the registry.
/// - Actors: D copies each actor's root, parent pair, world matrix and
///   ground point. A blends the last two only when the actor's root is
///   blended, the root and the pair are those D saw, and the position moved
///   3 units or less, which also keeps hidden actors parked far away out of
///   it. B writes them back to the actors still in the list. Only objects
///   that pass the slot-13 test are read or written.
/// - An attached actor's root matrix equals its parent's node at both
///   steps, so blending the two gives the same matrix. The root is blended
///   whenever the parent's root is, even past the move or turn limit. One
///   whose parent's root is not blended is not blended either, through
///   every level of a chain, so it stays on the parent's node. Its +0x3d0 is
///   not the node's motion and keeps the 3-unit limit.
/// - With F9, F5 or F8 off, the registry is empty and every hook returns at
///   once except `Model_Free`'s, which finds nothing to drop.
/// - The HP gauge and anything else anchored to a node follow through the
///   node blend.
/// - Inside the window the funnel registers nothing. B's restore takes the
///   menu character's pose off a root that A blended.
pub(super) fn install(module: &ModuleInfo, tag: &'static str) -> Option<Models> {
    const POSE_SIG: &str = "48 8B C4    41 54    41 56    41 57    48 81 EC 90 00 00 00";
    const FREE_SIG: &str = "48 8B C4    53    41 55    41 56    48 81 EC 30 01 00 00";
    const IK_RESET_SIG: &str = "48 89 5C 24 10    57    48 83 EC 60    48 8B D9";
    const SWITCH_LEADER_SIG: &str = "48 8B C4    53 55 56 57 41 54 41 55 41 56    48 81 EC 80 00 00 00";
    const PLACE_SIG: &str = "48 8B C4    53    41 57    48 81 EC A8 00 00 00    48 89 68 08    48 8B D9    \
         48 89 78 18    8B EA";
    const RESET_BY_FLAGS_SIG: &str = "4C 8B DC    55    41 54    41 56    41 57    48 8B EC    48 83 EC 68    \
         48 8B 81 00 1E 00 00";
    const ACTOR_RESET_SIG: &str = "C6 81 FB 0E 00 00 00    C6 81 05 0F 00 00 00    C7 81 A0 01 00 00 00 00 00 00    C3";
    const ACTOR_COUNT_SIG: &str = "48 8B 81 00 1E 00 00    48 8B F9    48 63 35 ?? ?? ?? ??    4C 8B B0 E0 61 2E 00";

    let site = |signature| find(module, &SignatureHook { tag, signature, offset: 0 });
    let (
        Some(pose),
        Some(free),
        Some(ik_reset),
        Some(switch_leader),
        Some(place),
        Some(reset_by_flags),
        Some(actor_reset),
        Some(actor_count),
    ) = (
        site(POSE_SIG),
        site(FREE_SIG),
        site(IK_RESET_SIG),
        site(SWITCH_LEADER_SIG),
        site(PLACE_SIG),
        site(RESET_BY_FLAGS_SIG),
        site(ACTOR_RESET_SIG),
        site(ACTOR_COUNT_SIG),
    )
    else {
        return None;
    };
    ACTOR_RESET.store(actor_reset, Relaxed);
    ACTOR_COUNT.store(rip_target(actor_count + 10, 3, 7), Relaxed);
    *registry() = Some(Registry::default());
    let party = |at| {
        hook_at(module, tag, at, |_| {
            super::effects::jump();
            if ENABLED.load(Relaxed) {
                with(|m| m.jump_all("party"));
            }
        })
    };
    (party(switch_leader)
        && party(place)
        && party(reset_by_flags)
        && hook_at(module, tag, ik_reset, |ctx| at_ik_reset(ctx.rcx as usize))
        && hook_at(module, tag, free, |ctx| at_free(ctx.rcx as usize))
        && hook_at(module, tag, pose, |ctx| at_pose(ctx.rcx as usize)))
    .then_some(Models)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Nodes and bone sets in memory of their own.
    struct Tree(Vec<Box<[u64]>>);

    impl Tree {
        fn block(&mut self, bytes: usize) -> usize {
            self.0.push(vec![0u64; bytes / 8].into_boxed_slice());
            self.0.last().unwrap().as_ptr() as usize
        }

        /// A node at x = `x` with `children`.
        fn node(&mut self, x: f32, children: &[usize]) -> usize {
            let node = self.block(0x4e0);
            let list = self.block(8 * MAX_CHILDREN as usize);
            unsafe {
                write(node + WORLD, matrix(x));
                write(node + CHILDREN, list);
                write(node + CHILD_COUNT, children.len() as i32);
                for (i, &child) in children.iter().enumerate() {
                    write(list + i * 8, child);
                    write(child + NODE_PARENT, node);
                }
            }
            node
        }

        /// Gives `node` a bone set with a palette of `count` matrices.
        fn skin(&mut self, node: usize, count: i16) -> usize {
            let set = self.block(0xe0);
            let palette = self.block(0x40 * count as usize);
            unsafe {
                write(node + BONE_SET, set);
                write(set + BONE_COUNT, count);
                write(set + PALETTE, palette);
            }
            palette
        }
    }

    fn matrix(x: f32) -> Mtx {
        let mut m = [0.0; 16];
        (m[0], m[5], m[10], m[15], m[12]) = (1.0, 1.0, 1.0, 1.0, x);
        m
    }

    fn x(at: usize) -> f32 {
        unsafe { read::<Mtx>(at)[12] }
    }

    fn set_x(at: usize, value: f32) {
        unsafe { write(at, matrix(value)) };
    }

    /// One step: D, then the model pass poses `root` at `to`.
    fn step(m: &mut Registry, root: usize, to: f32) {
        unsafe {
            m.step(&[]);
            m.pose(root, true);
            m.pose(root, true);
        }
        set_x(root + WORLD, to);
    }

    fn drawn(m: &mut Registry, root: usize, alpha: f32) -> f32 {
        unsafe { m.blend(alpha, &[]) };
        let seen = x(root + WORLD);
        unsafe { m.restore(&[]) };
        seen
    }

    #[test]
    fn the_walk_lists_nodes_depth_first_then_owned_palettes() {
        let mut t = Tree(Vec::new());
        let (a, b, c) = (t.node(0.0, &[]), t.node(0.0, &[]), t.node(0.0, &[]));
        let mid = t.node(0.0, &[a, b]);
        let root = t.node(0.0, &[mid, c]);
        let palette = t.skin(b, 2);
        let shared = t.skin(c, 2);
        unsafe { write(read::<usize>(c + BONE_SET) + PALETTE_SOURCE, b) };
        let (mut walk, mut stack) = (Walk::default(), Vec::new());
        assert!(unsafe { walk.read(root, &mut stack) });
        assert_eq!(walk.nodes, [root, mid, a, b, c]);
        assert_eq!(walk.skins.len(), 2);
        let palettes: Vec<usize> = walk.matrices().skip(5).collect();
        assert_eq!(palettes, [palette, palette + 0x40]);
        assert!(!palettes.contains(&shared));

        let mut other = Walk::default();
        unsafe { write(read::<usize>(b + BONE_SET) + BONE_COUNT, 1i16) };
        assert!(unsafe { other.read(root, &mut stack) });
        assert_ne!(walk, other);
    }

    #[test]
    fn a_root_blends_from_its_second_step() {
        let mut t = Tree(Vec::new());
        let child = t.node(0.0, &[]);
        let root = t.node(0.0, &[child]);
        let palette = t.skin(child, 1);
        let mut m = Registry::default();

        step(&mut m, root, 1.0);
        assert_eq!(drawn(&mut m, root, 0.5), 1.0);
        step(&mut m, root, 2.0);
        set_x(palette, 4.0);
        unsafe { m.blend(0.25, &[]) };
        assert_eq!((x(root + WORLD), x(palette)), (1.25, 1.0));
        unsafe { m.restore(&[]) };
        assert_eq!((x(root + WORLD), x(palette)), (2.0, 4.0));
        // A frame without a step blends further along.
        assert_eq!(drawn(&mut m, root, 0.75), 1.75);

        // A step that does not pose the root leaves no pose one step back.
        unsafe { m.step(&[]) };
        assert_eq!(drawn(&mut m, root, 0.5), 2.0);
        step(&mut m, root, 3.0);
        assert_eq!(drawn(&mut m, root, 0.5), 3.0);
        step(&mut m, root, 4.0);
        assert_eq!(drawn(&mut m, root, 0.5), 3.5);
    }

    #[test]
    fn a_jump_costs_the_next_step_too() {
        let mut t = Tree(Vec::new());
        let root = t.node(0.0, &[]);
        let mut m = Registry::default();
        step(&mut m, root, 1.0);
        step(&mut m, root, 2.0);
        // A pose outside a step.
        unsafe { m.pose(root, false) };
        assert_eq!(drawn(&mut m, root, 0.5), 2.0);
        step(&mut m, root, 3.0);
        assert_eq!(drawn(&mut m, root, 0.5), 3.0);
        step(&mut m, root, 4.0);
        assert_eq!(drawn(&mut m, root, 0.5), 3.5);
        // Too far for one step: held for the draw, not flagged.
        step(&mut m, root, 14.0);
        assert_eq!(drawn(&mut m, root, 0.5), 14.0);
        step(&mut m, root, 15.0);
        assert_eq!(drawn(&mut m, root, 0.5), 14.5);
        assert_eq!((m.stats.off_step, m.stats.held), (1, 1));
    }

    #[test]
    fn a_changed_tree_is_not_written() {
        let mut t = Tree(Vec::new());
        let (a, b) = (t.node(5.0, &[]), t.node(7.0, &[]));
        let root = t.node(0.0, &[a]);
        let mut m = Registry::default();
        step(&mut m, root, 1.0);
        step(&mut m, root, 2.0);
        // The child is replaced after the step.
        unsafe { write(read::<usize>(root + CHILDREN), b) };
        unsafe { m.blend(0.5, &[]) };
        assert_eq!((x(root + WORLD), x(a + WORLD), x(b + WORLD)), (2.0, 5.0, 7.0));
        assert!(m.open.is_empty());
        // A freed root is forgotten.
        m.roots.remove(&root);
        step(&mut m, root, 3.0);
        assert_eq!(drawn(&mut m, root, 0.5), 3.0);
    }

    #[test]
    fn attached_actors_go_with_their_parent() {
        let mut t = Tree(Vec::new());
        let roots = [t.node(0.0, &[]), t.node(0.0, &[]), t.node(0.0, &[])];
        let mut actor = |root: usize, parent: [usize; 2]| {
            let actor = t.block(0x8c0);
            unsafe {
                write(actor + MODEL, root);
                write(actor + ACTOR_PARENT, parent);
            }
            actor
        };
        let parent = actor(roots[0], [0, 0]);
        let child = actor(roots[1], [parent, roots[0]]);
        // The grandchild comes first, so one pass over the list is not enough.
        let live = [actor(roots[2], [child, roots[1]]), child, parent];
        let mut m = Registry::default();
        let step = |m: &mut Registry, to: [f32; 3]| {
            unsafe { m.step(&live) };
            for (root, x) in roots.into_iter().zip(to) {
                unsafe { m.pose(root, true) };
                set_x(root + WORLD, x);
            }
        };
        let drawn = |m: &mut Registry| {
            unsafe { m.blend(0.5, &live) };
            let seen = roots.map(|root| x(root + WORLD));
            unsafe { m.restore(&live) };
            seen
        };
        step(&mut m, [0.0; 3]);
        step(&mut m, [0.0; 3]);
        // The parent's node swings 10 units: the chain follows past the limit.
        step(&mut m, [1.0, 10.0, 10.0]);
        assert_eq!(drawn(&mut m), [0.5, 5.0, 5.0]);
        // The parent is held, and the whole chain with it.
        step(&mut m, [21.0, 11.0, 12.0]);
        assert_eq!(drawn(&mut m), [21.0, 11.0, 12.0]);
        assert_eq!(m.stats.held, 1);
    }

    #[test]
    fn held_matrices_are_those_a_left_alone() {
        let mut t = Tree(Vec::new());
        let child = t.node(0.0, &[]);
        let (near, far) = (t.node(0.0, &[child]), t.node(0.0, &[]));
        let live = [near, far].map(|root| {
            let actor = t.block(0x8c0);
            unsafe { write(actor + MODEL, root) };
            actor
        });
        let mut m = Registry::default();
        for to in [1.0, 2.0] {
            unsafe {
                m.step(&live);
                m.pose(near, true);
                m.pose(far, true);
            }
            set_x(near + WORLD, to);
            set_x(far + WORLD, 10.0 * to);
        }
        // `far` moved 10 units: it and its actor are drawn as the step left them.
        unsafe { m.blend(0.5, &live) };
        let mut at = vec![near + WORLD, child + WORLD, far + WORLD, live[0] + ACTOR_WORLD, live[1] + ACTOR_WORLD, 8];
        m.keep_held(&mut at);
        assert_eq!(at, [far + WORLD, live[1] + ACTOR_WORLD]);
        unsafe { m.restore(&live) };
    }

    #[test]
    fn turns_and_moves_have_limits() {
        let turn = |degrees: f32| {
            let (s, c) = degrees.to_radians().sin_cos();
            let mut m = matrix(0.0);
            (m[0], m[2], m[8], m[10]) = (c, s, -s, c);
            m
        };
        assert!(!too_far(&matrix(0.0), &matrix(2.9)));
        assert!(too_far(&matrix(0.0), &matrix(3.1)));
        assert!(!too_far(&turn(0.0), &turn(40.0)));
        assert!(too_far(&turn(0.0), &turn(50.0)));
        // A scale of 0 has no direction.
        assert!(!too_far(&[0.0; 16], &matrix(0.0)));
    }
}
