//! The plants built into a map's meshes lean by the same field as the
//! grass clumps.

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::ffi::c_void;
use std::mem::ManuallyDrop;
use std::ops::Range;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering::Relaxed};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
#[cfg(feature = "dev-keys")]
use std::sync::atomic::AtomicU64;

use grapnel::Context;
use windows::Win32::Graphics::Direct3D11::{
    D3D11_BIND_VERTEX_BUFFER, D3D11_BOX, D3D11_BUFFER_DESC, D3D11_CPU_ACCESS_READ, D3D11_CPU_ACCESS_WRITE, D3D11_MAP_FLAG_DO_NOT_WAIT, D3D11_MAP_READ,
    D3D11_MAP_WRITE_DISCARD, D3D11_MAPPED_SUBRESOURCE, D3D11_USAGE_DEFAULT, D3D11_USAGE_DYNAMIC, D3D11_USAGE_IMMUTABLE, D3D11_USAGE_STAGING, ID3D11Buffer,
    ID3D11Device, ID3D11DeviceContext1,
};
use windows::Win32::Graphics::Dxgi::DXGI_ERROR_WAS_STILL_DRAWING;
use windows::core::{GUID, Interface};

use super::{FIELD, Field, REACTS};
use crate::fixes::rt::view;
use crate::utils::{ModuleInfo, SignatureHook, inject_hook, lock, log_error, read};

/// A plant mesh's vertex: its size, and where its texture coordinates and, in
/// the grass shaders', its four sway weights are.
const STRIDE: usize = 88;
const UV: usize = 48;
const WEIGHTS: usize = 64;

/// How the parts of a mesh are held.
#[derive(Clone, Copy, PartialEq)]
#[repr(u32)]
enum Kind {
    /// By their sway weights.
    Weighed,
    /// By their sway weights, on no ground: ivy and a crown's fronds.
    Aloft,
    /// By the ground they stand on.
    Rooted,
    /// By the bottom of their picture, a frond's or a tree's.
    Frond,
    /// By the top of their picture.
    Hanging,
}

/// The textures of the grass shaders' ivy and crown fronds.
const ALOFT: [&str; 2] = ["100o62", "500o70"];
/// The textures of the grass shaders' meshes that are sails, rags, ropes and the
/// shells hung on them.
const CLOTH: [&str; 5] = ["001n", "002", "040a", "120m15", "310m0"];
/// The plants the game draws with the shaders of its walls and rocks, by the
/// start of their texture's name.
const PLANTS: [(&str, Kind); 13] = [
    ("100o60c1", Kind::Rooted),
    ("200o60c1", Kind::Rooted),
    ("400o60c1", Kind::Rooted),
    ("700o60c1", Kind::Rooted),
    ("540m01", Kind::Rooted),
    ("500o82c2", Kind::Rooted),
    ("100o80c3", Kind::Frond),
    ("100o81c2", Kind::Frond),
    ("200o80c2", Kind::Frond),
    ("200o81c4", Kind::Frond),
    ("500o84c2", Kind::Hanging),
    ("540m07", Kind::Hanging),
    ("200o81c3", Kind::Hanging),
];

/// The tallest and widest piece of a mesh that is a plant to walk through,
/// in metres; past it, it is a tree's.
const TALLEST: f32 = 3.2;
const WIDEST: f32 = 5.0;
/// A plant taller than this leans less: its top goes no further sideways
/// than one this tall would.
const SUPPLE: f32 = 1.3;
/// The ground under a plant rises no steeper than this from its lowest
/// point, in metres up per metre along.
const SLOPE: f32 = 0.7;
/// How far, in metres, a flower or a leaf that touches no stem may be from
/// the top of the one it goes with.
const STEM: f32 = 1.0;
/// Pieces nearer than this touch, in metres.
const TOUCH: f32 = 0.02;
/// A piece whose base is on another, further than this above the ground
/// under that one, is carried by it, in metres.
const CARRIED: f32 = 0.05;
/// The side of the boxes the triangles are looked up by, in metres, and the
/// most of them along a triangle: a longer one is a tree's.
const BOX: f32 = 0.25;
const LONGEST: i32 = 12;
/// How far a plant's foot may be above or below what moves it, in metres:
/// it leans in full to the first and not at all past the second.
const FOOT: [f32; 2] = [1.2, 2.2];
/// A plant wider than this that sways in no wind leans where it is touched,
/// not whole, in metres.
const BROAD: f32 = 1.2;
/// One as wide and taller than this lies on a wall and stays still, in metres.
const WALL: f32 = 1.8;
/// The sway weight of a leaf's end, and the most of a leaf that is held.
const END: f32 = 0.4;
const HELD: f32 = 0.05;
/// How far a leaf's end is brushed aside, in metres for a lean of one, and the
/// share of it for a leaf that no part of is held.
const BRUSH: f32 = 0.35;
const ADRIFT: f32 = 0.3;
/// The most a point of a leaf is brushed aside, in metres for each metre it is
/// from where the leaf is held.
const GIVE: f32 = 0.5;
/// How far the middle of a body's reach is above its feet, in metres.
const CHEST: f32 = 0.6;

/// How many meshes a frame are copied.
const PER_FRAME: u32 = 2;
/// How long a mesh is kept that is not drawn while others are, and how long at
/// a change of map.
const KEEP: Duration = Duration::from_secs(30);
pub(super) const KEEP_AT_CHANGE: Duration = Duration::from_millis(250);

/// The tag a plant mesh's vertex buffer carries: its key in
/// [`Meshes::known`] and its [`Kind`].
const TAG: GUID = GUID::from_u128(0x6f1d_3c52_84ab_4e0f_9b7e_2a51_c0d4_7e18);

/// One plant, or the part of it in one mesh: where its foot is, the share of
/// the lean it takes, and its vertices in [`Layout::tips`].
struct Plant {
    foot: [f32; 3],
    share: f32,
    tips: Range<usize>,
}

/// A mesh with plants that lean this frame.
pub(crate) struct Leaning {
    /// Its vertex and index buffers' addresses and its index count, and the
    /// key its vertex buffer is tagged with ([`key`]).
    pub(crate) mesh: (usize, usize, u32),
    pub(crate) key: u32,
    /// Where all of its vertices are, in the mesh's space.
    pub(crate) positions: Vec<[f32; 3]>,
}

/// A vertex that moves by itself: where its lean is taken from the field, its
/// height over what it leans about, the share of the lean it takes and the
/// share of a tremble.
struct End {
    vertex: u32,
    at: [f32; 3],
    height: f32,
    share: f32,
    tremble: f32,
}

/// A leaf, or a plant that is not leaned whole: its box, its vertices in
/// [`Layout::ends`] and, for a leaf of a [`Plant`], that plant's foot: what
/// leans the plant does not move the leaf.
struct Leaf {
    low: [f32; 3],
    high: [f32; 3],
    foot: f32,
    ends: Range<usize>,
}

/// The plants of a mesh, as [`survey`] finds them.
struct Layout {
    /// Takes a way in the world to one in the mesh (row vector).
    to_mesh: [[f32; 3]; 3],
    plants: Vec<Plant>,
    /// Each moving vertex and its height above the plant's foot.
    tips: Vec<(u32, f32)>,
    leaves: Vec<Leaf>,
    ends: Vec<End>,
    low: [f32; 3],
    high: [f32; 3],
}

/// A mesh's vertices as the game made them, its plants once they are found,
/// and the buffer its leaning copy is drawn from.
struct Plants {
    /// [`Leaning::mesh`].
    mesh: (usize, usize, u32),
    vertices: Arc<Vec<u8>>,
    layout: Option<Layout>,
    copy: Option<ID3D11Buffer>,
    /// Whether any plant leans this frame, so the copy is drawn.
    leans: bool,
}

/// What the surveying thread is told of: a mesh by its key, its kind, its
/// vertices, indices and world matrix, or one that is gone.
enum News {
    Mesh(u32, Kind, Arc<Vec<u8>>, Vec<u8>, Vec<u8>),
    Gone(u32),
}

/// The last survey's layouts by mesh key, until the draws take them.
static FOUND: Mutex<Option<HashMap<u32, Layout>>> = Mutex::new(None);

enum State {
    /// Copies the CPU can read, of the vertices, the indices and the world
    /// matrix.
    Copied([ID3D11Buffer; 3]),
    Read(Plants),
    /// One the game rewrites, or that could not be read.
    Still,
}

struct Meshes {
    /// The meshes drawn so far and when they last were.
    known: HashMap<u32, (State, Instant)>,
    /// When the frame began.
    now: Instant,
    /// When the last frame that drew a known mesh began.
    drawn: Instant,
    /// When the first frame after a pause began, until the meshes not drawn
    /// since are forgotten.
    resumed: Option<Instant>,
    /// [`TAGGED`] as of its change `tags`.
    tagged: HashSet<usize>,
    tags: u32,
    /// The frame, and the meshes copied in it.
    copied: (u32, u32),
    surveyor: Option<Sender<News>>,
}

thread_local! {
    /// The main thread's; never dropped, as at exit the D3D11 objects may
    /// outlive DXVK's device.
    static MESHES: ManuallyDrop<RefCell<Meshes>> = ManuallyDrop::new(RefCell::new(Meshes { known: HashMap::new(), now: Instant::now(), drawn: Instant::now(), resumed: None, tagged: HashSet::new(), tags: 0, copied: (0, 0), surveyor: None }));
    /// The frame's leaning meshes, for the traced scene to take.
    static LEANING_NOW: RefCell<Vec<Leaning>> = const { RefCell::new(Vec::new()) };
}

/// Starts a frame, before its draws: forgets the meshes that are no longer
/// drawn. `changed` is whether the map is another than the last frame's: a mesh
/// that both maps draw is read anew. `paused` is whether frames were missing
/// before this one, as while the same map loads again: the meshes that are
/// still drawn stay.
pub(super) fn begin(now: Instant, changed: bool, paused: bool) {
    MESHES.with(|meshes| {
        let meshes = &mut *meshes.borrow_mut();
        meshes.now = now;
        if paused {
            meshes.resumed = Some(now);
        }
        let resumed = meshes.resumed.take_if(|at| meshes.drawn.duration_since(*at) > KEEP_AT_CHANGE);
        let (until, keep) = if changed { (now, KEEP_AT_CHANGE) } else { (meshes.drawn, KEEP) };
        meshes.known.retain(|&key, (_, seen)| {
            let kept = until.duration_since(*seen) < keep && resumed.is_none_or(|at| *seen >= at);
            if !kept && let Some(surveyor) = &meshes.surveyor {
                let _ = surveyor.send(News::Gone(key));
            }
            kept
        });
    });
}

/// The meshes with plants that lean in the frame being drawn, once.
pub(crate) fn leaning_now() -> Vec<Leaning> {
    LEANING_NOW.take()
}

/// The key the vertex buffer `vb` is tagged with.
pub(crate) fn key(vb: &ID3D11Buffer) -> Option<u32> {
    let (mut tag, mut size) = ([0u32; 2], 8u32);
    unsafe { vb.GetPrivateData(&TAG, &mut size, Some(tag.as_mut_ptr().cast())) }.is_ok().then_some(tag[0])
}

/// The addresses of the vertex buffers tagged so far, and how often they
/// changed.
static TAGGED: Mutex<Option<HashSet<usize>>> = Mutex::new(None);
static TAGS: AtomicU32 = AtomicU32::new(0);

/// The buffer handed to `IASetVertexBuffers` in place of the game's.
static LEANING: AtomicUsize = AtomicUsize::new(0);

/// Per ten seconds: meshes read, plants leaned, meshes redrawn, bytes
/// written; the time all of it took, in nanoseconds.
#[cfg(feature = "dev-keys")]
pub(super) static COUNTS: [AtomicU32; 4] = [const { AtomicU32::new(0) }; 4];
#[cfg(feature = "dev-keys")]
pub(super) static SPENT: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// For the test harness: the time all of it took since the start.
#[cfg(feature = "autotest")]
pub static SPENT_IN_ALL: AtomicU64 = AtomicU64::new(0);
/// For the test harness: the bytes held in the meshes' vertices, their
/// layouts, the buffers their leaning copies are drawn from, the buffers
/// being read and what the surveying thread keeps.
#[cfg(feature = "autotest")]
pub static HELD_BYTES: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// Sums up [`HELD_BYTES`] for `known`.
#[cfg(feature = "autotest")]
fn count_bytes(known: &HashMap<u32, (State, Instant)>) {
    let size = |buffer: &ID3D11Buffer| {
        let mut desc = D3D11_BUFFER_DESC::default();
        unsafe { buffer.GetDesc(&mut desc) };
        desc.ByteWidth as usize
    };
    let mut sums = [0; 4];
    for (state, _) in known.values() {
        match state {
            State::Read(plants) => {
                sums[0] += plants.vertices.capacity();
                sums[1] += plants.layout.as_ref().map_or(0, |l| {
                    l.plants.capacity() * size_of::<Plant>() + l.tips.capacity() * size_of::<(u32, f32)>() + l.leaves.capacity() * size_of::<Leaf>() + l.ends.capacity() * size_of::<End>()
                });
                sums[2] += plants.copy.as_ref().map_or(0, size);
            }
            State::Copied(copies) => sums[3] += copies.iter().map(size).sum::<usize>(),
            State::Still => {}
        }
    }
    HELD_BYTES.iter().zip(sums).for_each(|(held, sum)| held.store(sum as u64, Relaxed));
}

fn buffer(device: &ID3D11Device, desc: D3D11_BUFFER_DESC) -> windows::core::Result<ID3D11Buffer> {
    let mut made = None;
    unsafe { device.CreateBuffer(&desc, None, Some(&mut made)) }?;
    made.ok_or_else(windows::core::Error::empty)
}

/// Starts copies of a mesh's vertices `vb`, its first `indices` indices in
/// `ib` and the world matrix the bound vertex constants start with, that the
/// CPU can read; None for a mesh the game rewrites.
fn copies(context: &ID3D11DeviceContext1, vb: &ID3D11Buffer, ib: &ID3D11Buffer, indices: u32) -> windows::core::Result<Option<[ID3D11Buffer; 3]>> {
    let mut desc = D3D11_BUFFER_DESC::default();
    unsafe { vb.GetDesc(&mut desc) };
    let (mut constants, mut first) = (None, 0u32);
    unsafe { context.VSGetConstantBuffers1(0, 1, Some(&mut constants), Some(&mut first), None) };
    let Some(constants) = constants else { return Ok(None) };
    if ![D3D11_USAGE_DEFAULT, D3D11_USAGE_IMMUTABLE].contains(&desc.Usage) {
        return Ok(None);
    }
    let device = unsafe { context.GetDevice() }?;
    let copy = |from: &ID3D11Buffer, at: u32, size: u32| {
        let to = buffer(&device, D3D11_BUFFER_DESC { ByteWidth: size, Usage: D3D11_USAGE_STAGING, CPUAccessFlags: D3D11_CPU_ACCESS_READ.0 as u32, ..Default::default() })?;
        let part = D3D11_BOX { left: at, top: 0, front: 0, right: at + size, bottom: 1, back: 1 };
        unsafe { context.CopySubresourceRegion(&to, 0, 0, 0, 0, from, 0, Some(&part)) };
        Ok::<_, windows::core::Error>(to)
    };
    Ok(Some([copy(vb, 0, desc.ByteWidth)?, copy(ib, 0, indices * 4)?, copy(&constants, first * 16, 64)?]))
}

/// The bytes of a copy; None while the GPU has not made it.
fn bytes(context: &ID3D11DeviceContext1, copy: &ID3D11Buffer) -> windows::core::Result<Option<Vec<u8>>> {
    let mut desc = D3D11_BUFFER_DESC::default();
    let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
    unsafe {
        copy.GetDesc(&mut desc);
        match context.Map(copy, 0, D3D11_MAP_READ, D3D11_MAP_FLAG_DO_NOT_WAIT.0 as u32, Some(&mut mapped)) {
            Err(e) if e.code() == DXGI_ERROR_WAS_STILL_DRAWING => return Ok(None),
            result => result?,
        }
        let bytes = std::slice::from_raw_parts(mapped.pData as *const u8, desc.ByteWidth as usize).to_vec();
        context.Unmap(copy, 0);
        Ok(Some(bytes))
    }
}

fn float(bytes: &[u8], at: usize) -> f32 {
    f32::from_le_bytes(bytes[at..at + 4].try_into().unwrap())
}

/// The inverse of `m`'s upper 3x3; None when it flattens the mesh.
fn inverse(m: &[f32; 16]) -> Option<[[f32; 3]; 3]> {
    let r: [[f32; 3]; 3] = std::array::from_fn(|i| std::array::from_fn(|j| m[i * 4 + j]));
    let cross = |a: [f32; 3], b: [f32; 3]| [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    let columns = [cross(r[1], r[2]), cross(r[2], r[0]), cross(r[0], r[1])];
    let det: f32 = (0..3).map(|i| r[0][i] * columns[0][i]).sum();
    (det.abs() > 1e-9).then(|| std::array::from_fn(|i| std::array::from_fn(|j| columns[j][i] / det)))
}

/// A connected piece of a mesh: its vertices, its box and, where it stands
/// on one, its foot's height.
struct Piece {
    vertices: Vec<u32>,
    low: [f32; 3],
    high: [f32; 3],
    foot: Option<f32>,
}

/// The pieces of the mesh with vertices at `at` and triangles `indices`,
/// joined where vertices share a place. One stands on its lowest vertex
/// without sway weight, unless that is in its upper half, where it hangs.
fn pieces(at: &[[f32; 3]], sway: &[f32], indices: &[u32]) -> Vec<Piece> {
    fn root(parent: &mut [u32], mut i: u32) -> u32 {
        while parent[i as usize] != i {
            parent[i as usize] = parent[parent[i as usize] as usize];
            i = parent[i as usize];
        }
        i
    }
    let mut parent: Vec<u32> = (0..at.len() as u32).collect();
    let mut places = HashMap::new();
    let mut join = |a: u32, b: u32| {
        let (a, b) = (root(&mut parent, a), root(&mut parent, b));
        parent[a as usize] = b;
    };
    for triangle in indices.as_chunks::<3>().0 {
        for &i in triangle {
            join(i, triangle[0]);
            join(i, *places.entry(at[i as usize].map(f32::to_bits)).or_insert(i));
        }
    }
    let mut used = vec![false; at.len()];
    indices.iter().for_each(|&i| used[i as usize] = true);
    let mut pieces: BTreeMap<u32, Piece> = BTreeMap::new();
    for i in (0..at.len() as u32).filter(|&i| used[i as usize]) {
        let piece = pieces.entry(root(&mut parent, i)).or_insert(Piece { vertices: Vec::new(), low: [f32::MAX; 3], high: [f32::MIN; 3], foot: None });
        let p = at[i as usize];
        piece.vertices.push(i);
        piece.low = std::array::from_fn(|k| piece.low[k].min(p[k]));
        piece.high = std::array::from_fn(|k| piece.high[k].max(p[k]));
        if sway[i as usize] <= 0.02 {
            piece.foot = Some(piece.foot.map_or(p[2], |foot| foot.min(p[2])));
        }
    }
    let mut pieces: Vec<Piece> = pieces.into_values().collect();
    for piece in &mut pieces {
        piece.foot = piece.foot.filter(|foot| foot - piece.low[2] <= 0.5 * (piece.high[2] - piece.low[2]));
    }
    pieces
}

fn centre(piece: &Piece) -> [f32; 2] {
    [0, 1].map(|i| (piece.low[i] + piece.high[i]) * 0.5)
}

fn small(piece: &Piece) -> bool {
    piece.high[2] - piece.low[2] <= TALLEST && (0..2).all(|i| piece.high[i] - piece.low[i] <= WIDEST)
}

/// The share of a lean that a plant takes with its foot `off` metres above or
/// below what moved the field.
fn rooted(off: f32) -> f32 {
    ((FOOT[1] - off.abs()) / (FOOT[1] - FOOT[0])).clamp(0.0, 1.0)
}

/// The height of the ground at `p` under the plant that stands on `stem`:
/// the lowest of the cones that rise from the stem's vertices.
fn ground(at: &[[f32; 3]], stem: &Piece, p: [f32; 3]) -> f32 {
    stem.vertices.iter().map(|&j| at[j as usize]).map(|q| q[2] + SLOPE * (p[0] - q[0]).hypot(p[1] - q[1])).fold(f32::MAX, f32::min)
}

/// The distance from `p` to a triangle.
fn distance(p: [f32; 3], triangle: [[f32; 3]; 3]) -> f32 {
    let sub = |a: [f32; 3], b: [f32; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let dot = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let [a, b, c] = triangle;
    let (ab, ac, ap) = (sub(b, a), sub(c, a), sub(p, a));
    let (bb, bc, cc, pb, pc) = (dot(ab, ab), dot(ab, ac), dot(ac, ac), dot(ap, ab), dot(ap, ac));
    let area = bb * cc - bc * bc;
    if area > 1e-12 {
        let (v, w) = ((cc * pb - bc * pc) / area, (bb * pc - bc * pb) / area);
        if v >= 0.0 && w >= 0.0 && v + w <= 1.0 {
            let off: [f32; 3] = std::array::from_fn(|k| ap[k] - ab[k] * v - ac[k] * w);
            return dot(off, off).sqrt();
        }
    }
    let edge = |from: [f32; 3], to: [f32; 3]| {
        let (way, off) = (sub(to, from), sub(p, from));
        let t = (dot(way, off) / dot(way, way).max(1e-12)).clamp(0.0, 1.0);
        let off: [f32; 3] = std::array::from_fn(|k| off[k] - way[k] * t);
        dot(off, off).sqrt()
    };
    edge(a, b).min(edge(b, c)).min(edge(c, a))
}

/// The piece each of `pieces` moves with: itself where it stands on the
/// ground, the plant that carries it, or the stem a flower or a leaf is of.
fn roots(at: &[[f32; 3]], indices: &[u32], pieces: &[Piece]) -> Vec<Option<usize>> {
    let mut owner = vec![0; at.len()];
    for (i, piece) in pieces.iter().enumerate() {
        piece.vertices.iter().for_each(|&v| owner[v as usize] = i);
    }
    let cell = |x: f32, y: f32| [x, y].map(|c| (c / BOX).floor() as i32);
    let mut boxes: HashMap<[i32; 2], Vec<[u32; 3]>> = HashMap::new();
    for triangle in indices.as_chunks::<3>().0 {
        let corners = triangle.map(|i| at[i as usize]);
        let [low, high] = [-TOUCH, TOUCH].map(|off| {
            let end = |k: usize| corners.iter().map(|c| c[k] + off).reduce(if off < 0.0 { f32::min } else { f32::max }).unwrap_or(0.0);
            cell(end(0), end(1))
        });
        if (0..2).any(|k| high[k] - low[k] > LONGEST) {
            continue;
        }
        for x in low[0]..=high[0] {
            for y in low[1]..=high[1] {
                boxes.entry([x, y]).or_default().push(*triangle);
            }
        }
    }
    // The pieces some of `vertices` touch, with those vertices.
    let touched = |vertices: &[u32]| {
        let mut touched: BTreeMap<usize, Vec<u32>> = BTreeMap::new();
        for &v in vertices {
            let p = at[v as usize];
            for triangle in boxes.get(&cell(p[0], p[1])).into_iter().flatten() {
                let other = owner[triangle[0] as usize];
                let corners = triangle.map(|i| at[i as usize]);
                let level = corners.iter().any(|c| c[2] <= p[2] + TOUCH) && corners.iter().any(|c| c[2] >= p[2] - TOUCH);
                if other != owner[v as usize] && level && distance(p, corners) <= TOUCH {
                    let by = touched.entry(other).or_default();
                    if by.last() != Some(&v) {
                        by.push(v);
                    }
                }
            }
        }
        touched
    };
    let base = |piece: &Piece| -> Vec<u32> {
        let top = piece.low[2] + 0.05 * (piece.high[2] - piece.low[2]) + 0.001;
        piece.vertices.iter().copied().filter(|&v| at[v as usize][2] <= top).collect()
    };

    let carrier: Vec<Option<usize>> = pieces
        .iter()
        .map(|piece| {
            let foot = piece.foot?;
            let base = base(piece);
            let carried = touched(&base).into_iter().filter(|(other, by)| by.len() * 2 >= base.len() && pieces[*other].foot.is_some_and(|under| under < foot));
            let height = |other: usize, by: &[u32]| by.iter().map(|&v| at[v as usize]).map(|p| p[2] - ground(at, &pieces[other], p)).fold(f32::MIN, f32::max);
            carried.map(|(other, by)| (by.len(), height(other, &by), other)).filter(|c| c.1 > CARRIED).max_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1))).map(|c| c.2)
        })
        .collect();
    let mut roots: Vec<Option<usize>> = (0..pieces.len())
        .map(|i| {
            pieces[i].foot?;
            Some(std::iter::successors(Some(i), |&i| carrier[i]).last().unwrap_or(i))
        })
        .collect();

    let off = |piece: &Piece, stem: &Piece| {
        let ([x, y], [sx, sy]) = (centre(piece), centre(stem));
        (x - sx).hypot(y - sy) + (piece.low[2] - stem.high[2]).abs()
    };
    let mut loose: Vec<(usize, BTreeMap<usize, Vec<u32>>)> =
        (0..pieces.len()).filter(|&i| roots[i].is_none()).map(|i| (i, if small(&pieces[i]) { touched(&pieces[i].vertices) } else { touched(&base(&pieces[i])) })).collect();
    for (i, touched) in &loose {
        let stems = touched.keys().copied().filter(|&other| pieces[other].foot.is_some());
        roots[*i] = stems.min_by(|&a, &b| off(&pieces[*i], &pieces[a]).total_cmp(&off(&pieces[*i], &pieces[b]))).and_then(|stem| roots[stem]);
    }
    loop {
        loose.retain(|(i, _)| roots[*i].is_none());
        let joined: Vec<(usize, usize)> = loose
            .iter()
            .filter_map(|(i, touched)| {
                let [x, y] = centre(&pieces[*i]);
                let near = touched.iter().filter_map(|(&other, by)| Some((by.len(), roots[other]?))).filter(|&(_, root)| {
                    let [rx, ry] = centre(&pieces[root]);
                    (x - rx).hypot(y - ry) <= STEM
                });
                Some((*i, near.max()?.1))
            })
            .collect();
        if joined.is_empty() {
            break;
        }
        joined.into_iter().for_each(|(i, root)| roots[i] = Some(root));
    }
    let standing: Vec<(usize, f32)> = (0..pieces.len()).filter(|&i| small(&pieces[i])).filter_map(|i| Some((i, pieces[i].foot?))).collect();
    for (i, _) in loose.iter().filter(|(i, _)| small(&pieces[*i])) {
        let piece = &pieces[*i];
        let near = standing.iter().filter(|(stem, foot)| piece.low[2] >= foot - 0.1 && off(piece, &pieces[*stem]) <= STEM);
        roots[*i] = near.min_by(|a, b| off(piece, &pieces[a.0]).total_cmp(&off(piece, &pieces[b.0]))).and_then(|&(stem, _)| roots[stem]);
    }
    roots
}

/// A mesh as the surveying thread keeps it: its vertices' places in the
/// world, how freely each sways, from 0 to 1, its indices and its
/// [`Layout::to_mesh`].
struct Mesh {
    kind: Kind,
    at: Vec<[f32; 3]>,
    sway: Vec<f32>,
    indices: Vec<u32>,
    to_mesh: [[f32; 3]; 3],
}

/// A mesh from its copies' bytes; None when they are not one.
fn mesh(kind: Kind, vertices: &[u8], indices: &[u8], world: &[u8]) -> Option<Mesh> {
    let world: [f32; 16] = std::array::from_fn(|i| float(world, i * 4));
    let records = vertices.as_chunks::<STRIDE>().0;
    let at: Vec<[f32; 3]> = records
        .iter()
        .map(|v| {
            let p = [0, 4, 8].map(|k| float(v, k));
            std::array::from_fn(|k| p[0] * world[k] + p[1] * world[4 + k] + p[2] * world[8 + k] + world[12 + k])
        })
        .collect();
    let sway = records.iter().map(|v| match kind {
        Kind::Weighed | Kind::Aloft => (0..4).map(|k| float(v, WEIGHTS + k * 4).abs()).sum(),
        Kind::Rooted => 0.0,
        Kind::Frond => (1.0 - float(v, UV + 4)).clamp(0.0, 1.0).powi(2),
        Kind::Hanging => float(v, UV + 4).clamp(0.0, 1.0).powi(2),
    });
    let sway = sway.map(|s: f32| if s.is_finite() { s } else { 0.0 }).collect();
    let indices: Vec<u32> = indices.as_chunks::<4>().0.iter().map(|&b| u32::from_le_bytes(b)).collect();
    let whole = indices.iter().all(|&i| (i as usize) < at.len()) && at.iter().flatten().all(|c| c.is_finite());
    whole.then_some(Mesh { kind, at, sway, indices, to_mesh: inverse(&world)? })
}

/// Adds the `part` of the leaf `piece` that is in the mesh of `layout`: each
/// vertex moves as freely as it sways, and no further than its way from where
/// the leaf is held allows. `first` is the mesh's first vertex and `foot` the
/// foot of the plant the leaf is of.
fn add_leaf(layout: &mut Layout, piece: &Piece, part: &[u32], first: u32, at: &[[f32; 3]], sway: &[f32], foot: f32) {
    // As far from where it is held as a point is brushed aside in full.
    const FAR: f32 = BRUSH / GIVE;
    let mut held: Vec<[f32; 3]> = piece.vertices.iter().filter(|&&i| sway[i as usize] <= HELD).map(|&i| at[i as usize]).collect();
    held.sort_by(|a, b| a[0].total_cmp(&b[0]));
    let ends = part.iter().filter(|&&i| sway[i as usize] > 0.02).map(|&i| {
        let p = at[i as usize];
        let near = held[held.partition_point(|q| q[0] < p[0] - FAR)..].iter().take_while(|q| q[0] <= p[0] + FAR);
        let way = near.map(|q| (0..3).map(|k| (p[k] - q[k]).powi(2)).sum::<f32>()).fold(FAR * FAR, f32::min).sqrt();
        let free = (sway[i as usize] / END).min(if held.is_empty() { ADRIFT } else { way / FAR });
        End { vertex: i - first, at: [p[0], p[1], p[2] - CHEST], height: BRUSH * free, share: 1.0, tremble: free }
    });
    let ends = ends.collect();
    layout.add(ends, foot, CHEST);
}

impl Layout {
    fn new(to_mesh: [[f32; 3]; 3]) -> Self {
        Self { to_mesh, plants: Vec::new(), tips: Vec::new(), leaves: Vec::new(), ends: Vec::new(), low: [f32::MAX; 3], high: [f32::MIN; 3] }
    }

    fn widen(&mut self, p: [f32; 3]) {
        self.low = std::array::from_fn(|k| self.low[k].min(p[k]));
        self.high = std::array::from_fn(|k| self.high[k].max(p[k]));
    }

    /// Adds a leaf of `ends`, which are `above` the places they lean by.
    fn add(&mut self, ends: Vec<End>, foot: f32, above: f32) {
        if ends.is_empty() {
            return;
        }
        let corner = |least: bool| std::array::from_fn(|k| ends.iter().map(|e| e.at[k] + if k == 2 { above } else { 0.0 }).reduce(if least { f32::min } else { f32::max }).unwrap_or(0.0));
        let (low, high) = (corner(true), corner(false));
        self.widen(low);
        self.widen(high);
        let start = self.ends.len();
        self.ends.extend(ends);
        self.leaves.push(Leaf { low, high, foot, ends: start..self.ends.len() });
    }
}

impl Layout {
    /// The way `field` moves each of the mesh's `vertices` that it moves, by
    /// the vertex, in the mesh.
    fn ways(&self, field: &Field, vertices: usize) -> Vec<(u32, [f32; 3])> {
        if !field.touches(self.low, self.high) {
            return Vec::new();
        }
        let to_mesh = |way: [f32; 3]| -> [f32; 3] { std::array::from_fn(|k| (0..3).map(|i| way[i] * self.to_mesh[i][k]).sum()) };
        // The way a metre of height moves by a lean.
        let bent = |lean: [f32; 2]| {
            let upright = 1.0 / (1.0 + lean[0] * lean[0] + lean[1] * lean[1]).sqrt();
            [lean[0] * upright, lean[1] * upright, upright - 1.0]
        };
        let mut ways = vec![[0.0f32; 3]; vertices];
        let mut moved: Vec<u32> = Vec::new();
        let mut shift = |vertex: u32, way: [f32; 3]| {
            if let Some(sum) = ways.get_mut(vertex as usize) {
                *sum = std::array::from_fn(|k| sum[k] + way[k]);
                moved.push(vertex);
            }
        };
        for plant in &self.plants {
            if !field.touches(plant.foot, plant.foot) {
                continue;
            }
            let lean = field.lean([plant.foot[0], plant.foot[1]], |z| rooted(z - plant.foot[2])).map(|l| l * plant.share);
            if lean == [0.0; 2] {
                continue;
            }
            #[cfg(feature = "dev-keys")]
            COUNTS[1].fetch_add(1, Relaxed);
            let way = to_mesh(bent(lean));
            self.tips[plant.tips.clone()].iter().for_each(|&(i, height)| shift(i, way.map(|w| w * height)));
        }
        for leaf in &self.leaves {
            let apart = |z: f32| 1.0 - rooted(z - leaf.foot);
            let beside = |z: f32| 1.0 - rooted(((z - leaf.foot).abs() - CHEST).max(0.0));
            let moves = field.moving.is_some_and(|(low, high)| apart(low[2]) + apart(high[2]) > 0.0) || field.trembles.iter().any(|t| beside(t.centre[2]) > 0.0);
            if !moves || !field.touches(leaf.low, leaf.high) {
                continue;
            }
            #[cfg(feature = "dev-keys")]
            COUNTS[1].fetch_add(1, Relaxed);
            for end in &self.ends[leaf.ends.clone()] {
                let lean = field.lean([end.at[0], end.at[1]], |z| rooted(z - end.at[2]) * apart(z)).map(|l| l * end.share);
                let off = if end.tremble > 0.0 { field.trembling([end.at[0], end.at[1], end.at[2] + CHEST], beside) } else { [0.0; 3] };
                if lean != [0.0; 2] || off != [0.0; 3] {
                    let bent = bent(lean);
                    shift(end.vertex, to_mesh(std::array::from_fn(|k| bent[k] * end.height + off[k] * end.tremble)));
                }
            }
        }
        moved.sort_unstable();
        moved.dedup();
        moved.into_iter().map(|i| (i, ways[i as usize])).collect()
    }
}

/// The plants of all of `meshes` together, by mesh; none for a mesh that has
/// nothing to move.
fn layouts(meshes: &BTreeMap<u32, Mesh>) -> HashMap<u32, Layout> {
    let mut found: HashMap<u32, Layout> = meshes.iter().map(|(&key, mesh)| (key, Layout::new(mesh.to_mesh))).collect();
    let (mut at, mut sway, mut indices, mut owner) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for (&key, mesh) in meshes {
        if ![Kind::Weighed, Kind::Rooted].contains(&mesh.kind) {
            for piece in pieces(&mesh.at, &mesh.sway, &mesh.indices) {
                add_leaf(found.get_mut(&key).unwrap(), &piece, &piece.vertices, 0, &mesh.at, &mesh.sway, f32::NEG_INFINITY);
            }
            continue;
        }
        let first = at.len() as u32;
        at.extend_from_slice(&mesh.at);
        sway.extend_from_slice(&mesh.sway);
        indices.extend(mesh.indices.iter().map(|i| i + first));
        owner.resize(at.len(), (key, first));
    }
    let pieces = pieces(&at, &sway, &indices);
    let roots = roots(&at, &indices, &pieces);
    // The top of each whole plant, and whether a part of it is a tree's.
    let mut tops: HashMap<usize, (f32, bool)> = HashMap::new();
    for (piece, root) in pieces.iter().zip(&roots) {
        if let Some(root) = root {
            let (top, tree) = tops.entry(*root).or_insert((f32::MIN, false));
            *top = top.max(piece.high[2]);
            *tree |= !small(piece);
        }
    }
    for (piece, root) in pieces.iter().zip(&roots) {
        let stem = root.and_then(|root| Some((&pieces[root], pieces[root].foot?, tops[&root])));
        for part in piece.vertices.chunk_by(|&a, &b| owner[a as usize] == owner[b as usize]) {
            let (key, first) = owner[part[0] as usize];
            let layout = found.get_mut(&key).unwrap();
            let still = meshes[&key].kind == Kind::Rooted;
            let Some((stem, foot, (top, tree))) = stem else {
                add_leaf(layout, piece, part, first, &at, &sway, f32::NEG_INFINITY);
                continue;
            };
            let height = top - foot;
            let share = (SUPPLE / height).min(1.0);
            let heights = part.iter().map(|&i| (i, at[i as usize])).map(|(i, p)| (i, p, ground(&at, stem, p))).filter(|(_, p, ground)| p[2] > *ground);
            if still && (0..2).any(|k| stem.high[k] - stem.low[k] > BROAD) {
                if height > WALL {
                    continue;
                }
                layout.add(heights.map(|(i, p, ground)| End { vertex: i - first, at: [p[0], p[1], ground], height: (p[2] - ground).min(height), share, tremble: 0.0 }).collect(), f32::NEG_INFINITY, 0.0);
                continue;
            }
            if tree || height > TALLEST {
                add_leaf(layout, piece, part, first, &at, &sway, f32::NEG_INFINITY);
                continue;
            }
            add_leaf(layout, piece, part, first, &at, &sway, foot);
            let start = layout.tips.len();
            layout.tips.extend(heights.map(|(i, p, ground)| (i - first, (p[2] - ground).min(height))));
            if layout.tips.len() > start {
                let [x, y] = centre(stem);
                layout.widen([x, y, foot]);
                layout.plants.push(Plant { foot: [x, y, foot], share, tips: start..layout.tips.len() });
            }
        }
    }
    found.retain(|_, layout| !layout.plants.is_empty() || !layout.leaves.is_empty());
    found
}

/// The surveying thread: finds the plants of the meshes it is told of, all
/// of them anew whenever they change.
fn survey(news: &Receiver<News>) {
    let mut meshes = BTreeMap::new();
    while let Ok(first) = news.recv() {
        let mut fresh = false;
        for news in std::iter::once(first).chain(std::iter::from_fn(|| news.recv_timeout(Duration::from_millis(100)).ok())) {
            match news {
                News::Mesh(key, kind, vertices, indices, world) => {
                    if let Some(mesh) = mesh(kind, &vertices, &indices, &world) {
                        meshes.insert(key, mesh);
                        fresh = true;
                    }
                }
                News::Gone(key) => {
                    meshes.remove(&key);
                }
            }
        }
        if fresh {
            #[cfg(feature = "dev-keys")]
            let started = Instant::now();
            let found = layouts(&meshes);
            #[cfg(feature = "autotest")]
            HELD_BYTES[4].store(meshes.values().map(|m| (m.at.capacity() * 12 + m.sway.capacity() * 4 + m.indices.capacity() * 4) as u64).sum(), Relaxed);
            #[cfg(feature = "dev-keys")]
            crate::utils::log(&format!(
                "grass sway: {} map meshes surveyed in {:.1} ms: {} plants, {} vertices, {} leaves, {} vertices",
                meshes.len(),
                started.elapsed().as_secs_f64() * 1e3,
                found.values().map(|l| l.plants.len()).sum::<usize>(),
                found.values().map(|l| l.tips.len()).sum::<usize>(),
                found.values().map(|l| l.leaves.len()).sum::<usize>(),
                found.values().map(|l| l.ends.len()).sum::<usize>()
            ));
            *lock(&FOUND) = Some(found);
        }
    }
}

impl Plants {
    /// Writes the leaning copy of the mesh with `key` where `field` leans any
    /// of its plants, and tells the traced scene of it.
    fn pose(&mut self, key: u32, context: &ID3D11DeviceContext1, field: &Field) -> windows::core::Result<()> {
        self.leans = false;
        let Some(ways) = self.layout.as_ref().map(|layout| layout.ways(field, self.vertices.len() / STRIDE)).filter(|ways| !ways.is_empty()) else { return Ok(()) };
        let size = self.vertices.len();
        let copy = match &self.copy {
            Some(copy) => copy,
            None => {
                let device = unsafe { context.GetDevice() }?;
                self.copy.insert(buffer(
                    &device,
                    D3D11_BUFFER_DESC {
                        ByteWidth: size as u32,
                        Usage: D3D11_USAGE_DYNAMIC,
                        BindFlags: D3D11_BIND_VERTEX_BUFFER.0 as u32,
                        CPUAccessFlags: D3D11_CPU_ACCESS_WRITE.0 as u32,
                        ..Default::default()
                    },
                )?)
            }
        };
        let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
        unsafe { context.Map(copy, 0, D3D11_MAP_WRITE_DISCARD, 0, Some(&mut mapped)) }?;
        let to = unsafe { std::slice::from_raw_parts_mut(mapped.pData as *mut u8, size) };
        to.copy_from_slice(&self.vertices);
        let mut positions = Vec::new();
        if view::tracing() {
            positions.extend(self.vertices.as_chunks::<STRIDE>().0.iter().map(|v| [0, 4, 8].map(|at| float(v, at))));
            for &(i, way) in &ways {
                let p = &mut positions[i as usize];
                *p = [0, 1, 2].map(|k| p[k] + way[k]);
            }
        }
        for (i, way) in ways {
            for (k, w) in way.into_iter().enumerate() {
                let at = i as usize * STRIDE + k * 4;
                to[at..at + 4].copy_from_slice(&(float(&self.vertices, at) + w).to_le_bytes());
            }
        }
        unsafe { context.Unmap(copy, 0) };
        self.leans = true;
        if !positions.is_empty() {
            LEANING_NOW.with_borrow_mut(|now| now.push(Leaning { mesh: self.mesh, key, positions }));
        }
        #[cfg(feature = "dev-keys")]
        {
            COUNTS[2].fetch_add(1, Relaxed);
            COUNTS[3].fetch_add(size as u32, Relaxed);
        }
        Ok(())
    }
}

/// The buffer to draw a mesh from in place of its own vertices, for the draw
/// of renderer `r` with `payload`; None where the game's own is right.
unsafe fn leaning(r: usize, payload: usize) -> windows::core::Result<Option<usize>> {
    /// The renderer's device context and its Present count.
    const CONTEXT: usize = 0x1cd8;
    const PRESENTS: usize = 0x644fc;

    if !REACTS.on() {
        return Ok(None);
    }
    let [indices, primitive, stride, offset] = unsafe { read::<[u32; 4]>(payload) };
    let [ib, vb] = unsafe { read::<[usize; 2]>(payload + 0x10) };
    MESHES.with(|meshes| {
        let meshes = &mut *meshes.borrow_mut();
        let tags = TAGS.load(Relaxed);
        if meshes.tags != tags {
            meshes.tags = tags;
            meshes.tagged = lock(&TAGGED).clone().unwrap_or_default();
        }
        if !meshes.tagged.contains(&vb) || primitive & 0xff != 0 || stride as usize != STRIDE || offset != 0 || indices < 3 {
            return Ok(None);
        }
        let [context, vb, ib] = [unsafe { read::<usize>(r + CONTEXT) }, vb, ib].map(|p| p as *mut c_void);
        let (Some(context), Some(vb), Some(ib)) = (unsafe { (ID3D11DeviceContext1::from_raw_borrowed(&context), ID3D11Buffer::from_raw_borrowed(&vb), ID3D11Buffer::from_raw_borrowed(&ib)) }) else {
            return Ok(None);
        };
        let (mut tag, mut size) = ([0u32; 2], 8u32);
        if unsafe { vb.GetPrivateData(&TAG, &mut size, Some(tag.as_mut_ptr().cast())) }.is_err() {
            // Another buffer at a freed one's address.
            meshes.tagged.remove(&(vb.as_raw() as usize));
            return Ok(None);
        }
        let key = tag[0];
        let Some(&kind) = [Kind::Weighed, Kind::Aloft, Kind::Rooted, Kind::Frond, Kind::Hanging].get(tag[1] as usize) else { return Ok(None) };
        let now = unsafe { read::<u32>(r + PRESENTS) };
        if meshes.copied.0 != now {
            meshes.copied = (now, 0);
            let mut found = FOUND.try_lock().ok().and_then(|mut found| found.take());
            let field = lock(&FIELD);
            let Some(field) = field.as_ref() else { return Ok(None) };
            LEANING_NOW.take();
            #[cfg(feature = "autotest")]
            if now.is_multiple_of(64) {
                count_bytes(&meshes.known);
            }
            for (key, (state, _)) in &mut meshes.known {
                if let State::Read(plants) = state {
                    if let Some(found) = &mut found {
                        plants.layout = found.remove(key);
                    }
                    plants.pose(*key, context, field)?;
                }
            }
        }
        let surveyor = meshes.surveyor.get_or_insert_with(|| {
            let (tell, news) = channel();
            std::thread::spawn(move || survey(&news));
            tell
        });
        let Some((state, seen)) = meshes.known.get_mut(&key) else {
            if meshes.copied.1 < PER_FRAME {
                meshes.copied.1 += 1;
                meshes.known.insert(key, (State::Still, meshes.now));
                if let Some(copies) = copies(context, vb, ib, indices)? {
                    meshes.known.insert(key, (State::Copied(copies), meshes.now));
                }
            }
            return Ok(None);
        };
        *seen = meshes.now;
        meshes.drawn = meshes.now;
        if let State::Copied(copies) = state {
            let mesh = (vb.as_raw() as usize, ib.as_raw() as usize, indices);
            let [vertices, indices, world] = match copies.each_ref().map(|copy| bytes(context, copy)) {
                [Ok(Some(vertices)), Ok(Some(indices)), Ok(Some(world))] => [vertices, indices, world],
                [Err(e), ..] | [_, Err(e), _] | [.., Err(e)] => {
                    *state = State::Still;
                    return Err(e);
                }
                _ => return Ok(None),
            };
            #[cfg(feature = "dev-keys")]
            COUNTS[0].fetch_add(1, Relaxed);
            let vertices = Arc::new(vertices);
            let _ = surveyor.send(News::Mesh(key, kind, vertices.clone(), indices, world));
            *state = State::Read(Plants { mesh, vertices, layout: None, copy: None, leans: false });
        }
        let State::Read(Plants { copy: Some(copy), leans: true, .. }) = state else { return Ok(None) };
        Ok(Some(copy.as_raw() as usize))
    })
}

/// The kind of plant a mesh of `render_type` with the texture `texture` is.
fn kind(render_type: u8, texture: &str) -> Option<Kind> {
    const GRASS: u8 = 45;
    if render_type == GRASS {
        return (!CLOTH.iter().any(|name| texture.starts_with(name))).then_some(if ALOFT.iter().any(|name| texture.starts_with(name)) { Kind::Aloft } else { Kind::Weighed });
    }
    PLANTS.iter().find(|(name, _)| texture.starts_with(name)).map(|&(_, kind)| kind)
}

/// Tags the new vertex buffers of the model's node `node` that are plants of a
/// map.
unsafe fn tag(node: usize) -> windows::core::Result<()> {
    const RENDER_TYPE: usize = 0x113;
    const MODEL: usize = 0xec;
    const MATERIAL_COUNT: usize = 0x120;
    const MATERIALS: usize = 0x198;
    const MESH: usize = 0x348;
    // Mesh fields: the count, the vertex buffers and the packs they are of.
    const BUFFERS: usize = 0x8;
    const PACKS: usize = 0x28;
    const PACK: usize = 0x170;
    const PACK_MATERIAL: usize = 0x14c;
    // Material fields: the count and the start of the textures' names.
    const MATERIAL: usize = 0x88;
    const NAMES: usize = 0x78;
    static KEYS: AtomicU32 = AtomicU32::new(1);

    let mesh = unsafe { read::<usize>(node + MESH) };
    let (count, materials) = unsafe { (read::<u16>(node + MATERIAL_COUNT), read::<usize>(node + MATERIALS)) };
    if mesh == 0 || materials == 0 || unsafe { read::<[u8; 2]>(node + MODEL) } != *b"mp" {
        return Ok(());
    }
    let [buffers, packs] = [BUFFERS, PACKS].map(|at| unsafe { read::<usize>(mesh + at) });
    if buffers == 0 || packs == 0 {
        return Ok(());
    }
    for i in 0..unsafe { read::<i32>(mesh + 4) }.max(0) as usize {
        let index = unsafe { read::<u16>(packs + i * PACK + PACK_MATERIAL) };
        if index >= count {
            continue;
        }
        let material = materials + index as usize * MATERIAL;
        let (names, name) = unsafe { (read::<i32>(material + NAMES), read::<usize>(material + NAMES + 8)) };
        let raw = unsafe { read::<usize>(buffers + i * 8) };
        let pointer = raw as *mut c_void;
        let Some(buffer) = (unsafe { ID3D11Buffer::from_raw_borrowed(&pointer) }) else { continue };
        if names < 1 || name == 0 {
            continue;
        }
        let texture = unsafe { read::<[u8; 0x20]>(name) };
        let texture = String::from_utf8_lossy(texture.split(|&c| c == 0).next().unwrap_or_default());
        let Some(kind) = kind(unsafe { read::<u8>(node + RENDER_TYPE) }, &texture) else { continue };
        let tag = [KEYS.fetch_add(1, Relaxed), kind as u32];
        unsafe { buffer.SetPrivateData(&TAG, 8, Some(tag.as_ptr().cast())) }?;
        lock(&TAGGED).get_or_insert_default().insert(raw);
        TAGS.fetch_add(1, Relaxed);
    }
    Ok(())
}

/// Draws a map mesh's plants leaned by the field: `RBX` the renderer, `RSI`
/// the draw's payload, `R9` where the vertex buffer to bind is.
fn draw(ctx: &mut Context) {
    #[cfg(feature = "dev-keys")]
    let started = Instant::now();
    match unsafe { leaning(ctx.rbx as usize, ctx.rsi as usize) } {
        Ok(Some(buffer)) => {
            LEANING.store(buffer, Relaxed);
            ctx.r9 = LEANING.as_ptr() as u64;
        }
        Ok(None) => {}
        Err(e) => {
            static LOGGED: std::sync::Once = std::sync::Once::new();
            LOGGED.call_once(|| log_error(&format!("grass sway: a map's plants stay still: {e}")));
        }
    }
    #[cfg(feature = "dev-keys")]
    {
        let took = started.elapsed().as_nanos() as u64;
        SPENT[0].fetch_add(took, Relaxed);
        SPENT[1].fetch_max(took, Relaxed);
        #[cfg(feature = "autotest")]
        SPENT_IN_ALL.fetch_add(took, Relaxed);
    }
}

/// Leans the plants that are part of a map's meshes: tall grass, flowers,
/// ferns and bushes whole or where they are touched, and brushes aside and
/// shakes the leaves of trees, palms and ivy.
///
/// # How it was found
///
/// Besides the `GROUPOBJ` clumps, a map's own model holds plants. Most are
/// nodes of render type 45, such as `o100a01_alpha` and `o100o60_alpha` of the
/// Nameless Coast, drawn with the grass shaders `45_vv` and, in the shadow
/// pass, `shdg_vv`. A node is hundreds of plants cut into vertex buffers of 88
/// bytes a vertex: the position at +0, the texture coordinates at +48 and the
/// four sway weights at +64. The same render type draws the trees' canopies,
/// the palms and the ivy. Later maps draw some of their plants as they draw
/// walls and rocks, with render types 8 (`04_vv`) and 23 (`23_vv`), whose
/// vertices have the same size and no sway weights; what they are is only in
/// the name of their texture. In every map model, a texture named in
/// [`PLANTS`] is on plants and on nothing else.
///
/// `Node_CreateGpuBuffers_Recurse` (0x14039a8b0) makes the vertex buffers of
/// each new node of a model, `RBX` the node:
///
/// ```text
/// 14039aa57  CALL MeshSet_CreateGpuBuffers
/// ...
/// 14039aac6  MOV  EBP,0x1                 <- hook
/// 14039aacb  MOV  byte ptr [RBX+0x11d],BPL
/// ```
///
/// The node has its model's name at +0xec, its render type at +0x113, its
/// materials at +0x198 (0x88 bytes each, the textures' names at +0x80) and its
/// mesh at +0x348: the buffers at +8 and, at +0x28, the packs they are made
/// from (0x170 bytes each, the material's index at +0x14c).
///
/// `Cmd00_DrawIndexed` (0x1400173a0) binds the vertex buffer of every
/// replayed draw, from the draw's payload:
///
/// ```text
/// 14001745a  LEA  R9,[RSI+0x18]           ; the payload's vertex buffer
/// 14001745e  MOV  [RSP+0x20],RDX          ; its stride
/// 140017463  XOR  EDX,EDX                 <- hook
/// 140017465  MOV  R10,[RCX]
/// 140017468  LEA  R8D,[RDX+0x1]
/// 14001746c  CALL [R10+0x90]              ; IASetVertexBuffers
/// ```
///
/// In the meshes, the triangles of one tuft, stem or leaf card are joined to
/// each other and to nothing else. Where one stands on the ground its lowest
/// vertices have no sway weight; a flower's head is a piece of its own, all of
/// it with weight, at the top of its stem's; a big plant's upper tufts, and
/// some flowers' heads, are pieces without weight at their own base, which is
/// on the stem. A tree's or a palm's leaves have no weight where they leave
/// the branch and hanging ivy none at its top; ivy on a wall has the same
/// weight all over.
///
/// # Why it works
///
/// A map's new vertex buffers that are plants' are tagged, with a key and with
/// what holds their parts, and only draws from those are looked at. The tag
/// goes with the buffer, so one the game makes at a freed one's address is not
/// taken for it. The first time such a mesh is drawn, its vertices, indices and
/// world matrix are copied for the CPU, and a thread splits all of the meshes
/// together into those pieces, as a node's cut into vertex buffers runs through
/// tufts and flowers: a piece whose base lies on another one is carried by it, a
/// flower's head goes with the stem it touches or else the nearest, and a plant
/// that carries a tree's piece is the tree's.
///
/// A plant leans about its foot: each vertex has a height above the ground
/// under it, taken as the lowest of the cones that rise from the standing
/// piece's vertices, the same for all the plant's pieces, so what is joined
/// stays joined and the uphill end of a tuft on a slope stays rooted. A bush or
/// a reed bed without sway weights that is [`BROAD`] takes the lean at each
/// vertex instead of at its foot, so it opens where it is touched. A leaf moves
/// by its sway weight, or by its place in the picture where it has none, and by
/// no more than its distance from where it is held allows, so it stays on its
/// branch, and the wood, which is in other meshes, never moves: it is brushed
/// aside at the height of a body, and trembles where an attack or a heavy
/// landing is near.
///
/// While something is in motion at a plant, the mesh is drawn from a copy, and
/// all the copies are written at the frame's first such draw, with the plants'
/// vertices moved as the clumps' placements move theirs: sideways by the lean
/// times the height, and down to keep the blade's length. Both passes bind the
/// same copy, so the shadow in the shadow map leans too. A mesh with nothing in
/// motion is drawn from the game's own buffer. The traced scene takes the
/// payload's buffer, whose plants stand upright, and where a mesh is drawn from
/// its copy the vertices from [`leaning_now`].
pub(super) fn react(module: &ModuleInfo) -> bool {
    const DRAW_SIG: &str = "4C 8D 4E 18    48 89 54 24 20    33 D2    4C 8B 11    44 8D 42 01";
    const MADE_SIG: &str = "BD 01 00 00 00    40 88 AB 1D 01 00 00";
    inject_hook(module, &SignatureHook { tag: "grass sway (map plants)", signature: DRAW_SIG, offset: 9 }, draw)
        && inject_hook(module, &SignatureHook { tag: "grass sway (new meshes)", signature: MADE_SIG, offset: 0 }, |ctx| {
            if let Err(e) = unsafe { tag(ctx.rbx as usize) } {
                log_error(&format!("grass sway: a map's plants stay still: {e}"));
            }
        })
}
