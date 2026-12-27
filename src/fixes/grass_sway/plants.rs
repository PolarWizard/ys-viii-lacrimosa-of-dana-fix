//! The plants built into a map's meshes lean by the same field as the
//! grass clumps.

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::ffi::c_void;
use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex};
use std::time::Duration;
#[cfg(feature = "dev-keys")]
use std::sync::atomic::{AtomicU32, AtomicU64};

use grapnel::Context;
use windows::Win32::Graphics::Direct3D11::{
    D3D11_BIND_VERTEX_BUFFER, D3D11_BOX, D3D11_BUFFER_DESC, D3D11_CPU_ACCESS_READ, D3D11_CPU_ACCESS_WRITE, D3D11_MAP_FLAG_DO_NOT_WAIT, D3D11_MAP_READ,
    D3D11_MAP_WRITE_DISCARD, D3D11_MAPPED_SUBRESOURCE, D3D11_USAGE_DEFAULT, D3D11_USAGE_DYNAMIC, D3D11_USAGE_IMMUTABLE, D3D11_USAGE_STAGING, ID3D11Buffer,
    ID3D11Device, ID3D11DeviceContext1,
};
use windows::Win32::Graphics::Dxgi::DXGI_ERROR_WAS_STILL_DRAWING;
use windows::core::{GUID, Interface};

use super::{FIELD, Field, REACTS};
use crate::fixes::grass_shadows;
use crate::utils::{ModuleInfo, SignatureHook, inject_hook, lock, log_error, read};

/// The grass shaders' vertex: its size, and where its four sway weights are.
const STRIDE: usize = 88;
const WEIGHTS: usize = 64;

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

/// How many meshes a frame are copied.
const PER_FRAME: u32 = 2;
/// A mesh not drawn for this many frames is forgotten.
const KEEP: u32 = 2000;

/// The tag a mesh's vertex buffer carries: its key in [`Meshes::known`].
const TAG: GUID = GUID::from_u128(0x6f1d_3c52_84ab_4e0f_9b7e_2a51_c0d4_7e18);

/// One plant, or the part of it in one mesh: where its foot is, the share of
/// the lean it takes, and its vertices in [`Layout::tips`].
struct Plant {
    foot: [f32; 3],
    share: f32,
    tips: Range<usize>,
}

/// The plants of a mesh, as [`survey`] finds them.
struct Layout {
    /// Takes a way in the world to one in the mesh (row vector).
    to_mesh: [[f32; 3]; 3],
    plants: Vec<Plant>,
    /// Each moving vertex and its height above the plant's foot.
    tips: Vec<(u32, f32)>,
    low: [f32; 2],
    high: [f32; 2],
}

/// A mesh's vertices as the game made them, its plants once they are found,
/// and the buffer its leaning copy is drawn from.
struct Plants {
    vertices: Arc<Vec<u8>>,
    layout: Option<Layout>,
    copy: Option<ID3D11Buffer>,
    /// Whether any plant leans this frame, so the copy is drawn.
    leans: bool,
}

/// What the surveying thread is told of: a mesh by its key, its vertices,
/// indices and world matrix, or one that is gone.
enum News {
    Mesh(u32, Arc<Vec<u8>>, Vec<u8>, Vec<u8>),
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
    known: HashMap<u32, (State, u32)>,
    next: u32,
    /// The frame, and the meshes copied in it.
    copied: (u32, u32),
    surveyor: Option<Sender<News>>,
}

thread_local! {
    static MESHES: RefCell<Meshes> = RefCell::new(Meshes { known: HashMap::new(), next: 1, copied: (0, 0), surveyor: None });
}

/// The buffer handed to `IASetVertexBuffers` in place of the game's.
static LEANING: AtomicUsize = AtomicUsize::new(0);

/// Per ten seconds: meshes read, plants leaned, meshes redrawn, bytes
/// written; the time all of it took, in nanoseconds.
#[cfg(feature = "dev-keys")]
pub(super) static COUNTS: [AtomicU32; 4] = [const { AtomicU32::new(0) }; 4];
#[cfg(feature = "dev-keys")]
pub(super) static SPENT: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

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
fn pieces(at: &[[f32; 3]], swayed: &[bool], indices: &[u32]) -> Vec<Piece> {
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
        if !swayed[i as usize] {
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
/// world, whether each has sway weight, its indices and its
/// [`Layout::to_mesh`].
struct Mesh {
    at: Vec<[f32; 3]>,
    swayed: Vec<bool>,
    indices: Vec<u32>,
    to_mesh: [[f32; 3]; 3],
}

/// A mesh from its copies' bytes; None when they are not one.
fn mesh(vertices: &[u8], indices: &[u8], world: &[u8]) -> Option<Mesh> {
    let world: [f32; 16] = std::array::from_fn(|i| float(world, i * 4));
    let records = vertices.as_chunks::<STRIDE>().0;
    let at: Vec<[f32; 3]> = records
        .iter()
        .map(|v| {
            let p = [0, 4, 8].map(|k| float(v, k));
            std::array::from_fn(|k| p[0] * world[k] + p[1] * world[4 + k] + p[2] * world[8 + k] + world[12 + k])
        })
        .collect();
    let swayed = records.iter().map(|v| (0..4).map(|k| float(v, WEIGHTS + k * 4).abs()).sum::<f32>() > 0.02).collect();
    let indices: Vec<u32> = indices.as_chunks::<4>().0.iter().map(|&b| u32::from_le_bytes(b)).collect();
    let whole = indices.iter().all(|&i| (i as usize) < at.len()) && at.iter().flatten().all(|c| c.is_finite());
    whole.then_some(Mesh { at, swayed, indices, to_mesh: inverse(&world)? })
}

/// The plants of all of `meshes` together, by mesh.
fn layouts(meshes: &BTreeMap<u32, Mesh>) -> HashMap<u32, Layout> {
    let (mut at, mut swayed, mut indices, mut owner) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for (&key, mesh) in meshes {
        let first = at.len() as u32;
        at.extend_from_slice(&mesh.at);
        swayed.extend_from_slice(&mesh.swayed);
        indices.extend(mesh.indices.iter().map(|i| i + first));
        owner.resize(at.len(), (key, first));
    }
    let pieces = pieces(&at, &swayed, &indices);
    let roots = roots(&at, &indices, &pieces);
    // The top of each whole plant; past all bounds where a part of it is a tree's.
    let mut tops: HashMap<usize, f32> = HashMap::new();
    for (piece, root) in pieces.iter().zip(&roots) {
        if let Some(root) = root {
            let top = tops.entry(*root).or_insert(f32::MIN);
            *top = top.max(if small(piece) { piece.high[2] } else { f32::MAX });
        }
    }
    let mut found: HashMap<u32, Layout> = HashMap::new();
    for (piece, root) in pieces.iter().zip(&roots) {
        let Some(root) = root else { continue };
        let stem = &pieces[*root];
        let Some(foot) = stem.foot else { continue };
        let height = tops[root] - foot;
        if height > TALLEST {
            continue;
        }
        let [x, y] = centre(stem);
        for part in piece.vertices.chunk_by(|&a, &b| owner[a as usize] == owner[b as usize]) {
            let (key, first) = owner[part[0] as usize];
            let layout = found.entry(key).or_insert_with(|| Layout { to_mesh: meshes[&key].to_mesh, plants: Vec::new(), tips: Vec::new(), low: [f32::MAX; 2], high: [f32::MIN; 2] });
            let start = layout.tips.len();
            for &i in part {
                let p = at[i as usize];
                let ground = ground(&at, stem, p);
                if p[2] > ground {
                    layout.tips.push((i - first, p[2] - ground));
                }
            }
            if layout.tips.len() > start {
                layout.low = [layout.low[0].min(x), layout.low[1].min(y)];
                layout.high = [layout.high[0].max(x), layout.high[1].max(y)];
                layout.plants.push(Plant { foot: [x, y, foot], share: (SUPPLE / height).min(1.0), tips: start..layout.tips.len() });
            }
        }
    }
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
                News::Mesh(key, vertices, indices, world) => {
                    if let Some(mesh) = mesh(&vertices, &indices, &world) {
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
            let started = std::time::Instant::now();
            let found = layouts(&meshes);
            #[cfg(feature = "dev-keys")]
            crate::utils::log(&format!(
                "grass sway: {} map meshes surveyed in {:.1} ms: {} plants, {} vertices",
                meshes.len(),
                started.elapsed().as_secs_f64() * 1e3,
                found.values().map(|l| l.plants.len()).sum::<usize>(),
                found.values().map(|l| l.tips.len()).sum::<usize>()
            ));
            *lock(&FOUND) = Some(found);
        }
    }
}

impl Plants {
    /// Writes the mesh's leaning copy where `field` leans any of its plants.
    fn pose(&mut self, context: &ID3D11DeviceContext1, field: &Field) -> windows::core::Result<()> {
        self.leans = false;
        let (Some((low, high)), Some(layout)) = (field.moving, &self.layout) else { return Ok(()) };
        if (0..2).any(|i| layout.high[i] < low[i] || layout.low[i] > high[i]) {
            return Ok(());
        }
        let mut moved: Vec<(usize, [f32; 3])> = Vec::new();
        for plant in &layout.plants {
            if (0..2).any(|i| plant.foot[i] < low[i] || plant.foot[i] > high[i]) {
                continue;
            }
            let lean = field.lean(plant.foot, |off| ((FOOT[1] - off) / (FOOT[1] - FOOT[0])).clamp(0.0, 1.0)).map(|l| l * plant.share);
            if lean == [0.0; 2] {
                continue;
            }
            #[cfg(feature = "dev-keys")]
            COUNTS[1].fetch_add(1, Relaxed);
            let upright = 1.0 / (1.0 + lean[0] * lean[0] + lean[1] * lean[1]).sqrt();
            let way = [lean[0] * upright, lean[1] * upright, upright - 1.0];
            let way: [f32; 3] = std::array::from_fn(|k| (0..3).map(|i| way[i] * layout.to_mesh[i][k]).sum());
            moved.extend(layout.tips[plant.tips.clone()].iter().map(|&(i, height)| (i as usize * STRIDE, way.map(|w| w * height))));
        }
        if moved.is_empty() {
            return Ok(());
        }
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
        for (at, way) in moved {
            for (k, w) in way.into_iter().enumerate() {
                let at = at + k * 4;
                to[at..at + 4].copy_from_slice(&(float(&self.vertices, at) + w).to_le_bytes());
            }
        }
        unsafe { context.Unmap(copy, 0) };
        self.leans = true;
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
    /// The renderer's device context, its bound instance stream and its
    /// Present count.
    const CONTEXT: usize = 0x1cd8;
    const STREAM: usize = 0x648f0;
    const PRESENTS: usize = 0x644fc;

    let stream = unsafe { read::<usize>(r + STREAM) };
    if stream == 0 || stream != grass_shadows::identity_buffer() || !REACTS.on() {
        return Ok(None);
    }
    let [indices, primitive, stride, offset] = unsafe { read::<[u32; 4]>(payload) };
    let [ib, vb] = unsafe { read::<[usize; 2]>(payload + 0x10) }.map(|b| b as *mut c_void);
    let raw = unsafe { read::<usize>(r + CONTEXT) } as *mut c_void;
    let (Some(context), Some(vb), Some(ib)) = (unsafe { (ID3D11DeviceContext1::from_raw_borrowed(&raw), ID3D11Buffer::from_raw_borrowed(&vb), ID3D11Buffer::from_raw_borrowed(&ib)) }) else {
        return Ok(None);
    };
    if primitive & 0xff != 0 || stride as usize != STRIDE || offset != 0 || indices < 3 {
        return Ok(None);
    }
    let now = unsafe { read::<u32>(r + PRESENTS) };
    MESHES.with(|meshes| {
        let meshes = &mut *meshes.borrow_mut();
        if meshes.copied.0 != now {
            meshes.copied = (now, 0);
            let mut found = FOUND.try_lock().ok().and_then(|mut found| found.take());
            let field = lock(&FIELD);
            let Some(field) = field.as_ref() else { return Ok(None) };
            for (key, (state, _)) in &mut meshes.known {
                if let State::Read(plants) = state {
                    if let Some(found) = &mut found {
                        plants.layout = found.remove(key);
                    }
                    plants.pose(context, field)?;
                }
            }
        }
        let surveyor = meshes.surveyor.get_or_insert_with(|| {
            let (tell, news) = channel();
            std::thread::spawn(move || survey(&news));
            tell
        });
        let (mut key, mut size) = (0u32, 4u32);
        let tagged = unsafe { vb.GetPrivateData(&TAG, &mut size, Some((&raw mut key).cast())) }.is_ok();
        let Some((state, seen)) = meshes.known.get_mut(&key).filter(|_| tagged) else {
            if meshes.copied.1 < PER_FRAME {
                meshes.copied.1 += 1;
                key = meshes.next;
                meshes.next += 1;
                unsafe { vb.SetPrivateData(&TAG, 4, Some((&raw const key).cast())) }?;
                meshes.known.retain(|&key, (_, seen)| {
                    let kept = now.wrapping_sub(*seen) < KEEP;
                    if !kept {
                        let _ = surveyor.send(News::Gone(key));
                    }
                    kept
                });
                meshes.known.insert(key, (State::Still, now));
                if let Some(copies) = copies(context, vb, ib, indices)? {
                    meshes.known.insert(key, (State::Copied(copies), now));
                }
            }
            return Ok(None);
        };
        *seen = now;
        if let State::Copied(copies) = state {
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
            let _ = surveyor.send(News::Mesh(key, vertices.clone(), indices, world));
            *state = State::Read(Plants { vertices, layout: None, copy: None, leans: false });
        }
        let State::Read(Plants { copy: Some(copy), leans: true, .. }) = state else { return Ok(None) };
        Ok(Some(copy.as_raw() as usize))
    })
}

/// Draws a map mesh's plants leaned by the field: `RBX` the renderer, `RSI`
/// the draw's payload, `R9` where the vertex buffer to bind is.
fn draw(ctx: &mut Context) {
    #[cfg(feature = "dev-keys")]
    let started = std::time::Instant::now();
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
    }
}

/// Leans the plants that are part of a map's meshes: tall grass, flowers,
/// ferns and low bushes.
///
/// # How it was found
///
/// Besides the `GROUPOBJ` clumps, a map's own model holds plants: nodes of
/// render type 45, such as `o100a01_alpha` and `o100o60_alpha` of the
/// Nameless Coast, drawn with the grass shaders `45_vv` and, in the shadow
/// pass, `shdg_vv`. A node is hundreds of plants in one vertex buffer, 88
/// bytes a vertex (the position at +0, the four sway weights at +64), and
/// has no placement of its own: the one-instance `g_IdentityInstanceVB` is
/// bound for it. The same render type draws the trees' canopies.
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
/// vertices have no sway weight; a canopy's pieces are 3 to 40 m tall and wide;
/// a flower's head is a piece of its own, all of it with weight, at the top of
/// its stem's; a big plant's upper tufts, and some flowers' heads, are pieces
/// without weight at their own base, which is on the stem; and ivy has its
/// weightless end at the top.
///
/// # Why it works
///
/// The first time such a mesh is drawn, its vertices, indices and world matrix
/// are copied for the CPU, and a thread splits all of the meshes together into
/// those pieces, as a node's cut into vertex buffers runs through tufts and
/// flowers: a piece whose base lies on another one is carried by it, a flower's
/// head goes with the stem it touches or else the nearest, and a plant that
/// carries a tree's piece is the tree's. Each plant has a foot, and each vertex
/// a height above the ground under it, taken as the lowest of the cones that
/// rise from the standing piece's vertices, the same for all the plant's
/// pieces, so what is joined stays joined and the uphill end of a tuft on a
/// slope stays rooted. While the field is in motion at a plant, the mesh is
/// drawn from a copy, and all the copies are written at the frame's first such
/// draw, with the plants' vertices moved as the clumps' placements move theirs:
/// sideways by the lean times the height, and down to keep the blade's length.
/// Both passes bind the same copy, so the shadow in the shadow map leans too. A
/// mesh with nothing leaning is drawn from the game's own buffer. A piece whose
/// foot is over [`FOOT`] from the height of what moved the grass, as a crown's
/// is over the head of who walks beneath, stays as it is. The key each buffer
/// is tagged with goes with the buffer, so one the game makes at a freed one's
/// address is read anew. The traced scene takes the payload's buffer, and holds
/// these plants upright.
pub(super) fn react(module: &ModuleInfo) -> bool {
    const DRAW_SIG: &str = "4C 8D 4E 18    48 89 54 24 20    33 D2    4C 8B 11    44 8D 42 01";
    grass_shadows::find_identity(module) && inject_hook(module, &SignatureHook { tag: "grass sway (map plants)", signature: DRAW_SIG, offset: 9 }, draw)
}
