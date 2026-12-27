//! The map meshes with plants that lean, in the traced scene: while any
//! plant of a mesh leans, the mesh is placed by a second bottom level, of
//! its vertices where the frame draws them.
//!
//! # How it was found
//!
//! A mesh's own bottom level is built once, from the game's vertices, where
//! its plants stand upright. The map's 22,873 meshes of the grass shaders
//! hold 34 vertices at the median and 1466 at the 99th percentile, 11,425 at
//! most, and those within 5 m of a spot 2438 triangles together at the 90th
//! percentile, so a whole mesh is little to follow.
//!
//! # Why it works
//!
//! The second bottom level has the mesh's triangles in the mesh's order, so
//! the mesh's record, whose kept vertices give a hit its texture coordinates
//! and alpha, holds for both, and an instance goes from one to the other by
//! its reference alone: the mesh is in every scene once. It is built when a
//! plant starts to lean and updated in place each frame after, which keeps
//! its tree's shape; the plants swing about the pose it was built at, so the
//! shape goes on fitting. The frame's commands write it before they build the
//! top level and after the passes that trace the last scene. When the mesh is
//! at rest again it is placed by its own bottom level, where its plants then
//! are, and the second goes.

use std::collections::HashMap;
use std::ops::Range;
use std::time::{Duration, Instant};
#[cfg(feature = "autotest")]
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

use ash::vk;

use super::super::gpu::{Res, bytes, err};
use super::capture::MeshKey;
use super::skin::{Grown, build_info, grow};
use super::tracer::{Block, Dead, Mesh, log_starved, room};
use crate::fixes::grass_sway::plants::{self, Leaning};

/// For the test harness: leaves every mesh placed by its own bottom level.
#[cfg(feature = "autotest")]
pub static TEST_UPRIGHT: AtomicBool = AtomicBool::new(false);
/// For the test harness, since it last read them: the traced frames with a
/// leaning mesh, their meshes, triangles and vertices, the meshes built, not
/// updated, the most triangles in a frame, the bytes its bottom levels held
/// then, the nanoseconds spent laying them out, and the leaning meshes the
/// traced scene does not hold or keeps no indices of.
#[cfg(feature = "autotest")]
pub static TALLY: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];

/// A leaning mesh's bottom level.
struct Lean {
    structure: vk::AccelerationStructureKHR,
    address: vk::DeviceAddress,
    /// Its place in the blocks of the meshes' bottom levels.
    block: usize,
    range: Range<u64>,
    built: bool,
    /// Where its build reads the mesh's indices and the frame's positions of
    /// its vertices, and how many of each.
    indices: vk::DeviceAddress,
    positions: vk::DeviceAddress,
    counts: [u32; 2],
    /// Where its build's scratch is, and the bytes a build and an update take.
    scratch: vk::DeviceAddress,
    scratch_sizes: [u64; 2],
}

/// The meshes that lean this frame, and the buffers their builds use.
#[derive(Default)]
pub(super) struct Leans {
    meshes: HashMap<MeshKey, Lean>,
    /// The frame's positions, written by the host.
    positions: Option<Grown>,
    scratch: Option<Grown>,
    /// When the GPU last refused it memory; it asks again a second later.
    starved: Option<Instant>,
}

impl Lean {
    fn geometry(&self) -> vk::AccelerationStructureGeometryKHR<'static> {
        let triangles = vk::AccelerationStructureGeometryTrianglesDataKHR::default()
            .vertex_format(vk::Format::R32G32B32_SFLOAT)
            .vertex_data(vk::DeviceOrHostAddressConstKHR { device_address: self.positions })
            .vertex_stride(12)
            .max_vertex(self.counts[1].saturating_sub(1))
            .index_type(vk::IndexType::UINT32)
            .index_data(vk::DeviceOrHostAddressConstKHR { device_address: self.indices });
        vk::AccelerationStructureGeometryKHR::default()
            .geometry_type(vk::GeometryTypeKHR::TRIANGLES)
            .geometry(vk::AccelerationStructureGeometryDataKHR { triangles })
            .flags(vk::GeometryFlagsKHR::OPAQUE)
    }

    /// Makes the bottom level, not yet built, in one of `blocks`.
    fn make(&mut self, d: &ash::Device, accel: &ash::khr::acceleration_structure::Device, memory: &vk::PhysicalDeviceMemoryProperties, blocks: &mut Vec<Block>) -> Res<()> {
        let geometry = [self.geometry()];
        let mut sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
        unsafe { accel.get_acceleration_structure_build_sizes(vk::AccelerationStructureBuildTypeKHR::DEVICE, &build_info(&geometry), &[self.counts[0] / 3], &mut sizes) };
        let size = sizes.acceleration_structure_size;
        let (block, range) = room(blocks, d, memory, size, vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR, 64 << 20, true)?;
        let info = vk::AccelerationStructureCreateInfoKHR::default()
            .buffer(blocks[block].buffer.buffer)
            .offset(range.start)
            .size(size)
            .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL);
        self.structure = match unsafe { accel.create_acceleration_structure(&info, None) } {
            Ok(structure) => structure,
            Err(e) => {
                blocks[block].free.free_range(range);
                return Err(err("create a leaning bottom level")(e));
            }
        };
        self.address = unsafe {
            accel.get_acceleration_structure_device_address(&vk::AccelerationStructureDeviceAddressInfoKHR::default().acceleration_structure(self.structure))
        };
        (self.block, self.range) = (block, range);
        self.scratch_sizes = [sizes.build_scratch_size, sizes.update_scratch_size];
        Ok(())
    }

    /// Its bottom level as the tracer destroys one, at the next traced frame.
    fn dead(self) -> Dead {
        (self.structure, self.block, self.range, None)
    }
}

impl Leans {
    /// Takes the frame's leaning meshes that `meshes` holds, and writes where
    /// their vertices are; the bottom levels of those at rest go to `dead`.
    /// The GPU must be done with the last frame.
    pub(super) fn prepare(
        &mut self,
        d: &ash::Device,
        accel: &ash::khr::acceleration_structure::Device,
        memory: &vk::PhysicalDeviceMemoryProperties,
        meshes: &HashMap<MeshKey, Mesh>,
        blocks: &mut Vec<Block>,
        dead: &mut Vec<Dead>,
    ) {
        #[cfg(feature = "autotest")]
        let started = std::time::Instant::now();
        let mut last = std::mem::take(&mut self.meshes);
        // By its tag: a freed buffer's address can pass to another mesh's.
        let leaning = plants::leaning_now();
        #[cfg(feature = "autotest")]
        let all = leaning.len();
        let now: Vec<(Leaning, vk::DeviceAddress)> = leaning
            .into_iter()
            .filter_map(|leaning| {
                let mesh = meshes.get(&leaning.mesh).filter(|mesh| plants::key(&mesh.buffers[0]) == Some(leaning.key))?;
                let indices = mesh.copy.as_ref()?.3;
                Some((leaning, indices))
            })
            .collect();
        #[cfg(feature = "autotest")]
        TALLY[8].fetch_add((all - now.len()) as u64, Relaxed);
        #[cfg(feature = "autotest")]
        let now = if TEST_UPRIGHT.load(Relaxed) { Vec::new() } else { now };
        if !now.is_empty()
            && self.starved.is_none_or(|at| at.elapsed() >= Duration::from_secs(1))
            && let Err(e) = self.lay_out(d, accel, memory, blocks, &mut last, now)
        {
            log_starved(&e);
            self.starved = Some(Instant::now());
            last.extend(self.meshes.drain());
        }
        dead.extend(last.into_values().map(Lean::dead));
        #[cfg(feature = "autotest")]
        if !self.meshes.is_empty() {
            let sum = |of: fn(&Lean) -> u64| self.meshes.values().map(of).sum::<u64>();
            let triangles = sum(|lean| u64::from(lean.counts[0] / 3));
            let sums = [1, sum(|_| 1), triangles, sum(|lean| u64::from(lean.counts[1])), sum(|lean| u64::from(!lean.built))];
            TALLY.iter().zip(sums).for_each(|(tally, n)| _ = tally.fetch_add(n, Relaxed));
            if TALLY[5].fetch_max(triangles, Relaxed) < triangles {
                TALLY[6].store(sum(|lean| lean.range.end - lean.range.start), Relaxed);
            }
            TALLY[7].fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
        }
    }

    fn lay_out(
        &mut self,
        d: &ash::Device,
        accel: &ash::khr::acceleration_structure::Device,
        memory: &vk::PhysicalDeviceMemoryProperties,
        blocks: &mut Vec<Block>,
        last: &mut HashMap<MeshKey, Lean>,
        now: Vec<(Leaning, vk::DeviceAddress)>,
    ) -> Res<()> {
        type U = vk::BufferUsageFlags;
        let size = now.iter().map(|(leaning, _)| size_of_val(&leaning.positions[..]) as u64).sum();
        grow(d, memory, &mut self.positions, size, U::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR, true)?;
        let Some(positions) = &self.positions else { return Ok(()) };
        let (mut at, mut scratch) = (0, 0);
        for (leaning, indices) in now {
            let bytes = bytes(&leaning.positions);
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), (positions.buffer.mapped + at) as *mut u8, bytes.len()) };
            let mut lean = match last.remove(&leaning.mesh) {
                Some(lean) => lean,
                None => {
                    let counts = [leaning.mesh.2, leaning.positions.len() as u32];
                    let mut lean = Lean { structure: vk::AccelerationStructureKHR::null(), address: 0, block: 0, range: 0..0, built: false, indices: 0, positions: 0, counts, scratch: 0, scratch_sizes: [0; 2] };
                    lean.make(d, accel, memory, blocks)?;
                    lean
                }
            };
            (lean.indices, lean.positions) = (indices, positions.buffer.address + at as u64);
            lean.scratch = scratch;
            scratch = (scratch + lean.scratch_sizes[usize::from(lean.built)]).next_multiple_of(256);
            at += bytes.len();
            self.meshes.insert(leaning.mesh, lean);
        }
        grow(d, memory, &mut self.scratch, scratch + 256, U::STORAGE_BUFFER, false)?;
        let base = self.scratch.as_ref().map_or(0, |scratch| scratch.buffer.address.next_multiple_of(256));
        self.meshes.values_mut().for_each(|lean| lean.scratch += base);
        Ok(())
    }

    /// The bottom level the mesh `key` is placed by while it leans.
    pub(super) fn of(&self, key: &MeshKey) -> Option<vk::DeviceAddress> {
        self.meshes.get(key).map(|lean| lean.address)
    }

    /// Records the frame's builds and updates. The meshes' kept indices are
    /// written before, and the top level's build waits for them.
    pub(super) fn record(&mut self, accel: &ash::khr::acceleration_structure::Device, cmd: vk::CommandBuffer, barrier: &dyn Fn(vk::PipelineStageFlags, vk::PipelineStageFlags)) {
        if self.meshes.is_empty() {
            return;
        }
        type Mode = vk::BuildAccelerationStructureModeKHR;
        barrier(vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::ACCELERATION_STRUCTURE_BUILD_KHR);
        let geometries: Vec<_> = self.meshes.values().map(|lean| [lean.geometry()]).collect();
        let infos: Vec<_> = self
            .meshes
            .values()
            .zip(&geometries)
            .map(|(lean, geometry)| {
                let info = build_info(geometry).dst_acceleration_structure(lean.structure).scratch_data(vk::DeviceOrHostAddressKHR { device_address: lean.scratch });
                if lean.built { info.mode(Mode::UPDATE).src_acceleration_structure(lean.structure) } else { info }
            })
            .collect();
        let ranges: Vec<_> = self.meshes.values().map(|lean| [vk::AccelerationStructureBuildRangeInfoKHR::default().primitive_count(lean.counts[0] / 3)]).collect();
        let ranges: Vec<&[_]> = ranges.iter().map(|r| &r[..]).collect();
        unsafe { accel.cmd_build_acceleration_structures(cmd, &infos, &ranges) };
        self.meshes.values_mut().for_each(|lean| lean.built = true);
    }

    /// Frees all but the blocks; the GPU must be done with it.
    pub(super) unsafe fn destroy(self, d: &ash::Device, accel: &ash::khr::acceleration_structure::Device) {
        for lean in self.meshes.values() {
            unsafe { accel.destroy_acceleration_structure(lean.structure, None) };
        }
        for grown in [self.positions, self.scratch].into_iter().flatten() {
            unsafe { grown.buffer.destroy(d) };
        }
    }
}
