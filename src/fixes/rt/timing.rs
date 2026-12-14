//! GPU and CPU time of the tracer's frame, always on while it runs.
//!
//! The tracer's frame command buffer writes Vulkan timestamps at the start
//! and after each part: the cut-out texture measure, the bottom-level builds
//! (with their input copies), the top-level build, the trace (the occlusion,
//! or the debug view of builds with developer keys), the filter and the
//! composite (with the blit over the target). The colour copy before HBAO+,
//! when the debug switch on Delete keeps HBAO+, has two of its own. Each
//! timestamp waits for all earlier work on the queue (`BOTTOM_OF_PIPE`), and
//! the parts are separated by barriers, so the difference of two neighbours
//! is the part between them. The tracer waits for its frame's fence before
//! recording the next one, so the results are read then, without waiting.
//!
//! Every 5 s the means are logged as one `rt gpu:` line, with the CPU time
//! `around_hbao` spends on the tracer's build, record and submit. Two shares
//! of that CPU time are waits. The fence wait is the GPU still running the
//! frame before. The DXVK hand-over is `FlushRenderingCommands` waiting for
//! DXVK's CS thread to run all recorded D3D11 work and `LockSubmissionQueue`
//! waiting for its submission thread to drain.
//!
//! The line's `frame sum` adds the parts of the frame command buffer only.
//! The water passes stamp their own command buffers, read once their fences
//! are, and follow the sum as their mean per pass. The shadow mask pass is
//! not in the line: it logs its own `rt shadow gpu:` line. The line's `cpu`
//! leaves out the CPU time of those two passes' submits and of the draw
//! hooks' capture.

use std::time::{Duration, Instant};

use ash::vk;

use crate::utils::{log, log_warn};

/// The frame command buffer's timestamps: start, then one after each part.
const PARTS: [&str; 6] = ["measure", "blas", "tlas", "ao", "filter", "composite"];
const FRAME_STAMPS: u32 = PARTS.len() as u32 + 1;
/// The colour copy's start and end.
pub const SAVE_START: u32 = FRAME_STAMPS;
pub const SAVE_END: u32 = FRAME_STAMPS + 1;
// The frame's stamps after each part, by the part they end.
pub const MEASURE: u32 = 1;
pub const BLAS: u32 = 2;
pub const TLAS: u32 = 3;
pub const AO: u32 = 4;
pub const FILTER: u32 = 5;
pub const COMPOSITE: u32 = 6;

/// For the test harness: the current summary window's mean water pass in ms,
/// as f32 bits.
#[cfg(feature = "autotest")]
pub static LAST_WATER_MS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

const SUMMARY: Duration = Duration::from_secs(5);
/// A gap between read frames longer than this means the passes were off: what
/// was summed before it is dropped, so a summary holds only one run.
const GAP: Duration = Duration::from_secs(1);

/// For the test harness: the current summary window's means in ms, as f32
/// bits: the parts, the colour copy, the CPU time, its DXVK hand-over and
/// its fence wait.
#[cfg(feature = "autotest")]
pub static LAST_MS: [std::sync::atomic::AtomicU32; PARTS.len() + 4] = [const { std::sync::atomic::AtomicU32::new(0) }; PARTS.len() + 4];

pub struct Timing {
    pool: vk::QueryPool,
    /// Milliseconds per tick, and the mask of a timestamp's valid bits.
    tick_ms: f64,
    mask: u64,
    /// Whether the colour copy wrote its timestamps since the last read.
    saved: bool,
    /// Sums over the window: the parts, the colour copy, the CPU time, its
    /// DXVK hand-over, its fence wait.
    sums: [f64; PARTS.len() + 4],
    frames: u32,
    saves: u32,
    cpu_frames: u32,
    /// The water passes' GPU time over the window, and how many.
    water_ms: f64,
    water_passes: u32,
    since: Instant,
    last: Instant,
}

impl Timing {
    /// The timestamps, or None (logged) when the queue family has none. Logs
    /// the GPU's name once.
    pub fn new(instance: &ash::Instance, d: &ash::Device, physical_device: vk::PhysicalDevice, queue_family: u32) -> Option<Self> {
        let properties = unsafe { instance.get_physical_device_properties(physical_device) };
        let families = unsafe { instance.get_physical_device_queue_family_properties(physical_device) };
        let bits = families.get(queue_family as usize).map_or(0, |f| f.timestamp_valid_bits);
        let name = properties.device_name_as_c_str().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        let period = properties.limits.timestamp_period;
        log(&format!(
            "rt gpu: device {name}, queue family {queue_family} with {bits} timestamp bits, {period} ns per tick (compute and graphics: {})",
            properties.limits.timestamp_compute_and_graphics != 0
        ));
        if bits == 0 {
            log_warn("rt gpu: the queue has no timestamps, the passes go untimed");
            return None;
        }
        let info = vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(SAVE_END + 1);
        let pool = match unsafe { d.create_query_pool(&info, None) } {
            Ok(pool) => pool,
            Err(e) => {
                log_warn(&format!("rt gpu: no timestamp query pool ({e:?}), the passes go untimed"));
                return None;
            }
        };
        let now = Instant::now();
        Some(Timing {
            pool,
            tick_ms: f64::from(period) / 1e6,
            mask: if bits >= 64 { u64::MAX } else { (1 << bits) - 1 },
            saved: false,
            sums: Default::default(),
            frames: 0,
            saves: 0,
            cpu_frames: 0,
            water_ms: 0.0,
            water_passes: 0,
            since: now,
            last: now,
        })
    }

    /// Starts the frame command buffer's timestamps.
    pub fn begin_frame(&self, d: &ash::Device, cmd: vk::CommandBuffer) {
        unsafe { d.cmd_reset_query_pool(cmd, self.pool, 0, FRAME_STAMPS) };
        self.stamp(d, cmd, 0);
    }

    /// Starts the colour copy's timestamps.
    pub fn begin_save(&mut self, d: &ash::Device, cmd: vk::CommandBuffer) {
        unsafe { d.cmd_reset_query_pool(cmd, self.pool, SAVE_START, 2) };
        self.stamp(d, cmd, SAVE_START);
        self.saved = true;
    }

    /// A timestamp once all earlier work is done.
    pub fn stamp(&self, d: &ash::Device, cmd: vk::CommandBuffer, query: u32) {
        unsafe { d.cmd_write_timestamp(cmd, vk::PipelineStageFlags::BOTTOM_OF_PIPE, self.pool, query) };
    }

    /// Adds the CPU time of one traced frame.
    pub fn cpu(&mut self, time: Duration) {
        self.sums[PARTS.len() + 1] += time.as_secs_f64() * 1e3;
        self.cpu_frames += 1;
    }

    /// Adds the CPU time of one hand-over to DXVK: its flush, the queue lock
    /// and the submit.
    pub fn sync(&mut self, time: Duration) {
        self.sums[PARTS.len() + 2] += time.as_secs_f64() * 1e3;
    }

    /// Adds the CPU time of one wait for the last frame's fence.
    pub fn wait(&mut self, time: Duration) {
        self.sums[PARTS.len() + 3] += time.as_secs_f64() * 1e3;
    }

    /// Adds one water pass, from its start and end timestamps.
    pub fn water(&mut self, from: u64, to: u64) {
        self.water_ms += self.ms(from, to);
        self.water_passes += 1;
        #[cfg(feature = "autotest")]
        LAST_WATER_MS.store(((self.water_ms / f64::from(self.water_passes)) as f32).to_bits(), std::sync::atomic::Ordering::Relaxed);
    }

    fn ms(&self, from: u64, to: u64) -> f64 {
        ticks(from, to, self.mask) as f64 * self.tick_ms
    }

    /// Reads the finished frame's timestamps, once its fence is signalled, and
    /// logs the summary every 5 s.
    pub fn read(&mut self, d: &ash::Device) {
        let now = Instant::now();
        if now - self.last > GAP {
            self.sums = Default::default();
            (self.frames, self.saves, self.cpu_frames, self.since) = (0, 0, 0, now);
            (self.water_ms, self.water_passes) = (0.0, 0);
        }
        self.last = now;
        let mut stamps = [0u64; FRAME_STAMPS as usize];
        if unsafe { d.get_query_pool_results(self.pool, 0, &mut stamps, vk::QueryResultFlags::TYPE_64) }.is_ok() {
            for (i, pair) in stamps.windows(2).enumerate() {
                self.sums[i] += self.ms(pair[0], pair[1]);
            }
            self.frames += 1;
        }
        let mut save = [0u64; 2];
        if std::mem::take(&mut self.saved)
            && unsafe { d.get_query_pool_results(self.pool, SAVE_START, &mut save, vk::QueryResultFlags::TYPE_64) }.is_ok()
        {
            self.sums[PARTS.len()] += self.ms(save[0], save[1]);
            self.saves += 1;
        }
        // The parts are per frame read, the colour copy per copy, the CPU times per frame traced.
        let mean = |i: usize| {
            let n = if i < PARTS.len() { self.frames } else if i == PARTS.len() { self.saves } else { self.cpu_frames };
            if n == 0 { 0.0 } else { self.sums[i] / f64::from(n) }
        };
        #[cfg(feature = "autotest")]
        for (i, out) in LAST_MS.iter().enumerate() {
            out.store((mean(i) as f32).to_bits(), std::sync::atomic::Ordering::Relaxed);
        }
        if now - self.since < SUMMARY || self.frames == 0 {
            return;
        }
        let parts: Vec<_> = PARTS.iter().enumerate().map(|(i, name)| format!("{name} {:.3}", mean(i))).collect();
        let sum: f64 = (0..PARTS.len()).map(mean).sum();
        let save = if self.saves == 0 { String::new() } else { format!(", HBAO+ colour save {:.3} ms ({} frames)", mean(PARTS.len()), self.saves) };
        let water = if self.water_passes == 0 {
            String::new()
        } else {
            format!("; water {:.3} ms per pass ({} passes)", self.water_ms / f64::from(self.water_passes), self.water_passes)
        };
        log(&format!(
            "rt gpu: {} ms ({} frames), frame sum {sum:.3} ms{save}{water}; cpu {:.3} ms per frame, of which GPU wait {:.3}, DXVK sync {:.3} ms ({} frames)",
            parts.join(", "),
            self.frames,
            mean(PARTS.len() + 1),
            mean(PARTS.len() + 3),
            mean(PARTS.len() + 2),
            self.cpu_frames
        ));
        self.sums = Default::default();
        (self.frames, self.saves, self.cpu_frames, self.since) = (0, 0, 0, now);
        (self.water_ms, self.water_passes) = (0.0, 0);
    }
}

/// The ticks from `from` to `to`, of timestamps with `mask`'s bits valid,
/// across one wrap of the counter.
fn ticks(from: u64, to: u64, mask: u64) -> u64 {
    to.wrapping_sub(from) & mask
}

#[cfg(test)]
mod tests {
    #[test]
    fn ticks_across_a_wrap() {
        let mask = (1u64 << 36) - 1;
        assert_eq!(super::ticks(100, 250, mask), 150);
        assert_eq!(super::ticks(mask - 9, 20, mask), 30);
        assert_eq!(super::ticks(u64::MAX - 1, 3, u64::MAX), 5);
    }
}
