//! A frame profiler behind a development key: where each drawn frame spends
//! its time on the main thread and on the GPU.

mod gpu;

use std::cell::RefCell;
use std::ffi::{CStr, c_void};
use std::fmt;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

use windows::Win32::Foundation::HMODULE;
use windows::Win32::Graphics::Direct3D11::{ID3D11Device, ID3D11DeviceContext};
use windows::Win32::Graphics::Dxgi::{IDXGIDevice1, IDXGISwapChain};
use windows::Win32::System::LibraryLoader::GetModuleFileNameW;
use windows::Win32::System::Performance::{QueryPerformanceCounter, QueryPerformanceFrequency};
use windows::Win32::System::ProcessStatus::K32EnumProcessModules;
use windows::Win32::System::Threading::GetCurrentProcess;
use windows::Win32::UI::Input::KeyboardAndMouse::VK_F11;
use windows::core::Interface;

use crate::fixes::window::{dev_key, game_in_front};
use crate::utils::{ModuleInfo, SignatureHook, detour_at, find, hook_at, log, log_error, read, readable, write_code};

// The renderer R, CGlobal+0x10, and its fields.
const RENDERER: usize = 0x10;
const DEVICE: usize = 0x1cc0; // ID3D11Device*
const CONTEXT: usize = 0x1cc8; // the immediate ID3D11DeviceContext*
const CUE_WRITE: usize = 0x64318; // u32, cue 0's write index
const CUE_READ: usize = 0x64320; // u32, cue 0's read index
const CUE_RING: u32 = 64000;
const TARGET_RIGHT: usize = 0x647e4; // i32, the pending target's width - 1
const TARGET_BOTTOM: usize = 0x647e8; // i32, its height - 1
/// The frame timer's one-shot target, f64 Hz, which replaces the call's.
const LIMITER_OVERRIDE: usize = 0x208;

// Main-thread buckets: each gets the time not spent in a bucket nested in it.
const OTHER: usize = 0;
const STEP: usize = 1;
const RECORD_3D: usize = 2;
const RECORD_2D: usize = 3;
const HAND_OFF: usize = 4;
const REPLAY: usize = 5;
const FLUSH: usize = 6;
const PRESENT: usize = 7;
const SPIN: usize = 8;
const PROFILER: usize = 9;
const BUCKETS: usize = 10;
// A frame's row: the buckets in ms, then these columns.
const FRAME: usize = BUCKETS;
const WAIT: usize = BUCKETS + 1;
const GAME: usize = BUCKETS + 2;
const D3D: usize = BUCKETS + 3;
const STEPS: usize = BUCKETS + 4;
const ENTRIES: usize = BUCKETS + 5;
const PASSES: usize = BUCKETS + 6;
const ROW: usize = BUCKETS + 7;

// GPU buckets; a GPU row is the frame in ms, then these.
const UNLABELLED: u8 = 0;
const SHADOW: u8 = 1;
const MAIN_3D: u8 = 2;
const HBAO: u8 = 3;
const POST: u8 = 4;
const TWO_D: u8 = 5;
const GPU_ROW: usize = 7;

// Label slots 0 and 1 are fixed; the game's labels follow.
const NO_LABEL: u8 = 0;
const HBAO_LABEL: u8 = 1;
const MAX_LABELS: usize = 64;
const END: u8 = u8::MAX;
const MAX_MARKERS: usize = 512;
/// Frames kept per summary: 5 s at up to 1600 FPS.
const MAX_ROWS: usize = 8192;
const SUMMARY_MS: f32 = 5000.0;

type Fn4 = unsafe extern "system" fn(usize, usize, usize, usize) -> usize;
type LimiterFn = unsafe extern "system" fn(usize, f64);
type LockFn = unsafe extern "system" fn(usize);

// The detoured functions, by their index in ORIGINALS.
const RUN_FRAME_FN: usize = 0;
const DRAW_3D_FN: usize = 1;
const CLOSE_FN: usize = 2;
const EXECUTE_FN: usize = 3;
const PENDING_BIND_FN: usize = 4;
const FLUSH_FN: usize = 5;
const STEP_FN: usize = 6;
const POST_FN: usize = 7;
const DETOURS: usize = 8;

static ORIGINALS: [OnceLock<Fn4>; DETOURS] = [const { OnceLock::new() }; DETOURS];
static LIMITER: OnceLock<LimiterFn> = OnceLock::new();
/// `FUN_1400274a0(R)` and `FUN_14002f700(R)`: enter and leave the context lock R+0x1e98.
static CONTEXT_LOCK: OnceLock<(LockFn, LockFn)> = OnceLock::new();
static TICKS_PER_MS: OnceLock<f64> = OnceLock::new();

/// F11's state. Each hook reads it first and does nothing else while it is off.
static ON: AtomicBool = AtomicBool::new(false);
static KEY_DOWN: AtomicBool = AtomicBool::new(false);
static MODULES_LOGGED: AtomicBool = AtomicBool::new(false);

thread_local! {
    /// The profiler, on the main thread only: F11 creates it there, so a hook
    /// on any other thread finds none. Leaked, so its queries are never
    /// released after the game's device.
    static INSTANCE: RefCell<Option<&'static mut Profiler>> = const { RefCell::new(None) };
}

/// Runs `f` on this thread's profiler; `None` on a thread without one.
fn with<T>(f: impl FnOnce(&mut Profiler) -> T) -> Option<T> {
    INSTANCE
        .try_with(|cell| {
            let mut profiler = cell.try_borrow_mut().ok()?;
            profiler.as_deref_mut().map(f)
        })
        .ok()
        .flatten()
}

fn original(hook: usize) -> Fn4 {
    *ORIGINALS[hook].get().expect("profile: detour called before its install finished")
}

fn now() -> i64 {
    let mut ticks = 0;
    let _ = unsafe { QueryPerformanceCounter(&mut ticks) };
    ticks
}

fn ms(ticks: i64) -> f32 {
    (ticks as f64 / TICKS_PER_MS.get().copied().unwrap_or(1.0)) as f32
}

/// The interface behind a raw COM pointer the game holds.
fn com<T: Interface>(raw: &*mut c_void) -> Option<&T> {
    unsafe { T::from_raw_borrowed(raw) }
}

/// Holds the game's context lock R+0x1e98 (recursive) while it lives.
struct ContextLock(usize);

impl ContextLock {
    fn new(renderer: usize) -> Option<Self> {
        let (lock, _) = CONTEXT_LOCK.get()?;
        unsafe { lock(renderer) };
        Some(Self(renderer))
    }
}

impl Drop for ContextLock {
    fn drop(&mut self) {
        if let Some((_, unlock)) = CONTEXT_LOCK.get() {
            unsafe { unlock(self.0) };
        }
    }
}

/// Mean, 99th percentile (nearest rank) and maximum of some values.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Summary {
    mean: f32,
    p99: f32,
    max: f32,
}

impl fmt::Display for Summary {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{:.2}/{:.2}", self.mean, self.p99)
    }
}

/// Summarises `values`, which it reorders; all zero when empty.
fn summary(values: &mut [f32]) -> Summary {
    if values.is_empty() {
        return Summary::default();
    }
    let mean = values.iter().map(|&v| f64::from(v)).sum::<f64>() / values.len() as f64;
    let max = values.iter().copied().fold(f32::MIN, f32::max);
    let rank = (values.len() * 99).div_ceil(100) - 1;
    let (_, p99, _) = values.select_nth_unstable_by(rank, f32::total_cmp);
    Summary { mean: mean as f32, p99: *p99, max }
}

/// Summarises column `col` of the rows `keep` accepts, through `scratch`.
fn stat<const N: usize>(rows: &[[f32; N]], scratch: &mut Vec<f32>, col: usize, keep: impl Fn(&[f32; N]) -> bool) -> Summary {
    scratch.clear();
    scratch.extend(rows.iter().filter(|row| keep(row)).map(|row| row[col]));
    summary(scratch)
}

/// What sets the frame time over a period, from the means: `cap` while the
/// frames hold the limiter's period; otherwise `gpu` if the GPU's frame is at
/// least the main thread's busy time, else that thread's larger share:
/// `cpu-main` (game code and recording) or `cpu-render` (D3D11 submission).
fn verdict(frame: f32, limit_period: f32, game: f32, d3d: f32, gpu: Option<f32>) -> &'static str {
    if frame <= limit_period * 1.02 {
        "cap"
    } else if gpu.is_some_and(|gpu| gpu >= game + d3d) {
        "gpu"
    } else if game >= d3d {
        "cpu-main"
    } else {
        "cpu-render"
    }
}

/// The GPU bucket of a game pass label.
fn bucket_of(name: &[u8]) -> u8 {
    match name {
        b"RENDER_SHADOWMAP" => SHADOW,
        b"DRAW_GAME2D" | b"DRAW_OTHER2D" | b"DRAW_MINIMAP" => TWO_D,
        b"DRAWDEPTH_2_LINEARZ" | b"DRAWSSAOBUF" | b"DRAWSSAO" | b"DRAWVOLBUF" | b"DRAWVOLUME" | b"DRAWGRAD"
        | b"DRAW_GLARE" | b"DRAW_AA" | b"DRAW_BLUR&KAGERO" | b"COPY2FULLSCREEN" => POST,
        name if name.starts_with(b"DRAW_DOF") => POST,
        _ => MAIN_3D,
    }
}

/// Adds one GPU frame to the rows and the label totals: each span between two
/// timestamps goes to the tag of the timestamp it starts at.
fn add_gpu_frame(rows: &mut Vec<[f32; GPU_ROW]>, label_ms: &mut [f64; MAX_LABELS], ticks: &[u64], tags: &[gpu::Tag], hz: u64) {
    let (Some(first), Some(last)) = (ticks.first(), ticks.last()) else { return };
    if rows.len() == rows.capacity() {
        return;
    }
    let to_ms = |t: u64| (t as f64 * 1000.0 / hz as f64) as f32;
    let mut row = [0.0; GPU_ROW];
    row[0] = to_ms(last.saturating_sub(*first));
    for (pair, &(label, bucket)) in ticks.windows(2).zip(tags) {
        let span = to_ms(pair[1].saturating_sub(pair[0]));
        if let Some(cell) = row.get_mut(1 + usize::from(bucket)) {
            *cell += span;
        }
        if let Some(total) = label_ms.get_mut(usize::from(label)) {
            *total += f64::from(span);
        }
    }
    rows.push(row);
}

/// Exclusive time per bucket: the time between two transitions goes to the
/// bucket on top of the stack. The bottom entry is the frame function's own.
struct Clock {
    stack: [usize; 16],
    depth: usize,
    /// Entries past the stack's capacity, popped first.
    over: usize,
    mark: i64,
    ticks: [i64; BUCKETS],
}

impl Clock {
    const fn new() -> Self {
        Self { stack: [OTHER; 16], depth: 0, over: 0, mark: 0, ticks: [0; BUCKETS] }
    }

    fn start(&mut self, now: i64) {
        *self = Self::new();
        self.depth = 1;
        self.mark = now;
    }

    fn top(&self) -> usize {
        self.stack[self.depth.saturating_sub(1)]
    }

    fn charge(&mut self, now: i64) {
        if self.depth > 0 {
            self.ticks[self.top()] += now - self.mark;
        }
        self.mark = now;
    }

    fn enter(&mut self, bucket: usize, now: i64) {
        self.charge(now);
        if self.depth < self.stack.len() {
            self.stack[self.depth] = bucket;
            self.depth += 1;
        } else {
            self.over += 1;
        }
    }

    fn leave(&mut self, now: i64) {
        self.charge(now);
        if self.over > 0 {
            self.over -= 1;
        } else if self.depth > 1 {
            self.depth -= 1;
        }
    }

    /// Moves the time from now on to `bucket` without nesting.
    fn switch(&mut self, bucket: usize, now: i64) {
        self.charge(now);
        if self.depth > 0 {
            self.stack[self.depth - 1] = bucket;
        }
    }
}

/// The game's pass labels: slot 0 is "no label", slot 1 HBAO+.
struct Labels {
    ptrs: [usize; MAX_LABELS],
    buckets: [u8; MAX_LABELS],
    len: usize,
}

impl Labels {
    fn new() -> Self {
        let mut buckets = [MAIN_3D; MAX_LABELS];
        buckets[usize::from(NO_LABEL)] = UNLABELLED;
        buckets[usize::from(HBAO_LABEL)] = HBAO;
        Self { ptrs: [0; MAX_LABELS], buckets, len: 2 }
    }

    /// The slot of the label string at `ptr`, added on first sight.
    fn slot(&mut self, ptr: usize) -> u8 {
        if let Some(i) = self.ptrs[2..self.len].iter().position(|&p| p == ptr) {
            return (i + 2) as u8;
        }
        if self.len == MAX_LABELS || !readable(ptr, 1) {
            return NO_LABEL;
        }
        self.ptrs[self.len] = ptr;
        self.buckets[self.len] = bucket_of(self.name(self.len).as_bytes());
        self.len += 1;
        (self.len - 1) as u8
    }

    fn name(&self, slot: usize) -> &str {
        match slot {
            0 => "unlabelled",
            1 => "HBAO+",
            _ => unsafe { CStr::from_ptr(self.ptrs[slot] as *const _) }.to_str().unwrap_or("?"),
        }
    }
}

/// One frame's pass markers in record order, as (cue index from the frame's
/// first, label slot or `END`), walked forward as the replay reaches them.
struct Markers {
    events: [(u32, u8); MAX_MARKERS],
    len: usize,
    next: usize,
    stack: [u8; 32],
    depth: usize,
}

impl Markers {
    const fn new() -> Self {
        Self { events: [(0, 0); MAX_MARKERS], len: 0, next: 0, stack: [0; 32], depth: 0 }
    }

    fn reset(&mut self) {
        (self.len, self.next, self.depth) = (0, 0, 0);
    }

    fn push(&mut self, index: u32, slot: u8) {
        if self.len < MAX_MARKERS {
            self.events[self.len] = (index, slot);
            self.len += 1;
        }
    }

    /// The tag of the command at cue `index`: its innermost label, and the
    /// bucket of the innermost label outside the 3D bucket, else 3D, else none.
    fn tag_at(&mut self, index: u32, labels: &Labels) -> gpu::Tag {
        while self.next < self.len && self.events[self.next].0 <= index {
            match self.events[self.next].1 {
                END => self.depth = self.depth.saturating_sub(1),
                slot if self.depth < self.stack.len() => {
                    self.stack[self.depth] = slot;
                    self.depth += 1;
                }
                _ => {}
            }
            self.next += 1;
        }
        let open = &self.stack[..self.depth];
        let Some(&label) = open.last() else { return (NO_LABEL, UNLABELLED) };
        let bucket = open.iter().rev().map(|&s| labels.buckets[usize::from(s)]).find(|&b| b != MAIN_3D);
        (label, bucket.unwrap_or(MAIN_3D))
    }
}

struct Profiler {
    renderer: usize,
    in_frame: bool,
    /// QPC at the frame function's entry; 0 before the first frame of a run.
    frame_start: i64,
    /// Limiter time since the last frame function returned.
    wait: i64,
    /// The limiter's last target, Hz.
    limit: f64,
    steps: u32,
    passes: u32,
    entries: u32,
    /// Cue 0's write index at the frame's start.
    base: u32,
    clock: Clock,
    markers: Markers,
    labels: Labels,
    /// The tag of the pass being replayed, restored after HBAO+.
    tag: gpu::Tag,
    gpu: gpu::Gpu,
    gpu_started: bool,
    scene: (i32, i32),
    info_due: bool,
    since: i64,
    rows: Vec<[f32; ROW]>,
    gpu_rows: Vec<[f32; GPU_ROW]>,
    label_ms: [f64; MAX_LABELS],
    scratch: Vec<f32>,
}

impl Profiler {
    fn new() -> Self {
        Self {
            renderer: 0,
            in_frame: false,
            frame_start: 0,
            wait: 0,
            limit: 60.0,
            steps: 0,
            passes: 0,
            entries: 0,
            base: 0,
            clock: Clock::new(),
            markers: Markers::new(),
            labels: Labels::new(),
            tag: (NO_LABEL, UNLABELLED),
            gpu: gpu::Gpu::default(),
            gpu_started: false,
            scene: (0, 0),
            info_due: false,
            since: 0,
            rows: Vec::with_capacity(MAX_ROWS),
            gpu_rows: Vec::with_capacity(MAX_ROWS),
            label_ms: [0.0; MAX_LABELS],
            scratch: Vec::with_capacity(MAX_ROWS),
        }
    }

    /// Starts a run at F11.
    fn start(&mut self) {
        (self.in_frame, self.frame_start, self.wait, self.since) = (false, 0, 0, now());
        self.rows.clear();
        self.gpu_rows.clear();
        self.label_ms = [0.0; MAX_LABELS];
        self.gpu.reset();
        self.scene = (0, 0);
        self.info_due = true;
    }

    /// The position of cue index `index` from the frame's first.
    fn rel(&self, index: u32) -> u32 {
        if index >= self.base { index - self.base } else { index + CUE_RING - self.base }
    }

    fn context(&self) -> *mut c_void {
        unsafe { read::<usize>(self.renderer + CONTEXT) as *mut c_void }
    }

    fn frame_begin(&mut self, cglobal: usize) {
        // The last frame ends here, and this one starts after the summary and
        // the cleanup, so the profiler's own logging is in no frame.
        let end = now();
        if self.frame_start != 0 {
            self.push_row(end);
        }
        if ms(end - self.since) >= SUMMARY_MS {
            self.summarise(end);
        }
        self.renderer = cglobal + RENDERER;
        if self.gpu.is_open() {
            let raw = self.context();
            if let Some(ctx) = com::<ID3D11DeviceContext>(&raw) {
                let _lock = ContextLock::new(self.renderer);
                self.gpu.abandon(ctx);
            }
        }
        let now = now();
        (self.frame_start, self.wait, self.steps, self.passes) = (now, 0, 0, 0);
        self.gpu_started = false;
        self.base = unsafe { read::<u32>(self.renderer + CUE_WRITE) };
        self.markers.reset();
        self.tag = (NO_LABEL, UNLABELLED);
        self.clock.start(now);
        self.in_frame = true;
    }

    fn frame_end(&mut self) {
        self.clock.charge(now());
        self.entries = self.rel(unsafe { read::<u32>(self.renderer + CUE_WRITE) });
        self.in_frame = false;
    }

    fn push_row(&mut self, now: i64) {
        if self.rows.len() == self.rows.capacity() {
            return;
        }
        let mut row = [0.0; ROW];
        for (cell, &ticks) in row.iter_mut().zip(&self.clock.ticks) {
            *cell = ms(ticks);
        }
        row[FRAME] = ms(now - self.frame_start);
        row[WAIT] = ms(self.wait);
        row[GAME] = row[STEP] + row[RECORD_3D] + row[RECORD_2D] + row[OTHER];
        row[D3D] = row[HAND_OFF] + row[REPLAY] + row[FLUSH];
        row[STEPS] = self.steps as f32;
        row[ENTRIES] = self.entries as f32;
        row[PASSES] = self.passes as f32;
        self.rows.push(row);
    }

    /// Notes the limiter's target; true if the call is the main loop's,
    /// between two frames, whose time is the frame's wait.
    fn limiter_begin(&mut self, target: f64) -> bool {
        if self.in_frame {
            return false;
        }
        if target > 0.0 {
            self.limit = target;
        }
        true
    }

    fn enter(&mut self, bucket: usize) -> bool {
        if !self.in_frame {
            return false;
        }
        let now = now();
        // The scene's hand-off ends the 2D record.
        if bucket == HAND_OFF && self.clock.depth == 1 && self.clock.top() == RECORD_2D {
            self.clock.switch(OTHER, now);
        }
        self.clock.enter(bucket, now);
        true
    }

    fn leave(&mut self, bucket: usize) {
        let now = now();
        self.clock.leave(now);
        // The 2D record follows the 3D record in the frame function.
        if bucket == RECORD_3D && self.clock.depth == 1 {
            self.clock.switch(RECORD_2D, now);
        }
    }

    fn count_step(&mut self) {
        if self.in_frame && self.clock.depth == 1 {
            self.steps += 1;
        }
    }

    fn marker(&mut self, label: Option<usize>) {
        if !self.in_frame {
            return;
        }
        let index = self.rel(unsafe { read::<u32>(self.renderer + CUE_WRITE) });
        let slot = label.map_or(END, |ptr| self.labels.slot(ptr));
        self.markers.push(index, slot);
    }

    /// The first replay of the frame: reads back finished GPU frames and
    /// starts this one.
    fn replay_begin(&mut self) {
        if !self.in_frame || self.gpu_started {
            return;
        }
        self.gpu_started = true;
        self.clock.enter(PROFILER, now());
        let (ctx, device) = (self.context(), unsafe { read::<usize>(self.renderer + DEVICE) as *mut c_void });
        if let (Some(ctx), Some(device)) = (com::<ID3D11DeviceContext>(&ctx), com::<ID3D11Device>(&device)) {
            let _lock = ContextLock::new(self.renderer);
            let Profiler { gpu, gpu_rows, label_ms, .. } = self;
            gpu.read_back(ctx, |ticks, tags, hz| add_gpu_frame(gpu_rows, label_ms, ticks, tags, hz));
            if let Err(e) = gpu.begin(device, ctx, (NO_LABEL, UNLABELLED)) {
                log_error(&format!("profile: no GPU timings, CreateQuery failed: {e}"));
            }
        }
        self.clock.leave(now());
    }

    /// A render-target pass starts at the command the replay is on.
    fn pass(&mut self) {
        if !self.in_frame {
            return;
        }
        self.passes += 1;
        let read_index = unsafe { read::<u32>(self.renderer + CUE_READ) };
        let index = self.rel(read_index.checked_sub(1).unwrap_or(CUE_RING - 1));
        self.tag = self.markers.tag_at(index, &self.labels);
        if self.tag.1 != SHADOW {
            let size = unsafe {
                (read::<i32>(self.renderer + TARGET_RIGHT) + 1, read::<i32>(self.renderer + TARGET_BOTTOM) + 1)
            };
            if i64::from(size.0) * i64::from(size.1) > i64::from(self.scene.0) * i64::from(self.scene.1) {
                self.scene = size;
            }
        }
        self.mark(self.tag);
    }

    fn mark(&mut self, tag: gpu::Tag) {
        if !self.in_frame || !self.gpu.is_open() {
            return;
        }
        let raw = self.context();
        if let Some(ctx) = com::<ID3D11DeviceContext>(&raw) {
            let _lock = ContextLock::new(self.renderer);
            self.gpu.mark(ctx, tag);
        }
    }

    /// The Present command, before `Present`: ends the GPU frame.
    fn present_begin(&mut self, swap_chain: usize, sync_interval: u32) {
        if !self.in_frame {
            return;
        }
        if self.gpu.is_open() {
            let raw = self.context();
            if let Some(ctx) = com::<ID3D11DeviceContext>(&raw) {
                let _lock = ContextLock::new(self.renderer);
                self.gpu.end(ctx);
            }
        }
        if std::mem::take(&mut self.info_due) {
            self.clock.enter(PROFILER, now());
            self.log_engine(swap_chain, sync_interval);
            self.clock.leave(now());
        }
        self.clock.enter(PRESENT, now());
    }

    fn present_end(&mut self) {
        if self.in_frame && self.clock.top() == PRESENT {
            self.clock.switch(SPIN, now());
        }
    }

    fn spin_end(&mut self) {
        if self.in_frame && self.clock.top() == SPIN {
            self.clock.leave(now());
        }
    }

    /// Logs what the engine draws to and how it presents.
    fn log_engine(&self, swap_chain: usize, sync_interval: u32) {
        let swap_chain = swap_chain as *mut c_void;
        let desc = com::<IDXGISwapChain>(&swap_chain).and_then(|s| unsafe { s.GetDesc() }.ok());
        let device = unsafe { read::<usize>(self.renderer + DEVICE) as *mut c_void };
        let dxgi = com::<ID3D11Device>(&device).and_then(|d| d.cast::<IDXGIDevice1>().ok());
        let latency = dxgi.as_ref().and_then(|d| unsafe { d.GetMaximumFrameLatency() }.ok());
        let adapter = dxgi.as_ref().and_then(|d| unsafe { d.GetAdapter() }.ok()).and_then(|a| unsafe { a.GetDesc() }.ok());
        let back_buffer = desc.map_or("unknown".to_owned(), |d| {
            format!(
                "{}x{}, {} buffers, swap effect {}, windowed {}",
                d.BufferDesc.Width,
                d.BufferDesc.Height,
                d.BufferCount,
                d.SwapEffect.0,
                d.Windowed.as_bool()
            )
        });
        let adapter = adapter.map_or("unknown".to_owned(), |a| {
            let len = a.Description.iter().position(|&c| c == 0).unwrap_or(a.Description.len());
            format!("{} ({} MB)", String::from_utf16_lossy(&a.Description[..len]), a.DedicatedVideoMemory >> 20)
        });
        log(&format!(
            "profile: back buffer {back_buffer}; Present sync interval {sync_interval} (VSync {}); \
             largest non-shadow render target {}x{}; maximum frame latency {}; adapter {adapter}",
            if sync_interval != 0 { "on" } else { "off" },
            self.scene.0,
            self.scene.1,
            latency.map_or("unknown".to_owned(), |l| l.to_string()),
        ));
    }

    /// The GPU time per frame of each label, highest first, labels of the
    /// same name merged.
    fn top_labels(&self, frames: usize) -> String {
        let mut totals = [0.0f64; MAX_LABELS];
        for slot in 0..self.labels.len {
            let first = (0..slot).find(|&s| self.labels.name(s) == self.labels.name(slot)).unwrap_or(slot);
            totals[first] += self.label_ms[slot];
        }
        let mut order: [usize; MAX_LABELS] = std::array::from_fn(|i| i);
        order.sort_unstable_by(|&a, &b| totals[b].total_cmp(&totals[a]));
        order
            .iter()
            .take(8)
            .filter(|&&slot| totals[slot] > 0.0)
            .map(|&slot| format!("{} {:.2}", self.labels.name(slot), totals[slot] / frames.max(1) as f64))
            .collect::<Vec<_>>()
            .join(", ")
    }

    /// Logs the period's two summary lines and starts the next period.
    fn summarise(&mut self, now: i64) {
        let seconds = ms(now - self.since) / 1000.0;
        let (rows, gpu_rows, scratch) = (&self.rows[..], &self.gpu_rows[..], &mut self.scratch);
        let all = |_: &[f32; ROW]| true;
        let frame = stat(rows, scratch, FRAME, all);
        let without_step = stat(rows, scratch, FRAME, |r| r[STEPS] == 0.0).mean;
        let with_step = stat(rows, scratch, FRAME, |r| r[STEPS] > 0.0).mean;
        let step_frames = rows.iter().filter(|r| r[STEPS] > 0.0).count();
        let parts = [
            (WAIT, "limiter wait"),
            (STEP, "step"),
            (RECORD_3D, "record 3D"),
            (RECORD_2D, "record 2D"),
            (HAND_OFF, "hand-off"),
            (REPLAY, "replay"),
            (FLUSH, "flush"),
            (PRESENT, "Present"),
            (SPIN, "occlusion spin"),
            (OTHER, "other"),
            (PROFILER, "profiler"),
        ]
        .map(|(col, name)| format!("{name} {}", stat(rows, scratch, col, all)))
        .join(", ");
        let game = stat(rows, scratch, GAME, all);
        let d3d = stat(rows, scratch, D3D, all);
        let passes = stat(rows, scratch, PASSES, all);
        let entries = stat(rows, scratch, ENTRIES, all);
        let gpu_all = |_: &[f32; GPU_ROW]| true;
        let gpu_frame = stat(gpu_rows, scratch, 0, gpu_all);
        let gpu_parts = [
            (SHADOW, "shadow"),
            (MAIN_3D, "3D"),
            (HBAO, "HBAO+/RT"),
            (POST, "post"),
            (TWO_D, "2D"),
            (UNLABELLED, "unlabelled"),
        ]
        .map(|(bucket, name)| format!("{name} {}", stat(gpu_rows, scratch, 1 + usize::from(bucket), gpu_all)))
        .join(", ");
        let (frames, gpu_frames) = (rows.len(), gpu_rows.len());
        let verdict = verdict(
            frame.mean,
            (1000.0 / self.limit) as f32,
            game.mean,
            d3d.mean,
            (gpu_frames > 0).then_some(gpu_frame.mean),
        );
        log(&format!(
            "profile: {seconds:.1} s, {frames} frames ({step_frames} with a step), limit {:.0} Hz, verdict {verdict}; \
             ms per frame as mean/p99: frame {frame} (max {:.2}; without a step {without_step:.2}, \
             with a step {with_step:.2}), {parts}; main thread busy: game {game}, D3D {d3d}; GPU frame {gpu_frame}",
            self.limit, frame.max,
        ));
        log(&format!(
            "profile: GPU {gpu_frames} frames read, {} disjoint, {} lost; ms per frame as mean/p99: {gpu_parts}; \
             top labels: {}; render-target passes per frame {:.0} (max {:.0}); cue entries per frame {:.0} \
             (max {:.0} of {CUE_RING})",
            self.gpu.disjoint,
            self.gpu.lost,
            self.top_labels(gpu_frames),
            passes.mean,
            passes.max,
            entries.mean,
            entries.max,
        ));
        self.rows.clear();
        self.gpu_rows.clear();
        self.label_ms = [0.0; MAX_LABELS];
        (self.gpu.disjoint, self.gpu.lost) = (0, 0);
        self.since = now;
    }
}

/// Logs every module in the process: Windows' own by file name, the rest by
/// full path.
fn log_modules() {
    let mut modules = [HMODULE::default(); 1024];
    let mut needed = 0;
    let size = size_of_val(&modules) as u32;
    if !unsafe { K32EnumProcessModules(GetCurrentProcess(), modules.as_mut_ptr(), size, &mut needed) }.as_bool() {
        return;
    }
    let count = (needed as usize / size_of::<HMODULE>()).min(modules.len());
    let windows_dir = std::env::var("SystemRoot").unwrap_or_default().to_lowercase();
    let names: Vec<String> = modules[..count]
        .iter()
        .map(|&module| {
            let mut buf = [0u16; 260];
            let len = unsafe { GetModuleFileNameW(Some(module), &mut buf) } as usize;
            let path = String::from_utf16_lossy(&buf[..len]);
            match path.rsplit_once('\\') {
                Some((dir, name)) if !windows_dir.is_empty() && dir.to_lowercase().starts_with(&windows_dir) => {
                    name.to_owned()
                }
                _ => path,
            }
        })
        .collect();
    log(&format!("profile: {count} modules: {}", names.join(", ")));
}

/// F11 pressed since the last frame, with the game window in front.
fn key_pressed() -> bool {
    let down = dev_key(VK_F11);
    let was_down = KEY_DOWN.swap(down, Relaxed);
    down && !was_down && game_in_front()
}

fn toggle() {
    if ON.swap(false, Relaxed) {
        with(|p| {
            if !p.rows.is_empty() {
                p.summarise(now());
            }
        });
        log("profile: off (F11)");
        return;
    }
    let started = INSTANCE.try_with(|cell| {
        let mut profiler = cell.try_borrow_mut().ok()?;
        profiler.get_or_insert_with(|| Box::leak(Box::new(Profiler::new()))).start();
        Some(())
    });
    if !matches!(started, Ok(Some(()))) {
        return;
    }
    if !MODULES_LOGGED.swap(true, Relaxed) {
        log_modules();
    }
    ON.store(true, Relaxed);
    log(
        "profile: on (F11), a summary every 5 s. The game has no render thread: the main thread replays \
         each frame onto the D3D11 immediate context at the hand-off, so D3D (hand-off, replay, flush) is \
         the render work and the render thread's busy and idle time do not exist",
    );
}

/// Times `call` into `bucket` while a frame is profiled on this thread.
fn timed(bucket: usize, call: impl FnOnce() -> usize) -> usize {
    if !ON.load(Relaxed) || with(|p| p.enter(bucket)) != Some(true) {
        return call();
    }
    let result = call();
    with(|p| p.leave(bucket));
    result
}

unsafe extern "system" fn run_frame(cglobal: usize, b: usize, c: usize, d: usize) -> usize {
    if key_pressed() {
        toggle();
    }
    let call = || unsafe { original(RUN_FRAME_FN)(cglobal, b, c, d) };
    if !ON.load(Relaxed) || with(|p| p.frame_begin(cglobal)).is_none() {
        return call();
    }
    let result = call();
    with(Profiler::frame_end);
    result
}

unsafe extern "system" fn limiter(timer: usize, target: f64) {
    let original = *LIMITER.get().expect("profile: detour called before its install finished");
    if !ON.load(Relaxed) {
        return unsafe { original(timer, target) };
    }
    let one_shot = unsafe { read::<f64>(timer + LIMITER_OVERRIDE) };
    let effective = if one_shot != 0.0 { one_shot } else { target };
    let between_frames = with(|p| p.limiter_begin(effective)) == Some(true);
    let start = now();
    unsafe { original(timer, target) };
    if between_frames {
        with(|p| p.wait += now() - start);
    }
}

unsafe extern "system" fn draw_3d(a: usize, b: usize, c: usize, d: usize) -> usize {
    timed(RECORD_3D, || unsafe { original(DRAW_3D_FN)(a, b, c, d) })
}

unsafe extern "system" fn close(a: usize, b: usize, c: usize, d: usize) -> usize {
    timed(HAND_OFF, || unsafe { original(CLOSE_FN)(a, b, c, d) })
}

unsafe extern "system" fn execute(a: usize, b: usize, c: usize, d: usize) -> usize {
    if ON.load(Relaxed) {
        with(Profiler::replay_begin);
    }
    timed(REPLAY, || unsafe { original(EXECUTE_FN)(a, b, c, d) })
}

unsafe extern "system" fn pending_bind(a: usize, b: usize, c: usize, d: usize) -> usize {
    if ON.load(Relaxed) {
        with(Profiler::pass);
    }
    unsafe { original(PENDING_BIND_FN)(a, b, c, d) }
}

/// Runs `command`, the replay of an HBAO+ command, between two GPU
/// timestamps of the HBAO+ bucket; called by ray tracing's detour of
/// `FUN_1400175e0`, where the ray-traced passes run in place of HBAO+ or
/// after it. The timestamps bracket the whole command: the tracer submits
/// its Vulkan work between DXVK's flush of the work before it and the work
/// after, on the same queue, so the bucket holds the traced passes too. It
/// is an upper bound on them: the closing mark runs only once DXVK submits
/// its next work, at its own next flush or at Present, so any GPU idle after
/// the traced passes counts here (and, with Delete keeping HBAO+, the idle
/// while the game thread records HBAO+ and the tracer's frame). The `rt gpu:`
/// line holds the passes alone; the two agree when the verdict is gpu.
pub fn time_hbao(command: impl FnOnce() -> usize) -> usize {
    let on = ON.load(Relaxed);
    if on {
        with(|p| p.mark((HBAO_LABEL, HBAO)));
    }
    let result = command();
    if on {
        with(|p| p.mark(p.tag));
    }
    result
}

unsafe extern "system" fn flush(a: usize, b: usize, c: usize, d: usize) -> usize {
    timed(FLUSH, || unsafe { original(FLUSH_FN)(a, b, c, d) })
}

unsafe extern "system" fn step(a: usize, b: usize, c: usize, d: usize) -> usize {
    if ON.load(Relaxed) {
        with(Profiler::count_step);
    }
    timed(STEP, || unsafe { original(STEP_FN)(a, b, c, d) })
}

unsafe extern "system" fn post(a: usize, b: usize, c: usize, d: usize) -> usize {
    timed(STEP, || unsafe { original(POST_FN)(a, b, c, d) })
}

unsafe extern "system" fn begin_marker(_renderer: usize, label: usize) {
    if ON.load(Relaxed) {
        with(|p| p.marker(Some(label)));
    }
}

unsafe extern "system" fn end_marker() {
    if ON.load(Relaxed) {
        with(|p| p.marker(None));
    }
}

/// Replaces the stub at `at` with `JMP [RIP+0]; <target>`.
fn jump_to(module: &ModuleInfo, tag: &str, at: usize, target: *const u8) {
    let mut code = [0xFF, 0x25, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    code[6..].copy_from_slice(&(target as usize).to_le_bytes());
    write_code(at, &code);
    log(&format!("{tag} : Replaced stub @ {}+{:x}", module.name, module.rva(at)));
}

/// An in-game profiler that F11 switches on and off, with the game window in
/// front. Off at start; off, each hook costs one atomic load, and the frame
/// function's also reads the key. On, it logs two `profile:` lines every 5 s:
/// per drawn frame, the mean and the 99th percentile of the frame, the
/// limiter's wait, each phase of the main thread, the GPU frame and its
/// passes, and a verdict.
///
/// # How it was found
///
/// One thread does a frame's work. The main loop `FUN_1401c4910` calls the
/// limiter `FUN_14003a920(timer, target Hz)` (sleep, then a QPC spin; a
/// non-zero timer+0x208 replaces the target once) and the frame function
/// `FUN_1401c5ec0(CGlobal)`, whose renderer R is CGlobal+0x10. In it:
///
/// - Recording: game code records 16-byte commands into cue 0 (write index
///   R+0x64318, read index R+0x64320, both wrapping at 64000).
///   `FUN_14028e4b0` records the 3D pass; the 2D pass and `FUN_140266480`
///   follow it until `Gfx_SetRenderState(0x1e)` closes the cue.
/// - Hand-off: `FUN_14002e770` rotates the constant and 2D vertex rings and
///   calls `FUN_14001dd70` at 0x14002e869, which replays the cue onto the
///   immediate context R+0x1cc8 on the same thread. Each render-target bind
///   is applied by `FUN_1400141d0` (call at 0x14001dfa3) at the first command
///   that draws into it, with the read index already past that command and
///   the target's size - 1 at R+0x647e4 and R+0x647e8. Command 0x14 runs
///   HBAO+ in `FUN_1400175e0`, which binds its own targets.
/// - Present: the Present command, sub-op 0x26 of `FUN_1400180c0`, calls
///   `IDXGISwapChain::Present(sync, 0)` with the swap chain in RCX:
///
///   ```text
///   0x14001885b  SETNZ DL                  ; sync = PcSystem+0x48 != 0
///   0x14001885e  XOR   R8D,R8D             ; <- before Present
///   0x140018861  MOV   R9,[RCX]
///   0x140018864  CALL  [R9+0x40]           ; Present
///   0x140018868  MOV   EAX,[R14+0x10]      ; <- after Present
///   0x140018890  ...   GetData(occlusion query, flags 0), Sleep(0), up to 20 ms
///   0x140018969  JNZ   0x140018890         ; 512 query slots
///   0x14001896f  MOV   EAX,[RBX+0x660e8]   ; <- after the spin
///   ```
///
///   The only queries in those slots are the occlusion queries of the sun
///   flare, so the spin waits for the GPU only on frames that drew one.
/// - After the Present, `FUN_14001ea90` replays anything left and calls
///   `ID3D11DeviceContext::Flush`; the step loop calls the update slot
///   `FUN_140288610` once per step, and the post slot `FUN_14028ff30` once
///   per frame that steps.
/// - Labels: the 3D and 2D passes call `FUN_140028670(R, label, -1)` before
///   each section ("RENDER_SHADOWMAP", "DRAWMAP", "DRAW_DOF_GLARE",
///   "DRAW_GAME2D", ... from 37 sites) and `FUN_1400285e0(R)` after it (37
///   sites, 2 of them tail jumps from void functions). Both are `RET 0`
///   followed by 13 bytes of `INT3` padding, and nothing holds a pointer to
///   either; after each call the caller writes the volatile registers before
///   it reads them.
/// - `FUN_1400274a0(R)` and `FUN_14002f700(R)` enter and leave the recursive
///   lock R+0x1e98 that the game holds around its context calls.
///
/// The loading thread runs the limiter, the replay and the Present itself
/// during loading screens. No other thread draws. Every signature matches once
/// in `.text`, each detour's prologue span holds no branch target, and none
/// overlaps a byte another hook of this crate patches.
///
/// # Why it works
///
/// - Clock: QueryPerformanceCounter at each hook. Every timed hook pushes its
///   bucket on a stack and pops it on return; the time between two hooks goes
///   to the bucket on top, so each phase is its own time without the phases
///   nested in it: the step (update and post slots), record 3D, record 2D
///   (from the 3D pass's return to the scene's hand-off), hand-off, replay,
///   flush, Present, occlusion spin, the profiler's own GPU readback and
///   engine line, and other (the frame function's own code). The frame is the
///   time from one frame function entry to the next, less the profiler's
///   summary, which runs between the two; the wait is the limiter's time
///   between them. The three Present points are mid-function hooks; the rest
///   are function-entry detours, and the label stubs become jumps to
///   functions of the same arguments.
/// - Threads: the profiler lives in the main thread's thread-local storage, so
///   the loading thread's calls find none and pass through, and no counter is
///   shared between threads. Only the key's state is shared, as an atomic.
///   Nothing is locked across a call into the game or D3D: the profiler takes
///   only the game's own context lock, around its own query calls.
/// - GPU: at the first replay of a frame, a timestamp-disjoint query begins
///   with a timestamp; each render-target pass and each edge of the HBAO+
///   command add one; the point before `Present` ends the frame, so the GPU
///   frame covers the replay and the copy to the swap chain. Results are
///   read back frames later without a flush, and a disjoint frame is dropped.
///   Each span goes to the pass it starts at: its innermost label, matched by
///   cue index against the labels recorded in the frame, and a bucket from
///   the label stack (shadow, 3D, HBAO+, post, 2D). Draws that need no new
///   target, such as the 2D pass after the composite, count in the pass
///   before them.
/// - Verdict: `cap` while the mean frame is within 2% of the limiter's
///   period. Otherwise the main thread's busy time (every phase except the
///   wait, Present, the spin and the profiler's own work) is compared with
///   the GPU frame, and the larger is what holds the frame rate: `gpu`, or
///   `cpu-main` (step, record, other) or `cpu-render` (hand-off, replay,
///   flush) by the larger share.
///
/// Each run also logs once the back buffer, the sync interval the game passes
/// to `Present`, the largest render target it binds outside the shadow pass,
/// the adapter and the maximum frame latency; the first run logs the loaded
/// modules.
pub fn install(module: &ModuleInfo) -> bool {
    const LIMITER_SIG: &str = "40 53 48 83 EC 40 80 39 00";
    const RUN_FRAME_SIG: &str = "48 89 5C 24 18 48 89 6C 24 20 56 57 41 55 41 56 41 57 48 83 EC 30";
    const DRAW_3D_SIG: &str = "48 8B C4 55 56 57 41 54 41 55 41 56 41 57 48 81 EC D0 01 00 00";
    const CLOSE_SIG: &str = "48 89 5C 24 08 48 89 6C 24 10 48 89 74 24 18 57 48 83 EC 20 48 63 DA 33 F6";
    const EXECUTE_SIG: &str = "40 55 41 57 48 8D 6C 24 F8";
    const PENDING_BIND_SIG: &str = "48 89 5C 24 18 55 56 57 48 8B EC";
    const FLUSH_SIG: &str = "48 89 5C 24 08 48 89 74 24 10 57 48 83 EC 20 8B 81 48 1F 00 00";
    const STEP_SIG: &str = "48 89 5C 24 18 89 54 24 10 55 56 57 41 54 41 55 41 56 41 57 48 8D AC 24 20 FF FF FF";
    const POST_SIG: &str = "48 89 5C 24 08 48 89 74 24 10 48 89 7C 24 18 55 41 54 41 55 41 56 41 57 \
         48 8D AC 24 90 73 FF FF";
    const PRE_PRESENT_SIG: &str = "45 33 C0    4C 8B 09    41 FF 51 40";
    const POST_PRESENT_SIG: &str = "41 8B 46 10    4C 8D A3 E8 58 06 00";
    const AFTER_SPIN_SIG: &str = "8B 83 E8 60 06 00    4C 8B 75 7F";
    // The stub, its padding, and the next function's first bytes.
    const BEGIN_MARKER_SIG: &str = "C2 00 00    CC CC CC CC CC CC CC CC CC CC CC CC CC    40 55 56";
    const END_MARKER_SIG: &str = "C2 00 00    CC CC CC CC CC CC CC CC CC CC CC CC CC    \
         48 89 5C 24 08 48 89 6C 24 10 48 89 74 24 18 57 48 83 EC 30";
    const LOCK_SIG: &str = "BA FF FF FF FF    48 81 C1 98 1E 00 00    44 8B C2    45 33 C9    E9 ?? ?? ?? ??";
    const UNLOCK_SIG: &str = "48 81 C1 98 1E 00 00    33 D2    E9 ?? ?? ?? ??";

    let tag = "profile";
    let site = |signature| find(module, &SignatureHook { tag, signature, offset: 0 });
    let (
        Some(limiter_at),
        Some(run_frame_at),
        Some(draw_3d_at),
        Some(close_at),
        Some(execute_at),
        Some(pending_bind_at),
        Some(flush_at),
        Some(step_at),
        Some(post_at),
        Some(pre_present),
        Some(post_present),
        Some(after_spin),
        Some(begin_marker_at),
        Some(end_marker_at),
        Some(lock),
        Some(unlock),
    ) = (
        site(LIMITER_SIG),
        site(RUN_FRAME_SIG),
        site(DRAW_3D_SIG),
        site(CLOSE_SIG),
        site(EXECUTE_SIG),
        site(PENDING_BIND_SIG),
        site(FLUSH_SIG),
        site(STEP_SIG),
        site(POST_SIG),
        site(PRE_PRESENT_SIG),
        site(POST_PRESENT_SIG),
        site(AFTER_SPIN_SIG),
        site(BEGIN_MARKER_SIG),
        site(END_MARKER_SIG),
        site(LOCK_SIG),
        site(UNLOCK_SIG),
    )
    else {
        return false;
    };
    let mut hz = 0;
    if unsafe { QueryPerformanceFrequency(&mut hz) }.is_err() || hz <= 0 {
        log_error("profile: no performance counter");
        return false;
    }
    let _ = TICKS_PER_MS.set(hz as f64 / 1000.0);
    // Ray tracing's own detour, which calls `time_hbao`; without ray tracing nothing else installs it.
    if !super::rt::detour_hbao(module) {
        return false;
    }
    let _ = CONTEXT_LOCK.set(unsafe {
        (std::mem::transmute::<usize, LockFn>(lock), std::mem::transmute::<usize, LockFn>(unlock))
    });

    let detours: [(usize, usize, Fn4); DETOURS - 1] = [
        (DRAW_3D_FN, draw_3d_at, draw_3d as Fn4),
        (CLOSE_FN, close_at, close as Fn4),
        (EXECUTE_FN, execute_at, execute as Fn4),
        (PENDING_BIND_FN, pending_bind_at, pending_bind as Fn4),
        (FLUSH_FN, flush_at, flush as Fn4),
        (STEP_FN, step_at, step as Fn4),
        (POST_FN, post_at, post as Fn4),
    ];
    let detour = |index: usize, at: usize, hook: Fn4| {
        detour_at(module, tag, at, hook as *const u8)
            .map(|original| ORIGINALS[index].set(unsafe { std::mem::transmute::<usize, Fn4>(original) }))
            .is_some()
    };
    if !detours.into_iter().all(|(index, at, hook)| detour(index, at, hook)) {
        return false;
    }
    let Some(original) = detour_at(module, tag, limiter_at, limiter as *const u8) else {
        return false;
    };
    let _ = LIMITER.set(unsafe { std::mem::transmute::<usize, LimiterFn>(original) });
    jump_to(module, tag, begin_marker_at, begin_marker as *const u8);
    jump_to(module, tag, end_marker_at, end_marker as *const u8);
    let on = || ON.load(Relaxed);
    // The frame function goes last: it reads the key, so a failed install leaves the profiler off.
    hook_at(module, tag, pre_present, move |ctx| {
        if on() {
            with(|p| p.present_begin(ctx.rcx as usize, ctx.rdx as u32));
        }
    }) && hook_at(module, tag, post_present, move |_| {
        if on() {
            with(Profiler::present_end);
        }
    }) && hook_at(module, tag, after_spin, move |_| {
        if on() {
            with(Profiler::spin_end);
        }
    }) && detour(RUN_FRAME_FN, run_frame_at, run_frame as Fn4)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn summary_is_mean_nearest_rank_p99_and_max() {
        let mut values: Vec<f32> = (1..=100).rev().map(|v| v as f32).collect();
        assert_eq!(summary(&mut values), Summary { mean: 50.5, p99: 99.0, max: 100.0 });
        // 1000 frames: the 990th smallest is the p99.
        let mut values: Vec<f32> = (1..=1000).map(|v| v as f32).collect();
        assert_eq!(summary(&mut values).p99, 990.0);
        assert_eq!(summary(&mut [4.0]), Summary { mean: 4.0, p99: 4.0, max: 4.0 });
        assert_eq!(summary(&mut []), Summary::default());
    }

    #[test]
    fn stat_reads_one_column_of_the_kept_rows() {
        let rows = [[1.0, 0.0], [3.0, 1.0], [5.0, 1.0]];
        let mut scratch = Vec::with_capacity(3);
        assert_eq!(stat(&rows, &mut scratch, 0, |r| r[1] > 0.0).mean, 4.0);
        assert_eq!(stat(&rows, &mut scratch, 0, |_| true).max, 5.0);
    }

    #[test]
    fn clock_gives_each_bucket_its_own_time() {
        let mut clock = Clock::new();
        clock.start(0);
        clock.enter(STEP, 10);
        clock.enter(RECORD_3D, 15);
        clock.leave(18);
        clock.leave(30);
        clock.switch(RECORD_2D, 32);
        clock.leave(35); // the frame's own entry stays
        clock.charge(40);
        assert_eq!(clock.ticks[OTHER], 12);
        assert_eq!(clock.ticks[STEP], 17);
        assert_eq!(clock.ticks[RECORD_3D], 3);
        assert_eq!(clock.ticks[RECORD_2D], 8);
        assert_eq!(clock.ticks.iter().sum::<i64>(), 40);
    }

    #[test]
    fn verdict_names_what_holds_the_frame() {
        let period = 1000.0 / 240.0;
        assert_eq!(verdict(4.2, period, 3.0, 0.5, Some(3.9)), "cap");
        assert_eq!(verdict(4.6, period, 2.0, 1.0, Some(4.4)), "gpu");
        assert_eq!(verdict(4.6, period, 3.0, 1.0, Some(3.5)), "cpu-main");
        assert_eq!(verdict(4.6, period, 1.0, 3.0, None), "cpu-render");
    }

    #[test]
    fn gpu_spans_go_to_the_pass_they_start_at() {
        let mut rows = Vec::with_capacity(1);
        let mut label_ms = [0.0; MAX_LABELS];
        // 1 tick = 1 ms.
        let ticks = [100, 103, 104, 110];
        let tags = [(2, SHADOW), (1, HBAO), (3, POST), (0, UNLABELLED)];
        add_gpu_frame(&mut rows, &mut label_ms, &ticks, &tags, 1000);
        assert_eq!(rows[0], [10.0, 0.0, 3.0, 0.0, 1.0, 6.0, 0.0]);
        assert_eq!(label_ms[..4], [0.0, 1.0, 3.0, 6.0]);
    }

    #[test]
    fn markers_tag_a_pass_by_its_label_stack() {
        let mut labels = Labels::new();
        let game_3d = labels.slot(c"DRAW_GAME3D".as_ptr() as usize);
        let shadow = labels.slot(c"RENDER_SHADOWMAP".as_ptr() as usize);
        let drawmap = c"DRAWMAP".as_ptr() as usize;
        let map = labels.slot(drawmap);
        assert_eq!(labels.slot(drawmap), map);
        let mut markers = Markers::new();
        for event in [(0, game_3d), (2, shadow), (2, map), (5, END), (5, END), (5, map), (9, END), (9, END)] {
            markers.push(event.0, event.1);
        }
        assert_eq!(markers.tag_at(1, &labels), (game_3d, MAIN_3D));
        assert_eq!(markers.tag_at(3, &labels), (map, SHADOW));
        assert_eq!(markers.tag_at(6, &labels), (map, MAIN_3D));
        assert_eq!(markers.tag_at(9, &labels), (NO_LABEL, UNLABELLED));
    }

    #[test]
    fn labels_sort_into_buckets() {
        assert_eq!(bucket_of(b"RENDER_SHADOWMAP"), SHADOW);
        assert_eq!(bucket_of(b"DRAW_DOF_1_PRE"), POST);
        assert_eq!(bucket_of(b"DRAW_MINIMAP"), TWO_D);
        assert_eq!(bucket_of(b"ARGBASEDRAW"), MAIN_3D);
    }
}
