//! A fixed 60 Hz simulation step under a free draw rate, on unless the
//! config's `[decoupled_rendering]` is off, with development keys to switch it and its
//! parts.

mod draw_side;
mod interp;

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::Relaxed};
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use grapnel::Context;
use windows::Win32::UI::Input::KeyboardAndMouse::{VIRTUAL_KEY, VK_F3, VK_F4, VK_F5, VK_F6, VK_F8, VK_F9};

use crate::fixes::window::{dev_key, game_in_front};
use crate::utils::{ModuleInfo, SignatureHook, find, hook_at, log, read, rip_target, write, write_code};

// CGlobal, which RDI holds through the frame function. The renderer R is CGlobal+0x10.
const RENDERER: usize = 0x10;
const INPUT_MODE: usize = 0x30; // R+0x20, the touch update's second argument
const PRESENT_COUNT: usize = 0x34; // R+0x24, u32, +1 per Present
const PRESENT_STAMP: usize = 0x64518; // R+0x64508, f64 ms of the last Present
const FRAME_TIME: usize = 0x64520; // R+0x64510, f32, time since the last Present in 60 FPS frames
const HALF_FRAME_TIME: usize = 0x64524; // R+0x64514
const LOADING_CALLBACK: usize = 0x64628; // R+0x64618, nonzero while the loading thread runs
const FRAME_ARENA: usize = 0x686f8; // R+0x686e8: u64 size, then u64 bytes free
const PAD_STATE: usize = 0x120448;
const TOUCH: usize = 0x123eb0;
const CPAD: usize = 0x16b2d0;
const LEVEL_MASK: usize = 0x16c0c8;
const MOVIE: usize = 0x16bbb0;
const CGAME: usize = 0x172178;
const STEP_COUNT: usize = 0x1723fc; // i8, re-read by the loop every iteration

// CGame, GameMain and the frame limiter.
const LAST_DEVICE: usize = 0x60; // CGame+0x60, the last-device update's argument
const SAVE_DIALOG_BUSY: usize = 0x2c71c4;
const GAME_MAIN: usize = 0x251bf8;
const STOP_FLAGS: usize = 0x2ebbb0;
const STOPFLAG_YESNO: u32 = 0x200;
const GM_CGAME: usize = 0x1e00;
const STEP_FACTOR: usize = 0x185740; // f32, the filtered frame factor of the last step
const PC_MOUSE: usize = 0x68; // in the PC system object
const LIMITER_OVERRIDE: usize = 0x208; // f64, one-shot target of the frame limiter

/// Steps run per drawn frame at most; the rest of a long frame is dropped.
/// The game's own step takes at most 4 frames too:
/// `GameMain_UpdateStepsAndFactors` 0x14029d9e0 takes min(R+0x64510,
/// 1 << CGame+0x24ed10) (0x14029de89), and `CGame_Init` writes 2 there
/// (0x1401b9a5a).
const MAX_STEPS: f32 = 4.0;
/// The lowest frame cap at which `MAX_STEPS` steps a frame keep real time.
const MIN_CAP: u32 = 15;
/// A measured frame this close to one 60 FPS frame counts as exactly one.
const SNAP: f32 = 0.05;
/// The limiter target with no cap: a frame period of a microsecond, which no
/// frame waits for.
const UNCAPPED: f64 = 1.0e6;
/// From the config: whether the step starts on, and the frame cap (0: none).
static START_ON: AtomicBool = AtomicBool::new(true);
static CAP: AtomicU32 = AtomicU32::new(0);
/// Set once the limiter hook is in.
static FRAME_HOOK: AtomicBool = AtomicBool::new(false);
/// Set once every hook of the step is in; until then the limiter hook runs
/// only the other modules' per-frame work.
static READY: AtomicBool = AtomicBool::new(false);
/// The frame caps F6 steps through, in order, before it turns the cap off.
const CAPS: [f64; 3] = [60.0, 40.0, 30.0];
const SUMMARY_PERIOD: Duration = Duration::from_secs(5);
/// A 5-byte NOP over a `CALL rel32`.
const NOP5: [u8; 5] = [0x0F, 0x1F, 0x44, 0x00, 0x00];

/// The loop's bookkeeping.
///
/// Every hook site runs on the main thread: the loading thread presents
/// through its own frame callback, which reaches none of them. No hook holds
/// the lock across a call into the game, so the reset hook, which the nested
/// frames of a yes/no box reach between the step hooks, never finds it taken.
static STATE: Mutex<State> = Mutex::new(State::new());

struct State {
    /// The key's latched value. The limiter hook sets it before each frame,
    /// and every other site in that frame reads it.
    on: bool,
    /// Whether the first limiter call has switched the step on.
    started: bool,
    key_down: bool,
    /// Interpolation (`interp`); on whenever F8 turns `on` on.
    interp: bool,
    interp_key_down: bool,
    /// The models' share of the interpolation; on whenever F8 turns `on` on.
    models: bool,
    models_key_down: bool,
    /// The effects' share of the interpolation; on whenever F8 turns `on` on.
    effects: bool,
    effects_key_down: bool,
    /// The HUD channel's share of the interpolation; on whenever F8 turns `on` on.
    hud: bool,
    hud_key_down: bool,
    /// F6's frame cap, applied with the fixed step on or off.
    cap: Option<f64>,
    cap_key_down: bool,
    /// Steps owed, in 60 FPS frames.
    owed: f32,
    /// What the snapped frames measured beyond 1.0, short of a whole step.
    drift: f32,
    /// Steps the loop exit takes off `owed`.
    paid: u8,
    /// The step count written for this frame; 0 skips the post slot.
    count: i8,
    /// The game's fast-forward count this frame; 0 outside fast-forward.
    batch: u8,
    /// R+0x64510 and R+0x64514 as this frame's Present measured them.
    measured: (f32, f32),
    steps_since_draw: u32,
    map_loaded: bool,
    presents_at_p: u32,
    /// R+0x24 at the loop exit, for the next frame's limiter call.
    presents_at_f: Option<u32>,
    stamp_at_step: u64,
    reset_owed: bool,
    /// GameMain+0x185740 summed over the paid steps since the play-time call.
    play_sum: f32,
    /// GameMain and its own +0x185740, put back after the play-time call.
    play_saved: Option<(usize, f32)>,
    /// The save dialog's last P and its 60 FPS frames owed.
    dialog_at: Option<Instant>,
    dialog_owed: f32,
    /// The blend weight the last frame drew with.
    drawn_alpha: f32,
    /// The last C.
    at_c: Option<Instant>,
    stats: Stats,
}

struct Stats {
    since: Option<Instant>,
    frames: u32,
    steps: u32,
    /// Frames by steps run: 0, 1, 2, 3, 4, more (fast-forward).
    per_frame: [u32; 6],
    /// Frames of the movie branch, which runs no step.
    movie_frames: u32,
    nested: u32,
    prelude: u32,
    after_loop: u32,
    resets_paid: u32,
    map_loads: u32,
    /// Targeting-fade steps D ran for the actors the draws recorded.
    ramps: u32,
    /// R+0x64510 and the wall time the accumulator took, in 60 FPS frames.
    game_time: f32,
    wall_time: f32,
}

impl State {
    const fn new() -> Self {
        Self {
            on: false,
            started: false,
            key_down: false,
            interp: false,
            interp_key_down: false,
            models: false,
            models_key_down: false,
            effects: false,
            effects_key_down: false,
            hud: false,
            hud_key_down: false,
            cap: None,
            cap_key_down: false,
            owed: 0.0,
            drift: 0.0,
            paid: 0,
            count: 0,
            batch: 0,
            measured: (0.0, 0.0),
            steps_since_draw: 0,
            map_loaded: false,
            presents_at_p: 0,
            presents_at_f: None,
            stamp_at_step: 0,
            reset_owed: false,
            play_sum: 0.0,
            play_saved: None,
            dialog_at: None,
            dialog_owed: 0.0,
            drawn_alpha: 0.0,
            at_c: None,
            stats: Stats::new(None),
        }
    }

    fn toggle(&mut self) {
        self.on = !self.on;
        self.owed = 0.0;
        self.drift = 0.0;
        if self.on {
            self.interp = true;
            self.models = true;
            self.effects = true;
            self.hud = true;
            // The frame before ran the game's own steps: one draw's worth for K.
            self.paid = 1;
            self.stats = Stats::new(Some(Instant::now()));
            // Only builds with developer keys have the keys to name.
            let key = |key: &str| if cfg!(feature = "dev-keys") { format!(" ({key})") } else { String::new() };
            log(&format!(
                "fixed step: on{}, 60 Hz steps, frames {}, interpolation on{}, models on{}, effects on{}, hud on{}",
                key("F8"),
                self.limit_text(),
                key("F5"),
                key("F9"),
                key("F4"),
                key("F3"),
            ));
        } else {
            log("fixed step: off (F8)");
        }
    }

    /// The frame limit while the fixed step runs.
    fn limit(&self) -> f64 {
        let target = match CAP.load(Relaxed) {
            0 => UNCAPPED,
            cap => f64::from(cap),
        };
        self.cap.map_or(target, |cap| target.min(cap))
    }

    /// The frame limit as the log gives it.
    fn limit_text(&self) -> String {
        let limit = self.limit();
        if limit < UNCAPPED { format!("limited to {limit} Hz") } else { "uncapped".to_string() }
    }

    /// The last step's weight in the next draw: what `owed` holds past the
    /// steps the last loop paid, in steps. It is read before the frame's own
    /// count, and grows on a frame without a step.
    fn alpha(&self) -> f32 {
        self.owed.clamp(0.0, 1.0)
    }

    /// Whether the running step is one the accumulator paid for.
    fn paid_step(&self) -> bool {
        self.steps_since_draw < u32::from(self.paid)
    }

    /// Adds one measured frame, in 60 FPS frames, to `owed`.
    fn owe(&mut self, frame: f32) {
        if (frame - 1.0).abs() <= SNAP {
            self.drift += frame - 1.0;
            let carry = self.drift.trunc();
            self.drift -= carry;
            self.owed += 1.0 + carry;
        } else {
            self.owed += frame;
        }
    }

    /// Adds one measured frame and returns the whole steps owed, at most
    /// `MAX_STEPS`; the rest of a longer debt is dropped.
    fn plan(&mut self, frame: f32) -> i8 {
        self.owe(frame);
        let whole = self.owed.floor();
        if whole > MAX_STEPS {
            self.owed -= whole - MAX_STEPS;
        }
        whole.min(MAX_STEPS) as i8
    }

    /// Logs the counts since the last summary and starts the next period.
    fn summarise(&mut self) {
        let s = &self.stats;
        let [s0, s1, s2, s3, s4, more] = s.per_frame;
        log(&format!(
            "fixed step: {:.1} s: {} frames, {} steps, steps per frame 0:{s0} 1:{s1} 2:{s2} 3:{s3} 4:{s4} more:{more}, \
             {} movie frames, {} steps with a nested Present, {} frames with prelude Presents, \
             {} frames with Presents after the step loop, {} resets paid, {} map loads, frames {}, \
             frame times {:.1} measured by the game and {:.1} taken, \
             {} actor ramp steps, interpolation {}, models {}, effects {}, hud {}, {}",
            s.since.map_or(0.0, |t| t.elapsed().as_secs_f32()),
            s.frames,
            s.steps,
            s.movie_frames,
            s.nested,
            s.prelude,
            s.after_loop,
            s.resets_paid,
            s.map_loads,
            self.limit_text(),
            s.game_time,
            s.wall_time,
            s.ramps,
            if self.interp { "on" } else { "off" },
            if self.models { "on" } else { "off" },
            if self.effects { "on" } else { "off" },
            if self.hud { "on" } else { "off" },
            interp::take_summary(),
        ));
        self.stats = Stats::new(Some(Instant::now()));
    }
}

impl Stats {
    const fn new(since: Option<Instant>) -> Self {
        Self {
            since,
            frames: 0,
            steps: 0,
            per_frame: [0; 6],
            movie_frames: 0,
            nested: 0,
            prelude: 0,
            after_loop: 0,
            resets_paid: 0,
            map_loads: 0,
            ramps: 0,
            game_time: 0.0,
            wall_time: 0.0,
        }
    }
}

fn state() -> MutexGuard<'static, State> {
    STATE.lock().unwrap_or_else(PoisonError::into_inner)
}

/// GameMain, or 0 outside the game.
fn game_main(cglobal: usize) -> usize {
    unsafe { read::<usize>(read::<usize>(cglobal + CGAME) + GAME_MAIN) }
}

/// The engine functions the hooks call, read from the `CALL rel32`s inside
/// the signatures, and the save worker's state word.
#[derive(Clone, Copy)]
struct Game {
    input_frame_update: InputUpdateFn,
    pc_system: GetterFn,
    pc_mouse_update: ObjectFn,
    touch_update: TouchUpdateFn,
    detect_last_device: ObjectFn,
    reset_frame_flags: ObjectFn,
    save_worker_state: usize,
}

/// `FUN_1401d2cc0(pad state, R, CPad, level mask, R+0x64514)`.
type InputUpdateFn = unsafe extern "system" fn(usize, usize, usize, usize, f32);
/// `FUN_1401d37c0(touch, R+0x20, pad state)`.
type TouchUpdateFn = unsafe extern "system" fn(usize, i32, usize);
type GetterFn = unsafe extern "system" fn() -> usize;
type ObjectFn = unsafe extern "system" fn(usize);

impl Game {
    /// The four input producers, in the frame function's order, with the
    /// arguments it builds at 0x1401c6585..0x1401c65f6.
    fn poll_input(&self, cglobal: usize, half_frame_time: f32) {
        unsafe {
            (self.input_frame_update)(
                cglobal + PAD_STATE,
                cglobal + RENDERER,
                cglobal + CPAD,
                cglobal + LEVEL_MASK,
                half_frame_time,
            );
            (self.pc_mouse_update)((self.pc_system)() + PC_MOUSE);
            (self.touch_update)(cglobal + TOUCH, read::<i32>(cglobal + INPUT_MODE), cglobal + PAD_STATE);
            (self.detect_last_device)(read::<usize>(cglobal + CGAME) + LAST_DEVICE);
        }
    }

    /// The PC save or load dialog owns the input: the loop clears the pad
    /// state before every step.
    fn save_dialog_open(&self, cgame: usize) -> bool {
        unsafe { read::<i32>(self.save_worker_state) != 0 && read::<i32>(cgame + SAVE_DIALOG_BUSY) == 0 }
    }
}

/// The cap after `cap` in F6's cycle: off, then each of `CAPS`, then off.
fn next_cap(cap: Option<f64>) -> Option<f64> {
    match cap {
        None => Some(CAPS[0]),
        Some(cap) => CAPS.into_iter().find(|&next| next < cap),
    }
}

/// Whether the frame being drawn follows no step, so the game state is what
/// the last drawn frame showed. False with the fixed step off.
pub fn idle_frame() -> bool {
    draw_side::idle_frame()
}

/// Whether the limiter hook, which runs quick start's per-frame step, is in.
pub fn frame_hook_in() -> bool {
    FRAME_HOOK.load(Relaxed)
}

/// Limiter call in the main loop (RAX = timer, XMM1 = target, RDI =
/// CGlobal): runs the other modules' per-frame work, then, once every hook of
/// the step is in, latches the keys and owns the target.
fn at_limiter(ctx: &mut Context) {
    let cglobal = ctx.rdi as usize;
    super::gpu::poll_key();
    super::characters::poll_key();
    super::grass_shadows::poll_key();
    super::hud::poll_key();
    #[cfg(feature = "autotest")]
    super::autotest::frame(cglobal);
    super::quickboot::frame(cglobal);
    if !READY.load(Relaxed) {
        return;
    }
    let mut s = state();
    if !s.started {
        s.started = true;
        if START_ON.load(Relaxed) {
            s.toggle();
        }
    }
    if game_in_front() {
        let pressed = |key: VIRTUAL_KEY| dev_key(key);
        let down = pressed(VK_F8);
        if down && !s.key_down {
            s.toggle();
        }
        s.key_down = down;
        let down = pressed(VK_F5);
        if down && !s.interp_key_down && s.on {
            s.interp = !s.interp;
            log(if s.interp { "fixed step: interpolation on (F5)" } else { "fixed step: interpolation off (F5)" });
        }
        s.interp_key_down = down;
        let down = pressed(VK_F9);
        if down && !s.models_key_down && s.on {
            s.models = !s.models;
            log(if s.models { "fixed step: models on (F9)" } else { "fixed step: models off (F9)" });
        }
        s.models_key_down = down;
        let down = pressed(VK_F4);
        if down && !s.effects_key_down && s.on {
            s.effects = !s.effects;
            log(if s.effects { "fixed step: effects on (F4)" } else { "fixed step: effects off (F4)" });
        }
        s.effects_key_down = down;
        let down = pressed(VK_F3);
        if down && !s.hud_key_down && s.on {
            s.hud = !s.hud;
            log(if s.hud { "fixed step: hud on (F3)" } else { "fixed step: hud off (F3)" });
        }
        s.hud_key_down = down;
        let down = pressed(VK_F6);
        if down && !s.cap_key_down {
            s.cap = next_cap(s.cap);
            match s.cap {
                Some(cap) => log(&format!("fixed step: frames capped at {cap} Hz (F6)")),
                None => log("fixed step: frame cap off (F6)"),
            }
        }
        s.cap_key_down = down;
    }
    // K: the vanilla draws the last batch stands for, one per paid step.
    let k = s.steps_since_draw.min(u32::from(s.paid));
    // With the blend on, the steps the drawn picture moves by: K plus the
    // change in the blend weight.
    let alpha = s.alpha();
    let smooth = if s.interp { (k as f32 + alpha - s.drawn_alpha).max(0.0) } else { k as f32 };
    s.drawn_alpha = alpha;
    draw_side::begin_frame(cglobal, s.on.then_some((k, smooth)));
    interp::begin_frame(s.on && s.interp, s.models, s.effects, s.hud, alpha);
    let presents_at_f = s.presents_at_f.take();
    let movie = unsafe { read::<usize>(cglobal + MOVIE) } != 0;
    let loading = unsafe { read::<usize>(cglobal + LOADING_CALLBACK) } != 0;
    if !s.on {
        // The game's own target, or the one-shot override that replaces it.
        if let Some(cap) = s.cap.filter(|_| !movie && !loading) {
            let over = ctx.rax as usize + LIMITER_OVERRIDE;
            unsafe {
                if read::<f64>(over) > cap {
                    write(over, cap);
                }
            }
            ctx.xmm1.f64()[0] = ctx.xmm1.f64()[0].min(cap);
        }
        return;
    }
    if presents_at_f.is_some_and(|n| unsafe { read::<u32>(cglobal + PRESENT_COUNT) } != n) {
        s.stats.after_loop += 1;
        interp::jump();
    }
    if s.stats.since.is_some_and(|t| t.elapsed() >= SUMMARY_PERIOD) {
        s.summarise();
    }
    unsafe { write::<f64>(ctx.rax as usize + LIMITER_OVERRIDE, 0.0) };
    if !movie {
        // The loading thread moves the limiter's mark 30 times a second: a longer wait would never end.
        ctx.xmm1.f64()[0] = if loading { s.limit().max(60.0) } else { s.limit() };
    } else {
        s.stats.movie_frames += 1;
    }
}

/// P, after the draw, the NOPed producers and the play-time call's load of
/// the count byte into EDX.
fn at_play_time(ctx: &mut Context, game: &Game) {
    let cglobal = ctx.rdi as usize;
    let cgame = unsafe { read::<usize>(cglobal + CGAME) };
    let (poll, dialog_count) = {
        let mut s = state();
        s.steps_since_draw = 0;
        s.presents_at_p = unsafe { read::<u32>(cglobal + PRESENT_COUNT) };
        let sum = std::mem::take(&mut s.play_sum);
        let gm = unsafe { read::<usize>(cgame + GAME_MAIN) };
        if s.on && gm != 0 {
            s.play_saved = Some((gm, unsafe { read::<f32>(gm + STEP_FACTOR) }));
            unsafe { write(gm + STEP_FACTOR, sum) };
        }
        let mut dialog_count = None;
        if s.on && game.save_dialog_open(cgame) {
            // A longer gap is a newly opened dialog: it gets one frame.
            let since = s.dialog_at.map(|at| at.elapsed().as_secs_f32()).filter(|&t| t < 0.25);
            let (count, owed) = dialog_frames(s.dialog_owed, since);
            s.dialog_at = Some(Instant::now());
            s.dialog_owed = owed;
            dialog_count = Some(count);
        }
        (!s.on || dialog_count.is_some_and(|count| count > 0), dialog_count)
    };
    if poll {
        game.poll_input(cglobal, unsafe { read::<f32>(cglobal + HALF_FRAME_TIME) });
    }
    // The save dialog's count in the count byte's place.
    if let Some(count) = dialog_count {
        ctx.rdx = count as u64;
    }
}

/// The 60 FPS frames due after `since` seconds (one if unknown), rounded so
/// that a call every 1/60 s pays one each, at most `MAX_STEPS`, and what
/// stays owed.
fn dialog_frames(owed: f32, since: Option<f32>) -> (i8, f32) {
    let owed = owed + since.map_or(1.0, |t| t * 60.0);
    let count = (owed + 0.5).floor().clamp(0.0, MAX_STEPS);
    (count as i8, (owed - count).clamp(-0.5, 0.5))
}

/// C, after the Present: plans this frame's steps.
fn at_count(ctx: &mut Context) {
    let cglobal = ctx.rdi as usize;
    let mut s = state();
    if let Some((gm, value)) = s.play_saved.take()
        && game_main(cglobal) == gm
    {
        unsafe { write(gm + STEP_FACTOR, value) };
    }
    let map_loaded = std::mem::take(&mut s.map_loaded);
    let now = Instant::now();
    let since = s.at_c.replace(now);
    if !s.on {
        return;
    }
    let measured = unsafe { (read::<f32>(cglobal + FRAME_TIME), read::<f32>(cglobal + HALF_FRAME_TIME)) };
    s.measured = measured;
    // The wall time since the last C; after a pause, the time since the last Present.
    let frame = since.map(|at| (now - at).as_secs_f32() * 60.0).filter(|&wall| wall <= MAX_STEPS);
    let frame = frame.unwrap_or(measured.0);
    s.stats.game_time += measured.0;
    s.stats.wall_time += frame;
    if map_loaded {
        s.owed = 0.0;
        s.drift = 0.0;
    }
    if unsafe { read::<u32>(cglobal + PRESENT_COUNT) }.wrapping_sub(s.presents_at_p) > 1 {
        s.stats.prelude += 1;
        interp::jump();
    }
    let steps = s.plan(frame);
    let vanilla = unsafe { read::<i8>(cglobal + STEP_COUNT) };
    // The game's count is above 1 only in fast-forward (x8 or x16 of 1): each owed step runs a whole batch.
    s.count = if vanilla > 1 { vanilla.saturating_mul(steps) } else { steps };
    s.batch = if vanilla > 1 { vanilla as u8 } else { 0 };
    s.paid = steps as u8;
    unsafe { write(cglobal + STEP_COUNT, s.count) };
}

/// D, the top of every step.
fn at_step(ctx: &mut Context, game: &Game) {
    let cglobal = ctx.rdi as usize;
    let cgame = unsafe { read::<usize>(cglobal + CGAME) };
    let (reset, poll, draw_side, interp) = {
        let mut s = state();
        let reset = std::mem::take(&mut s.reset_owed);
        if s.on {
            unsafe {
                write(cglobal + FRAME_TIME, 1.0f32);
                write(cglobal + HALF_FRAME_TIME, 0.5f32);
                s.stamp_at_step = read::<u64>(cglobal + PRESENT_STAMP);
            }
        }
        let poll = s.on && s.steps_since_draw == 0 && !game.save_dialog_open(cgame);
        // The draw side runs on paid steps. A catch-up step is a paid one with no draw since the step before.
        let catch_up = s.steps_since_draw > 0;
        let draw_side = (s.on && s.paid_step()).then_some(catch_up);
        (reset, poll.then_some(0.5 * f32::from(s.paid)), draw_side, s.on && s.interp)
    };
    if interp {
        interp::at_step(cglobal);
    }
    if let Some(catch_up) = draw_side {
        let ramps = draw_side::at_step(cglobal, catch_up);
        state().stats.ramps += ramps;
    }
    // Off, a debt exists only if the key went off before a step paid it.
    let gm = if reset { unsafe { read::<usize>(cgame + GAME_MAIN) } } else { 0 };
    if gm != 0 {
        unsafe { (game.reset_frame_flags)(gm) };
        state().stats.resets_paid += 1;
    }
    if let Some(half_frame_time) = poll {
        game.poll_input(cglobal, half_frame_time);
    }
}

/// E, after the update slot returns.
fn at_step_end(ctx: &mut Context) {
    let cglobal = ctx.rdi as usize;
    let gm = game_main(cglobal);
    let mut s = state();
    if gm != 0 && (!s.on || s.paid_step()) {
        s.play_sum += unsafe { read::<f32>(gm + STEP_FACTOR) };
    }
    s.steps_since_draw += 1;
    if !s.on {
        return;
    }
    s.stats.steps += 1;
    // Between two batches of fast-forward: the next one runs only if the
    // frame arena, with twice what a batch has taken so far, has room for it.
    let (run, batch) = (s.steps_since_draw, u32::from(s.batch));
    if batch > 1 && run.is_multiple_of(batch) && run < unsafe { read::<i8>(cglobal + STEP_COUNT) } as u32 {
        let [size, free] = unsafe { read::<[u64; 2]>(cglobal + FRAME_ARENA) };
        if free * u64::from(run / batch) < 2 * size.saturating_sub(free) {
            unsafe { write(cglobal + STEP_COUNT, run as i8) };
        }
    }
    if unsafe { read::<u64>(cglobal + PRESENT_STAMP) } != s.stamp_at_step {
        s.stats.nested += 1;
        interp::jump();
    }
    if s.interp {
        interp::at_step_end(cglobal);
    }
}

/// F, the loop exit.
fn at_loop_exit(ctx: &mut Context) {
    draw_side::end_batch();
    interp::at_loop_exit();
    let cglobal = ctx.rdi as usize;
    let mut s = state();
    if !s.on {
        return;
    }
    unsafe {
        write(cglobal + FRAME_TIME, s.measured.0);
        write(cglobal + HALF_FRAME_TIME, s.measured.1);
        s.presents_at_f = Some(read::<u32>(cglobal + PRESENT_COUNT));
    }
    s.owed -= f32::from(s.paid);
    s.stats.frames += 1;
    let bucket = (s.steps_since_draw as usize).min(5);
    s.stats.per_frame[bucket] += 1;
}

/// G, after the post slot's load into RAX.
fn at_post_slot(ctx: &mut Context) {
    let s = state();
    if s.on && s.count == 0 {
        ctx.rax = 0;
    }
}

/// H, the NOPed actor reset at the end of the 3D pass (RBP = GameMain).
fn at_reset(ctx: &mut Context, game: &Game) {
    let gm = ctx.rbp as usize;
    let yes_no = unsafe { read::<u32>(read::<usize>(gm + GM_CGAME) + STOP_FLAGS) } & STOPFLAG_YESNO != 0;
    {
        let mut s = state();
        if s.on && !yes_no {
            s.reset_owed = true;
            return;
        }
        s.reset_owed = false;
    }
    unsafe { (game.reset_frame_flags)(gm) };
}

/// Replaces each `CALL rel32` in `calls` with a NOP and installs `hook` at
/// `at`, or puts the calls back if the hook does not go in.
fn move_calls<F>(module: &ModuleInfo, tag: &str, calls: &[usize], at: usize, hook: F) -> bool
where
    F: FnMut(&mut Context) + Send + 'static,
{
    let saved: Vec<[u8; 5]> = calls.iter().map(|&call| unsafe { read(call) }).collect();
    for &call in calls {
        write_code(call, &NOP5);
    }
    if hook_at(module, tag, at, hook) {
        return true;
    }
    for (&call, bytes) in calls.iter().zip(&saved) {
        write_code(call, bytes);
    }
    false
}

/// Runs the game's update as a fixed 60 Hz step, 0 to 4 times per drawn
/// frame (in fast-forward, 0 to 4 batches of the game's 8 or 16 steps, as
/// many as its frame arena has room for),
/// while frames are drawn at up to `cap` a second, or as fast as they can
/// be with `cap` 0. A `cap` below 15 is raised to 15: 4 steps a frame at a
/// lower rate would run the game slower than real time. On from the first
/// frame if `on`; off, the game's own loop runs as it does without the fix,
/// and the hooks still go in. The camera, the models and the actors are
/// drawn between the last two steps (`interp`), and so are the effects and
/// the weather, and the popups, the billboard matrix, debris, damage numbers,
/// bubble tails, the map clock, menu tweens and the SP and EXP orbs. Trail
/// ribbons keep their 60 Hz samples; only the newest segment follows the
/// blended place. The draw's own clocks and state changes follow the steps
/// too (`draw_side`). In builds with developer keys, while the game window
/// is in front, F8 switches the step off and on, and while it runs F5
/// switches the interpolation, F9 the models and actors alone, F4 the
/// effects and the weather alone, and F3 the rest alone; F6 caps the frame
/// rate at 60, 40 or 30 FPS, or not at all, with the step on or off.
///
/// # How it was found
///
/// The main loop `FUN_1401c4910` calls the limiter `FUN_14003a920(timer,
/// 60.0)` and then `FUN_1401c5ec0(CGlobal)`, which runs one drawn frame with
/// CGlobal in RDI and the renderer R at CGlobal+0x10:
///
/// ```text
/// 0x1401c49f8  MOV  RCX,RAX / CALL FUN_14003a920   ; limiter            <- limiter hook
/// 0x1401c5f2a  CALL FUN_140021f20         ; 1 or 2 from R+0x64510, divided
///                                         ; and floored to 1; x8 or x16 in fast-forward
/// 0x1401c601a  MOV  [RDI+0x1723fc],BL     ; the step count
/// 0x1401c6027  JZ                         ; CGlobal+0x16bbb0 != 0: movie, no step
///              draw slots                 ; FUN_14028e4b0 draws the 3D
/// 0x1401c65ac  CALL FUN_1401d2cc0         ; pad and keyboard edges      <- NOP
/// 0x1401c65ba  CALL FUN_14002ae30         ; mouse                       <- NOP
/// 0x1401c65d0  CALL FUN_1401d37c0         ; touch                       <- NOP
/// 0x1401c65f6  CALL FUN_1401d44d0         ; last input device           <- NOP
/// 0x1401c65fb  MOVSX EDX,[RDI+0x1723fc]  ; the count byte, its second argument
/// 0x1401c6602  ... CALL FUN_1401b6920     ; play time, PC save dialog   <- P
/// 0x1401c6616  CALL FUN_1401c8310         ; Present
/// 0x1401c661b                                                           <- C
/// 0x1401c6640  loop top                                                 <- D
/// 0x1401c6860  CALL RAX                   ; the update slot: one step
/// 0x1401c6862  MOV  [RDI+0x1723fa],AL     ; its result                  <- E
///              JL loop top                ; i < [RDI+0x1723fc], re-read every pass
/// 0x1401c68a1  loop exit                                                <- F
/// 0x1401c6a7b  MOV  RAX,[RDI+0x172160]    ; the post slot
/// 0x1401c6a82  TEST RAX,RAX / JZ                                        <- G
/// ```
///
/// - Every Present (`FUN_14002f060`) stamps R+0x64508 (f64 ms), stores
///   R+0x64510 = clamp(ms since the last stamp, 1, 100) * 60 / 1000 and half
///   of it in R+0x64514, and adds 1 to R+0x24. The step derives every rate
///   from R+0x64510 (`FUN_14029d9e0`: the filtered factor GameMain+0x185740,
///   the actor factors and timers), and the loop body adds R+0x64514 to the
///   30 Hz counter, the sound clocks and the autosave indicator. Outside
///   fast-forward the count is 1: one step per drawn frame, of that frame's
///   length.
/// - `FUN_14028e4b0` ends with `FUN_140274a90(GameMain)` (H, 0x14028f998),
///   which clears every actor's drawn flags (+0xefb, +0xf05, +0x1a0); only a
///   step sets them again, so a second draw without a step shows no
///   characters. The call is skipped in the inactive pause and the overlay
///   menus (0x14028f96f..0x14028f993).
/// - `FUN_1401b6920` adds GameMain+0x185740 to the play time, the leader's
///   time and a countdown once per call, whatever the step count, and runs
///   the PC save dialog (`FUN_14040ac30`), which reads the input edges per
///   Present. Its iteration count is twice its second argument, the count
///   byte CGlobal+0x1723fc (`LEA ECX,[RDX+RDX]` 0x1401b6a8e, passed on
///   through `FUN_140037760` and `FUN_14040fa00`), and the frame sets that
///   byte (0x1401c601a, 1 outside fast-forward) before P. Each iteration
///   counts a held direction's repeat (`DAT_1407057c4` for one: +1 at
///   0x14040b000, a move on 1 and on every fifth count above 0x30 at
///   0x14040b006) and an input lockout down (`DAT_140707254`). While the
///   dialog works (`DAT_1406a1410 != 0` and
///   CGame+0x2c71c4 == 0, CGame = `[CGlobal+0x172178]`) the loop clears the
///   pad state before each step (0x1401c66ec..0x1401c671f).
/// - The loop passes the update slot i == 0 as its third argument
///   (0x1401c66b2), and on that step `FUN_140288610` skips the event queue
///   `FUN_14027b870` (0x140288773). The post slot runs the queue once more
///   (0x140290335). The event skip test `FUN_1402cf390` and the script
///   prompts read press edges there, and `FUN_1401d2cc0` sets an edge only on
///   the call that first sees the key down.
/// - The yes/no boxes `FUN_1403262b0` and `FUN_140325cc0` run whole frames of
///   their own (input, draw slots, update slot, Present at 60 FPS) with bit
///   0x200 of CGame+0x2ebbb0 set, nested inside a step, inside
///   `FUN_1401b6920` or inside the post slot.
/// - `FUN_14003a920` replaces its target with the one-shot timer+0x208 (200
///   from the player update, 72 from climbing) and clears it. It waits until
///   1 / target seconds have passed since the mark timer+0x10, then sets the
///   mark. The loading thread `FUN_140030550` calls it too, with the same
///   timer and a target of 30 (0x1400305a2), for as long as its frame
///   callback R+0x64618 is set, and the main loop keeps running through a
///   save's load: the thread then moves the mark every 33 ms, and a main
///   loop that waits longer than that never gets out. With a cap of 10, 15,
///   16 or 20 the game stayed on the loading logo after a save's load, its
///   main thread in that wait; at 30 and uncapped it went on.
/// - The steps take memory from the frame arena R+0x686e8 (0x4b000 bytes;
///   size at +0, bytes free at +8), which only `FUN_1401c16d0` empties, once
///   a frame after the post slot (0x1401c6aa2). `FUN_1403c8a40` returns 0
///   when it is full, and `FUN_140274660`, called from the step, writes
///   through the result unchecked (0x1402748dd). In Castaway Village, with
///   191 actors, a batch of 16 steps takes 99 KB: two batches fit, and with
///   64 steps a frame the game crashed there.
/// - `FUN_1402f0580` loads a map, only after the post slot (from the deferred
///   queue) or from a save load.
///
/// Every signature below matches once in `.text`, and no branch lands inside
/// the bytes a hook replaces. E hooks the 6-byte store alone: a longer patch
/// would cover 0x1401c6868, the target of the null-slot `JZ`. The post-slot
/// signature keeps the trailing `MOV EDX,R15D`; without it, it also matches
/// the post-slot calls of the two yes/no boxes. The save worker's state word
/// `DAT_1406a1410` comes from the loop's own test of it at 0x1401c66f5.
///
/// # Why it works
///
/// - Limiter: the target is the config's cap, or with none a rate no frame
///   reaches, and the one-shot override is cleared. While a movie plays the target
///   stays 60: the movie branch runs no step and counts Presents. F6's cap
///   lowers the target, and with the step off the override too, so the
///   limiter waits for the cap. While the loading thread runs, a cap below
///   60 gives way to 60, the game's own target, which the main loop's wait
///   reaches 16.7 ms after the thread's mark.
/// - C: an accumulator in 60 FPS frames takes the wall time since the last
///   C, read from the performance counter as the game reads it, so the
///   frame times add up to the time played. R+0x64510 read once per frame
///   does not: on the title and in menus at 240 FPS it adds up to about 6%
///   more (308 to 321 per 5 s, against 300 in the field and from the wall
///   clock). A gap longer than 4 steps (a yes/no box's frames, a load, a
///   movie, a hitch) takes R+0x64510 instead, the time since the last
///   Present clamped to 100 ms, as the game's update does, so the time a
///   box's own frames ran is not owed again. A value
///   within 5% of 1.0 counts as exactly 1.0, and its difference from 1.0
///   waits until it adds up to a whole step, so a 60 Hz display runs one step
///   per frame and a steady rate near 60 still keeps real time. Whole frames
///   become the count, at most 4: the rest is dropped, and past 66.7 ms the
///   game slows down as vanilla does, whose step takes at most 4 frames
///   (`MAX_STEPS`). A game count above 1 is fast-forward: each
///   owed step becomes a batch of that count, as each vanilla frame at 60 FPS
///   is, and is paid, so fast-forward, the play time, the pad poll and the
///   draw side keep their speed below 60 FPS. A map load empties the
///   accumulator.
/// - E, between two batches: the loop reads the count again on every pass,
///   so the count set to the steps run ends it. That happens when the frame
///   arena's free bytes are less than twice what the batches so far took on
///   average, counting all the arena holds as theirs: the next batch then
///   leaves at least one batch's worth for the post slot. The first batch
///   always runs, as in vanilla. The batches left out stay paid, so only
///   fast-forward itself slows down, in a crowded map below 30 FPS.
/// - The step's own code also takes any count above 1 as fast-forward, so a
///   catch-up frame (below 60 FPS, or after a hitch) runs its 2 to 4 steps
///   as vanilla's fast-forward runs its batch: `Field_UpdateEnvironment`
///   0x1402794a0 takes a factor of 1.0 (0x14027982a) and, with that factor
///   and the clock rate GameMain+0x185734 both 1.0, moves the map clock
///   GameMain+0x185730 halfway to the nearest whole number on each step
///   (0x14027984f); `CCharMgr::GetDrawAlpha`, called from the step
///   (0x140221842, 0x1402254d6, 0x1402fff84), advances actor+0xcdc by the
///   count while stop flag 0x8000 is set (0x14024303d), so that fade runs up
///   to 4 times as fast per step; and the loop passes the update slot
///   isLast = 0 on every step but the last (0x1401c669f..0x1401c66aa), which
///   `GameMain_Update` 0x140288610 hands to `Actors_UpdateAll` and the menu
///   updates, and on which it skips its no-menu camera block.
/// - D, every step: R+0x64510 = 1.0 and R+0x64514 = 0.5, the times of an
///   exact 60 FPS frame, so every value the step derives is the 60 FPS one.
///   F puts the measured times back for the per-Present readers and takes
///   the paid steps off the accumulator.
/// - Input: the four producers are NOPed and run at the first D of a frame,
///   with R+0x64514 times the steps the frame pays for, so a frame without a
///   step polls nothing and the pad's hold timers keep wall time. Every later
///   step and the post slot read the same edges, as in vanilla fast-forward.
///   The event queue runs only on those, so a poll per step would hide every
///   press from it on a frame with 2 or more steps. While the save dialog
///   works, P runs the producers in their own place instead, on the frames
///   where the dialog iterates: it reads them then, and the steps clear the
///   pad anyway.
/// - Save dialog: P hands it the 60 FPS frames that wall time has run since
///   the last P (rounded, at most 4) in place of the count byte: P sits
///   after the byte's load into EDX (+7 into its signature) and replaces
///   EDX. The dialog then iterates twice per 60 Hz frame at any draw rate,
///   as at 60 FPS, so its repeat and lockout keep their speed. A frame with
///   none only draws the dialog, and its input waits for the next one that
///   iterates.
/// - H turns the reset into a debt that D pays before the next step, so a
///   draw without a step before it still shows the characters. Inside a
///   yes/no box (bit 0x200) H resets at once, as the box's own frames need,
///   and that reset settles the debt.
/// - Play time: P hands `FUN_1401b6920` the sum of GameMain+0x185740 over the
///   steps the accumulator paid for since the last P, so the clocks gain wall
///   time. A fast-forward frame adds one step's value per batch, as vanilla
///   at 60 FPS adds one per frame, and the extra step that the menu update
///   `FUN_1400e69a0` requests by raising the count inside the loop
///   (0x1400e6a31) adds nothing. C puts the last step's value back.
/// - G: with no step this frame, RAX = 0 makes the `JZ` skip the post slot,
///   so events and scripts run once per step.
/// - Presents outside the frame's own: the Present count R+0x24, noted at P
///   and compared at C, catches the save dialog's yes/no box. Noted at F and
///   compared at the next limiter call, it catches a yes/no box opened from
///   the post slot (an event's, at one step per frame) or the loading thread
///   presenting after the loop; a movie frame never reaches F and compares
///   nothing. The stamp R+0x64508, noted at D and compared at E, catches a
///   yes/no box or the loading thread presenting inside a step. Each of
///   these, and a map load, is a discontinuity for the interpolation. One
///   log line every 5 s counts the frames, the steps per frame, the movie
///   frames and each of these events.
///
/// The limiter hook reads the key once per frame, before the frame, and
/// every site follows that value until the next frame; a toggle empties the
/// accumulator. Off, the game behaves as without the hooks: P runs the NOPed
/// producers in order with the frame function's arguments (nothing between
/// the calls reads their output, and the counter CGlobal+0x172400 that gates
/// the last call goes from 0 to 1 every frame, so it always runs), H calls
/// the reset at once, and the other sites change nothing.
///
/// The limiter hook goes in first and on its own: it also runs quick start,
/// the test harness and other modules' developer keys before every frame,
/// whatever becomes of the rest. Its own part waits until every other hook
/// is in, so a failed install leaves the key unread.
pub fn install(module: &ModuleInfo, on: bool, cap: u32) -> bool {
    START_ON.store(on, Relaxed);
    if (1..MIN_CAP).contains(&cap) {
        log(&format!("fixed step: frame cap {cap} raised to {MIN_CAP}, the lowest that keeps the game at full speed"));
    }
    CAP.store(if cap == 0 { 0 } else { cap.max(MIN_CAP) }, Relaxed);
    const LIMITER_SIG: &str = "0F 28 CE    48 8B C8    E8 ?? ?? ?? ??    48 8B CF    E8 ?? ?? ?? ??    85 C0    75 E4";
    const RESET_SIG: &str = "F6 85 68 57 18 00 20    75 25    48 83 BD 10 1E 00 00 00    74 13    8B 85 08 1E 00 00    \
         83 F8 03    74 10    83 C0 F7    83 F8 02    76 08    48 8B CD    E8 ?? ?? ?? ??";
    const INPUT_SIG: &str = "4C 8D 8F C8 C0 16 00    48 8D 57 10    F3 0F 11 44 24 20    48 8D 8F 48 04 12 00    \
         E8 ?? ?? ?? ??    E8 ?? ?? ?? ??    48 8D 48 68    E8 ?? ?? ?? ??";
    const TOUCH_SIG: &str = "8B 57 30    48 8D 8F B0 3E 12 00    4C 8D 87 48 04 12 00    E8 ?? ?? ?? ??    \
         FF 87 ?? ?? ?? ??    44 39 AF 00 24 17 00    7E 17    48 8B 8F 78 21 17 00    48 83 C1 60    \
         44 89 AF 00 24 17 00    E8 ?? ?? ?? ??";
    const PLAY_TIME_SIG: &str = "0F BE 97 FC 23 17 00    45 0F B6 C7    48 8B 8F 78 21 17 00    E8 ?? ?? ?? ??";
    const COUNT_SIG: &str = "48 8B 0D ?? ?? ?? ??    E8 ?? ?? ?? ??    41 8B ED    40 38 AF FC 23 17 00";
    const STEP_SIG: &str = "F3 0F 10 8F 24 45 06 00    F2 0F 10 05 ?? ?? ?? ??    0F 5A C9";
    const STEP_END_SIG: &str = "FF D0    88 87 FA 23 17 00    F3 0F 10 8F 24 45 06 00";
    const LOOP_EXIT_SIG: &str = "45 33 ED    48 8B 8F 78 21 17 00    4C 8B 64 24 68";
    const POST_SLOT_SIG: &str = "48 8B 87 60 21 17 00    48 85 C0    74 ??    48 63 8F 68 21 17 00    41 8B D7";
    const MAP_LOAD_SIG: &str = "48 8B C4    44 89 40 18    55 53 56 57 41 54 41 55 41 56 41 57    \
         48 8D A8 18 FD FF FF    48 81 EC A8 03 00 00";
    const SAVE_STATE_SIG: &str = "83 B9 C4 71 2C 00 00    75 ??    83 3D ?? ?? ?? ?? 00    74 ??";

    let tag = "fixed step";
    let site = |signature, offset| find(module, &SignatureHook { tag, signature, offset });
    let Some(limiter) = site(LIMITER_SIG, 3) else {
        return false;
    };
    if !hook_at(module, tag, limiter, at_limiter) {
        return false;
    }
    FRAME_HOOK.store(true, Relaxed);
    let (
        Some(reset),
        Some(input),
        Some(touch),
        Some(play_time),
        Some(count),
        Some(step),
        Some(step_end),
        Some(loop_exit),
        Some(post_slot),
        Some(map_load),
        Some(save_state),
    ) = (
        site(RESET_SIG, 0x29),
        site(INPUT_SIG, 0x18),
        site(TOUCH_SIG, 0x11),
        site(PLAY_TIME_SIG, 0),
        site(COUNT_SIG, 0),
        site(STEP_SIG, 0),
        site(STEP_END_SIG, 2),
        site(LOOP_EXIT_SIG, 3),
        site(POST_SLOT_SIG, 7),
        site(MAP_LOAD_SIG, 0),
        site(SAVE_STATE_SIG, 9),
    )
    else {
        return false;
    };
    // From the first producer call: +5 the PC system getter, +0xe the mouse.
    // From the touch call: +0x26 the last-device update.
    let producers = [input, input + 0xe, touch, touch + 0x26];
    let call = |at: usize| rip_target(at, 1, 5);
    let game = unsafe {
        Game {
            input_frame_update: std::mem::transmute::<usize, InputUpdateFn>(call(input)),
            pc_system: std::mem::transmute::<usize, GetterFn>(call(input + 5)),
            pc_mouse_update: std::mem::transmute::<usize, ObjectFn>(call(input + 0xe)),
            touch_update: std::mem::transmute::<usize, TouchUpdateFn>(call(touch)),
            detect_last_device: std::mem::transmute::<usize, ObjectFn>(call(touch + 0x26)),
            reset_frame_flags: std::mem::transmute::<usize, ObjectFn>(call(reset)),
            save_worker_state: rip_target(save_state, 2, 7),
        }
    };

    // Past the signature's `MOVSX EDX` (7 bytes), at the `MOVZX R8D,R15B` before the call.
    let ready = move_calls(module, tag, &producers, play_time + 7, move |ctx| at_play_time(ctx, &game))
        && move_calls(module, tag, &[reset], reset, move |ctx| at_reset(ctx, &game))
        && hook_at(module, tag, count, at_count)
        && hook_at(module, tag, step, move |ctx| at_step(ctx, &game))
        && hook_at(module, tag, step_end, at_step_end)
        && hook_at(module, tag, loop_exit, at_loop_exit)
        && hook_at(module, tag, post_slot, at_post_slot)
        && hook_at(module, tag, map_load, |_| {
            let mut s = state();
            s.map_loaded = true;
            s.stats.map_loads += 1;
            interp::map_load();
        })
        && draw_side::install(module)
        && interp::install(module);
    READY.store(ready, Relaxed);
    ready
}

#[cfg(test)]
mod tests {
    use super::{State, dialog_frames};

    /// The save dialog's frames over `calls` calls `period` seconds apart.
    fn dialog(period: f32, calls: u32) -> u32 {
        let mut owed = 0.0;
        let mut total = 0;
        for _ in 0..calls {
            let (count, rest) = dialog_frames(owed, Some(period));
            owed = rest;
            total += count as u32;
        }
        total
    }

    #[test]
    fn dialog_keeps_60_frames_a_second() {
        assert_eq!(dialog(1.0 / 60.0, 60), 60);
        assert_eq!(dialog(1.0 / 240.0, 240), 60);
        assert!((59..=61).contains(&dialog(1.0 / 144.0, 144)));
        assert_eq!(dialog(1.0 / 30.0, 30), 60);
        // Jitter around 60 FPS still pays one frame every call.
        let mut owed = 0.0;
        for i in 0..60 {
            let (count, rest) = dialog_frames(owed, Some(if i % 2 == 0 { 0.015 } else { 0.0183 }));
            owed = rest;
            assert_eq!(count, 1);
        }
        assert_eq!(dialog_frames(0.0, None).0, 1);
    }

    /// Steps paid over `frames` frames that each measure `frame`.
    fn steps(frame: f32, frames: u32) -> f32 {
        let mut s = State::new();
        let mut paid = 0.0;
        for _ in 0..frames {
            s.owe(frame);
            let whole = s.owed.floor();
            s.owed -= whole;
            paid += whole;
        }
        paid
    }

    #[test]
    fn snapped_frames_keep_real_time() {
        assert_eq!(steps(1.0, 600), 600.0);
        assert!((steps(60.0 / 58.0, 580) - 600.0).abs() <= 1.0);
        assert!((steps(60.0 / 62.0, 620) - 600.0).abs() <= 1.0);
    }

    #[test]
    fn jitter_around_60_runs_one_step_per_frame() {
        let mut s = State::new();
        for i in 0..600 {
            s.owe(if i % 2 == 0 { 0.97 } else { 1.03 });
            assert_eq!(s.owed.floor(), 1.0);
            s.owed -= 1.0;
        }
    }

    /// Alpha at the draw after each of `frames` frames that measure `frame`,
    /// as C plans the steps and F pays them.
    fn alphas(frame: f32, frames: usize) -> Vec<f32> {
        let mut s = State::new();
        (0..frames)
            .map(|_| {
                let steps = s.plan(frame);
                s.owed -= f32::from(steps);
                s.alpha()
            })
            .collect()
    }

    #[test]
    fn alpha_is_the_step_left_over() {
        // 60 Hz snaps to one step a frame: the draw shows prev.
        assert!(alphas(1.0, 120).iter().all(|&a| a == 0.0));
        assert!(alphas(1.03, 120).iter().all(|&a| a == 0.0));
        assert_eq!(alphas(0.25, 8), [0.25, 0.5, 0.75, 0.0, 0.25, 0.5, 0.75, 0.0]);
        // A catch-up frame pays 2 of 2.5 steps; past the cap the rest is dropped.
        assert_eq!(alphas(2.5, 1), [0.5]);
        assert_eq!(alphas(6.25, 1), [0.25]);
        // Past a whole step owed, the weight is 1.
        let mut s = State::new();
        s.owed = 3.5;
        assert_eq!(s.alpha(), 1.0);
    }

    #[test]
    fn f6_cycles_the_caps_then_off() {
        let seen: Vec<_> = std::iter::successors(Some(None), |&cap| Some(super::next_cap(cap))).take(5).collect();
        assert_eq!(seen, [None, Some(60.0), Some(40.0), Some(30.0), None]);
    }
}
