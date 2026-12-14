//! The draw window: the state the draw reads, blended between the last two
//! steps.

mod camera;
mod effects;
mod hud;
mod models;
mod weather;

use std::sync::{Mutex, MutexGuard, PoisonError};

use grapnel::Context;

pub(super) use models::objects;
use super::game_main;
use crate::utils::{ModuleInfo, SignatureHook, find, hook_at, log, read};

/// Cuts logged per summary period; the rest are only counted.
const LOGGED_CUTS: u32 = 10;

/// State that the draw reads and the step writes, shown between two steps.
///
/// D copies the live state as `prev` before every step. A reads the live
/// state as `cur`, which holds the last step and whatever ran after it,
/// writes the blend in place and keeps `cur`; B writes `cur` back. A channel
/// tests its own discontinuities at A and then shows `cur`, as it does when
/// the window asks for a snap.
trait Channel: Send {
    /// D, before every step: `prev` is the live state.
    fn snapshot(&mut self, cglobal: usize);
    /// E, after every step.
    fn step_end(&mut self, _cglobal: usize) {}
    /// A: takes `cur`, sets `prev = cur` on `snap` or on a discontinuity of
    /// its own (returned), then writes `prev + (cur - prev) * alpha` in place.
    fn open(&mut self, cglobal: usize, alpha: f32, snap: bool) -> Option<Cut>;
    /// B: writes back what A wrote over, if A wrote.
    fn close(&mut self, cglobal: usize);
    /// Interpolation switched on or off: nothing kept from before is valid.
    fn forget(&mut self);
}

/// A channel's discontinuity between `prev` and `cur`.
struct Cut {
    what: &'static str,
    detail: String,
}

struct Window {
    /// The fixed step and its interpolation both on; the limiter hook sets it before each frame.
    active: bool,
    /// The last step's weight in the next draw, set with `active`.
    alpha: f32,
    /// A discontinuity since the last D: the next A shows `cur`.
    jump: bool,
    channels: Vec<Box<dyn Channel>>,
    stats: Stats,
}

#[derive(Default)]
struct Stats {
    blended: u32,
    snapped: u32,
    cuts: u32,
    by_what: Tally,
}

impl Stats {
    const NEW: Self = Self { blended: 0, snapped: 0, cuts: 0, by_what: Tally::NEW };

    fn count(&mut self, cut: Cut) {
        self.cuts += 1;
        self.by_what.add(cut.what);
        if self.cuts <= LOGGED_CUTS {
            log(&format!("fixed step: camera cut, {}", cut.detail));
        }
    }
}

/// Every site runs on the main thread. A site may take this lock while it
/// holds the fixed step's, never the other way round.
static WINDOW: Mutex<Window> =
    Mutex::new(Window { active: false, alpha: 0.0, jump: false, channels: Vec::new(), stats: Stats::NEW });

fn window() -> MutexGuard<'static, Window> {
    WINDOW.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Called by the limiter hook before every frame: `active` with the fixed
/// step and F5 both on, `models` with F9 on, `effects` with F4 on, `hud`
/// with F3 on.
pub(super) fn begin_frame(active: bool, models: bool, effects: bool, hud: bool, alpha: f32) {
    let mut w = window();
    if active != w.active {
        w.channels.iter_mut().for_each(|c| c.forget());
        w.jump = true;
        w.stats = Stats::NEW;
    }
    models::enable(active && models);
    effects::enable(active && effects);
    weather::enable(active && effects);
    hud::enable(active && hud);
    w.active = active;
    w.alpha = alpha;
}

/// A discontinuity for every channel: the next draw shows the last step
/// unless another step runs first.
pub(super) fn jump() {
    window().jump = true;
}

/// `Map_Load`.
pub(super) fn map_load() {
    jump();
    models::clear();
}

/// F, the loop exit.
pub(super) fn at_loop_exit() {
    models::end_steps();
}

/// D, while interpolation runs.
pub(super) fn at_step(cglobal: usize) {
    let mut w = window();
    w.jump = false;
    w.channels.iter_mut().for_each(|c| c.snapshot(cglobal));
}

/// E, while interpolation runs.
pub(super) fn at_step_end(cglobal: usize) {
    window().channels.iter_mut().for_each(|c| c.step_end(cglobal));
}

/// The counts since the last call or since interpolation switched on, for
/// the fixed step's summary.
pub(super) fn take_summary() -> String {
    let s = std::mem::take(&mut window().stats);
    let (models, effects, hud) = (models::take_summary(), effects::take_summary(), hud::take_summary());
    let weather = weather::take_summary();
    format!(
        "{} frames blended, {} snapped, {} camera cuts{}, {models}, {effects}, {hud}, {weather}",
        s.blended, s.snapped, s.cuts, s.by_what
    )
}

/// A, before the draw (RDI = CGlobal).
fn at_draw_start(ctx: &mut Context) {
    let cglobal = ctx.rdi as usize;
    let mut w = window();
    if !w.active {
        return;
    }
    let snap = std::mem::take(&mut w.jump);
    let alpha = w.alpha;
    let Window { channels, stats, .. } = &mut *w;
    for channel in channels.iter_mut() {
        if let Some(cut) = channel.open(cglobal, alpha, snap) {
            stats.count(cut);
        }
    }
    stats.blended += 1;
    stats.snapped += u32::from(snap);
}

/// B, after the draw (RDI = CGlobal).
fn at_draw_end(ctx: &mut Context) {
    let cglobal = ctx.rdi as usize;
    window().channels.iter_mut().rev().for_each(|c| c.close(cglobal));
}

/// `a + (b - a) t`: `a` at t = 0, and `a` again for any t when `b == a`.
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

fn mix<const N: usize>(a: [f32; N], b: [f32; N], t: f32) -> [f32; N] {
    std::array::from_fn(|i| lerp(a[i], b[i], t))
}

fn distance(a: [f32; 3], b: [f32; 3]) -> f32 {
    (0..3).map(|i| (a[i] - b[i]).powi(2)).sum::<f32>().sqrt()
}

/// Counts by cause, shown as " (cause n, ...)" after a total, or nothing.
#[derive(Default)]
struct Tally(Vec<(&'static str, u32)>);

impl Tally {
    const NEW: Self = Self(Vec::new());

    fn add(&mut self, what: &'static str) {
        match self.0.iter_mut().find(|(w, _)| *w == what) {
            Some((_, n)) => *n += 1,
            None => self.0.push((what, 1)),
        }
    }
}

impl std::fmt::Display for Tally {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        if self.0.is_empty() {
            return Ok(());
        }
        let what: Vec<String> = self.0.iter().map(|(what, n)| format!("{what} {n}")).collect();
        write!(f, " ({})", what.join(", "))
    }
}

/// The entries of a game list that are not null: the array of pointers
/// whose address is at `list_at`, with an i32 count at `count_at`, read as
/// at most `max`.
///
/// # Safety
///
/// `list_at` and `count_at` are the list's array and count, and the array
/// has room for `max` pointers.
unsafe fn pointers(list_at: usize, count_at: usize, max: i32) -> Vec<usize> {
    unsafe {
        let list = read::<usize>(list_at);
        let count = if list == 0 { 0 } else { read::<i32>(count_at).clamp(0, max) };
        (0..count as usize).map(|i| read::<usize>(list + i * 8)).filter(|&entry| entry != 0).collect()
    }
}

/// Shows the state the draw reads between the last two fixed steps, at the
/// point of the frame the accumulator has reached, instead of the last step
/// alone. Runs while the fixed step runs; in builds with developer keys F5
/// switches it off and on, and every F8 switch-on turns it on. Its channels
/// are the field camera (`camera`), the models with their actors
/// (`models`), the effect elements (`effects`), the popups, the billboard
/// matrix, debris, damage numbers, bubble tails, the map clock, menu tweens
/// and the SP and EXP orbs (`hud`), and the rain, snow and spore quads
/// (`weather`).
///
/// # How it was found
///
/// `FUN_1401c5ec0` (CGlobal in RDI) draws the frame before it steps:
///
/// ```text
/// 0x1401c630f  MOVZX EAX,byte [RDI+0x1723fa] ; the last step's result
/// 0x1401c631e  JZ   0x1401c6430              ; 0: the 2D-only path (draw2 slot at 0x1401c64b6)
/// 0x1401c6337  CALL Gfx_SetRenderState       ;                                  <- A
/// 0x1401c6356  CALL RAX                      ; the draw slot +0x172118, the 3D
/// 0x1401c638c  CALL RAX                      ; the draw2 slot +0x172130, the 2D
/// 0x1401c638e  CALL CRipple_DrawScreen       ; 0x140266480
/// 0x1401c6418  CALL Gfx_SetRenderState
/// 0x1401c641d  MOVZX EAX,byte [RDI+0x1723fa] ;                                  <- B
///              ... play time, Present, the step loop D..E, F, the post slot
/// ```
///
/// - Every branch between A and B lands between them, and B follows the last
///   call, so every A reaches B with nothing drawn after it.
/// - The draws outside the window: the 2D-only path; the yes/no boxes, whose
///   frames call the slots themselves from inside a step, the play-time call
///   or the post slot; the movie branch, which reaches neither A nor the
///   step loop; and the loading thread, which `Frame_Begin` 0x1401c4800 stops
///   (`Loading_Stop` 0x1401c00d0) before A.
/// - The draw copies what it reads from the game's objects into its command
///   cue as it records (`Gfx_UploadCB` 0x14002b800, `Mesh_BuildDrawConstants`
///   0x1403040b0), so the cue's later replay does not read them again.
///
/// Both signatures match once in `.text`, and no branch lands inside the
/// bytes either hook replaces (A: the `CALL rel32`; B: the 7-byte `MOVZX`).
///
/// # Why it works
///
/// - Alpha: the accumulator after the last loop exit, in steps, at most 1:
///   the part of a step that wall time has run past the last step paid.
///   A frame without a step keeps adding to it. With the 60 Hz snap it is 0
///   on every frame of a 60 Hz display; at 240 Hz it runs 0, 0.25, 0.5,
///   0.75; a frame that pays 2 of 2.5 owed steps draws at 0.5.
/// - prev is copied at every D, and cur read at A, so the draw always blends
///   across one step, the last one: the canonical fixed-step rule. cur holds
///   the post slot and the deferred work that ran after the step too. The
///   draw shows the state one step behind the last one at alpha 0, 16.7 ms
///   later than the step alone.
/// - B writes cur back, so every step, the post slot and the draws outside
///   the window read only the values the steps wrote. A frame without a step
///   reads cur again at A and blends further along.
/// - A discontinuity makes A show cur (prev = cur until the next D): a map
///   load (`FUN_1402f0580`), a Present inside a step (the stamp changed from
///   D to E), Presents in the prelude (the Present count moved by more than
///   one from P to C), Presents after the step loop (it moved from F to the
///   next limiter call), and interpolation switching on. Each of these ran
///   steps of a yes/no box or showed a loading screen between prev and cur.
///   The next D clears it: prev is then taken after the jump. Each channel
///   adds its own.
/// - Off, A returns at once, B finds nothing to write back, and D and E are
///   not called: the game behaves as with the fixed step alone. Switching
///   on or off makes every channel forget what it kept, and starts the
///   counts and the cut log lines afresh.
pub(super) fn install(module: &ModuleInfo) -> bool {
    const DRAW_START_SIG: &str = "41 8D 56 17    48 8D 4F 10    E8 ?? ?? ?? ??    48 8B 87 18 21 17 00";
    const DRAW_END_SIG: &str = "41 8D 51 1E    E8 ?? ?? ?? ??    0F B6 87 FA 23 17 00";

    let tag = "fixed step (interpolation)";
    let site = |signature, offset| find(module, &SignatureHook { tag, signature, offset });
    let (Some(start), Some(end)) = (site(DRAW_START_SIG, 8), site(DRAW_END_SIG, 9)) else {
        return false;
    };
    let Some(camera) = camera::install(module, tag) else {
        return false;
    };
    let Some(models) = models::install(module, tag) else {
        return false;
    };
    let Some(hud) = hud::install(module, tag) else {
        return false;
    };
    let Some(weather) = weather::install(module, tag) else {
        return false;
    };
    window().channels.extend([
        Box::new(camera) as Box<dyn Channel>,
        Box::new(models),
        Box::new(effects::channel()),
        Box::new(hud),
        Box::new(weather),
    ]);
    hook_at(module, tag, end, at_draw_end) && hook_at(module, tag, start, at_draw_start)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lerp_keeps_its_ends() {
        assert_eq!(lerp(1.25, 7.5, 0.0), 1.25);
        assert_eq!(lerp(0.1, 0.1, 0.37), 0.1);
        assert_eq!(lerp(-2.0, 2.0, 0.75), 1.0);
        assert_eq!(mix([0.0, 4.0], [1.0, 8.0], 0.25), [0.25, 5.0]);
    }
}
