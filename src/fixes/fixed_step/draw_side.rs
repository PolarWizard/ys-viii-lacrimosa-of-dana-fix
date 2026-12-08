//! The draw's own state changes, paced by the fixed step instead of the
//! drawn frame.

use std::sync::atomic::{AtomicI8, AtomicI32, AtomicU32, AtomicUsize, Ordering::Relaxed};
use std::sync::{Mutex, MutexGuard, PoisonError};

use grapnel::Context;
use windows::Win32::System::Threading::GetCurrentThreadId;

use super::{CGAME, GAME_MAIN, STEP_COUNT, STOP_FLAGS, STOPFLAG_YESNO};
use crate::utils::{ModuleInfo, SignatureHook, find, hook_at, log, read, write};

// Actor fields.
const TARGET_ALPHA: usize = 0x5dc; // f32, the targeting fade
const PARENT: usize = 0x8b0;
const AILMENTS: usize = 0xa60; // f32 timers; only the first 8 move
const HP: usize = 0x1088;
const LINKED_HP: usize = 0x36a8;
const IS_SUB_PART: usize = 0x320; // vftable slot 100

// GameMain fields.
const WORLD_STEP: usize = 0x185738;
const MENU: usize = 0x1e10;
const TRACKED: usize = 0x181640; // 32 rows of 0x30: actor +0x0, live +0x8 >= 0, row +0x24
const HUD_MODE: usize = 0x18576c;
const HUD_ALPHA: usize = 0x1857ac;
const MINIMAP_ALPHA: usize = 0x1857c8;

// CGame fields.
const MINIGAME: usize = 0x2c7070;
const MINIMAP_MODE: usize = 0x2c7100;
const LEADER: usize = 0x2e61f8;
const BOSS: usize = 0x2e6238;
const MINIMAP_DEBOUNCE: usize = 0x2f204a;

const POPUP_Y: usize = 0xf4;
const MENCAP_ALPHA: usize = 0x38;

/// K, the steps the accumulator paid for in the last batch, while the draw
/// side runs; -1 otherwise. The limiter hook sets it before each frame, with
/// the two values below.
static STEPS: AtomicI32 = AtomicI32::new(-1);
static CGLOBAL: AtomicUsize = AtomicUsize::new(0);
static MAIN_THREAD: AtomicU32 = AtomicU32::new(0);

/// The game's count byte, kept while the draw-alpha call reads K there.
static GAME_COUNT: AtomicI8 = AtomicI8::new(0);

/// The actors the last draw would have ramped, each with its target. D
/// replays them once per paid step and F clears them.
static RAMPS: Mutex<Vec<(usize, f32)>> = Mutex::new(Vec::new());

fn ramps() -> MutexGuard<'static, Vec<(usize, f32)>> {
    RAMPS.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Called by the limiter hook before every frame: `steps` is `None` while
/// the fixed step or the draw side is off.
pub(super) fn begin_frame(cglobal: usize, steps: Option<u32>) {
    CGLOBAL.store(cglobal, Relaxed);
    MAIN_THREAD.store(unsafe { GetCurrentThreadId() }, Relaxed);
    STEPS.store(steps.map_or(-1, |k| k as i32), Relaxed);
}

/// Whether the caller runs on the main loop's thread.
pub(super) fn on_main_thread() -> bool {
    MAIN_THREAD.load(Relaxed) == unsafe { GetCurrentThreadId() }
}

/// K for a draw-side site; `None` where the draw keeps its own pacing: the
/// draw side off, a thread other than the main loop's (the loading screen),
/// or the frames of a yes/no box, which run their own 60 FPS steps.
fn draw_steps() -> Option<u32> {
    let steps = STEPS.load(Relaxed);
    if steps < 0 || !on_main_thread() {
        return None;
    }
    let cgame = unsafe { read::<usize>(CGLOBAL.load(Relaxed) + CGAME) };
    (unsafe { read::<u32>(cgame + STOP_FLAGS) } & STOPFLAG_YESNO == 0).then_some(steps as u32)
}

/// One step of the targeting fade, as the main pass leaves it: toward
/// `target` by `d`, floored at 0 on the way down and capped at the target on
/// the way up (0x140240b58..0x140240bbb), then 0 below 0.001 (0x140240bd3),
/// the value 0x140240c0d stores back.
fn ramp(alpha: f32, target: f32, d: f32) -> f32 {
    let alpha = if alpha > target {
        let alpha = alpha - d;
        if 0.0 > alpha { 0.0 } else { alpha }
    } else if target > alpha {
        let alpha = d + alpha;
        if alpha >= target { target } else { alpha }
    } else {
        alpha
    };
    if 0.001 > alpha { 0.0 } else { alpha }
}

/// The ramp in `CCharMgr::Draw` (RDI = actor, XMM6 = target): records the
/// actor and makes the draw's own ramp a no-op.
fn at_ramp(ctx: &mut Context) {
    if draw_steps().is_none() {
        return;
    }
    let actor = ctx.rdi as usize;
    let target = ctx.xmm6.f32()[0];
    let mut ramps = ramps();
    match ramps.iter_mut().find(|r| r.0 == actor) {
        Some(r) => r.1 = target,
        None => ramps.push((actor, target)),
    }
    ctx.xmm6.f32()[0] = unsafe { read::<f32>(actor + TARGET_ALPHA) };
}

/// D, on a step the accumulator paid for while the draw side runs: one ramp
/// step for each recorded actor, and on a catch-up step the HUD's ailment
/// hand-off. Returns the ramp steps run.
pub(super) fn at_step(cglobal: usize, catch_up: bool) -> u32 {
    let cgame = unsafe { read::<usize>(cglobal + CGAME) };
    let gm = unsafe { read::<usize>(cgame + GAME_MAIN) };
    if gm == 0 {
        return 0;
    }
    let d = unsafe { read::<f32>(gm + WORLD_STEP) } * 0.1;
    let ramps = ramps();
    for &(actor, target) in ramps.iter() {
        let alpha = unsafe { read::<f32>(actor + TARGET_ALPHA) };
        let next = ramp(alpha, target, d);
        if next != alpha {
            unsafe { write(actor + TARGET_ALPHA, next) };
        }
    }
    let count = ramps.len() as u32;
    drop(ramps);
    if catch_up {
        hand_off_ailments(cgame, gm);
    }
    count
}

/// F: the batch is over.
pub(super) fn end_batch() {
    ramps().clear();
}

/// The HUD pass's ailment hand-off, under the gates the draw tests on the
/// way from its draw2 slot to 0x1402b0609.
fn hand_off_ailments(cgame: usize, gm: usize) {
    // The last step's result at CGlobal+0x1723fa is non-zero on every catch-up
    // step: the loop stops on a 0.
    let hud = unsafe {
        let page = if read::<usize>(gm + MENU) != 0 {
            read::<i32>(gm + HUD_MODE) == 4
        } else {
            read::<i32>(cgame + MINIMAP_MODE) != 1
        };
        read::<usize>(cgame + LEADER) != 0
            && read::<i32>(cgame + MINIGAME) == 0
            && page
            && read::<f32>(gm + HUD_ALPHA) > 0.01
    };
    if !hud {
        return;
    }
    let boss = unsafe { read::<usize>(cgame + BOSS) };
    for row in 0..32 {
        let Some(slot) = (0..32)
            .map(|i| gm + TRACKED + i * 0x30)
            .find(|&slot| unsafe { read::<i32>(slot + 8) >= 0 && read::<i32>(slot + 0x24) == row })
        else {
            break;
        };
        let part = unsafe { read::<usize>(slot) };
        if part == 0 || part == boss || !is_sub_part(part) {
            continue;
        }
        let parent = unsafe { read::<usize>(part + PARENT) };
        if unsafe { read::<i32>(part + LINKED_HP) != 0 || read::<f32>(part + HP) < 1.0 } || parent == 0 {
            continue;
        }
        for i in 0..8 {
            let timer = unsafe { read::<f32>(part + AILMENTS + 4 * i) };
            if timer > 0.0 {
                unsafe {
                    write(parent + AILMENTS + 4 * i, timer);
                    write(part + AILMENTS + 4 * i, 0.0f32);
                }
                log(&format!("fixed step: catch-up step moved ailment {i} from part {part:#x} to {parent:#x}"));
            }
        }
    }
}

/// The actor's vftable slot 100: 1 for a `CSubAtari` part, 0 for every
/// other actor class.
fn is_sub_part(actor: usize) -> bool {
    unsafe {
        let call = read::<usize>(read::<usize>(actor) + IS_SUB_PART);
        std::mem::transmute::<usize, unsafe extern "C" fn(usize) -> u32>(call)(actor) != 0
    }
}

// The clock sites: K is never 1 here, the draw's own advance.

fn scale_xmm0(ctx: &mut Context, k: u32) {
    ctx.xmm0.f32()[0] *= k as f32;
}

fn scale_xmm1(ctx: &mut Context, k: u32) {
    ctx.xmm1.f32()[0] *= k as f32;
}

/// EAX = old - 1, of a count that stops at 0.
fn count_down(ctx: &mut Context, k: u32) {
    ctx.rax = (ctx.rax as i32 + 1 - k as i32).max(0) as u32 as u64;
}

/// EAX = old + 1, of a count that stops at R8D.
fn count_up(ctx: &mut Context, k: u32) {
    ctx.rax = (ctx.rax as i32 - 1 + k as i32).min(ctx.r8 as i32) as u32 as u64;
}

/// AL = old - 1, of the zone fade that stops at 0.
fn zone_fade_out(ctx: &mut Context, k: u32) {
    let al = (i32::from(ctx.rax as u8) + 1 - k as i32).max(0);
    ctx.rax = ctx.rax & !0xff | al as u64;
}

/// AL = old + 1, of the zone fade that stops at 30.
fn zone_fade_in(ctx: &mut Context, k: u32) {
    let al = (i32::from(ctx.rax as u8) - 1 + k as i32).min(30);
    ctx.rax = ctx.rax & !0xff | al as u64;
}

/// Before the debounce's `INC word [RDX+0x2f204a]` (RDX = CGame).
fn minimap_debounce(ctx: &mut Context, k: u32) {
    let at = ctx.rdx as usize + MINIMAP_DEBOUNCE;
    unsafe { write(at, read::<u16>(at).wrapping_add(k as u16).wrapping_sub(1)) };
}

/// Before the draw-alpha call, which scales its advance by the count byte.
fn draw_alpha_count(_: &mut Context, k: u32) {
    let at = CGLOBAL.load(Relaxed) + STEP_COUNT;
    GAME_COUNT.store(unsafe { read(at) }, Relaxed);
    unsafe { write(at, k as i8) };
}

/// After the draw-alpha call, under the same gate: the game's count goes back.
fn restore_count(_: &mut Context, _: u32) {
    unsafe { write(CGLOBAL.load(Relaxed) + STEP_COUNT, GAME_COUNT.load(Relaxed)) };
}

/// Before `Math_LerpLinear(a = XMM0, b = XMM1, t = XMM2)`, which returns
/// (b - a) t + a: K - 1 lerps here, the last one in the call.
fn hud_fade(ctx: &mut Context, k: u32) {
    let (b, t) = (ctx.xmm1.f32()[0], ctx.xmm2.f32()[0]);
    if k == 0 {
        ctx.xmm2.f32()[0] = 0.0;
        return;
    }
    let a = &mut ctx.xmm0.f32()[0];
    for _ in 1..k {
        *a = (b - *a) * t + *a;
    }
}

/// XMM0 = old + 0.01 (old below 0.05) or old + 0.1; the cap at 1 follows.
fn minimap_rise(ctx: &mut Context, k: u32) {
    let mut alpha = unsafe { read::<f32>(ctx.rax as usize + MINIMAP_ALPHA) };
    for _ in 0..k {
        alpha += if alpha < 0.05 { 0.01 } else { 0.1 };
    }
    ctx.xmm0.f32()[0] = alpha;
}

/// XMM1 = old - 0.1; the floor at 0 follows.
fn minimap_fall(ctx: &mut Context, k: u32) {
    let mut alpha = unsafe { read::<f32>(ctx.rax as usize + MINIMAP_ALPHA) };
    for _ in 0..k {
        alpha -= 0.1;
    }
    ctx.xmm1.f32()[0] = alpha;
}

/// XMM0 = old - 0.1 if old > 0, else 0; nothing clamps after it.
fn minimap_hide(ctx: &mut Context, k: u32) {
    let mut alpha = unsafe { read::<f32>(ctx.rax as usize + MINIMAP_ALPHA) };
    for _ in 0..k {
        alpha = if alpha > 0.0 { alpha - 0.1 } else { 0.0 };
    }
    ctx.xmm0.f32()[0] = alpha;
}

/// XMM0 = 0.96 old + XMM2, old = popup+0xf4 (RAX = popup).
fn popup_glide(ctx: &mut Context, k: u32) {
    let c = ctx.xmm2.f32()[0];
    let mut y = unsafe { read::<f32>(ctx.rax as usize + POPUP_Y) };
    for _ in 0..k {
        y = y * 0.96 + c;
    }
    ctx.xmm0.f32()[0] = y;
}

/// XMM0 = old ± 2.5, old = menu+0x38 (RCX = menu); XMM1 is that value
/// clamped to 0..12.
fn mencap_fade(ctx: &mut Context, k: u32) {
    let old = unsafe { read::<f32>(ctx.rcx as usize + MENCAP_ALPHA) };
    let alpha = (old + k as f32 * (ctx.xmm0.f32()[0] - old)).min(12.0);
    ctx.xmm1.f32()[0] = if alpha > 0.0 { alpha } else { 0.0 };
}

/// Paces the draw's own state changes by the fixed step: each advances
/// once per step the accumulator pays for, as at 60 FPS, instead of once per
/// drawn frame. Runs only while the fixed step runs; F7 switches it off and
/// on, and every F8 switch-on turns it on.
///
/// # How it was found
///
/// Every function reachable from the draw slots, from 0x1401c6337 to
/// 0x1401c641d of `FUN_1401c5ec0`, with the virtual and pointer calls
/// resolved through the vftables, was scanned for stores that outlive the
/// frame. GM is GameMain, CGame+0x251bf8.
///
/// - `CCharMgr::Draw` 0x1402406b0 moves actor+0x5dc toward a target once per
///   main-pass draw (0x140240b58..0x140240bbb; the shadow pass, GM+0x1dd48
///   != 0, branches away at 0x140240b4b): down by GM+0x185738 x 0.1 and
///   floored at 0, or up and capped at the target. The draw's colour takes
///   the result, 0 below 0.001 (0x140240bd3), and the main pass stores the
///   colour back at +0x5d0, alpha at +0x5dc (0x140240c0d). The target in
///   XMM6 is 0, half the draw alpha, or the full alpha within GM+0x19a714 of
///   the leader, for actors with a type-4 entry among the six bytes at
///   actor+0x10b0. `FUN_1402a5680` rejects a target at 0.01 or below, and
///   the target pickers and the homing effects read the value: the draw rate
///   decides when a hidden actor can be targeted.
/// - `FUN_1402affd0`, the HUD's status draw, moves the ailment timers
///   +0xa60[i] of a `CSubAtari` part (vftable slot 100 returns 1) to its
///   parent +0x8b0 and zeroes the part's (0x1402b0600..0x1402b0622). Until it
///   moves, the ailment ticks on the part every step. On the way from the
///   draw2 slot `FUN_14028d8e0` the draw tests: GM and the leader
///   CGame+0x2e61f8 set (0x14028d945, 0x14028d94e), the last step's result
///   CGlobal+0x1723fa (0x14028d963), CGame+0x2c7070 == 0 (0x14028da72),
///   GM+0x18576c == 4 while a menu is open (GM+0x1e10 set), else
///   CGame+0x2c7100 != 1 (0x14028da7f..0x14028dc3b), and the HUD alpha
///   GM+0x1857ac > 0.01 (0x1402af12f). The part must be a row of the
///   tracked-enemy table GM+0x181640, walked by row number from 0 to the
///   first missing one (`FUN_140341890`), with +0x36a8 == 0, not the boss
///   CGame+0x2e6238 (0x1402afa3e..0x1402afa65), HP +0x1088 >= 1
///   (0x1402b0014), the parent set (0x1402b05d5) and the timer > 0
///   (0x1402b05c4). The display map at 0x1406901e0 is -1 for ailments 8..14
///   (0x1402b04c7), so only 0..7 move. Apart from an HP clamp to the
///   maximum, which the step applies too, only the step writes the fields
///   the gates read.
/// - Twenty clock sites, each advanced once per draw and read only by the
///   draw:
///   - the fishing catch animation in `FUN_140157800`: its dt XMM1 at the
///     call 0x1401579a2;
///   - the pause fade GM+0x19a8fc += GM+0x18573c (XMM0, 0x1402b9506);
///   - the popup countdown GM+0x18577c -= 1 (EAX, 0x14028dfb1);
///   - the draw alpha call 0x140240c1a: while stop flag 0x8000 is set, its
///     callees advance actor+0xcdc by the count byte CGlobal+0x1723fc
///     (0x14024303d), which at the draw holds the count the frame function
///     wrote at 0x1401c601a, 1 outside fast-forward. After the draw, the
///     play-time call (0x1401c65fb) and the fixed step's C read the byte;
///   - the minimap mode debounce `INC word [CGame+0x2f204a]` 0x140285ef4,
///     latched at 2;
///   - `FUN_14037d060`'s zone fade node+0x10e, one of 30 per drawn pass,
///     down (AL, 0x14037d746) or up (AL, 0x14037d76b);
///   - the boss glows of `BOSS_O::CMonsB163::Draw` +0x86b0 (0x1400783f7)
///     and `BOSS_O::CMonsB165::Draw` +0xb0cc and +0xb0d0 (0x140078503,
///     0x1400785ec), each -= actor+0xe0 x 0.1 (XMM0);
///   - the menu character clock R2+0x7ca8 += actor+0xe0 (XMM0, 0x1400bc3a8,
///     and 0x1400bc41d after a reseed), R2 = the RSF work block;
///   - the RSF fade counter R2+0x7cb0, int, up to R2+0x7cb4 (R8D) (EAX,
///     0x1400c459f) or down to 0 (EAX, 0x1400c460a). The save and load flow
///     waits until it reaches R2+0x7cb4;
///   - the HUD gauge fade GM+0x1857b4 = lerp(old, target, 0.2) through
///     `FUN_1401ce160`, which returns (b - a) t + a (call 0x1402a8ca1);
///   - the minimap alpha GM+0x1857c8: up by 0.01 below 0.05, else by 0.1
///     (XMM0, 0x1402b2de9), down by 0.1 while the HUD alpha is 0 (XMM1,
///     0x1402b2e17), or down by 0.1 to 0 while the map is hidden (XMM0,
///     0x1402b88ff);
///   - the battle popup glide popup+0xf4 = 0.96 old + XMM2 (XMM0,
///     0x140346ffc; 0x140347005 stores it);
///   - the "mencap" overlay alpha menu+0x38, ± 2.5 per draw, clamped to
///     0..12 (XMM1, 0x1400e6d32).
///
/// Every signature below matches once in `.text`, and no branch lands
/// inside the bytes a hook replaces.
///
/// # Why it works
///
/// - K: before each frame draws, the limiter hook publishes the steps the
///   accumulator paid for in the last batch: the vanilla draws that batch
///   stands for. At 60 FPS vanilla draws once per paid step, so a clock that
///   gains K draw advances per draw gains one per paid step. A frame without
///   a step advances nothing, and a catch-up frame advances 2 to 4. A
///   fast-forward frame pays for one step, and the extra step that closing a
///   menu requests (0x1400e6a31, 0x1402892f1) pays for none: vanilla at 60
///   FPS draws once for each of those batches. K = 1 leaves the draw's own
///   code alone. Off the main thread (the loading screen draws from its own)
///   and inside a yes/no box's frames (bit 0x200 of CGame+0x2ebbb0), which
///   run their own steps at 60, every site keeps vanilla behaviour.
/// - Clocks: a scaled advance (dt, the glows, the pause fade, the menu
///   character) is multiplied by K. A count moves by K and stops where the
///   draw stops it. The lerp runs K - 1 times before the call and the call
///   runs the last, or gets t = 0 for K = 0. The minimap alpha and the popup
///   glide repeat the draw's own rule K times from the stored value, so the
///   result has the same bits as K draws. The count byte gets K before the
///   alpha call, and the game's count goes back at the next instruction,
///   0x140240c20. The call changes neither K nor the stop flags, so both
///   hooks pass the same gate. The play-time call and C read the game's own
///   count, and C takes a count above 1 as fast-forward.
/// - Targeting fade: the draw's ramp records the actor and its target and
///   sets XMM6 to the current value, so both of its compares fail and it
///   draws the value unchanged. D runs the same ramp, with the zeroing below
///   0.001, once per paid step for every recorded actor, with GM+0x185738 as
///   the step finds it, and F empties the list. An actor ramps once per paid
///   step exactly when the draw before the batch drew it, under every
///   condition that draw tested. At 60 FPS every step reads the value it
///   reads in vanilla, and the draw shows each value one frame later.
/// - Ailment hand-off: the draw's own move stays. A copy runs at D only on a
///   catch-up step, a step with no draw since the one before, when the draw
///   that vanilla would have run between them is missing. It tests the
///   gates above with the draw's comparisons; at 60 FPS it never runs. The
///   yes/no box's frames, which draw without D, keep the draw's move.
pub(super) fn install(module: &ModuleInfo) -> bool {
    const RAMP_SIG: &str = "44 39 AA 48 DD 01 00    74 ??    F3 0F 11 74 24 ??    E9 ?? ?? ?? ??    \
         F3 0F 10 8F DC 05 00 00";
    const DRAW_ALPHA_SIG: &str = "48 8B 07    48 8B CF    FF 90 70 02 00 00    F3 0F 11 87 6C 07 00 00";
    type Clock = (&'static str, usize, fn(&mut Context, u32));
    let clocks: [Clock; 21] = [
        ("48 8D 9F C0 39 00 00    0F 28 CE    48 8B CB    E8 ?? ?? ?? ??    48 8B 4B 50", 0xd, scale_xmm1),
        ("F3 0F 10 81 3C 57 18 00    48 8B F9    F3 0F 58 81 FC A8 19 00", 0xb, scale_xmm0),
        ("8B 81 7C 57 18 00    85 C0    7E ??    FF C8    89 81 7C 57 18 00", 0xc, count_down),
        (DRAW_ALPHA_SIG, 0x6, draw_alpha_count),
        (DRAW_ALPHA_SIG, 0xc, restore_count),
        ("3B C8    74 ??    66 FF 82 4A 20 2F 00", 0x4, minimap_debounce),
        ("0F B6 82 0E 01 00 00    84 C0    0F 84 ?? ?? ?? ??    FE C8    88 82 0E 01 00 00", 0x11, zone_fade_out),
        ("0F B6 82 0E 01 00 00    3C 1E    73 ??    FE C0    88 82 0E 01 00 00", 0xd, zone_fade_in),
        (
            "F3 0F 10 8B B0 86 00 00    F3 0F 10 83 E0 00 00 00    F3 0F 59 05 ?? ?? ?? ??    F3 0F 5C C8    0F 2F D9",
            0x18,
            scale_xmm0,
        ),
        (
            "F3 0F 10 8B CC B0 00 00    F3 0F 10 83 E0 00 00 00    F3 0F 59 05 ?? ?? ?? ??    F3 0F 5C C8    0F 2F D9",
            0x18,
            scale_xmm0,
        ),
        (
            "F3 0F 10 8B D0 B0 00 00    F3 0F 10 83 E0 00 00 00    F3 0F 59 05 ?? ?? ?? ??    F3 0F 5C C8    0F 2F D9",
            0x18,
            scale_xmm0,
        ),
        ("48 8B 9D ?? ?? ?? ??    48 8B 43 30    F3 0F 10 87 E0 00 00 00    F3 0F 58 80 A8 7C 00 00", 0x13, scale_xmm0),
        ("89 81 A8 7C 00 00    48 8B 43 30    F3 0F 10 87 E0 00 00 00    F3 0F 58 80 A8 7C 00 00", 0x12, scale_xmm0),
        ("41 3B C0    7D ??    FF C0    89 82 B0 7C 00 00", 0x7, count_up),
        ("85 C0    7E ??    FF C8    89 82 B0 7C 00 00", 0x6, count_down),
        ("F3 0F 10 81 B4 57 18 00    E8 ?? ?? ?? ??", 0x8, hud_fade),
        ("F3 0F 58 C1    F3 0F 11 80 C8 57 18 00", 0x4, minimap_rise),
        ("F3 41 0F 5C C8    F3 0F 11 88 C8 57 18 00", 0x5, minimap_fall),
        ("F3 0F 5C 05 ?? ?? ?? ??    EB ??    0F 57 C0    F3 0F 11 80 C8 57 18 00", 0xd, minimap_hide),
        ("F3 0F 59 C6    F3 0F 10 35 ?? ?? ?? ??    F3 0F 58 C2    F3 0F 11 45 ??", 0x10, popup_glide),
        ("F3 0F 5D C8    0F 2F CE    77 ??    0F 57 C9    F3 0F 11 49 38", 0xc, mencap_fade),
    ];

    let tag = "fixed step (draw side)";
    let site = |signature, offset| find(module, &SignatureHook { tag, signature, offset });
    let Some(ramp) = site(RAMP_SIG, 0x14) else {
        return false;
    };
    let Some(sites) = clocks.iter().map(|&(signature, offset, _)| site(signature, offset)).collect::<Option<Vec<_>>>()
    else {
        return false;
    };
    hook_at(module, tag, ramp, at_ramp)
        && sites.into_iter().zip(clocks).all(|(at, (_, _, advance))| {
            hook_at(module, tag, at, move |ctx| {
                if let Some(k) = draw_steps().filter(|&k| k != 1) {
                    advance(ctx, k);
                }
            })
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ramp_matches_the_draw() {
        assert_eq!(ramp(0.5, 1.0, 0.1), 0.6);
        assert_eq!(ramp(0.95, 1.0, 0.1), 1.0);
        assert_eq!(ramp(0.05, 0.0, 0.1), 0.0);
        assert_eq!(ramp(0.5, 0.25, 0.1), 0.4);
        // Down, it can pass below the target: only 0 stops it.
        assert_eq!(ramp(0.3, 0.25, 0.1), 0.3 - 0.1);
        assert_eq!(ramp(0.7, 0.7, 0.1), 0.7);
        // The main pass stores a result below 0.001 as 0.
        assert_eq!(ramp(0.0505, 0.0, 0.05), 0.0);
        assert_eq!(ramp(0.0, 0.0005, 0.1), 0.0);
    }

    #[test]
    fn counts_move_by_k_and_stop_where_the_draw_stops() {
        let mut ctx: Context = unsafe { std::mem::zeroed() };
        ctx.rax = 0xffff_ff00 | 4; // AL = 5 - 1
        zone_fade_out(&mut ctx, 3);
        assert_eq!(ctx.rax, 0xffff_ff00 | 2);
        zone_fade_out(&mut ctx, 0);
        assert_eq!(ctx.rax & 0xff, 3);
        ctx.rax = 29; // AL = 28 + 1
        zone_fade_in(&mut ctx, 4);
        assert_eq!(ctx.rax, 30);
        ctx.rax = 1; // EAX = 2 - 1
        count_down(&mut ctx, 4);
        assert_eq!(ctx.rax, 0);
        (ctx.rax, ctx.r8) = (6, 10); // EAX = 5 + 1, limit 10
        count_up(&mut ctx, 0);
        assert_eq!(ctx.rax, 5);
        ctx.rax = 6;
        count_up(&mut ctx, 8);
        assert_eq!(ctx.rax, 10);
    }

    #[test]
    fn hud_fade_runs_k_lerps() {
        let lerp = |a: f32| (1.0 - a) * 0.2 + a;
        let mut ctx: Context = unsafe { std::mem::zeroed() };
        (ctx.xmm0.f32()[0], ctx.xmm1.f32()[0], ctx.xmm2.f32()[0]) = (0.0, 1.0, 0.2);
        hud_fade(&mut ctx, 3);
        // The call runs the third.
        assert_eq!(lerp(ctx.xmm0.f32()[0]), lerp(lerp(lerp(0.0))));
        hud_fade(&mut ctx, 0);
        assert_eq!(ctx.xmm2.f32()[0], 0.0);
    }
}
