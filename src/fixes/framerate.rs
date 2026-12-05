//! Game logic that assumes 60 updates per second.
//!
//! Field gameplay runs one update per rendered frame at up to 200 FPS: the
//! field update `FUN_14022b9b0` calls `FUN_14025b290`, which raises the frame
//! limiter's cap to 200.0 every frame (`FUN_14003ac30`). Most timers scale by
//! the game's dt (GameMain+0x18573c, [`DT_AT_60_FPS`] per update at 60 FPS);
//! the ones below count updates or apply a per-update factor instead, so they
//! run at the wrong speed above 60 FPS. Each fix makes them behave as at
//! 60 FPS, whatever the frame rate.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use crate::utils::{ModuleInfo, SignatureHook, detour_at, find, hook_at, inject_hook, read, rip_target, write, write_code};

/// The game dt of one update at 60 FPS: the game counts time in 1/30 s.
///
/// The frame time is measured at Present in `FUN_14002f060` as
/// `ms * 60 / 1000` (R+0x64510, 1.0 at 60 FPS; R = CGame+0x28). The
/// per-update tick `FUN_14029d9e0` caps it and halves it while R+0x20 is 1
/// before storing the real dt (GameMain+0x185740) and the game dt
/// (GameMain+0x18573c, the real dt times the script game speed):
///
/// ```text
/// MOV    RDX,[RAX+0x28]          ; R
/// MOV    ECX,[RAX+0x24ed10]      ; 2
/// ...
/// MINSS  XMM6,[RDX+0x64510]      ; min(4.0, frame time)
/// ...
/// CMP    dword ptr [RDX+0x20],1
/// JNZ    +5
/// MULSS  XMM6,XMM12              ; * 0.5 (DAT_1405a8cdc)
/// ```
///
/// R+0x20 is set to 1 at startup (0x1401b9a64); the loading screen
/// (`FUN_140026610`) sets it to 2 and `FUN_140026920` restores the saved
/// value when the load ends. The game's 30 Hz frame id (CGame+0x2c6a00, the
/// floor of the summed R+0x64514 = frame time / 2) advances by the same
/// amount, one id per 1.0 of dt.
const DT_AT_60_FPS: f32 = 0.5;

/// Lets a hit on a character whose re-hit table is full evict the table's
/// oldest lockout, as it does for the first character an attack touches.
///
/// # How it was found
///
/// Each character keeps 32 re-hit lockouts at chr+0x3568, `{attack id, timer}`
/// pairs; an attack whose id has a live lockout skips the hit. The hit test
/// `FUN_1402e00d0` loops over the characters an attack overlaps. For each, it
/// looks for a free slot (ESI) and, failing that, the slot with the smallest
/// timer (EDI, running minimum XMM7), then writes the attack's lockout there
/// before calling the damage handler `FUN_140214270`:
///
/// ```text
/// MOVSS   XMM8,[999999.0]
/// MOVAPS  XMM7,XMM8            ; once, before the loop over characters
/// ...
/// LEA     R15,[RAX+0x3568]     <- hook (per character): XMM7 = XMM8
/// MOV     ESI,-1               ; free slot
/// MOV     EDI,ESI              ; smallest-timer slot
/// ...
/// TEST    EDI,EDI
/// JS      skip_slot_write      ; no slot: hit lands, no lockout recorded
/// ```
///
/// Only the slot indices are reset per character. With a full table, every
/// character after the first finds no timer below the previous character's
/// minimum, so the attack hits without a lockout, and hits again on every
/// update while it overlaps. Multi-part bosses share the parent's table
/// (R14+0x8b0), so their second and later parts take these hits. Lockouts
/// last longer above 60 FPS (see [`decay_rehit_lockouts_in_time`]), which is
/// what fills the tables.
///
/// # Why it works
///
/// Resetting the running minimum from XMM8, which holds 999999.0 for the
/// whole function, at the per-character slot reset makes every character's
/// search start fresh: a full table always yields its smallest timer.
pub fn evict_oldest_rehit(module: &ModuleInfo) -> bool {
    const SLOT_RESET_SIG: &str = "4C 8D B8 68 35 00 00    BE FF FF FF FF    8B FE";

    let sig = SignatureHook { tag: "framerate (re-hit eviction)", signature: SLOT_RESET_SIG, offset: 0 };
    inject_hook(true, module, &sig, |ctx| ctx.xmm7 = ctx.xmm8.clone())
}

/// The game-state global (`DAT_1406cac28`) read by [`decay_rehit_lockouts`].
static GAME_STATE: OnceLock<usize> = OnceLock::new();

unsafe extern "system" fn decay_rehit_lockouts(chr: usize) {
    let Some(&global) = GAME_STATE.get() else { return };
    unsafe {
        let game = read::<usize>(global);
        let frame = read::<i32>(game + 0x2c6a00);
        let last = read::<i32>(chr + 0xffc);
        if frame == last {
            return;
        }
        let elapsed = frame.wrapping_sub(last).clamp(1, 4) as f32 * DT_AT_60_FPS;
        for slot in 0..32 {
            let timer = chr + 0x356c + slot * 8;
            let remaining = read::<f32>(timer);
            if remaining > 0.0 {
                // GameMain is read only here, under a live lockout, as the game reads it.
                let speed = read::<f32>(read::<usize>(game + 0x251bf8) + 0x18574c);
                write(timer, (remaining - elapsed * speed).max(0.0));
            }
        }
        write(chr + 0xffc, frame);
    }
}

/// Runs re-hit lockouts down at their 60 FPS speed at any frame rate.
///
/// # How it was found
///
/// `FUN_1404c48f0(chr)` ages a character's 32 re-hit lockouts (timers at
/// chr+0x356c + 8i). It acts only when the 30 Hz frame id CGame+0x2c6a00
/// (the floor of the summed frame time in 1/30 s) has changed since its last
/// call, kept in chr+0xffc, and then subtracts one update's game dt:
///
/// ```text
/// MOV  RAX,[DAT_1406cac28]     <- detour
/// MOV  R9,RCX
/// MOV  EDX,[RAX+0x2c6a00]
/// CMP  [RCX+0xffc],EDX
/// JZ   return
/// ...  timer = max(timer - [GameMain+0x18573c], 0), 32 times
/// ```
///
/// The id changes 30 times per second at any frame rate. At 60 FPS dt is
/// 0.5 ([`DT_AT_60_FPS`]): 15 units per second. At 200 FPS dt is 0.15, so a
/// lockout of 50 lasts 11 s instead of 3.3 s; multi-hit attacks land fewer
/// hits and the tables fill up. Below 60 FPS the opposite: lockouts end early.
///
/// The game dt is the real dt times the script game speed GameMain+0x18574c
/// (`MULSS XMM6,[RDI+0x18574c]` in `FUN_14029d9e0`), which is 1.0 except
/// while the script command Slow (`MOVSS [R10+0x18574c],XMM0` at 0x1404684fe)
/// slows the game down. GameMain is `*(CGame+0x251bf8)`, the value the game
/// copies into `DAT_1406cac30` (`FUN_14024a920`).
///
/// # Why it works
///
/// The replacement subtracts the number of 30 Hz ids that passed, each worth
/// what it is worth at 60 FPS, 0.5 times the script game speed, so every
/// lockout lasts as long as at 60 FPS whatever the frame rate, in slow motion
/// too. A gap of more than 4 ids (a stall, or a character that was not
/// updated) counts as 4: 2.0, the most the game's capped dt subtracts in one
/// update.
pub fn decay_rehit_lockouts_in_time(module: &ModuleInfo) -> bool {
    const DECAY_SIG: &str = "48 8B 05 ?? ?? ?? ??    4C 8B C9    8B 90 00 6A 2C 00    39 91 FC 0F 00 00    0F 84";

    let tag = "framerate (re-hit lockouts)";
    let Some(decay) = find(module, &SignatureHook { tag, signature: DECAY_SIG, offset: 0 }) else {
        return false;
    };
    let _ = GAME_STATE.set(rip_target(decay, 3, 7));
    detour_at(module, tag, decay, decay_rehit_lockouts as *const u8).is_some()
}

/// Fraction of a 60 Hz update carried over to the next game update.
static UPDATE_REMAINDER: AtomicU32 = AtomicU32::new(0);
/// Whole 60 Hz updates that passed in the current game update.
static UPDATES: AtomicU32 = AtomicU32::new(0);

/// Counts the hazard-damage cooldown and the chr+0xf08 counter in 60 Hz
/// updates rather than frames.
///
/// # How it was found
///
/// The per-update game tick `FUN_14029d9e0` (called once per update from
/// `FUN_140288610`) stores the new real-time dt (GameMain+0x185740,
/// [`DT_AT_60_FPS`] at 60 FPS) and then walks the actor list, decrementing two
/// counters by one per update:
///
/// ```text
/// MOVSS [RDI+0x185740],XMM2    <- hook 1: count whole 60 Hz updates
/// MOVSS [RDI+0x18573c],XMM1
/// ...                          ; for each actor (RBX):
/// MOV   EAX,[RBX+0x3554]       <- hook 2: decrement both counters by the count
/// TEST  EAX,EAX
/// JZ    +8
/// DEC   EAX                    <- NOP
/// MOV   [RBX+0x3554],EAX
/// MOVZX EAX,byte ptr [RBX+0xf08]
/// TEST  AL,AL
/// JLE   +8
/// DEC   AL                     <- NOP
/// MOV   [RBX+0xf08],AL
/// ```
///
/// chr+0x3554 is the cooldown between hits from damage floors
/// (`FUN_140224b00` case 7) and object hazards (`FUN_14023ad50`,
/// `FUN_1404a5a80`), so at 144 FPS hazards hurt 2.4 times as often.
///
/// # Why it works
///
/// Hook 1 adds each update's dt, divided by its 60 FPS value, to a running
/// total and keeps its whole part, the number of 60 Hz updates that passed
/// (1 every update at 60 FPS, 0 or 1 above it). Hook 2 subtracts that number
/// from both counters, stopping at 0,
/// and the game's own decrements are removed, so the counters run at the
/// 60 FPS speed. The game's stores then write back the values hook 2 set.
pub fn count_hazard_ticks_in_time(module: &ModuleInfo) -> bool {
    const DT_STORE_SIG: &str = "F3 0F 11 97 40 57 18 00    F3 0F 11 8F 3C 57 18 00";
    const COUNTERS_SIG: &str = "8B 83 54 35 00 00    85 C0    74 08    FF C8    89 83 54 35 00 00    \
         0F B6 83 08 0F 00 00    84 C0    7E 08    FE C8    88 83 08 0F 00 00";
    const COOLDOWN_DEC: usize = 10;
    const F08_DEC: usize = 29;

    let tag = "framerate (hazard ticks)";
    let (Some(dt_store), Some(counters)) = (
        find(module, &SignatureHook { tag, signature: DT_STORE_SIG, offset: 0 }),
        find(module, &SignatureHook { tag, signature: COUNTERS_SIG, offset: 0 }),
    ) else {
        return false;
    };
    write_code(counters + COOLDOWN_DEC, &[0x90; 2]);
    write_code(counters + F08_DEC, &[0x90; 2]);
    hook_at(module, tag, dt_store, |ctx| {
        let total = f32::from_bits(UPDATE_REMAINDER.load(Ordering::Relaxed)) + ctx.xmm2.f32()[0] / DT_AT_60_FPS;
        let whole = total.floor();
        UPDATE_REMAINDER.store((total - whole).to_bits(), Ordering::Relaxed);
        UPDATES.store(whole as u32, Ordering::Relaxed);
    }) && hook_at(module, tag, counters, |ctx| {
        let chr = ctx.rbx as usize;
        let updates = UPDATES.load(Ordering::Relaxed) as i32;
        unsafe {
            let cooldown = read::<i32>(chr + 0x3554);
            if cooldown > 0 {
                write(chr + 0x3554, (cooldown - updates).max(0));
            }
            let counter = read::<i8>(chr + 0xf08);
            if counter > 0 {
                write(chr + 0xf08, (counter as i32 - updates).max(0) as i8);
            }
        }
    })
}

/// Moves effect bullets, the projectiles bosses and monsters fire, at their
/// 60 FPS speed above 60 FPS.
///
/// # How it was found
///
/// The scene update `FUN_140288610` (CGame in R14 for the whole function)
/// advances the effect-bullet pool `FUN_140149540` once per update with a
/// constant step, 1.0, or 0 while paused, never the frame's dt:
///
/// ```text
/// MOV    RAX,[R14+0x251bf8]    ; GameMain
/// MOVSS  XMM0,[RAX+0x185740]   ; real dt
/// CALL   FUN_140261520         ; a different pool, given the dt
/// ...
/// TEST   R12D,R12D             ; paused?
/// JZ     +6
/// MOVAPS XMM0,XMM10            ; 0
/// JMP    +4
/// MOVAPS XMM0,XMM8             ; 1.0
/// CALL   FUN_140149540         <- hook: XMM0 *= min(dt / 0.5, 1)
/// MOV    RCX,[R14+0x251bf8]
/// ```
///
/// The pool passes the step to each bullet's update `FUN_14014a960`, which
/// multiplies the bullet's speed (+0xc0) by it and adds the result to the
/// bullet's time (+0x130). Movement, turning, lifetime (+0x128 against
/// +0x130) and the periodic impacts (+0x144/+0x148 and +0x14c/+0x150, fired
/// when the time crosses a multiple of their period) all follow that step.
/// Bullets are created by `FUN_140148e00`, called from 22 functions of the
/// boss and monster code (0x1400424c0 to 0x14013ddb0) and from the handler
/// of the motion-script command FireBullet (`FUN_1404b0630`). At 144 FPS they
/// fly, expire and fire their impacts 2.4 times as fast as at 60 FPS, at
/// 200 FPS 3.3 times.
///
/// # Why it works
///
/// Multiplying the step by the real dt (GameMain+0x185740, what the update
/// gives the other pool just before) over its 60 FPS value
/// ([`DT_AT_60_FPS`]) gives every bullet 1.0 per 1/60 s, so it covers its
/// path in its 60 FPS time at any rate above 60, and the crossing tests
/// still fire each impact once. The factor is capped at 1.0: at 60 FPS and
/// below bullets step as they always have, never farther per update than at
/// 60 FPS, so a stall does not make them jump. A paused update's 0 stays 0.
pub fn move_bullets_in_time(module: &ModuleInfo) -> bool {
    const POOL_CALL_SIG: &str =
        "45 85 ??    74 06    41 0F 28 ??    EB 04    41 0F 28 ??    E8 ?? ?? ?? ??    49 8B 8E F8 1B 25 00";
    const CALL: usize = 15;

    let sig = SignatureHook { tag: "framerate (bullets)", signature: POOL_CALL_SIG, offset: CALL };
    inject_hook(true, module, &sig, |ctx| {
        let dt = unsafe { read::<f32>(read::<usize>(ctx.r14 as usize + 0x251bf8) + 0x185740) };
        ctx.xmm0.f32()[0] *= (dt / DT_AT_60_FPS).min(1.0);
    })
}

/// Slows a party member sinking into water the same amount at any frame rate.
///
/// # How it was found
///
/// The character physics `FUN_140227cf0` damps the falling speed of a party
/// member in water (chr+0x9b8 bit 27, vz = chr+0x8d8 < 0) once per update,
/// with chr+0xe0 the character's dt:
///
/// ```text
/// MOVSS  XMM1,[RBX+0xe0]       ; dt
/// MOVSS  XMM0,[1.0]
/// COMISS XMM0,XMM1
/// JBE    +4
/// MULSS  XMM1,XMM1             ; dt < 1: dt * dt
/// MOVSS  XMM0,[0.15]
/// DIVSS  XMM0,XMM1
/// MULSS  XMM0,XMM2             ; vz * 0.15 / dt^2
///                              <- hook
/// JMP    store                 ; chr+0x8d8 = XMM0
/// ```
///
/// At 60 FPS (dt 0.5, [`DT_AT_60_FPS`]) that is vz * 0.6 per update. The
/// factor passes 1 at dt 0.387 (78 FPS), so above that the sinking speeds up
/// instead: at 144 FPS (dt 0.208) vz grows 3.5 times per update.
///
/// # Why it works
///
/// vz * 0.6^(dt / 0.5) is the per-update factor that compounds to 0.6 every
/// 1/60 s, so the sinking matches 60 FPS at any frame rate; at dt 0.5 it is
/// the game's own value.
pub fn damp_water_sink_in_time(module: &ModuleInfo) -> bool {
    const DAMPING_SIG: &str = "F3 0F 10 8B E0 00 00 00    F3 0F 10 05 ?? ?? ?? ??    0F 2F C1    76 04    F3 0F 59 C9    \
         F3 0F 10 05 ?? ?? ?? ??    F3 0F 5E C1    F3 0F 59 C2";
    const AFTER_DAMPING: usize = 41;
    const DAMPING_AT_60_FPS: f32 = 0.15 / (DT_AT_60_FPS * DT_AT_60_FPS);

    let sig = SignatureHook { tag: "framerate (water sinking)", signature: DAMPING_SIG, offset: AFTER_DAMPING };
    inject_hook(true, module, &sig, |ctx| {
        let dt = unsafe { read::<f32>(ctx.rbx as usize + 0xe0) };
        let vz = ctx.xmm2.f32()[0];
        ctx.xmm0.f32()[0] = vz * DAMPING_AT_60_FPS.powf(dt / DT_AT_60_FPS);
    })
}

/// The game clock in double precision (f64 bits).
static CLOCK: AtomicU64 = AtomicU64::new(0);
/// The f32 last stored from [`CLOCK`] into GameMain+0x185744.
static CLOCK_STORED: AtomicU32 = AtomicU32::new(0);

/// The value at which the game wraps its clock (`DAT_1405b9558`).
const CLOCK_WRAP: f64 = 9_999_999.0;

/// One game-clock step. `clock` is the f64 clock and `stored` the f32 last
/// stored from it; `previous` is the clock the game kept as previous this
/// update. Returns the new f64 clock and the previous and current values to
/// store as f32.
fn advance_clock(clock: f64, stored: f32, previous: f32, dt: f32) -> (f64, f32, f32) {
    let old = if previous.to_bits() == stored.to_bits() { clock } else { f64::from(previous) };
    let (old, new) = match old + f64::from(dt) {
        new if new > CLOCK_WRAP => (old - CLOCK_WRAP, new - CLOCK_WRAP),
        new => (old, new),
    };
    (new, old as f32, new as f32)
}

/// Keeps the game clock's interval ticks on time in long sessions above
/// 60 FPS.
///
/// # How it was found
///
/// The per-update tick `FUN_14029d9e0` (RDI = GameMain) adds the game dt to
/// a float game clock on every unpaused update, keeps the old value beside
/// it, and wraps both at 9999999.0:
///
/// ```text
/// MOVSS  XMM1,[RDI+0x185744]   ; clock
/// MOVSS  XMM3,[RDI+0x18573c]   ; game dt
/// MOVAPS XMM0,XMM1
/// MOVSS  XMM2,[9999999.0]
/// ADDSS  XMM0,XMM3
/// ...
/// MOVSS  [RDI+0x185748],XMM1   ; previous
/// COMISS XMM0,XMM2
/// MOVSS  [RDI+0x185744],XMM0   ; clock
/// JBE    done
/// SUBSS  XMM1,XMM2
/// SUBSS  XMM0,XMM2
/// MOVSS  [RDI+0x185748],XMM1
/// MOVSS  [RDI+0x185744],XMM0
/// done:
/// MULSS  XMM3,[...]            <- hook
/// ```
///
/// `FUN_1402a6130(GameMain, period, phase)` reports a tick when the whole
/// part of the clock passes `phase` modulo `period` between the previous and
/// the current value. Its 21 call sites include the status-effect damage and
/// regeneration in `FUN_1402217c0` and the damage floors in `FUN_140224b00`.
/// The clock restarts only with GameMain, at the title or a save load, and
/// gains 30 per second of unpaused play. A float's spacing doubles with
/// every power of two, so a sum of small steps rounds. At 60 FPS the step is
/// about 0.5 ([`DT_AT_60_FPS`]) and the sum stays exact for 77 h. At 200 FPS
/// (step 0.15), from 2^19 (4.9 h) every step adds 0.125 and the ticks come
/// 17% late; from 2^21 (19 h) it adds 0.25 and they come 67% early; from
/// 2^22 (39 h) it adds nothing and the ticks stop.
///
/// # Why it works
///
/// The hook keeps the clock in an f64, adds the same game dt (still in XMM3)
/// and stores the previous and new values back rounded to f32. Whole numbers
/// below 2^24 are exact in f32, so every tick fires once and on time. When
/// the previous value the game kept is not the f32 the hook last stored,
/// something else set the clock (a new GameMain, or the game's own wrap),
/// and the f64 clock restarts from that value.
pub fn keep_game_clock_exact(module: &ModuleInfo) -> bool {
    const CLOCK_STORES_SIG: &str = "F3 0F 11 8F 48 57 18 00    F3 0F 11 87 44 57 18 00    F3 0F 59 1D";
    const AFTER_STORES: usize = 16;

    let sig = SignatureHook { tag: "framerate (game clock)", signature: CLOCK_STORES_SIG, offset: AFTER_STORES };
    inject_hook(true, module, &sig, |ctx| {
        let game_main = ctx.rdi as usize;
        let clock = f64::from_bits(CLOCK.load(Ordering::Relaxed));
        let stored = f32::from_bits(CLOCK_STORED.load(Ordering::Relaxed));
        unsafe {
            let previous = read::<f32>(game_main + 0x185748);
            let (clock, previous, current) = advance_clock(clock, stored, previous, ctx.xmm3.f32()[0]);
            write(game_main + 0x185748, previous);
            write(game_main + 0x185744, current);
            CLOCK.store(clock.to_bits(), Ordering::Relaxed);
            CLOCK_STORED.store(current.to_bits(), Ordering::Relaxed);
        }
    })
}

#[cfg(test)]
mod tests {
    use super::advance_clock;

    /// Runs `steps` updates of `dt` from the game's clock value `start`,
    /// returning the stored clock.
    fn run(start: f32, dt: f32, steps: usize) -> f32 {
        let (mut clock, mut stored, mut previous) = (0.0, 0.0, start);
        for _ in 0..steps {
            let (next, _, current) = advance_clock(clock, stored, previous, dt);
            (clock, stored, previous) = (next, current, current);
        }
        stored
    }

    #[test]
    fn game_clock_steps_exactly() {
        // At 60 FPS: the same as the game's own f32 sum.
        assert_eq!(run(0.0, 0.5, 1000), 500.0);
        // At 200 FPS from 2^19, where the f32 sum gains 0.125 per 0.15 step.
        let start = 524_288.0;
        assert_eq!((0..1000).fold(start, |t: f32, _| t + 0.15), start + 125.0);
        assert!((run(start, 0.15, 1000) - (start + 150.0)).abs() <= 0.0625);
        // Wrap at 9999999, as the game does.
        assert_eq!(advance_clock(9_999_998.5, 9_999_998.0, 9_999_998.0, 1.0), (0.5, -0.5, 0.5));
    }
}
