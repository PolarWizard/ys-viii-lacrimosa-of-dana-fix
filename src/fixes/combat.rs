//! Hit detection between attacks and characters.

use std::sync::atomic::{AtomicU32, Ordering};

use crate::utils::{ModuleInfo, SignatureHook, inject_hook, log, read, write};

/// Searches that found a slot only because of the reset, for the log.
static SLOTS_FOUND: AtomicU32 = AtomicU32::new(0);

/// Whether the game's search of a re-hit table, `{attack id, timer bits}`
/// pairs, picks no slot when its running minimum starts at `carried` instead
/// of `start`: every timer runs (above 0, so no slot is free), none is below
/// `carried`, and none reaches `start`.
fn picks_no_slot(table: &[[u32; 2]; 32], carried: f32, start: f32) -> bool {
    table.iter().map(|&[_, timer]| f32::from_bits(timer)).all(|t| t > 0.0 && t >= carried && t < start)
}

/// Lets an attack that overlaps several characters record its re-hit lockout
/// on each of them, so it cannot hit a character with a full re-hit table on
/// every update.
///
/// # How it was found
///
/// Each character keeps 32 re-hit lockouts at chr+0x3568, `{attack id, timer}`
/// pairs. An attack whose id has a running lockout skips the hit. The hit test
/// `FUN_1402e00d0` loops over the characters an attack overlaps. For each one
/// it looks for a free slot (ESI) and, failing that, the slot with the
/// smallest timer (EDI, running minimum XMM7). After the hit it writes the
/// attack's lockout to that slot:
///
/// ```text
/// MOVSS   XMM8,[999999.0]      ; DAT_1405a9ff8
/// MOVAPS  XMM7,XMM8            ; once, before the loop over characters
/// ...
/// CMP     byte ptr [RSP+0x70],0
/// LEA     R15,[RAX+0x3568]     <- hook (per character): XMM7 = XMM8
/// MOV     ESI,-1               ; free slot
/// MOV     EDI,ESI              ; smallest-timer slot
/// ...
/// MOV     RCX,[RBX+0x18]       ; per occupied slot: the attack
/// MOV     EAX,[R8]             ; the slot's attack id
/// CMP     [RCX+0x28c],EAX      ; the attack's own id: locked out, no hit
/// ...
/// COMISS  XMM7,XMM0            ; timer below the minimum: new minimum
/// ...
/// TEST    EDI,EDI
/// JS      no_slot              ; at 0x1402e0b54: the hit lands, no lockout
/// ```
///
/// Only the slot indices are reset per character. XMM7 is written nowhere else
/// in the loop except to a smaller timer or to 0, so it keeps the previous
/// characters' minimum. A later character whose full table holds only larger
/// timers gets no slot (EDI = -1): the attack hits it, records nothing, and
/// hits it again on the next update while it still overlaps. Multi-part bosses
/// share the parent's table (RAX = [R14+0x8b0]), and a party using many
/// multi-hit skills on one large target can fill a table.
///
/// # Why it works
///
/// XMM8 holds 999999.0 until the loop ends: the function writes it once, at
/// 0x1402e07ad, and every call in the loop preserves it. Copying it into XMM7
/// at the per-character slot reset makes every character's search start
/// fresh, so a full table always yields its smallest timer, as it already
/// does for the first character tested. A table with a free slot never needs
/// XMM7, so nothing changes there. The hit test runs the same at every frame
/// rate and aspect ratio.
///
/// Before the copy, XMM7 still holds the minimum the game would have carried
/// over. The hook counts the searches that minimum would have lost: the
/// search runs (ZF from the `CMP` above is set), every timer lies between
/// that minimum and 999999.0, and no slot holds the attack's own id. The
/// total is logged at 1, 2, 4, 8, ... searches, which shows in a player's log
/// whether the fix changed a hit.
pub fn evict_oldest_rehit(module: &ModuleInfo) -> bool {
    const SLOT_RESET_SIG: &str = "4C 8D B8 68 35 00 00    BE FF FF FF FF    8B FE";
    const TABLE: usize = 0x3568;
    const ATTACK: usize = 0x18;
    const ATTACK_ID: usize = 0x28c;
    const ZF: u64 = 1 << 6;

    let sig = SignatureHook { tag: "combat (re-hit eviction)", signature: SLOT_RESET_SIG, offset: 0 };
    inject_hook(true, module, &sig, |ctx| {
        let carried = ctx.xmm7.f32()[0];
        ctx.xmm7 = ctx.xmm8.clone();
        if ctx.rflags & ZF == 0 {
            return;
        }
        let table = unsafe { read::<[[u32; 2]; 32]>(ctx.rax as usize + TABLE) };
        if !picks_no_slot(&table, carried, ctx.xmm8.f32()[0]) {
            return;
        }
        // Every slot is occupied, so the game's search reads this pointer too.
        let id = unsafe { read::<u32>(read::<usize>(ctx.rbx as usize + ATTACK) + ATTACK_ID) };
        if table.iter().all(|&[slot_id, _]| slot_id != id) {
            let n = SLOTS_FOUND.fetch_add(1, Ordering::Relaxed) + 1;
            if n.is_power_of_two() {
                log(&format!("combat (re-hit eviction): {n} re-hit searches found a slot the game would have missed"));
            }
        }
    })
}

/// Zeroes the negative resists among the six ailment bytes of `resists`
/// (roster+0x116..0x11b) when the seventh, the "all ailments" resist
/// (roster+0x11c), is 100 or more.
fn cancel_curses(resists: &mut [i8; 7]) {
    if resists[6] >= 100 {
        resists[..6].iter_mut().for_each(|r| *r = (*r).max(0));
    }
}

/// Lets the Earth Orb stop the Savage Wristband's permanent poison, as it
/// stops every other status ailment.
///
/// # How it was found
///
/// The Savage Wristband's curse is a poison resist of -1. The roster record
/// (`[actor+0x37b8]`) holds the equipment totals as signed bytes: one resist
/// per ailment at +0x116..0x11b and the "all ailments" resist at +0x11c
/// (the Earth Orb's 100). `FUN_1402217c0` (`Actor_UpdateAilments`) starts its
/// per-update ailment pass by reading the poison resist:
///
/// ```text
/// MOV   RSI,[RDI+0x37b8]
/// ...                              ; memset of a 0x70-byte local
/// MOVZX EAX,byte ptr [RSI+0x116]   ; sig start, 0x1402219ad   <- hook
/// ...
/// TEST  AL,AL / JZ none / JNS positive
///                                  ; negative: permanent poison, +0x11c unread
/// ```
///
/// A negative value runs the permanent-poison branch without consulting
/// +0x11c. The hit path, `FUN_14021a620`, adds the two: -1 + 100 = 99, so
/// poison still builds up and then stays. A Snake Amulet cancels the curse
/// because it adds to the poison resist itself.
///
/// # Why it works
///
/// The hook runs before that read, every update, and sets every negative one
/// of the six ailment bytes to 0 while +0x11c is 100 or more. The poison
/// branch is then skipped and a hit adds 0 + 100, so the Orb blocks poison as
/// it blocks the other ailments. The totals are rebuilt from the equipment,
/// so a loaded save is covered at once and taking the Orb off brings the
/// curse back at the next rebuild. The hook only changes bytes the game
/// reads in the same function. Nothing here depends on the aspect ratio or
/// the frame rate.
pub fn orb_blocks_curses(module: &ModuleInfo) -> bool {
    const POISON_RESIST_SIG: &str = "0F B6 86 16 01 00 00    F3 0F 10 3D ?? ?? ?? ??    C7 45 F0 00 00 80 3F";
    const RESISTS: usize = 0x116;

    let sig = SignatureHook { tag: "combat (Earth Orb curses)", signature: POISON_RESIST_SIG, offset: 0 };
    inject_hook(true, module, &sig, |ctx| {
        let at = ctx.rsi as usize + RESISTS;
        unsafe {
            let before = read::<[i8; 7]>(at);
            let mut resists = before;
            cancel_curses(&mut resists);
            if resists != before {
                write(at, resists);
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_orb_cancels_every_curse_and_keeps_every_bonus() {
        let mut r = [-1, 20, -5, 0, 3, -128, 100];
        cancel_curses(&mut r);
        assert_eq!(r, [0, 20, 0, 0, 3, 0, 100]);
        let mut r = [-1, 20, -5, 0, 3, -128, 99];
        cancel_curses(&mut r);
        assert_eq!(r, [-1, 20, -5, 0, 3, -128, 99]);
    }

    #[test]
    fn a_carried_minimum_misses_a_full_table_of_larger_timers() {
        let start = 999_999.0;
        let mut table = [[7, 3.0f32.to_bits()]; 32];
        assert!(picks_no_slot(&table, 2.0, start));
        assert!(!picks_no_slot(&table, 4.0, start));
        assert!(!picks_no_slot(&table, start, start));
        table[31][1] = 0.0f32.to_bits();
        assert!(!picks_no_slot(&table, 2.0, start));
        table[31][1] = start.to_bits();
        assert!(!picks_no_slot(&table, 2.0, start));
    }
}
