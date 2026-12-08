//! Hit detection between attacks and characters.

use std::sync::atomic::{AtomicU32, Ordering};

use crate::utils::{ModuleInfo, SignatureHook, inject_hook, log, read};

/// Victim checks that found every re-hit slot in use, for the log.
static FULL_TABLES: AtomicU32 = AtomicU32::new(0);

/// Whether every slot of a re-hit table holds a running lockout, as the game
/// tests it: a slot whose timer is 0 or less is free.
fn table_full(table: &[[f32; 2]; 32]) -> bool {
    table.iter().all(|&[_, timer]| timer > 0.0)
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
/// LEA     R15,[RAX+0x3568]     <- hook (per character): XMM7 = 999999.0
/// MOV     ESI,-1               ; free slot
/// MOV     EDI,ESI              ; smallest-timer slot
/// ...
/// COMISS  XMM7,XMM0            ; per occupied slot: timer below the minimum?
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
/// share the parent's table (RAX = R14+0x8b0), and a party with many
/// multi-hit skills on one large target is what fills a table.
///
/// # Why it works
///
/// Reloading XMM7 with the loop's own start value at the per-character slot
/// reset makes every character's search start fresh, so a full table always
/// yields its smallest timer, as it already does for the first character
/// tested. A table with a free slot never reads XMM7, so nothing changes
/// there. The hit test runs the same at every frame rate and aspect ratio.
///
/// The hook also counts the searches that met a full table (ZF from the
/// `CMP` above is set when the search runs) and logs the total at 1, 2, 4,
/// 8, ... checks, which shows in a player's log whether the case occurred.
pub fn evict_oldest_rehit(module: &ModuleInfo) -> bool {
    const SLOT_RESET_SIG: &str = "4C 8D B8 68 35 00 00    BE FF FF FF FF    8B FE";
    const TABLE: usize = 0x3568;
    const ZF: u64 = 1 << 6;

    let sig = SignatureHook { tag: "combat (re-hit eviction)", signature: SLOT_RESET_SIG, offset: 0 };
    inject_hook(true, module, &sig, |ctx| {
        ctx.xmm7.f32()[0] = 999_999.0;
        if ctx.rflags & ZF != 0 && table_full(&unsafe { read(ctx.rax as usize + TABLE) }) {
            let n = FULL_TABLES.fetch_add(1, Ordering::Relaxed) + 1;
            if n.is_power_of_two() {
                log(&format!("combat (re-hit eviction): {n} hit checks met a full re-hit table"));
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_table_is_full_only_when_every_timer_runs() {
        let mut table = [[0.0, 3.0]; 32];
        assert!(table_full(&table));
        table[31][1] = 0.0;
        assert!(!table_full(&table));
        table[31][1] = -0.5;
        assert!(!table_full(&table));
    }
}
