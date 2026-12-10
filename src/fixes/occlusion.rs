//! The sun's occlusion queries, read back without waiting for the GPU.

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::Relaxed};
use std::sync::{Mutex, PoisonError};

use grapnel::Context;
use windows::Win32::Foundation::S_OK;
use windows::Win32::Graphics::Direct3D11::{D3D11_ASYNC_GETDATA_DONOTFLUSH, ID3D11DeviceContext};
use windows::Win32::UI::Input::KeyboardAndMouse::{GetAsyncKeyState, VK_F2};
use windows::core::Interface;

use crate::fixes::window::game_in_front;
use crate::utils::{ModuleInfo, SignatureHook, find, hook_at, log, read};

// The renderer R, which RBX holds in the command executor.
const CONTEXT: usize = 0x1cc8; // the immediate ID3D11DeviceContext*
const FLAGS: usize = 0x650e8; // u32 per slot: ISSUED | the query index, if the frame issued one
const RESULTS: usize = 0x658e8; // u32 per slot: the samples that passed
const QUERIES: usize = 0x660f8; // ID3D11Query* per query index
const SLOTS: usize = 0x200;
const QUERY_COUNT: usize = 32;
const ISSUED: u32 = 0x8000_0000;
/// Query indices from here on hold queries still in flight; the frames use
/// the ones below.
const PARK: usize = 16;

static LATE: Mutex<Late> = Mutex::new(Late::new());
/// The game's wait loop runs once over this instead of R's slots: slot 0 is
/// never issued, and the loop clears slot 0 and stores 0 in the last.
static SCRATCH: [AtomicU32; SLOTS + 1] = [const { AtomicU32::new(0) }; SLOTS + 1];

/// What `GetData` gave for a query.
enum Poll {
    Ready(u64),
    NotReady,
    Failed,
}

/// A query issued for `slot` in Present `frame`, parked at query index `spot`.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Pending {
    slot: usize,
    spot: usize,
    frame: u64,
}

struct Late {
    /// Oldest first.
    pending: Vec<Pending>,
    /// Per slot, the Present whose result the slot holds.
    written: [u64; SLOTS],
    frame: u64,
}

impl Late {
    const fn new() -> Self {
        Self { pending: Vec::new(), written: [0; SLOTS], frame: 0 }
    }

    /// One Present: takes the queries the frame issued into `pending`, parks
    /// their objects out of the indices the next frames use, and stores every
    /// result `poll` has ready, newest last. A slot without a query this frame
    /// reads 0 at once.
    fn present(&mut self, flags: &mut [u32], results: &mut [u32], queries: &mut [usize], mut poll: impl FnMut(usize) -> Poll) {
        self.frame += 1;
        for (slot, flag) in flags.iter_mut().enumerate() {
            let flag = std::mem::take(flag);
            if flag == 0 {
                results[slot] = 0;
                self.written[slot] = self.frame;
                continue;
            }
            let index = (flag & !ISSUED) as usize;
            let spot = if index < PARK {
                let spot = self.free_spot();
                queries.swap(index, spot);
                spot
            } else if index < QUERY_COUNT {
                // Issued from a parked index: whatever was parked there is gone.
                self.pending.retain(|p| p.spot != index);
                index
            } else {
                continue;
            };
            self.pending.push(Pending { slot, spot, frame: self.frame });
        }
        let Self { pending, written, .. } = self;
        pending.retain(|p| {
            p.frame > written[p.slot]
                && match poll(queries[p.spot]) {
                    Poll::Ready(samples) => {
                        results[p.slot] = samples as u32;
                        written[p.slot] = p.frame;
                        false
                    }
                    Poll::NotReady => true,
                    Poll::Failed => false,
                }
        });
    }

    /// A parking index no pending query holds; the oldest query's, dropped,
    /// if every one is held.
    fn free_spot(&mut self) -> usize {
        (PARK..QUERY_COUNT)
            .find(|&spot| self.pending.iter().all(|p| p.spot != spot))
            .unwrap_or_else(|| self.pending.remove(0).spot)
    }
}

/// `GetData` once, without a flush.
fn poll(context: &ID3D11DeviceContext, query: usize) -> Poll {
    if query == 0 {
        return Poll::Failed;
    }
    let mut samples = 0u64;
    let hr = unsafe {
        (Interface::vtable(context).GetData)(
            context.as_raw(),
            query as *mut c_void,
            &mut samples as *mut u64 as *mut c_void,
            size_of::<u64>() as u32,
            D3D11_ASYNC_GETDATA_DONOTFLUSH.0 as u32,
        )
    };
    match hr {
        S_OK => Poll::Ready(samples),
        hr if hr.is_ok() => Poll::NotReady,
        _ => Poll::Failed,
    }
}

static LATE_ON: AtomicBool = AtomicBool::new(true);
static KEY_DOWN: AtomicBool = AtomicBool::new(false);

/// Whether the queries are read late: on until F2, edge-triggered with the
/// game window in front, switches it.
fn late_queries() -> bool {
    let down = unsafe { GetAsyncKeyState(i32::from(VK_F2.0)) } as u16 & 0x8000 != 0;
    if down && !KEY_DOWN.swap(down, Relaxed) && game_in_front() {
        let on = !LATE_ON.fetch_xor(true, Relaxed);
        log(&format!("occlusion: queries read late {} (F2)", if on { "on" } else { "off" }));
    }
    KEY_DOWN.store(down, Relaxed);
    LATE_ON.load(Relaxed)
}

/// The wait loop's head, past `MOV R14D,0x200` (RBX = R).
fn at_wait_loop(ctx: &mut Context) {
    let mut late = LATE.lock().unwrap_or_else(PoisonError::into_inner);
    if !late_queries() {
        late.pending.clear();
        return;
    }
    let renderer = ctx.rbx as usize;
    let raw = unsafe { read::<usize>(renderer + CONTEXT) } as *mut c_void;
    let Some(context) = (unsafe { ID3D11DeviceContext::from_raw_borrowed(&raw) }) else {
        return;
    };
    let (flags, results, queries) = unsafe {
        (
            std::slice::from_raw_parts_mut((renderer + FLAGS) as *mut u32, SLOTS),
            std::slice::from_raw_parts_mut((renderer + RESULTS) as *mut u32, SLOTS),
            std::slice::from_raw_parts_mut((renderer + QUERIES) as *mut usize, QUERY_COUNT),
        )
    };
    late.present(flags, results, queries, |query| poll(context, query));
    // One pass, over SCRATCH: R12 - 0x800 is its slot 0.
    ctx.r14 = 1;
    ctx.r12 = SCRATCH[SLOTS].as_ptr() as u64;
}

/// Reads the sun's occlusion queries a frame or more late instead of waiting
/// for the GPU after every Present. The lens flare and the sun's share of
/// the lighting follow the sun 1 to 3 drawn frames late. On by default; F2
/// switches it.
///
/// # How it was found
///
/// `FUN_140287800` draws an octagon at the sun's screen position inside an
/// occlusion query (render-state ops 0x27 and 0x28, slot = its argument), and
/// the 3D pass `FUN_14028e4b0` calls it twice a frame (0x14028eb61 with slot
/// 0, 0x14028f5f1 with slot 1) when the lens flare is on and the sun is in
/// front. The command executor `FUN_1400180c0` (RBX = R) runs them:
///
/// ```text
/// ; op 0x27: Begin(R+0x660f8[R+0x661f8]); R+0x660f0 = slot
/// ; op 0x28: End(same); R+0x650e8[slot] = index | 0x80000000; index += 1
/// ; op 0x26, after IDXGISwapChain::Present:
/// 0x14001886c  LEA  R12,[RBX+0x658e8]       ; results
/// 0x140018885  MOV  R14D,0x200
/// 0x14001888b  NOP                           <- hook
/// 0x140018890  MOV  R13D,[R12-0x800]        ; the slot's flag
///              ...  JZ: store 0
/// 0x1400188c3  CALL [RAX+0xe8]              ; GetData(query, &u64, 8, 0)
/// 0x14001892b  CALL [Sleep]                 ; Sleep(0) until ready or 20 ms
///              ...  ready: store the low 32 bits, else 0; clear the flag
/// 0x140018961  ADD  R12,4 / SUB R14,1 / JNZ 0x140018890
/// 0x1400189a1  MOV  [RBX+0x661f8],EDI       ; index = 0
/// ```
///
/// After every Present the main thread waits for the GPU to finish the
/// frame's queries, nearly the whole 3D pass, so the CPU and the GPU take
/// turns instead of overlapping. The only reader of the results is
/// `FUN_140022ba0` (slot < 0x200: R+0x658e8[slot]), which `FUN_1402794a0`
/// (from the update `FUN_140288610`) calls for slots 0 and 1: the sun's
/// visibility is min(r0 / area, 1) * min(r1 / area, 1), eased into
/// GameMain+0x19a46c. `FUN_14027ce10` reads them the same way and has no
/// caller. The queries are created once (`FUN_140023350`), and only ops
/// 0x27, 0x28 and this loop read the object array R+0x660f8.
///
/// The signature matches once in `.text`, and no branch lands inside the
/// 5-byte NOP the hook replaces.
///
/// # Why it works
///
/// At the hook, the frame's issued queries are taken from the flag array and
/// each query object is swapped into one of the indices 16..31, where it
/// waits until `GetData` with `D3D11_ASYNC_GETDATA_DONOTFLUSH` has its
/// result; the frames keep issuing from index 0, which now holds a free
/// object. Every query in flight is polled once per Present, oldest first, so
/// a slot holds its newest finished result, or keeps its last one while none
/// is ready. A slot whose frame drew no octagon reads 0 at once, as it does
/// in the game, and older results for it are dropped. With every index held
/// the oldest query is given up. The loop is then sent once over a scratch
/// slot (R14 = 1, R12 into a zeroed array), so it stores nothing in R. The
/// command executor holds the game's context lock throughout, and the
/// loading thread, which also presents here, issues no queries. Off, the
/// pending queries are dropped and the game's loop waits as before.
pub fn read_late(module: &ModuleInfo) -> bool {
    const WAIT_LOOP_SIG: &str = "44 8D 7F 08    89 83 80 44 06 00    41 BE 00 02 00 00    0F 1F 44 00 00    \
         45 8B AC 24 00 F8 FF FF";
    const AT_NOP: usize = 0x10;

    let tag = "occlusion";
    let Some(at) = find(module, &SignatureHook { tag, signature: WAIT_LOOP_SIG, offset: AT_NOP }) else {
        return false;
    };
    hook_at(module, tag, at, at_wait_loop)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A frame that issued `issued` (slot, index) pairs.
    fn flags(issued: &[(usize, usize)]) -> Vec<u32> {
        let mut flags = vec![0; SLOTS];
        for &(slot, index) in issued {
            flags[slot] = ISSUED | index as u32;
        }
        flags
    }

    #[test]
    fn results_arrive_late_and_keep_the_last_value() {
        let mut late = Late::new();
        let mut results = vec![0; SLOTS];
        let mut queries: Vec<usize> = (100..100 + QUERY_COUNT).collect();
        // Frame 1 draws the octagon in slots 0 and 1; nothing is ready.
        late.present(&mut flags(&[(0, 0), (1, 1)]), &mut results, &mut queries, |_| Poll::NotReady);
        assert_eq!(&results[..2], [0, 0]);
        // Both objects are parked, and indices 0 and 1 hold free ones.
        let parked: Vec<usize> = late.pending.iter().map(|p| queries[p.spot]).collect();
        assert_eq!(parked, [100, 101]);
        assert!(!parked.contains(&queries[0]) && !parked.contains(&queries[1]));
        // Frame 2: frame 1's queries are ready, frame 2's are not.
        late.present(&mut flags(&[(0, 0), (1, 1)]), &mut results, &mut queries, |q| {
            if q == 100 || q == 101 { Poll::Ready(q as u64) } else { Poll::NotReady }
        });
        assert_eq!(&results[..2], [100, 101]);
        assert_eq!(late.pending.len(), 2);
        // Frame 3: nothing ready, the slots keep frame 1's values.
        late.present(&mut flags(&[(0, 0), (1, 1)]), &mut results, &mut queries, |_| Poll::NotReady);
        assert_eq!(&results[..2], [100, 101]);
        assert_eq!(late.pending.len(), 4);
    }

    #[test]
    fn the_newest_result_wins_and_a_frame_without_the_sun_reads_zero() {
        let mut late = Late::new();
        let mut results = vec![0; SLOTS];
        let mut queries: Vec<usize> = (100..100 + QUERY_COUNT).collect();
        late.present(&mut flags(&[(0, 0)]), &mut results, &mut queries, |_| Poll::NotReady);
        let first = queries[late.pending[0].spot];
        late.present(&mut flags(&[(0, 0)]), &mut results, &mut queries, |_| Poll::NotReady);
        let second = queries[late.pending[1].spot];
        // The second finishes first: the first's result is stale and dropped.
        late.present(&mut flags(&[(0, 0)]), &mut results, &mut queries, |q| {
            if q == second { Poll::Ready(7) } else { Poll::NotReady }
        });
        assert_eq!(results[0], 7);
        late.present(&mut flags(&[]), &mut results, &mut queries, |q| {
            assert_ne!(q, first);
            Poll::Ready(9)
        });
        // No octagon this frame: 0 at once, and nothing older is kept.
        assert_eq!(results[0], 0);
        assert!(late.pending.is_empty());
    }

    #[test]
    fn a_full_park_gives_up_the_oldest_query() {
        let mut late = Late::new();
        let mut results = vec![0; SLOTS];
        let mut queries: Vec<usize> = (0..QUERY_COUNT).collect();
        for _ in 0..QUERY_COUNT {
            late.present(&mut flags(&[(0, 0), (1, 1)]), &mut results, &mut queries, |_| Poll::NotReady);
        }
        assert_eq!(late.pending.len(), QUERY_COUNT - PARK);
        assert!(late.pending.iter().all(|p| (PARK..QUERY_COUNT).contains(&p.spot)));
        // Every object is still in the array, once.
        let mut seen = queries.clone();
        seen.sort_unstable();
        assert_eq!(seen, (0..QUERY_COUNT).collect::<Vec<_>>());
    }
}
