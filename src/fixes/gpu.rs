//! GPU work the game spends on pictures nobody reads, behind one development
//! key (F1) that cycles the fixes so each can be timed against the vanilla
//! frame with the profiler.

use std::sync::atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering::Relaxed};

use windows::Win32::UI::Input::KeyboardAndMouse::{GetAsyncKeyState, VK_F1};

use crate::fixes::window::game_in_front;
use crate::utils::{ModuleInfo, SignatureHook, find, hook_at, log, read, write};

// The renderer R (CGame+0x28) and its pending render-target bind.
const PENDING: usize = 0x64760; // i32, a target bind waits for the next command
const TARGET_COUNT: usize = 0x647c0; // i32, render-target views in the pending bind
const TARGET_VIEW: usize = 0x64770; // [ID3D11RenderTargetView*; 8]
const TARGET_DEPTH: usize = 0x647b0; // ID3D11DepthStencilView*

// CGame, and the render-target record of the shadow map.
const SHADOW_RECORD: usize = 0x251bb8;
const RECORD_DEPTH: usize = 0x10; // the record's depth buffer
const RECORD_VIEW: usize = 0x20; // the record's colour view
const DEPTH_VIEW: usize = 0x20; // a depth buffer's view

/// Shadow pass without a colour target.
const SHADOW: u8 = 1;

/// The states F1 steps through, in order and back to the first.
const CYCLE: [u8; 2] = [SHADOW, 0];

/// Which fixes are on. Starts with all of them.
static MODE: AtomicU8 = AtomicU8::new(CYCLE[0]);
static KEY_DOWN: AtomicBool = AtomicBool::new(false);
/// CGame, from the shadow target's creation.
static CGAME: AtomicUsize = AtomicUsize::new(0);

/// The state after `mode` in F1's cycle; an unknown one restarts it.
fn next_mode(mode: u8) -> u8 {
    let at = CYCLE.iter().position(|&m| m == mode).map_or(0, |i| i + 1);
    CYCLE[at % CYCLE.len()]
}

fn describe(mode: u8) -> &'static str {
    if mode & SHADOW != 0 { "shadow depth-only on" } else { "shadow depth-only off (vanilla)" }
}

/// Called once per drawn frame from the main loop: F1, edge-triggered with the
/// game window in front, steps to the next state.
pub fn poll_key() {
    let down = unsafe { GetAsyncKeyState(i32::from(VK_F1.0)) } as u16 & 0x8000 != 0;
    if down && !KEY_DOWN.swap(down, Relaxed) && game_in_front() {
        let mode = next_mode(MODE.load(Relaxed));
        MODE.store(mode, Relaxed);
        log(&format!("gpu: {} (F1)", describe(mode)));
    }
    KEY_DOWN.store(down, Relaxed);
}

/// Draws the shadow map without its colour target: the pass's colour clear
/// and every colour write drop out, and only the depth is written.
///
/// # How it was found
///
/// `Shadow_CreateTarget` (0x14027ed00) makes the shadow map with
/// `RenderTarget_Create`, which pairs a B8G8R8X8 colour texture with a D24S8
/// depth buffer, and stores the record at CGame+0x251bb8. Its readers
/// (`Mesh_BuildDrawConstants` 0x1403040b0, `Volumetrics_DrawBuffer`
/// 0x140287f90) bind the depth texture only (record+0x10); nothing samples the
/// colour. `Game_Draw3DPass` binds the record with `R_SetRenderTargetCached`
/// before `Pass_ShadowMap` (0x1402988a0), whose first command is the clear
/// (type 2, sub 0x16). On replay a bind (command 6) only stages the views in
/// the renderer, and `R_ApplyPendingBindViewport` (0x1400141d0) issues
/// `OMSetRenderTargets(count, R+0x64770, R+0x647b0)` before the next command
/// that needs it; the clear then reads the bound views back with
/// `OMGetRenderTargets` and clears each non-null colour view and the depth.
///
/// ```text
/// 0x1400141d0  MOV [RSP+0x18],RBX     <- hook; RCX = R
/// 0x1400141d5  PUSH RBP ...
/// ```
///
/// # Why it works
///
/// When the staged bind is the shadow record's (one view equal to the record's
/// colour view at +0x20, depth view equal to the depth buffer's +0x20), the
/// hook zeroes the staged colour view. The bind then reaches the device as a
/// null render target plus the depth view, which D3D11 accepts, so the colour
/// target takes no writes; the clear finds no colour view and clears only the
/// depth. Alpha-tested casters keep their pixel shader and still `discard`.
/// The viewport comes from the record's size, not the view, so it is
/// unchanged, and the record's own view is left intact for the next bind.
fn install_shadow(module: &ModuleInfo) -> bool {
    const BIND_SIG: &str = "48 89 5C 24 18  55  56  57  48 8B EC  48 81 EC 80 00 00 00  83 B9 60 47 06 00 00  49 8B F0  \
         8B FA  48 8B D9  0F 84 ?? ?? ?? ??";
    const CREATE_SIG: &str = "48 89 5C 24 08  48 89 74 24 10  57  48 83 EC 60  48 8B 79 28  48 8B F1  E8 ?? ?? ?? ??  \
         48 8B C8  E8";

    let bind = SignatureHook { tag: "gpu (shadow bind)", signature: BIND_SIG, offset: 0 };
    let create = SignatureHook { tag: "gpu (shadow create)", signature: CREATE_SIG, offset: 0 };
    let (Some(bind_at), Some(create_at)) = (find(module, &bind), find(module, &create)) else {
        return false;
    };
    hook_at(module, create.tag, create_at, |ctx| CGAME.store(ctx.rcx as usize, Relaxed))
        && hook_at(module, bind.tag, bind_at, |ctx| {
            if MODE.load(Relaxed) & SHADOW != 0 {
                drop_shadow_colour(ctx.rcx as usize, CGAME.load(Relaxed));
            }
        })
}

pub fn install(module: &ModuleInfo) -> bool {
    install_shadow(module)
}

/// Zeroes the staged colour view of `renderer` when the staged bind is the
/// shadow record of `cgame`'s; returns whether it did.
fn drop_shadow_colour(renderer: usize, cgame: usize) -> bool {
    unsafe {
        if cgame == 0 || read::<i32>(renderer + PENDING) == 0 || read::<i32>(renderer + TARGET_COUNT) != 1 {
            return false;
        }
        let record = read::<usize>(cgame + SHADOW_RECORD);
        let view = read::<usize>(renderer + TARGET_VIEW);
        if record == 0 || view == 0 || view != read::<usize>(record + RECORD_VIEW) {
            return false;
        }
        let depth = read::<usize>(record + RECORD_DEPTH);
        if depth == 0 || read::<usize>(renderer + TARGET_DEPTH) != read::<usize>(depth + DEPTH_VIEW) {
            return false;
        }
        write::<usize>(renderer + TARGET_VIEW, 0);
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f1_cycles_and_wraps() {
        let mut mode = CYCLE[0];
        for want in CYCLE.iter().cycle().skip(1).take(2 * CYCLE.len()) {
            mode = next_mode(mode);
            assert_eq!(mode, *want);
        }
        assert_eq!(next_mode(0xff), CYCLE[0]);
    }

    /// A fake renderer, CGame, record and depth buffer.
    struct Fake {
        renderer: Vec<u64>,
        cgame: Vec<u64>,
        record: Vec<u64>,
        depth: Vec<u64>,
    }

    impl Fake {
        fn new() -> Self {
            let mut f = Fake {
                renderer: vec![0; 0x64800 / 8],
                cgame: vec![0; 0x251c00 / 8],
                record: vec![0; 8],
                depth: vec![0; 8],
            };
            f.record[RECORD_VIEW / 8] = 0xAAAA;
            f.depth[DEPTH_VIEW / 8] = 0xBBBB;
            f.record[RECORD_DEPTH / 8] = f.depth.as_ptr() as u64;
            f.cgame[SHADOW_RECORD / 8] = f.record.as_ptr() as u64;
            f.renderer[PENDING / 8] = 1;
            f.renderer[TARGET_COUNT / 8] = 1;
            f.renderer[TARGET_VIEW / 8] = 0xAAAA;
            f.renderer[TARGET_DEPTH / 8] = 0xBBBB;
            f
        }

        fn run(&self) -> bool {
            drop_shadow_colour(self.renderer.as_ptr() as usize, self.cgame.as_ptr() as usize)
        }
    }

    #[test]
    fn shadow_bind_loses_its_colour_view() {
        let f = Fake::new();
        assert!(f.run());
        assert_eq!(f.renderer[TARGET_VIEW / 8], 0);
        assert_eq!(f.record[RECORD_VIEW / 8], 0xAAAA);
    }

    #[test]
    fn other_binds_are_left_alone() {
        let mut f = Fake::new();
        f.renderer[TARGET_VIEW / 8] = 0xCCCC;
        assert!(!f.run());
        let mut f = Fake::new();
        f.renderer[TARGET_DEPTH / 8] = 0xCCCC;
        assert!(!f.run());
        let mut f = Fake::new();
        f.renderer[TARGET_COUNT / 8] = 2;
        assert!(!f.run());
        let mut f = Fake::new();
        f.renderer[PENDING / 8] = 0;
        assert!(!f.run());
        let mut f = Fake::new();
        f.cgame[SHADOW_RECORD / 8] = 0;
        assert!(!f.run());
        assert_eq!(f.renderer[TARGET_VIEW / 8], 0xAAAA);
    }
}
