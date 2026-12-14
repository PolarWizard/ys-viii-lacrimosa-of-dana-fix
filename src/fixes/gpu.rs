//! GPU work the game spends on a shadow-map colour target nobody samples and
//! on redrawing the minimap on frames that follow no game step, behind one
//! development key (F1) that cycles the fixes so each can be timed against
//! the vanilla frame with the profiler.

use std::sync::{Mutex, OnceLock, PoisonError};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering::Relaxed};

use windows::Win32::UI::Input::KeyboardAndMouse::VK_F1;

use crate::fixes::window::{dev_key, game_in_front};
use crate::fixes::fixed_step::idle_frame;
use crate::utils::{ModuleInfo, SignatureHook, detour_at, find, hook_at, log, log_error, read, write};

// The renderer R (CGame+0x28) and its pending render-target bind.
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
/// Minimap drawn only on frames that follow a step.
const MINIMAP: u8 = 2;

/// The states F1 steps through, in order and back to the first.
const CYCLE: [u8; 4] = [SHADOW | MINIMAP, SHADOW, MINIMAP, 0];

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

fn describe(mode: u8) -> String {
    let on = |bit| if mode & bit != 0 { "on" } else { "off" };
    format!("shadow depth-only {}, minimap on step frames only {}", on(SHADOW), on(MINIMAP))
}

/// Called once per drawn frame from the main loop: F1, edge-triggered with the
/// game window in front, steps to the next state.
pub fn poll_key() {
    let down = dev_key(VK_F1);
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
/// The hook sits past the function's return when no bind is pending and past
/// its lock, clear of the entry bytes the profiler detours:
///
/// ```text
/// 0x140014211  CALL RecursiveLock_Enter
/// 0x140014216  MOV RCX,[RBX+0x1cc8]   <- hook; RBX = R, a bind is pending
/// 0x14001421d  LEA R8,[RBX+0x64770]
/// 0x140014224  MOV R9,[RBX+0x647b0]
/// 0x14001422b  MOV EDX,[RBX+0x647c0]
/// 0x140014234  CALL [RAX+0x108]       ; OMSetRenderTargets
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
    const BIND_SIG: &str = "48 8B 8B C8 1C 00 00  4C 8D 83 70 47 06 00  4C 8B 8B B0 47 06 00  8B 93 C0 47 06 00";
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
                drop_shadow_colour(ctx.rbx as usize, CGAME.load(Relaxed));
            }
        })
}

/// Installs both fixes, the depth-only shadow map (`install_shadow`) and the
/// minimap drawn on step frames only (`install_minimap`), each whatever the
/// other's result; true when both are in.
pub fn install(module: &ModuleInfo) -> bool {
    install_shadow(module) & install_minimap(module)
}

// GameMain, CGame and the minimap.
const GM_CGAME: usize = 0x1e00;
const MAP_MODE: usize = 0x2c7100; // CGame, i32: 1 = the full-screen map
const MINIMAP_RECORD: usize = 0x2f2040; // CGame, the minimap's render-target record
const RECORD_TEXTURE: usize = 0; // i32, the colour texture's id

type MinimapFn = unsafe extern "C" fn(usize);
static MINIMAP_PASS: OnceLock<MinimapFn> = OnceLock::new();
/// The minimap target (record, texture id) the last executed pass drew into,
/// (0, 0) after a full-screen map pass.
static DRAWN: Mutex<(usize, i32)> = Mutex::new((0, 0));

/// Skips the minimap pass on frames that follow no step, keeping the last
/// image in its target.
///
/// # How it was found
///
/// `Game_Draw3DPass` (0x14028e4b0) calls `Pass_MinimapRender` (0x140285840,
/// RCX = GameMain) every drawn frame. It binds the minimap record at
/// CGame+0x2f2040, clears it, draws the map nodes, markers and fog into it
/// and ends with a state counter at CGame+0x2f2048/+0x2f204a. The target is
/// created once in `CGame_Init` and destroyed in the matching teardown; its
/// only other users are `Minimap_DrawHUD` (0x1402b2a60), which reads its
/// texture id and size to draw it in the HUD, and the layout readers of
/// +0x2f2048, which read no pixels. Nothing else binds, clears or copies into
/// it. With CGame+0x2c7100 = 1 (the full-screen map) the same pass draws
/// straight to the back buffer instead.
///
/// ```text
/// 0x140285840  MOV RAX,RSP            <- detoured; RCX = GameMain
/// 0x140285843  MOV [RAX+8],RCX
/// ```
///
/// # Why it works
///
/// With the fixed step on, the game state the pass draws changes only on a
/// step; between steps only the interpolated camera moves, whose yaw and look
/// target (camera+0x6e0) turn and centre the map. Skipping the pass on frames
/// with no step leaves the target holding the image of the last step, so the
/// minimap follows at the step rate. The pass already returns early without
/// drawing whenever the minimap is hidden, so the caller copes with a skipped
/// pass: outside the full-screen map the next call, `Post_Copy2FullScreen`
/// (0x14027cf10), binds its own target and sets its own render states. The
/// counter at CGame+0x2f2048 moves only in an executed pass, so a layout
/// change settles over two steps instead of two frames. The pass runs
/// whenever the fixed step is off, in the full-screen map, and when the target
/// is not the one the last executed pass drew into (first frame, the frame
/// after the full-screen map, or a recreated target).
fn install_minimap(module: &ModuleInfo) -> bool {
    const PASS_SIG: &str = "48 8B C4  48 89 48 08  55  53  56  57  41 54  41 55  41 56  41 57  48 8D A8 18 FD FF FF           48 81 EC A8 03 00 00  48 C7 45 58 FE FF FF FF";

    let pass = SignatureHook { tag: "gpu (minimap)", signature: PASS_SIG, offset: 0 };
    let Some(at) = find(module, &pass) else { return false };
    let Some(original) = detour_at(module, pass.tag, at, minimap_pass as *const u8) else {
        return false;
    };
    if MINIMAP_PASS.set(unsafe { std::mem::transmute::<usize, MinimapFn>(original) }).is_err() {
        log_error("gpu (minimap): installed twice");
        return false;
    }
    true
}

/// Whether the pass can be skipped: `idle` is a frame after no step, `map` the
/// full-screen map flag, `target` the minimap's (record, texture id) and
/// `drawn` the target the last executed pass drew into.
fn skip_minimap(mode: u8, idle: bool, map: i32, target: (usize, i32), drawn: (usize, i32)) -> bool {
    mode & MINIMAP != 0 && idle && map != 1 && target.0 != 0 && target == drawn
}

unsafe extern "C" fn minimap_pass(game_main: usize) {
    let cgame = unsafe { read::<usize>(game_main + GM_CGAME) };
    let record = unsafe { read::<usize>(cgame + MINIMAP_RECORD) };
    let target = (record, if record == 0 { 0 } else { unsafe { read::<i32>(record + RECORD_TEXTURE) } });
    let mut drawn = DRAWN.lock().unwrap_or_else(PoisonError::into_inner);
    let map = unsafe { read::<i32>(cgame + MAP_MODE) };
    if skip_minimap(MODE.load(Relaxed), idle_frame(), map, target, *drawn) {
        return;
    }
    // The full-screen map's pass draws to the back buffer, not the target.
    *drawn = if map == 1 { (0, 0) } else { target };
    drop(drawn);
    if let Some(original) = MINIMAP_PASS.get() {
        unsafe { original(game_main) };
    }
}

/// Zeroes the staged colour view of `renderer` when the staged bind is the
/// shadow record of `cgame`'s; returns whether it did.
fn drop_shadow_colour(renderer: usize, cgame: usize) -> bool {
    unsafe {
        if cgame == 0 || read::<i32>(renderer + TARGET_COUNT) != 1 {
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
    fn minimap_skips_only_idle_frames_of_a_drawn_target() {
        let t = (0x1000, 7);
        assert!(skip_minimap(MINIMAP, true, 0, t, t));
        assert!(!skip_minimap(MINIMAP, false, 0, t, t));
        assert!(!skip_minimap(MINIMAP, true, 1, t, t));
        assert!(!skip_minimap(MINIMAP, true, 0, t, (0x1000, 8)));
        assert!(!skip_minimap(MINIMAP, true, 0, (0, 0), (0, 0)));
        assert!(!skip_minimap(SHADOW, true, 0, t, t));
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
        f.cgame[SHADOW_RECORD / 8] = 0;
        assert!(!f.run());
        assert_eq!(f.renderer[TARGET_VIEW / 8], 0xAAAA);
    }
}
