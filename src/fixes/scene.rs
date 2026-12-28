//! Removing the three 16:9 locks on the 3D image (see [`crate::fixes`]):
//!
//! 1. [`unclamp_render_size`]: the internal render size.
//! 2. [`fix_camera_aspect`]: the field camera's aspect.
//! 3. [`fix_scene_viewport`]: the viewport the composite resolves to.
//!
//! [`fix_screen_copy_uv`] and [`fix_title_scene`] extend 3 to the
//! blur/heat-haze copy and the title backdrop. With `[hud] enable = false`,
//! [`crate::fixes::hud::fill_fit_rect`] replaces 3, and [`fix_title_aspect`]
//! covers the title camera. [`capture_full_screen`] widens the crossfade,
//! loading-screen, talk-scene and full-screen map captures, and
//! [`fix_full_map`] draws the map's backdrop across the screen, with
//! [`crate::fixes::full_map`] widening the map itself.

use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

use grapnel::Context;

use crate::fixes::commands::{self, GM_CGAME, MAP_MODE, R_CGAME};
use crate::fixes::cutscenes::{PORTRAIT_ENTRY, PORTRAIT_MANAGER, PORTRAIT_SLOTS};
use crate::fixes::full_map;
use crate::utils::{
    ModuleInfo, SignatureHook, find, hook_at, inject_hook, log, log_error, pattern_scan_all, read, write_code,
};

/// Whether the full-screen map shows the live scene and its backdrop across
/// the screen: set once its hooks are in.
pub(super) static WIDE_MAP: AtomicBool = AtomicBool::new(false);

/// The title backdrop's projection setup in `FUN_14035b470`: the aspect load
/// `MOVSS XMM2,[rip+disp32]` 14 bytes in, then the FOV load and the call to
/// the perspective builder (listing in [`fix_title_scene`]).
const TITLE_ASPECT_SIG: &str =
    "F3 0F 11 44 24 20    F3 0F 10 1D ?? ?? ?? ??    F3 0F 10 15 ?? ?? ?? ??    F3 0F 10 0D ?? ?? ?? ??    48 8D 4D 30    E8";
/// Just past the aspect load in [`TITLE_ASPECT_SIG`].
const AFTER_ASPECT_LOAD: usize = 22;

/// Removes the 16:9 clamp on the internal 3D render size. Finds the clamp
/// and returns the patch, for the caller to write once the rest of the 3D's
/// widening is in; `None`, logged, when the clamp is not found.
///
/// # How it was found
///
/// The scene render targets are sized from `DAT_14068d03c`/`DAT_14068e0e0`,
/// written once, in the graphics init `FUN_140023350`, from the output of
/// `FUN_1401b5910`. That function scales the configured resolution by the
/// RenderRes factor (0.5/1/1.5/2), then clamps the aspect:
///
/// ```text
/// +7c  COMISD XMM1,[1.7877777]   ; w/h, as double
/// +84  JBE    +a0
/// +86  SHL    ECX,4              ; w = h*16/9, the /9 via the 0x38e38e39
/// +89  MOV    EAX,0x38e38e39     ;   reciprocal-multiply idiom
///      ...                       ; store clamped w, RET
/// +a0  COMISD [1.7677777],XMM1   ; narrower than 16:9: h = w*9/16
/// ```
///
/// # Why it works
///
/// `JBE` -> `JMP` (`76` -> `EB`, same rel8) always takes the height branch,
/// which only clamps aspects below 1.7677777, so wide sizes return unclamped
/// and 16:9-or-narrower is unaffected. The render targets then match the
/// output aspect that [`fix_camera_aspect`] projects for. The function runs
/// only at startup (callers `FUN_1401c3f60`, `FUN_140023350`).
pub fn unclamp_render_size(module: &ModuleInfo) -> Option<impl FnOnce() + '_> {
    const CLAMP_SIG: &str = "66 0F 2F 0D ?? ?? ?? ??    76 ??    C1 E1 04    B8 39 8E E3 38";
    const JBE_OFFSET: usize = 8;

    let hit = find(module, &SignatureHook { tag: "scene (render size)", signature: CLAMP_SIG, offset: 0 })?;
    Some(move || {
        write_code(hit + JBE_OFFSET, &[0xEB]);
        log(&format!("scene (render size): 16:9 clamp disabled @ {}+{:x}", module.name, module.rva(hit + JBE_OFFSET)));
    })
}

/// Sets the field camera's aspect to the output aspect. Finds the stores and
/// returns the patch, for the caller to write once the rest of the 3D's
/// widening is in; `None`, logged, when no store is found.
///
/// # How it was found
///
/// Scanning for the 16/9 immediate (`0x3fe38e39`) in `MOV dword ptr
/// [reg+disp32],imm32` stores gives exactly two hits, both on camera+0x830:
///
/// ```text
/// FUN_1402061b0  C7 87 30 08 00 00 39 8E E3 3F   MOV [RDI+0x830],0x3fe38e39
/// FUN_140206980  C7 83 30 08 00 00 39 8E E3 3F   MOV [RBX+0x830],0x3fe38e39
/// ```
///
/// Both callers (GameMain's init `FUN_140291820`, and `FUN_1402f5970`) pass
/// `LEA RCX,[RDI+0x1e18]`, the field camera embedded in GameMain. Readers of
/// +0x830 are the perspective builds in `FUN_1401fbac0` and `FUN_1401fd170`
/// (passed as the aspect argument), `FUN_1401fef60`, and the frustum culling
/// `FUN_140208e20`.
///
/// # Why it works
///
/// A larger aspect lowers `m00` and widens the horizontal FOV at the same
/// vertical FOV. Culling reads the same field, so geometry at the sides is not
/// culled, and world-anchored 2D (damage numbers, enemy gauges) is projected
/// through the same camera matrices. The haze takes a vertical scale from the
/// field and is given 16/9 by [`fix_haze_height`]. The imm32 at +6 is patched
/// in place; the ModRM byte is wildcarded since the two sites use different
/// base registers.
pub fn fix_camera_aspect(module: &ModuleInfo, aspect: f32) -> Option<impl FnOnce() + '_> {
    const ASPECT_STORE_SIG: &str = "C7 ?? 30 08 00 00    39 8E E3 3F";
    const IMM_OFFSET: usize = 6;

    let hits = pattern_scan_all(module.address, ASPECT_STORE_SIG);
    if hits.is_empty() {
        log_error("scene (camera aspect): 16/9 stores not found");
        return None;
    }
    Some(move || {
        for hit in hits {
            write_code(hit + IMM_OFFSET, &aspect.to_le_bytes());
            log(&format!("scene (camera aspect): 16/9 -> {aspect:.4} @ {}+{:x}", module.name, module.rva(hit)));
        }
    })
}

/// Sets the field camera's FOV while it follows the player, as `degrees`
/// across at 16:9.
///
/// # How it was found
///
/// `Camera_GetFov` 0x140205cf0 returns `(+0x840 * +0x73c * +0x918 + +0x820) *
/// +0x828` of the camera GameMain+0x1e18, or under a PreSCam (+0x938 > 0)
/// `state+0x20 * +0x840 * +0x918`. +0x73c is the orbit's angle, 60 degrees in
/// the field, and +0x840 a multiplier that is 1 outside conversations.
/// `FUN_1401fef60`, the matrix build that `Camera_UpdateFollow` 0x1402005b0,
/// the event camera and the PreSCam share, eases +0x840 a quarter of the way
/// toward its goal +0x83c per update, or sets it at once when its fifth
/// argument is not 0:
///
/// ```text
/// 1401ff169  MOVSS  XMM4,[RSI+0x840]     ; RSI = camera
/// 1401ff171  MOVSS  XMM3,[RSI+0x83c]
/// 1401ff179  MOVUPS XMM0,[RAX]           <- hook
/// ...                                    ; XMM3 = XMM3 * 0.25 + XMM4 * 0.75
/// 1401ff1cd  MOVSS  [RSI+0x840],XMM3
/// ```
///
/// `Camera_UpdateFrame` 0x1401f9670 takes the follow path when +0x938 is 0
/// and the script's stop flags CGame+0x2ebbb0 have neither bit of 0x400004.
/// `inc/def.h` in the game folder names them: 0x4 `STOPFLAG_CAMERA`, which the
/// event and conversation masks include, and 0x400000 `STOPFLAG_BTLCAMERA`,
/// the EX skills' camera. A PreSCam runs in boss fights that frame the boss and
/// while fishing. The fishing manager CGame+0x2ec588 has its state at +0x2958,
/// 0 when nobody fishes (`FUN_140164930`).
///
/// The signature matches once in `.text`.
///
/// # Why it works
///
/// The goal is scaled in XMM3 only, so +0x83c stays the game's and the scale
/// lives in +0x840. The projection, the backdrop's second one,
/// `Camera_GetFov` (culling planes, shadow camera, point lights, haze,
/// lock-on) and the inlined copies in the follow camera and in the matrix
/// build while the camera is stopped (0x1401fbac0) all multiply by that, so
/// they see one angle, and what works from the projection matrix follows it.
/// `Camera_GetBaseFov` 0x140205cc0 returns +0x73c alone, so its callers (the
/// view cones of debris, `CFlashObj` and `CHagitoriObj_BreakVer`, the lock-on
/// sight's size) keep the game's angle.
///
/// When an event, a conversation, an EX skill, a PreSCam or fishing takes the
/// camera, the goal is the game's again and the view eases to it; it eases
/// back afterwards. The functions that place the camera after a load or a warp
/// run several updates at once with the fifth argument set, so they end on the
/// scaled value.
///
/// The projection's vertical scale is `1.3333 / tan(angle / 2)`, so at 16:9
/// the view is `2 * atan(4/3 * tan(angle / 2))` across: 75 degrees for the
/// field's 60. The scale is the angle that shows `degrees` over those 60. The
/// limits only keep the angle where its tangent is positive and finite.
pub fn set_field_of_view(module: &ModuleInfo, degrees: f32) -> bool {
    const GOAL_LOAD_SIG: &str = "F3 0F 10 ?? 40 08 00 00    F3 0F 10 ?? 3C 08 00 00    0F 10 00";
    const AFTER_LOAD: usize = 16;
    const PRESCAM_MODE: usize = 0x938;
    const CAM_GAME_MAIN: usize = 0x8d8;
    const STOP_FLAGS: usize = 0x2ebbb0;
    const STOPFLAG_ANY_CAMERA: u32 = 0x400004;
    const FISHING_STATE: usize = 0x2ec588 + 0x2958;

    let half = degrees.clamp(1.0, 170.0).to_radians() / 2.0;
    let multiplier = (0.75 * half.tan()).atan() / 30f32.to_radians();
    let sig = SignatureHook { tag: "scene (field of view)", signature: GOAL_LOAD_SIG, offset: AFTER_LOAD };
    inject_hook(module, &sig, move |ctx| unsafe {
        let camera = ctx.rsi as usize;
        let cgame = read::<usize>(read::<usize>(camera + CAM_GAME_MAIN) + GM_CGAME);
        if read::<i32>(camera + PRESCAM_MODE) <= 0
            && read::<u32>(cgame + STOP_FLAGS) & STOPFLAG_ANY_CAMERA == 0
            && read::<i32>(cgame + FISHING_STATE) == 0
        {
            ctx.xmm3.f32()[0] *= multiplier;
        }
    })
}

/// Keeps the haze over the scene at the height it has at 16:9.
///
/// # How it was found
///
/// `Gradation_Draw` (0x140282000) fills a half-size target with the haze, a
/// horizontal band of the map's haze colour (map slot +0x284, half height
/// +0x290) and a halo around the sun, and the composite screen-blends it over
/// the scene. The `grad` pixel shader fades the band by its distance in rows
/// from `sunpos.z`, which the function computes from the sun's direction in the
/// view and a scale taken from the camera's aspect, camera+0x830:
///
/// ```text
/// 1402823fe  MOVSS XMM8,[R14+0x2648]   ; GameMain+0x1e18 is the camera
/// 140282407  LEA   RCX,[R14+0x1e18]    <- hook
/// 14028240e  MULSS XMM8,[1.333333]
/// 14028241b  CALL  Camera_GetFov       ; vertical
/// 140282430  DIVSS XMM8,XMM0
/// ...                                  ; angles * XMM8, then
/// 1402824fa  ADDSS XMM10,XMM13         ; row = (y * 0.5 + 0.5) * height
/// ```
///
/// The signature matches once in `.text`.
///
/// # Why it works
///
/// The row is vertical and the vertical FOV does not depend on the aspect, so
/// 16/9 is a constant of the scale, not a property of the output. A wider
/// aspect multiplies the band's offset from the middle of the image and moves
/// it off the screen. With 16/9 in the register the band has its 16:9 height
/// at any width, and as the shader reads only the row for it, it runs across
/// the whole image. The halo is placed from the projected sun and needs no
/// change.
pub fn fix_haze_height(module: &ModuleInfo) -> bool {
    const ASPECT_LOAD_SIG: &str = "F3 45 0F 10 86 ?? ?? ?? ??    49 8D 8E ?? ?? ?? ??    F3 44 0F 59 05";
    const AFTER_LOAD: usize = 9;

    let sig = SignatureHook { tag: "scene (haze height)", signature: ASPECT_LOAD_SIG, offset: AFTER_LOAD };
    inject_hook(module, &sig, |ctx| ctx.xmm8.f32()[0] = 16.0 / 9.0)
}

/// Sets the title backdrop's projection aspect to the output aspect (`[hud]
/// enable = false` only).
///
/// # How it was found
///
/// The title backdrop's perspective build in `FUN_14035b470` loads its aspect
/// into XMM2 from a single `.rdata` float, `04 E2 E1 3F` (1.76471, about
/// 30/17, `DAT_1405c1970`), right before the call (listing in
/// [`fix_title_scene`]). The float's only other reader is the full-screen map
/// camera `FUN_1401fcdc0` (0x1401fcf97).
///
/// # Why it works
///
/// [`crate::fixes::hud::fill_fit_rect`] makes the fit rect the whole screen, so
/// the backdrop, drawn in it, needs the output aspect. The value is replaced in
/// XMM2 after the load rather than in `.rdata`, so the full-screen map keeps
/// 30/17: its terrain, fog of war, culling and icons are all laid out for that
/// view, and they stretch across the screen together like the rest of the 2D.
pub fn fix_title_aspect(module: &ModuleInfo, aspect: f32) -> bool {
    let sig = SignatureHook { tag: "scene (title aspect)", signature: TITLE_ASPECT_SIG, offset: AFTER_ASPECT_LOAD };
    inject_hook(module, &sig, move |ctx| ctx.xmm2.f32()[0] = aspect)
}

/// Makes COPY2FULLSCREEN, the composite of the scene render target onto the
/// back buffer, cover the whole back buffer instead of the fit rect.
///
/// # How it was found
///
/// Enumerating the `RSSetViewports` call sites (context vtable +0x160) leads to
/// the bind-resolution logic in `FUN_1400141d0` (see [`crate::fixes`]).
/// `FUN_14027cf10`, entered with the debug marker "COPY2FULLSCREEN", binds the
/// back buffer and then records render state. The depth-state entries it
/// records first are exempt from bind resolution, so the entry that resolves
/// the bind is alpha test off (type 2, sub 2), which selects the fit rect.
///
/// ```text
/// MOV  R14,RCX                  ; GameMain, [R14+0x1e00] = CGame
/// ...
/// MOV  RCX,RDI                  ; renderer
/// CALL <SetRenderTargetCached>  ; bind back buffer
///                               <- hook
/// XOR  R9D,R9D
/// MOV  [RSP+0x20],R13D
/// LEA  EDX,[R13+0x7]            ; first render-state record
/// ```
///
/// # Why it works
///
/// A viewport command (type 0xd) recorded at the hook is the first command
/// after the bind. It is not a fit-rect trigger, so the bind resolves to the
/// full target, and the command then sets its own rect, `(0, 0, w, h)`. The
/// composite quad spans the full canvas, so it now fills the output.
/// DRAW_OVERLAYS and DRAW_BLUR&KAGERO inherit this viewport until
/// [`crate::fixes::hud::fix_hud_viewport`] restores the fit rect for the 2D
/// pass.
///
/// While the full-screen map is open (CGame+0x2c7100 == 1) the
/// composite is full-width only once [`fix_full_map`] is in, so the live
/// scene shows at the sides; the map's terrain, drawn right after with the
/// composite's viewport, is put back in the fit rect by [`fix_full_map`]
/// unless the map itself is wide ([`full_map::wide`]). Without
/// [`fix_full_map`] the composite keeps the fit rect while the map is open.
pub fn fix_scene_viewport(module: &ModuleInfo, w: i32, h: i32) -> bool {
    const SCENE_BIND_SIG: &str =
        "44 88 6C 24 20    48 8B CF    E8 ?? ?? ?? ??    45 33 C9    44 89 6C 24 20    41 8D 55 07";
    const AFTER_BIND: usize = 13;

    let sig = SignatureHook { tag: "scene (viewport)", signature: SCENE_BIND_SIG, offset: AFTER_BIND };
    inject_hook(module, &sig, move |ctx| {
        let cgame = unsafe { read::<usize>(ctx.r14 as usize + GM_CGAME) };
        let full_map_open = unsafe { read::<i32>(cgame + MAP_MODE) } == 1;
        if !full_map_open || WIDE_MAP.load(Relaxed) {
            commands::record_viewport(ctx.rdi as usize, 0, 0, w, h);
        }
    })
}

/// Makes the DRAW_BLUR&KAGERO screen copy sample the whole back buffer.
///
/// # How it was found
///
/// Among the readers of the fit rect (PC-system +0x1c..+0x28), `FUN_1400137a0`
/// builds a full-viewport quad (NDC +-1) that copies the back-buffer texture
/// into a work texture, with UVs = fit rect / texture size:
///
/// ```text
/// CALL [RAX+0x50]           ; ID3D11Texture2D::GetDesc
/// CALL <PC-system getter>
/// MOV  EDX,[vb write offset]
/// MOV  ESI,[RAX+0x24]       ; fit x
/// MOV  R14D,[RAX+0x28]      ; fit y
/// MOV  R15D,[RAX+0x1c]      ; fit w
/// MOV  R12D,[RAX+0x20]      ; fit h
///                           <- hook
/// ```
///
/// # Why it works
///
/// With the composite widened, fit-rect UVs would copy only the centre 16:9
/// and stretch it across the screen. The back-buffer textures are allocated at
/// the swap-chain size (`FUN_14002a820`), so `(0, 0, w, h)` gives UVs 0..1.
pub fn fix_screen_copy_uv(module: &ModuleInfo, w: i32, h: i32) -> bool {
    const FIT_LOADS_SIG: &str =
        "E8 ?? ?? ?? ??    8B 15 ?? ?? ?? ??    8B 70 24    44 8B 70 28    44 8B 78 1C    44 8B 60 20";
    const AFTER_LOADS: usize = 26;

    let sig = SignatureHook { tag: "scene (screen copy)", signature: FIT_LOADS_SIG, offset: AFTER_LOADS };
    inject_hook(module, &sig, move |ctx| {
        ctx.rsi = 0;
        ctx.r14 = 0;
        ctx.r15 = w as u64;
        ctx.r12 = h as u64;
    })
}

/// Makes the crossfade, loading-screen, talk-scene and full-screen map
/// captures sample the whole screen.
///
/// # How it was found
///
/// Each captures the last frame with a screen readback (cmd 8) into a buffer of
/// the internal render size and upload it as a texture: the crossfade into
/// `capbuf` at R+0x64950 (`FUN_1400168c0`, recorded in `FUN_14002f060`), the
/// loading screen into its own buffer at R+0x648e0 (`FUN_140026b50`, freed and
/// zeroed by `FUN_140026920` when the load ends). The full-screen map's
/// backdrop is the texture "mencap", read back from the menu capture buffer at
/// R+0x172180 (`FUN_140279c40`, when the map opens; the renderer R is
/// CGlobal+0x10). The still scene behind the character in some talk scenes is
/// the texture "PRSS", which the script command `Portrait_SS` puts in a
/// portrait slot (`FUN_140351770`): the slot's first field holds the buffer,
/// and `FUN_14034f450`, which draws the portraits of a layer, requests its
/// readback. The slot's unload zeroes the field. `FUN_140016d00` replays the
/// readback: it copies the screen texture to a staging texture and
/// point-samples the fit rect into the destination's width x height (request
/// +0x10/+0x14):
///
/// ```text
/// CALL <PC-system getter>
/// ...
/// MOV  EBX,[RAX+0x24]          ; fit x
/// MOV  EBP,[RAX+0x28]          ; fit y
/// MOV  R14D,[RAX+0x1c]         ; fit w
/// MOV  R15D,[RAX+0x20]         ; fit h
///                              <- hook; RDI = request ([RDI] = destination), R13 = renderer
/// ```
///
/// # Why it works
///
/// With the render size unclamped those buffers are as wide as the screen, so
/// a fit-rect readback fills them with the 16:9 region stretched. Sampling
/// `(0, 0, w, h)` for these destinations captures the whole screen 1:1,
/// which [`crate::fixes::cutscenes::widen_crossfade`],
/// [`crate::fixes::loading::widen_loading_screen`] and [`fix_full_map`] draw
/// back full-screen. The scripts draw "PRSS" over the full canvas in portrait
/// layer 0, which the 3D pass draws under its full-screen viewport. The menu
/// capture buffer also serves menu backgrounds and save thumbnails, which keep
/// the fit rect: only a readback made while the map flag (CGame+0x2c7100, CGame
/// = `[R+0x172168]`) is set is widened.
pub fn capture_full_screen(module: &ModuleInfo, w: i32, h: i32) -> bool {
    const READBACK_CROP_SIG: &str = "8B 58 24    8B 68 28    44 8B 70 1C    44 8B 78 20";
    const AFTER_CROP: usize = 14;
    const CROSSFADE_BUFFER: usize = 0x64950;
    const LOADING_BUFFER: usize = 0x648e0;
    const MENU_BUFFER: usize = 0x172180;

    let sig = SignatureHook { tag: "scene (screen captures)", signature: READBACK_CROP_SIG, offset: AFTER_CROP };
    inject_hook(module, &sig, move |ctx| {
        let destination = unsafe { read::<usize>(ctx.rdi as usize) };
        let buffer = |offset: usize| unsafe { read::<usize>(ctx.r13 as usize + offset) };
        let map_open = || unsafe { read::<i32>(buffer(R_CGAME) + MAP_MODE) } == 1;
        let map_backdrop = destination == buffer(MENU_BUFFER) && WIDE_MAP.load(Relaxed) && map_open();
        let portraits = buffer(R_CGAME) + PORTRAIT_MANAGER;
        let talk_backdrop =
            || (0..PORTRAIT_SLOTS).any(|slot| unsafe { read::<usize>(portraits + slot * PORTRAIT_ENTRY) } == destination);
        if destination == buffer(CROSSFADE_BUFFER)
            || destination == buffer(LOADING_BUFFER)
            || map_backdrop
            || talk_backdrop()
        {
            ctx.rbx = 0;
            ctx.rbp = 0;
            ctx.r14 = w as u64;
            ctx.r15 = h as u64;
        }
    })
}

/// Widens the title backdrop while the title logo and menu stay in the fit
/// rect.
///
/// # How it was found
///
/// The title projection loads its aspect from the 30/17 constant (see
/// [`fix_title_aspect`]). `FUN_14035b470` draws straight to the back
/// buffer after a clear flagged "game area" (resolving to the fit rect),
/// renders the 3D backdrop between two `FUN_140377dd0` calls, then draws the 2D
/// logo and menu. A six-level call-graph walk from the backdrop draws
/// (`FUN_140396410`, `FUN_14037d060`, `FUN_14037e720`) finds no render-target
/// bind or viewport change, so the viewport set before them holds throughout.
///
/// ```text
/// MOVSS XMM2,[1.7647059]       ; aspect     <- hook after load: output aspect
/// MOVSS XMM1,[0.001745]        ; fov
/// LEA   RCX,[RBP+0x30]
/// CALL  <perspective builder>
/// ...
/// CALL  FUN_140377dd0
///                              <- hook: full-screen viewport
/// MOV   RAX,[RDI+0x2f2050]     ; RDI = game object, renderer at [RDI+0x28]
/// ...                          ; backdrop draws
/// CALL  FUN_14037e720
/// CALL  FUN_140377dd0
///                              <- hook: fit-rect viewport
/// MOVSS XMM7,[16.0]            ; 2D logo and menu follow
/// ```
///
/// # Why it works
///
/// Same viewport technique as [`fix_scene_viewport`], bracketing the backdrop.
/// The aspect is replaced in XMM2 after the load rather than in `.rdata`, so the
/// full-screen map camera keeps 30/17 for its fit-rect layout. All three sites
/// are found before any hook goes in, the fit-rect hook first and the aspect
/// last, so a missing site never leaves the logo and menu full-screen or the
/// backdrop at the wrong aspect.
pub fn fix_title_scene(module: &ModuleInfo, aspect: f32, w: i32, h: i32, region: (i32, i32, i32, i32)) -> bool {
    const TITLE_3D_BEGIN_SIG: &str = "E8 ?? ?? ?? ??    48 8B 87 50 20 2F 00    48 8D 48 18    66 0F 6E 80 FC 04 00 00";
    const AFTER_BEGIN: usize = 5;
    const TITLE_3D_END_SIG: &str = "E8 ?? ?? ?? ??    E8 ?? ?? ?? ??    F3 0F 10 3D ?? ?? ?? ??    F3 0F 11 BD 08 02 00 00";
    const AFTER_END: usize = 10;

    let site = |tag, signature, offset| find(module, &SignatureHook { tag, signature, offset });
    let (Some(aspect_at), Some(begin), Some(end)) = (
        site("scene (title, aspect)", TITLE_ASPECT_SIG, AFTER_ASPECT_LOAD),
        site("scene (title)", TITLE_3D_BEGIN_SIG, AFTER_BEGIN),
        site("scene (title)", TITLE_3D_END_SIG, AFTER_END),
    ) else {
        return false;
    };
    let renderer = |ctx: &Context| commands::game_renderer(ctx.rdi as usize);
    commands::full_screen_between(module, "scene (title)", begin, end, renderer, (w, h), region)
        && hook_at(module, "scene (title, aspect)", aspect_at, move |ctx| ctx.xmm2.f32()[0] = aspect)
}

/// Draws the full-screen map's backdrop across the whole screen, and installs
/// [`full_map`], which widens the terrain, fog and icons to match. Without
/// it they stay in the fit rect.
///
/// # How it was found
///
/// With the map open, `Game_Draw3DPass` (0x14028e4b0) composites the scene and
/// then runs `Pass_MinimapRender` (0x140285840), which draws straight to the
/// back buffer in the composite's viewport. Its first commands are two
/// full-canvas quads (0, 0, 1920, 1080): the tint (the white texture, coloured
/// by the dungeon clear colour) and the frozen "mencap" capture. Next come the
/// terrain draws, whose projection is built for 16:9. The fog in
/// `Minimap_DrawHUD` (0x1402b2a60) samples "mencap" in its `mmask` shader
/// through a screen-to-texture rect built from the fit rect, `PcSystem`
/// +0x24/+0x28 (x, y) and +0x1c/+0x20 (w, h):
///
/// ```text
/// CALL Draw2D_TexQuad          ; 0x140006860, mencap backdrop (0x140285c94)
///                              <- hook: fit-rect viewport
/// MOV  [RSP+0x20],EDI          ; render states, then the terrain
/// ...
/// MOVD XMM3,[RAX+0x24]         ; fit x
/// CMOVG EDX,[RAX+0x1c]         ; fit w
/// MOVD XMM4,[RAX+0x28]         ; fit y
/// MOV  EAX,[RAX+0x20]          ; fit h
/// CMOVG ECX,EAX
///                              <- hook: whole screen (0x1402b34bc)
/// XOR  R8D,R8D
/// MOVD XMM1,EDX
/// ```
///
/// # Why it works
///
/// [`fix_scene_viewport`] leaves the composite full-width, so the quads before
/// the hook span the screen, and [`capture_full_screen`] makes the capture a
/// whole-screen image that maps back 1:1. While the map is not wide
/// ([`full_map::wide`]), the viewport recorded after the backdrop puts the
/// terrain back in the fit rect it is then projected for; a wide map's terrain
/// keeps the whole-screen viewport. The following 2D pass sets the fit rect
/// itself. The fog shader computes its texture coordinate as
/// `(pixel - origin) / size`; with the whole screen as origin and size it reads
/// the capture at the pixel's own position.
pub fn fix_full_map(module: &ModuleInfo, w: i32, h: i32, region: (i32, i32, i32, i32)) -> bool {
    const BACKDROP_SIG: &str =
        "41 8B D4    48 8B 8D 00 03 00 00    E8 ?? ?? ?? ??    89 7C 24 20    45 33 C9    41 8D 51 07    45 8D 41 01";
    const AFTER_BACKDROP: usize = 15;
    const FOG_RECT_SIG: &str =
        "39 78 1C    66 0F 6E 58 24    0F 4F 50 1C    66 0F 6E 60 28    8B 40 20    3B C7    0F 5B DB    0F 4F C8    45 33 C0";
    const AFTER_RECT: usize = 28;

    let backdrop = SignatureHook { tag: "scene (full-screen map, terrain viewport)", signature: BACKDROP_SIG, offset: AFTER_BACKDROP };
    let fog = SignatureHook { tag: "scene (full-screen map, fog rect)", signature: FOG_RECT_SIG, offset: AFTER_RECT };
    let (Some(after_backdrop), Some(after_rect)) = (find(module, &backdrop), find(module, &fog)) else {
        return false;
    };
    let (x, y, rw, rh) = region;
    let installed = hook_at(module, backdrop.tag, after_backdrop, move |ctx| {
        if !full_map::wide() {
            commands::record_viewport(ctx.r13 as usize, x, y, rw, rh);
        }
    }) && hook_at(module, fog.tag, after_rect, move |ctx| {
        if WIDE_MAP.load(Relaxed) {
            ctx.xmm3.f32()[0] = 0.0;
            ctx.xmm4.f32()[0] = 0.0;
            ctx.rdx = w as u64;
            ctx.rcx = h as u64;
        }
    });
    WIDE_MAP.store(installed, Relaxed);
    installed && full_map::install(module, w as f32 / h as f32, w, h, region)
}
