//! Removing the three 16:9 locks on the 3D image (see [`crate::fixes`]):
//!
//! 1. [`unclamp_render_size`]: the internal render size.
//! 2. [`fix_camera_aspect`]: the field camera's aspect.
//! 3. [`fix_scene_viewport`]: the viewport the composite resolves to.
//!
//! [`fix_screen_copy_uv`] and [`fix_title_scene`] extend 3 to the blur/heat-haze
//! copy and the title backdrop. With `[hud] enable = false`,
//! [`crate::fixes::hud::fill_fit_rect`] replaces 3, and [`fix_shared_3d_aspect`]
//! covers the title and full-screen map cameras.
//! [`capture_full_screen`] widens the crossfade, loading-screen and full-screen
//! map captures, and [`fix_full_map`] draws the map's backdrop across the
//! screen, with [`crate::fixes::full_map`] widening the map itself.

use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

use windows::Win32::UI::Input::KeyboardAndMouse::{GetAsyncKeyState, VK_INSERT};

use crate::fixes::{commands, full_map};
use crate::fixes::window::game_in_front;
use crate::utils::{
    ModuleInfo, SignatureHook, find, hook_at, inject_hook, log, log_error, pattern_scan, pattern_scan_all, rip_target,
    write_code,
};

/// Whether the full-screen map shows the live scene and its backdrop across
/// the screen: set once its hooks are in; Insert turns it off to compare with
/// the map boxed to 16:9. The world map follows the same switch.
pub(super) static WIDE_MAP: AtomicBool = AtomicBool::new(false);
static WIDE_MAP_KEY_DOWN: AtomicBool = AtomicBool::new(false);

/// Called once per drawn frame from the main loop: Insert, edge-triggered with
/// the game window in front, switches the wide maps on or off. The area map's
/// capture is taken when it opens, so reopen it after switching; the world
/// map switches at once.
pub fn poll_key() {
    let down = unsafe { GetAsyncKeyState(i32::from(VK_INSERT.0)) } as u16 & 0x8000 != 0;
    #[cfg(feature = "autotest")]
    let down = down || crate::fixes::autotest::key_down(i32::from(VK_INSERT.0));
    if down && !WIDE_MAP_KEY_DOWN.swap(down, Relaxed) && game_in_front() {
        let on = !WIDE_MAP.fetch_xor(true, Relaxed);
        log(&format!("scene: wide area and world maps {} (Insert)", if on { "on" } else { "off" }));
    }
    WIDE_MAP_KEY_DOWN.store(down, Relaxed);
}

/// The title backdrop's projection setup in `FUN_14035b470`: the aspect load
/// `MOVSS XMM2,[rip+disp32]` 14 bytes in, then the FOV load and the call to
/// the perspective builder (listing in [`fix_title_scene`]).
const TITLE_ASPECT_SIG: &str =
    "F3 0F 11 44 24 20    F3 0F 10 1D ?? ?? ?? ??    F3 0F 10 15 ?? ?? ?? ??    F3 0F 10 0D ?? ?? ?? ??    48 8D 4D 30    E8";

/// Removes the 16:9 clamp on the internal 3D render size.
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
pub fn unclamp_render_size(module: &ModuleInfo) -> bool {
    const CLAMP_SIG: &str = "66 0F 2F 0D ?? ?? ?? ??    76 ??    C1 E1 04    B8 39 8E E3 38";
    const JBE_OFFSET: usize = 8;

    let Some(hit) = pattern_scan(module.address, CLAMP_SIG) else {
        log_error("render_size: clamp not found");
        return false;
    };
    write_code(hit + JBE_OFFSET, &[0xEB]);
    log(&format!("render_size: 16:9 clamp disabled @ {}+{:x}", module.name, module.rva(hit + JBE_OFFSET)));
    true
}

/// Sets the field camera's aspect to the output aspect.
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
/// through the same camera matrices. The imm32 at +6 is patched in place; the
/// ModRM byte is wildcarded since the two sites use different base registers.
pub fn fix_camera_aspect(module: &ModuleInfo, aspect: f32) -> bool {
    const ASPECT_STORE_SIG: &str = "C7 ?? 30 08 00 00    39 8E E3 3F";
    const IMM_OFFSET: usize = 6;

    let hits = pattern_scan_all(module.address, ASPECT_STORE_SIG);
    for &hit in &hits {
        write_code(hit + IMM_OFFSET, &aspect.to_le_bytes());
        log(&format!("camera_aspect: 16/9 -> {aspect:.4} @ {}+{:x}", module.name, module.rva(hit)));
    }
    if hits.is_empty() {
        log_error("camera_aspect: 16/9 stores not found");
    }
    !hits.is_empty()
}

/// Sets the 30/17 projection aspect shared by the title backdrop and the
/// full-screen map to the output aspect (`[hud] enable = false` only).
///
/// # How it was found
///
/// The aspect is a single `.rdata` float, `04 E2 E1 3F` (1.76471, about 30/17).
/// Its two readers are the perspective builds of the title backdrop
/// (`FUN_14035b470`) and the full-screen map camera (`FUN_1401fcdc0`). Its
/// address is the RIP-relative operand of the title's `MOVSS XMM2` load, 14
/// bytes into [`TITLE_ASPECT_SIG`].
///
/// # Why it works
///
/// With the fit rect spanning the screen, both are drawn full-width and need
/// the output aspect; patching the constant covers both.
pub fn fix_shared_3d_aspect(module: &ModuleInfo, aspect: f32) -> bool {
    const ASPECT_LOAD: usize = 14;

    let Some(hit) = pattern_scan(module.address, TITLE_ASPECT_SIG) else {
        log_error("shared_3d_aspect: title aspect load not found");
        return false;
    };
    let constant = rip_target(hit + ASPECT_LOAD, 4, 8);
    write_code(constant, &aspect.to_le_bytes());
    log(&format!("shared_3d_aspect: 30/17 -> {aspect:.4} @ {}+{:x}", module.name, module.rva(constant)));
    true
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
/// MOV  R14,RCX                  ; field object, [R14+0x1e00] = game object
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
/// While the full-screen map is open (game object +0x2c7100 == 1) the
/// composite is still full-width, so the live scene shows at the sides; the
/// map's terrain, drawn right after with the composite's viewport, is put back
/// in the fit rect by [`fix_full_map`] unless the map itself is wide
/// ([`full_map::wide`]).
pub fn fix_scene_viewport(module: &ModuleInfo, w: i32, h: i32) -> bool {
    const SCENE_BIND_SIG: &str =
        "44 88 6C 24 20    48 8B CF    E8 ?? ?? ?? ??    45 33 C9    44 89 6C 24 20    41 8D 55 07";
    const AFTER_BIND: usize = 13;

    let sig = SignatureHook { tag: "scene_viewport", signature: SCENE_BIND_SIG, offset: AFTER_BIND };
    inject_hook(true, module, &sig, move |ctx| {
        let game_object = unsafe { *((ctx.r14 as usize + 0x1e00) as *const usize) };
        let full_map_open = unsafe { *((game_object + 0x2c7100) as *const i32) } == 1;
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

    let sig = SignatureHook { tag: "screen_copy_uv", signature: FIT_LOADS_SIG, offset: AFTER_LOADS };
    inject_hook(true, module, &sig, move |ctx| {
        ctx.rsi = 0;
        ctx.r14 = 0;
        ctx.r15 = w as u64;
        ctx.r12 = h as u64;
    })
}

/// Makes the crossfade, loading-screen and full-screen map captures sample the
/// whole screen.
///
/// # How it was found
///
/// Both capture the last frame with a screen readback (cmd 8) into a buffer of
/// the internal render size and upload it as a texture: the crossfade into
/// `capbuf` at R+0x64950 (`FUN_1400168c0`, recorded in `FUN_14002f060`), the
/// loading screen into its own buffer at R+0x648e0 (`FUN_140026b50`, freed and
/// zeroed by `FUN_140026920` when the load ends). The full-screen map's
/// backdrop is the texture "mencap", read back from the menu capture buffer at
/// R+0x172180 (`FUN_140279c40`, when the map opens; the renderer R is
/// CGlobal+0x10). `FUN_140016d00` replays the readback: it copies the screen
/// texture to a staging texture and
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
/// back full-screen. The menu capture buffer also serves menu backgrounds and
/// save thumbnails, which keep the fit rect: only a readback made while the map
/// flag (CGame+0x2c7100, CGame = `[R+0x172168]`) is set is widened.
pub fn capture_full_screen(module: &ModuleInfo, w: i32, h: i32) -> bool {
    const READBACK_CROP_SIG: &str = "8B 58 24    8B 68 28    44 8B 70 1C    44 8B 78 20";
    const AFTER_CROP: usize = 14;
    const CROSSFADE_BUFFER: usize = 0x64950;
    const LOADING_BUFFER: usize = 0x648e0;
    const MENU_BUFFER: usize = 0x172180;
    const CGAME: usize = 0x172168;

    let sig = SignatureHook { tag: "screen_captures", signature: READBACK_CROP_SIG, offset: AFTER_CROP };
    inject_hook(true, module, &sig, move |ctx| {
        let destination = unsafe { *(ctx.rdi as *const usize) };
        let buffer = |offset: usize| unsafe { *((ctx.r13 as usize + offset) as *const usize) };
        let map_open = || unsafe { *((buffer(CGAME) + 0x2c7100) as *const i32) } == 1;
        let map_backdrop = destination == buffer(MENU_BUFFER) && WIDE_MAP.load(Relaxed) && map_open();
        if destination == buffer(CROSSFADE_BUFFER) || destination == buffer(LOADING_BUFFER) || map_backdrop {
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
/// The title projection is the other reader of the 30/17 constant (see
/// [`fix_shared_3d_aspect`]). `FUN_14035b470` draws straight to the back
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
/// full-screen map camera keeps 30/17 for its fit-rect layout.
pub fn fix_title_scene(module: &ModuleInfo, aspect: f32, w: i32, h: i32, region: (i32, i32, i32, i32)) -> bool {
    const AFTER_ASPECT_LOAD: usize = 22;
    const TITLE_3D_BEGIN_SIG: &str = "E8 ?? ?? ?? ??    48 8B 87 50 20 2F 00    48 8D 48 18    66 0F 6E 80 FC 04 00 00";
    const AFTER_BEGIN: usize = 5;
    const TITLE_3D_END_SIG: &str = "E8 ?? ?? ?? ??    E8 ?? ?? ?? ??    F3 0F 10 3D ?? ?? ?? ??    F3 0F 11 BD 08 02 00 00";
    const AFTER_END: usize = 10;

    let renderer = |game_object: u64| unsafe { *((game_object as usize + 0x28) as *const usize) };

    let sig = SignatureHook { tag: "title_aspect", signature: TITLE_ASPECT_SIG, offset: AFTER_ASPECT_LOAD };
    let aspect_set = inject_hook(true, module, &sig, move |ctx| {
        ctx.xmm2.f32()[0] = aspect;
    });

    let sig = SignatureHook { tag: "title_scene_begin", signature: TITLE_3D_BEGIN_SIG, offset: AFTER_BEGIN };
    let widened = inject_hook(true, module, &sig, move |ctx| {
        commands::record_viewport(renderer(ctx.rdi), 0, 0, w, h);
    });

    let (x, y, rw, rh) = region;
    let sig = SignatureHook { tag: "title_scene_end", signature: TITLE_3D_END_SIG, offset: AFTER_END };
    let boxed = inject_hook(true, module, &sig, move |ctx| {
        commands::record_viewport(renderer(ctx.rdi), x, y, rw, rh);
    });
    aspect_set && widened && boxed
}

/// Draws the full-screen map's backdrop across the whole screen, and installs
/// [`full_map`], which widens the terrain, fog and icons to match. Without
/// it they stay in the fit rect.
///
/// # How it was found
///
/// With the map open, `Game_Draw3DPass` composites the scene and then runs
/// `Pass_MinimapRender` (0x140285840), which draws straight to the back buffer
/// in the composite's viewport. Its first commands are two full-canvas quads
/// (0, 0, 1920, 1080): the tint (the white texture, coloured by the dungeon
/// clear colour) and the frozen "mencap" capture. Next come the terrain draws,
/// whose projection is built for 16:9. The fog in `Minimap_DrawHUD` (0x1402b2a60)
/// samples "mencap" in its `mmask` shader through a screen-to-texture rect
/// built from the fit rect, `PcSystem` +0x24/+0x28 (x, y) and +0x1c/+0x20
/// (w, h):
///
/// ```text
/// CALL Draw2D_TexQuad          ; mencap backdrop (0x140285c94)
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
/// terrain back in the fit rect it is then projected for; a wide map's
/// terrain keeps the whole-screen viewport. The following 2D pass sets the
/// fit rect itself. The fog shader computes its
/// texture coordinate as `(pixel - origin) / size`; with the whole screen as
/// origin and size it reads the capture at the pixel's own position.
pub fn fix_full_map(module: &ModuleInfo, w: i32, h: i32, region: (i32, i32, i32, i32)) -> bool {
    const BACKDROP_SIG: &str =
        "41 8B D4    48 8B 8D 00 03 00 00    E8 ?? ?? ?? ??    89 7C 24 20    45 33 C9    41 8D 51 07    45 8D 41 01";
    const AFTER_BACKDROP: usize = 15;
    const FOG_RECT_SIG: &str =
        "39 78 1C    66 0F 6E 58 24    0F 4F 50 1C    66 0F 6E 60 28    8B 40 20    3B C7    0F 5B DB    0F 4F C8    45 33 C0";
    const AFTER_RECT: usize = 28;

    let backdrop = SignatureHook { tag: "full_map (terrain viewport)", signature: BACKDROP_SIG, offset: AFTER_BACKDROP };
    let fog = SignatureHook { tag: "full_map (fog rect)", signature: FOG_RECT_SIG, offset: AFTER_RECT };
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
