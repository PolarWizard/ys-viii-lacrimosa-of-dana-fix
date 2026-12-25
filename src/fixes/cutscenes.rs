//! Cutscene effects drawn across the whole screen. They are full-canvas 2D,
//! which the 2D pass maps onto the fit rect (see [`crate::fixes`]), so each
//! one gets a full-screen viewport for its own draw and the fit rect back
//! right after it.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

use grapnel::Context;

use crate::fixes::commands;
use crate::utils::{ModuleInfo, SignatureHook, detour_at, find, hook_at, read, rip_target};

/// The renderer of the game manager (GameMain) a cutscene draw runs on:
/// GameMain+0x1e00 is the game object, whose +0x28 is the renderer.
fn renderer_of(game_main: u64) -> usize {
    commands::game_renderer(unsafe { read(game_main as usize + commands::GM_CGAME) })
}

/// Stretches the subtitle band, the dark gradient behind cutscene subtitles,
/// across the whole screen.
///
/// # How it was found
///
/// Cutscene scripts set `STOPFLAG_SUPERIMPOSE`, which ramps a factor at
/// GameMain+0x1857c0. `FUN_1402a82c0`, called from DRAW_GAME2D right after the
/// fade, draws the band while that factor is above 0: six colour vertices
/// spanning canvas x 0..1920, transparent at y 802, 65% black from y 898 down to
/// 1080, submitted in one `FUN_1401d9b50` call. RDI holds GameMain throughout.
///
/// ```text
/// CALL FUN_1401cc400           ; last vertex
/// XOR  R9D,R9D                 <- hook: full-screen viewport
/// ...
/// CALL FUN_1401d9b50           ; the band
/// LEA  RCX,[RDI+0x1c380]       <- hook: fit-rect viewport (also the skip target)
/// CALL FUN_1402806a0
/// ```
///
/// # Why it works
///
/// Every 2D call records its own draw command in order, and the 2D vertices are
/// converted relative to the viewport active at replay. Viewport commands
/// recorded on either side of the call make the band's 0..1920 span the
/// screen. The band is a vertical gradient, so the horizontal stretch does not
/// show. The second hook sits where the draw and its skip branch meet, so it
/// also runs on frames without a band, where re-recording the fit rect changes
/// nothing.
pub fn stretch_subtitle_band(module: &ModuleInfo, w: i32, h: i32, region: (i32, i32, i32, i32)) -> bool {
    const BAND_DRAW_SIG: &str = "45 33 C9    C7 44 24 30 00 00 00 00    C7 44 24 28 FF FF FF FF    48 8D 54 24 50    \
         48 8B CE    C7 44 24 20 01 00 00 00    45 8D 41 04    E8 ?? ?? ?? ??    48 8D 8F 80 C3 01 00";
    const AFTER_DRAW: usize = 44;

    let sig = SignatureHook { tag: "cutscenes (subtitle band)", signature: BAND_DRAW_SIG, offset: 0 };
    let Some(before) = find(module, &sig) else {
        return false;
    };
    let renderer = |ctx: &Context| renderer_of(ctx.rdi);
    commands::full_screen_between(module, sig.tag, before, before + AFTER_DRAW, renderer, (w, h), region)
}

/// Stretches the grey tint behind yes/no prompts across the whole screen.
/// Pausing a cutscene opens one (skip the event?), as do the game's other
/// yes/no confirmations.
///
/// # How it was found
///
/// The skip input during an event with a skip script (`FUN_1402cf390`) opens
/// the modal yes/no `FUN_1403262b0`, a nested frame loop whose prompt is drawn
/// by `FUN_140315250`. That function first dims the canvas: eight black rects
/// (`white.itp` tinted to RGB 0, alpha from the open timer) across x 0..1920 in
/// 256-unit steps, submitted in one `FUN_1401d94e0` call, then draws the box
/// centred on (960, 540). R14 holds the game object, loaded before the dim's
/// branch (`MOV R14,[CGlobal+0x172178]`):
///
/// ```text
/// CALL FUN_1401cc300           ; last dim vertex
/// MOV  EDX,[R13+0x17219c]      <- hook: full-screen viewport
/// LEA  R8,[RSP+0xb0]           ; 16 vertices
/// MOV  RCX,[R14+0x38]          ; texture manager
/// MOV  R9D,0x8
/// ...
/// CALL FUN_1401d94e0           ; the dim
/// MOV  EDI,0xff000000          <- hook: fit-rect viewport (also the no-dim branch target)
/// ```
///
/// # Why it works
///
/// Same technique as [`stretch_subtitle_band`]: the dim's 0..1920 span is
/// converted relative to a full-screen viewport, and the prompt after it is
/// drawn in the fit rect again. A flat tint shows no stretch. The game
/// object's +0x28 is the renderer.
pub fn stretch_pause_tint(module: &ModuleInfo, w: i32, h: i32, region: (i32, i32, i32, i32)) -> bool {
    const DIM_BEGIN_SIG: &str = "41 8B 95 9C 21 17 00    4C 8D 84 24 B0 00 00 00    49 8B 4E 38    41 B9 08 00 00 00";
    const DIM_END_SIG: &str = "E8 ?? ?? ?? ??    BF 00 00 00 FF    0F 29 B4 24 C0 02 00 00";
    const AFTER_DIM: usize = 5;

    let begin = SignatureHook { tag: "cutscenes (pause tint)", signature: DIM_BEGIN_SIG, offset: 0 };
    let end = SignatureHook { tag: "cutscenes (pause tint)", signature: DIM_END_SIG, offset: AFTER_DIM };
    let (Some(before), Some(after)) = (find(module, &begin), find(module, &end)) else {
        return false;
    };
    let renderer = |ctx: &Context| commands::game_renderer(ctx.r14 as usize);
    commands::full_screen_between(module, begin.tag, before, after, renderer, (w, h), region)
}

/// Widens the camera-cut crossfade to the whole screen: the outgoing frame,
/// captured in full by [`crate::fixes::scene::capture_full_screen`], is drawn
/// back 1:1 over the incoming one.
///
/// # How it was found
///
/// The crossfade script command reaches `FUN_1400168c0`, which sets the fade
/// length (R+0x64944/+0x64948) and creates a capture buffer `capbuf`
/// (R+0x64950) and texture `_xfade` (R+0x6494c), both at the internal render
/// size. At the next end of frame `FUN_14002f060` records a screen readback
/// into `capbuf` (cmd 8) and its upload into `_xfade` (cmd 9). On every frame of
/// the fade it then binds the screen (`0x19`) and draws `_xfade` as a
/// 1920x1080 sprite with alpha = counter / frames. RBX holds the renderer:
///
/// ```text
/// MOV   EDX,[RBX+0x6494c]      ; _xfade
/// TEST  EDX,EDX
/// JS    <no texture>
/// MOVSS XMM1,[RBX+0x64944]     <- hook: full-screen viewport
/// ...
/// CALL  FUN_140006800          ; the sprite
/// MOV   R9D,EDI                <- hook: fit-rect viewport
/// ```
///
/// # Why it works
///
/// See [`commands::full_screen_between`]: the full-screen capture maps back
/// 1:1. When the sprite is the first command after the screen bind, the
/// viewport command before it also makes the bind take its full-target branch.
pub fn widen_crossfade(module: &ModuleInfo, w: i32, h: i32, region: (i32, i32, i32, i32)) -> bool {
    const SPRITE_BEGIN_SIG: &str = "8B 93 4C 49 06 00    85 D2    0F 88 ?? ?? ?? ??    F3 0F 10 8B 44 49 06 00";
    const BEFORE_SPRITE: usize = 14;
    const SPRITE_END_SIG: &str = "E8 ?? ?? ?? ??    44 8B CF    44 89 74 24 20    41 B8 01 00 00 00";
    const AFTER_SPRITE: usize = 5;

    let begin = SignatureHook { tag: "cutscenes (crossfade)", signature: SPRITE_BEGIN_SIG, offset: BEFORE_SPRITE };
    let end = SignatureHook { tag: "cutscenes (crossfade)", signature: SPRITE_END_SIG, offset: AFTER_SPRITE };
    let (Some(before), Some(after)) = (find(module, &begin), find(module, &end)) else {
        return false;
    };
    commands::full_screen_between(module, begin.tag, before, after, |ctx| ctx.rbx as usize, (w, h), region)
}

/// Stretches fades, to and from black or a colour, across the whole screen.
///
/// # How it was found
///
/// FadeIn/FadeOut fill the fade object at game object +0x2e6278.
/// `FUN_14020a9e0`, called from DRAW_GAME2D after the portraits, draws it as
/// one quad, (0, 0) to (1920, 1080) from immediates, through `FUN_1401d94e0`.
/// RBX holds the fade object, whose +0x20 is the renderer:
///
/// ```text
/// MOV  EDX,[RBX+0x10]          <- hook: full-screen viewport
/// LEA  R9D,[RDI+0x2]
/// MOV  RCX,[RBX+0x28]          ; texture manager
/// ...
/// CALL FUN_1401d94e0           ; the fade quad
/// MOV  R15,[RSP+0x60]          <- hook: fit-rect viewport
/// ```
///
/// # Why it works
///
/// See [`commands::full_screen_between`]. A flat colour shows no stretch.
pub fn stretch_fades(module: &ModuleInfo, w: i32, h: i32, region: (i32, i32, i32, i32)) -> bool {
    const FADE_DRAW_SIG: &str = "8B 53 10    44 8D 4F 02    48 8B 4B 28    4D 8B C7    89 7C 24 38             C7 44 24 30 FF FF FF FF    C7 44 24 28 01 00 00 00    89 7C 24 20    E8 ?? ?? ?? ??    4C 8B 7C 24 60";
    const AFTER_DRAW: usize = 43;

    let sig = SignatureHook { tag: "cutscenes (fades)", signature: FADE_DRAW_SIG, offset: 0 };
    let Some(before) = find(module, &sig) else {
        return false;
    };
    let renderer = |ctx: &Context| unsafe { read::<usize>(ctx.rbx as usize + 0x20) };
    commands::full_screen_between(module, sig.tag, before, before + AFTER_DRAW, renderer, (w, h), region)
}

/// Stretches the dim behind the PAUSE text across the whole screen.
///
/// # How it was found
///
/// With the pause flags set (GameMain+0x185768 & 0x28) for 15 frames,
/// `FUN_1402b94f0`, the last call in DRAW_GAME2D, draws one quad from the
/// static vertices at `DAT_14068fd54`, (0, 0) to (1920, 1080) in 50% black,
/// through `FUN_1401d9b50`, then the blinking pause text centred at y 520. RDI
/// holds GameMain throughout:
///
/// ```text
/// CMP   dword ptr [RCX+0x2c705c],0x0
/// JNZ   <skip>
/// MOVSS XMM0,[DAT_14068fd54]       <- hook: full-screen viewport
/// ...                              ; quad vertices
/// CALL  FUN_1401d9b50              ; the dim
/// MOV   RBX,[RDI+0x1e00]           <- hook: fit-rect viewport
/// ```
///
/// # Why it works
///
/// See [`commands::full_screen_between`]. The text after the dim stays in the
/// fit rect.
pub fn stretch_pause_screen(module: &ModuleInfo, w: i32, h: i32, region: (i32, i32, i32, i32)) -> bool {
    const DIM_BEGIN_SIG: &str = "83 B9 5C 70 2C 00 00    0F 85 ?? ?? ?? ??    F3 0F 10 05";
    const BEFORE_DIM: usize = 13;
    const DIM_END_SIG: &str = "E8 ?? ?? ?? ??    48 8B 9F 00 1E 00 00    B8 89 88 88 88";
    const AFTER_DIM: usize = 5;

    let begin = SignatureHook { tag: "cutscenes (pause screen)", signature: DIM_BEGIN_SIG, offset: BEFORE_DIM };
    let end = SignatureHook { tag: "cutscenes (pause screen)", signature: DIM_END_SIG, offset: AFTER_DIM };
    let (Some(before), Some(after)) = (find(module, &begin), find(module, &end)) else {
        return false;
    };
    commands::full_screen_between(module, begin.tag, before, after, |ctx| renderer_of(ctx.rdi), (w, h), region)
}

/// Stretches the dim behind script picture overlays across the whole screen.
///
/// # How it was found
///
/// While a picture overlay is up (GameMain+0x19a9c5), DRAW_GAME2D draws a dim
/// from the same static full-canvas quad as the pause screen (`DAT_14068fd54`,
/// black, alpha up to 175) through `FUN_1401d9b50`, then the 992x544 picture.
/// RSI holds the game object, whose +0x28 is the renderer:
///
/// ```text
/// MOV  RCX,[RSI+0x38]          <- hook: full-screen viewport  ; texture manager
/// ...                          ; quad vertices
/// CALL FUN_1401d9b50           ; the dim
/// MOV  RAX,[RSI+0x251bf8]      <- hook: fit-rect viewport
/// ```
///
/// # Why it works
///
/// See [`commands::full_screen_between`]. The picture after the dim stays in
/// the fit rect.
pub fn stretch_picture_dim(module: &ModuleInfo, w: i32, h: i32, region: (i32, i32, i32, i32)) -> bool {
    const DIM_BEGIN_SIG: &str = "48 8B 4E 38    44 89 7C 24 30    C7 44 24 28 FF FF FF FF    F3 0F 11 45 9C";
    const DIM_END_SIG: &str = "E8 ?? ?? ?? ??    48 8B 86 F8 1B 25 00    83 B8 60 A9 19 00 FF";
    const AFTER_DIM: usize = 5;

    let begin = SignatureHook { tag: "cutscenes (picture dim)", signature: DIM_BEGIN_SIG, offset: 0 };
    let end = SignatureHook { tag: "cutscenes (picture dim)", signature: DIM_END_SIG, offset: AFTER_DIM };
    let (Some(before), Some(after)) = (find(module, &begin), find(module, &end)) else {
        return false;
    };
    let renderer = |ctx: &Context| commands::game_renderer(ctx.rsi as usize);
    commands::full_screen_between(module, begin.tag, before, after, renderer, (w, h), region)
}

/// Stretches the fade to black after a fall, and behind the Game Over menu
/// that can follow it, across the whole screen.
///
/// # How it was found
///
/// While GameMain+0x19a9d0 is above 0, `Game_Draw2DPass` (0x14028d8e0) fills
/// (0, 0) to (1920, 1080) with black at that alpha through
/// `TexMgr_DrawRect` (`FUN_140006eb0`). RSI holds the game object, whose
/// +0x28 is the renderer:
///
/// ```text
/// COMISS XMM0,XMM9             ; the alpha against 0
/// JBE    0x14028e390
/// ...
/// MOV    RCX,[RSI+0x38]        <- hook: full-screen viewport  ; 0x14028e352, texture manager
/// ...                          ; the corners and the colour
/// CALL   FUN_140006eb0         ; the fill
/// MOV    RCX,[RSI+0x28]        <- hook: fit-rect viewport     ; 0x14028e390
/// ```
///
/// # Why it works
///
/// See [`commands::full_screen_between`]. A flat colour shows no stretch. The
/// second hook is also where the skip branch lands, so it runs on frames
/// without a fade too, where recording the fit rect again changes nothing.
pub fn stretch_fall_fade(module: &ModuleInfo, w: i32, h: i32, region: (i32, i32, i32, i32)) -> bool {
    const FILL_SIG: &str = "48 8B 4E 38    41 0F 28 C9    F3 44 0F 11 4C 24 ??";
    const AFTER_FILL: usize = 0x3e;

    let sig = SignatureHook { tag: "cutscenes (fall fade)", signature: FILL_SIG, offset: 0 };
    let Some(before) = find(module, &sig) else {
        return false;
    };
    let renderer = |ctx: &Context| commands::game_renderer(ctx.rsi as usize);
    commands::full_screen_between(module, sig.tag, before, before + AFTER_FILL, renderer, (w, h), region)
}

/// Stretches the dark band at the top of the screen during fast-forward
/// across the whole screen.
///
/// # How it was found
///
/// Holding the fast-forward input in an event that allows it sets
/// GameMain+0x19a9c2 to 120. While it is above 44, `FUN_1402a82c0` (after the
/// subtitle band) draws a black gradient band across the canvas top
/// (`FUN_1401dbe50` pattern 4, x 0..1920, feather 64), then a spinning ">>"
/// glyph anchored at (144, 66). RDI holds GameMain:
///
/// ```text
/// CALL  FUN_1405723b8              ; spinner phase
/// MOVSS XMM3,[RBP+0x50]            <- hook: full-screen viewport
/// ...
/// CALL  FUN_1401dbe50              ; the band
/// MOVSS XMM1,[RBP+0x58]            <- hook: fit-rect viewport (glyph follows)
/// ```
///
/// # Why it works
///
/// See [`commands::full_screen_between`]. The band is a vertical gradient, so
/// the horizontal stretch does not show; the glyph stays in the fit rect.
pub fn stretch_fast_forward_band(module: &ModuleInfo, w: i32, h: i32, region: (i32, i32, i32, i32)) -> bool {
    const BAND_BEGIN_SIG: &str = "F3 0F 10 5D 50    0F 57 FF    F3 0F 10 0D ?? ?? ?? ??    F3 0F 58 DE    F2 0F 5A F8";
    const BAND_END_SIG: &str = "E8 ?? ?? ?? ??    F3 0F 10 4D 58    48 8D 4C 24 50    F3 0F 10 15";
    const AFTER_BAND: usize = 5;

    let begin = SignatureHook { tag: "cutscenes (fast-forward band)", signature: BAND_BEGIN_SIG, offset: 0 };
    let end = SignatureHook { tag: "cutscenes (fast-forward band)", signature: BAND_END_SIG, offset: AFTER_BAND };
    let (Some(before), Some(after)) = (find(module, &begin), find(module, &end)) else {
        return false;
    };
    commands::full_screen_between(module, begin.tag, before, after, |ctx| renderer_of(ctx.rdi), (w, h), region)
}

/// `FUN_14034df70(manager, slot, pass, x0, y0, x1, y1, u0, v0, u1, v1, depth,
/// alpha, ...)`, 17 parameters: x0 arrives in XMM3, everything from y0 on in
/// 8-byte stack slots, which the detour passes through untouched.
type PortraitQuadFn = unsafe extern "system" fn(
    u64, u64, u64, f32, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64,
) -> u64;

/// `FUN_140006eb0(texture_manager, x0, y0, x1, y1, rgb, depth, alpha,
/// rotation)`: a filled rect in canvas units.
type DrawRectFn = unsafe extern "system" fn(usize, f32, f32, f32, f32, u32, f32, f32, f32) -> u64;

struct ScriptFades {
    draw_rect: DrawRectFn,
    screen: (i32, i32),
    region: (i32, i32, i32, i32),
}

static PORTRAIT_QUAD: OnceLock<PortraitQuadFn> = OnceLock::new();
static SCRIPT_FADES: OnceLock<ScriptFades> = OnceLock::new();

/// The portrait manager's offset in the game object, whose +0x28 is the
/// renderer and +0x38 the texture manager.
pub const PORTRAIT_MANAGER: usize = 0x2e92c0;
/// The number of portrait slots in the manager.
pub const PORTRAIT_SLOTS: usize = 32;
/// A portrait slot's layer, in its entry in the manager, and the entry size.
const PORTRAIT_LAYER: usize = 0x44;
pub const PORTRAIT_ENTRY: usize = 0x90;

#[allow(clippy::too_many_arguments)] // Mirrors the game function it replaces.
unsafe extern "system" fn portrait_quad(
    manager: u64,
    slot: u64,
    pass: u64,
    x0: f32,
    y0: u64,
    x1: u64,
    y1: u64,
    u0: u64,
    v0: u64,
    u1: u64,
    v1: u64,
    depth: u64,
    alpha: u64,
    a14: u64,
    a15: u64,
    a16: u64,
    a17: u64,
) -> u64 {
    let (Some(original), Some(setup)) = (PORTRAIT_QUAD.get(), SCRIPT_FADES.get()) else {
        return 0;
    };
    let draw =
        || unsafe { original(manager, slot, pass, x0, y0, x1, y1, u0, v0, u1, v1, depth, alpha, a14, a15, a16, a17) };
    let float = |arg: u64| f32::from_bits(arg as u32);
    let layer = unsafe { read::<i32>(manager as usize + PORTRAIT_LAYER + slot as u32 as usize * PORTRAIT_ENTRY) };
    if layer == 0 || !(x0 <= 0.0 && float(y0) <= 0.0 && float(x1) >= 1920.0 && float(y1) >= 1080.0) {
        return draw();
    }
    let game = manager as usize - PORTRAIT_MANAGER;
    let renderer = commands::game_renderer(game);
    let (w, h) = setup.screen;
    let (x, y, rw, rh) = setup.region;

    // A fade card samples a 32x32 texture across the canvas, so its UVs run far past 1.
    if float(u1) > 1.0 || float(v1) > 1.0 {
        commands::record_viewport(renderer, 0, 0, w, h);
        let result = draw();
        commands::record_viewport(renderer, x, y, rw, rh);
        return result;
    }

    let texture_manager = unsafe { read::<usize>(game + 0x38) };
    let side = x as f32 * 1920.0 / w as f32;
    commands::record_viewport(renderer, 0, 0, w, h);
    unsafe {
        (setup.draw_rect)(texture_manager, 0.0, 0.0, side, 1080.0, 0, 0.0, float(alpha), 0.0);
        (setup.draw_rect)(texture_manager, 1920.0 - side, 0.0, 1920.0, 1080.0, 0, 0.0, float(alpha), 0.0);
    }
    commands::record_viewport(renderer, x, y, rw, rh);
    draw()
}

/// Stretches full-canvas script fade cards across the whole screen, and gives
/// full-canvas script art black bars that fade with it.
///
/// # How it was found
///
/// Event scripts fade with portraits as well as with the fade object:
/// `Portrait_Create(slot, 0, 0, 0, 0, 1920, 1080, alpha, ...)` after loading
/// `system/black.itp` (31 of the 38 full-canvas creates in the shipped
/// scripts) or `white.itp`, both 32x32. Other full-canvas portraits are 16:9
/// art, such as the map cards that title a new area. `FUN_14034f450` draws
/// each portrait of a layer through `FUN_14034df70`, passing the quad as
/// x0 = x, y0 = y, x1 = x + |u1 - u0| * scale x, y1 = y + |v1 - v0| * scale y
/// in canvas units, the UVs as source rect / texture size, and alpha as the
/// entry's alpha byte / 255; `FUN_14034df70` converts the quad with
/// hard-coded 960/540, i.e. relative to the viewport. Its first argument is the
/// portrait manager, which GameMain's init (`FUN_140291820`) passes as game
/// object +0x2e92c0, and its second the slot, whose entry (manager + slot *
/// 0x90) holds the layer at +0x44. The 2D pass's `FUN_14034ece0(mgr, 0)` draws
/// layers 1 to 20 and 999; the 3D pass draws layer 0 into the scene render
/// target, through `FUN_14034ece0(mgr, 1)` at 0x14028ecb3 in `FUN_14028e4b0`.
/// Filled rects come from `FUN_140006eb0`, reached through the jump at the end
/// of its integer wrapper `FUN_140006e80`:
///
/// ```text
/// MOVD     XMM5,[RSP+0x28]     ; y1
/// MOVD     XMM3,R9D            ; x1
/// MOVD     XMM2,R8D            ; y0
/// MOVD     XMM1,EDX            ; x0
/// CVTDQ2PS ...                 ; to float
/// JMP      FUN_140006eb0
/// ```
///
/// # Why it works
///
/// Layer 0 is drawn as the game draws it: it lands in the scene render
/// target, which already spans the screen, and a viewport recorded there would
/// also squeeze the 3D pass's draws that follow it. Of the other layers the
/// detour acts only on quads covering the whole canvas. A fade card's UVs
/// exceed 1, so it is drawn between a full-screen viewport and the fit rect
/// (the technique of [`commands::full_screen_between`]) and spans the screen.
/// Art keeps the fit rect; under a full-screen viewport the side areas are
/// canvas x 0..s and 1920-s..1920 with s = fit_x * 1920 / W, so two black
/// rects there, at the portrait's own alpha, fade in and out with the picture.
/// Every smaller portrait draws as before.
pub fn stretch_script_fades(module: &ModuleInfo, w: i32, h: i32, region: (i32, i32, i32, i32)) -> bool {
    const PORTRAIT_QUAD_SIG: &str = "48 8B C4    55    41 54    41 55    41 56    41 57    48 8D A8 88 FE FF FF    48 81 EC 50 02 00 00";
    const DRAW_RECT_INT_SIG: &str = "66 0F 6E 6C 24 28    66 41 0F 6E D9    66 41 0F 6E D0    66 0F 6E CA    0F 5B ED    \
         0F 5B DB    0F 5B D2    0F 5B C9    F3 0F 11 6C 24 28    E9";
    const TAIL_JUMP: usize = 0x26;

    let sig = SignatureHook { tag: "cutscenes (script fades)", signature: PORTRAIT_QUAD_SIG, offset: 0 };
    let rect = SignatureHook { tag: "cutscenes (script fades, rect)", signature: DRAW_RECT_INT_SIG, offset: 0 };
    let (Some(addr), Some(wrapper)) = (find(module, &sig), find(module, &rect)) else {
        return false;
    };
    let draw_rect = unsafe { std::mem::transmute::<usize, DrawRectFn>(rip_target(wrapper + TAIL_JUMP, 1, 5)) };
    let _ = SCRIPT_FADES.set(ScriptFades { draw_rect, screen: (w, h), region });
    let Some(original) = detour_at(module, sig.tag, addr, portrait_quad as *const u8) else {
        return false;
    };
    let _ = PORTRAIT_QUAD.set(unsafe { std::mem::transmute::<usize, PortraitQuadFn>(original) });
    true
}

/// Stretches the flat tints of the effect system across the whole screen: the
/// one behind an EX skill cut-in, and the blue flash as a monster of the
/// `mp6301` to `mp6304` scenes appears.
///
/// # How it was found
///
/// The 2D pass draws effect layer 4 with `libEfxDraw_DrawLayer` (0x1403d53b0)
/// in the fit rect. A definition with bit 3 of its flags (+0x24) set is in
/// screen space: its sprite, in effect units, is drawn with identity matrices
/// on a 480x270 canvas centred on 0. Such sprites (types 1 and 3) come through
/// one argument block, which ends in the call other sprites share. RBX is the
/// effect manager, whose +0x700 is the renderer, R15 the definition, and
/// R14+0x18 the instance:
///
/// ```text
/// MOV   RAX,[RBX+0x700]        <- hook: full-screen viewport for a tint (0x1403d8bef)
/// LEA   R8,[RBX+0x850]         ; identity view
/// LEA   R9,[RBX+0x890]         ; identity projection
/// ...
/// JMP   <shared call>
/// ...
/// CALL  FUN_1400066b0          ; the sprite
/// NOP                          <- hook: fit-rect viewport after a tint (0x1403d8ebe)
/// LEA   RCX,[RSP+0x70]
/// ```
///
/// Twelve definitions in the game's `efx` files have the layer, the screen bit
/// alone, position 0 and a size of at least 480x270, all in one colour on the
/// `white` texture. Nine are the cut-in tints x991 (`efx_c001` to `c005`,
/// `c007`, `c008`, `c0e0`, `c0e1`; 484x272), children of the groups x990 that
/// the EX skills in the `chr/pc/c00*.mtd` motion scripts spawn. One is the
/// additive flash 105537 of `efx_sys` (2000x2000), under 105530, which those
/// scenes' scripts start. Two, 82999 and 83049 of `efx_intc` (480x272), have
/// no parent, and no script or code spawns them. `Efx_SpawnInstance`
/// (0x1403cd6c0) gives them an identity base matrix (origin mode 0), so the
/// position stays 0.
///
/// # Why it works
///
/// See [`commands::full_screen_between`]; a flat colour shows no stretch. The
/// portraits and streaks of a cut-in are off centre or smaller, and the
/// hologram of `efx_ev09`, which is patterned, has other flags: they keep the
/// fit rect. The end hook is shared with every other sprite, in the 3D pass
/// too, so it acts only after a tint.
pub fn stretch_effect_tints(module: &ModuleInfo, w: i32, h: i32, region: (i32, i32, i32, i32)) -> bool {
    const SPRITE_SIG: &str = "48 8B 83 00 07 00 00    4C 8D 83 50 08 00 00    4C 8D 8B 90 08 00 00    8B 40 1C    89 44 24 58";
    const SPRITE_END_SIG: &str = "90    48 8D 4C 24 70    E8 ?? ?? ?? ??    F3 0F 10 35 ?? ?? ?? ??    F3 44 0F 10 05";
    static OPEN: AtomicBool = AtomicBool::new(false);

    let begin = SignatureHook { tag: "cutscenes (effect tints)", signature: SPRITE_SIG, offset: 0 };
    let end = SignatureHook { tag: "cutscenes (effect tints)", signature: SPRITE_END_SIG, offset: 0 };
    let (Some(before), Some(after)) = (find(module, &begin), find(module, &end)) else {
        return false;
    };
    let renderer = |ctx: &Context| unsafe { read::<usize>(ctx.rbx as usize + 0x700) };
    let is_tint = |ctx: &Context| unsafe {
        let definition = ctx.r15 as usize;
        let instance = read::<usize>(ctx.r14 as usize + 0x18);
        read::<u8>(definition + 0x9) == 4
            && read::<u32>(definition + 0x24) == 8
            && read::<[f32; 2]>(instance + 0x1a0) == [0.0; 2]
            && read::<f32>(instance + 0x110) >= 480.0
            && read::<f32>(instance + 0x114) >= 270.0
    };
    let (x, y, rw, rh) = region;
    hook_at(module, end.tag, after, move |ctx| {
        if OPEN.swap(false, Relaxed) {
            commands::record_viewport(renderer(ctx), x, y, rw, rh);
        }
    }) && hook_at(module, begin.tag, before, move |ctx| {
        if is_tint(ctx) {
            OPEN.store(true, Relaxed);
            commands::record_viewport(renderer(ctx), 0, 0, w, h);
        }
    })
}
