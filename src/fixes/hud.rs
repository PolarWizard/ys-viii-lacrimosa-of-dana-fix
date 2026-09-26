//! Keeping the 2D pass in the fit rect, plus the one 2D element whose geometry
//! depends on the camera aspect: the full-screen map's fog of war.

use crate::fixes::commands;
use crate::utils::{ModuleInfo, SignatureHook, inject_hook};

/// Restores the fit-rect viewport for the in-game 2D pass.
///
/// # How it was found
///
/// All in-game 2D (HUD, minimap, damage numbers, dialogue, fades, field menus)
/// is recorded by `FUN_14028d8e0` (debug marker "DRAW_GAME2D"), called through
/// the scene's draw2 slot right after the 3D pass. It never binds a render
/// target of its own, so it inherits the composite's viewport, which
/// [`crate::fixes::scene::fix_scene_viewport`] makes full-screen.
///
/// ```text
/// MOV  [RSP+0x8],RCX          <- hook; RCX = game object
/// PUSH RBP / PUSH RSI / PUSH R14
/// LEA  RBP,[RSP-0x200]
/// SUB  RSP,0x300
/// MOV  RSI,RCX
/// LEA  RDX,["DRAW_GAME2D"]
/// MOV  RCX,[RCX+0x28]         ; renderer
/// ```
///
/// # Why it works
///
/// The 2D converters are viewport-relative, so a fit-rect viewport recorded at
/// entry places the canvas exactly where vanilla does. Render-target switches
/// inside the pass (portrait blur chain, menu model views, RSF layers) re-bind
/// the back buffer and resolve to the fit rect by the game's own rule, so one
/// command at entry covers the pass. Hooking the callee rather than the call
/// site also catches the modal yes/no loops, which invoke the same slot.
pub fn fix_hud_viewport(module: &ModuleInfo, region: (i32, i32, i32, i32)) -> bool {
    const HUD_PASS_SIG: &str = "48 89 4C 24 08    55    56    41 56    48 8D AC 24 00 FE FF FF    \
         48 81 EC 00 03 00 00    48 8B F1    48 8D 15 ?? ?? ?? ??    48 8B 49 28";

    let (x, y, w, h) = region;
    let sig = SignatureHook { tag: "hud_viewport", signature: HUD_PASS_SIG, offset: 0 };
    inject_hook(true, module, &sig, move |ctx| {
        let renderer = unsafe { *((ctx.rcx as usize + 0x28) as *const usize) };
        commands::record_viewport(renderer, x, y, w, h);
    })
}

/// Makes the fit rect span the whole screen (`[hud] enable = false`): 3D and
/// 2D alike are drawn full-width, with the 2D stretched.
///
/// # How it was found
///
/// `FUN_1401b3690` derives the fit rect from the back-buffer size (the render
/// resolution in borderless mode) using one constant, 9/16, loaded once and
/// used both ways:
///
/// ```text
/// CMP   dword ptr [RCX+0x44],0x2   ; borderless: use the render resolution
/// ...
/// MOVSS XMM2,[0.5625]              <- hook after load: h/w
/// ...
/// MULSS XMM0,XMM2                  ; fit h = w * 9/16
/// ...
/// DIVSS XMM0,XMM2                  ; fit w = h / (9/16)
/// ```
///
/// # Why it works
///
/// With the output's own h/w in XMM2 the fit rect degenerates to the full back
/// buffer, and every consumer follows: the viewport, the screen captures, and
/// the mouse rect set at the end of the same function. The value is replaced
/// in the register, not in `.rdata`: six other functions read that constant,
/// including the party HUD `FUN_1402abfb0`, where it is an atlas texture
/// coordinate.
pub fn fill_fit_rect(module: &ModuleInfo, height_over_width: f32) -> bool {
    const FIT_ASPECT_SIG: &str = "83 79 44 02    44 8B 51 14    44 8B 41 18    0F 29 74 24 30    75 08    \
         44 8B 51 2C    44 8B 41 30    F3 0F 10 15 ?? ?? ?? ??";
    const AFTER_LOAD: usize = 35;

    let sig = SignatureHook { tag: "fill_fit_rect", signature: FIT_ASPECT_SIG, offset: AFTER_LOAD };
    inject_hook(true, module, &sig, move |ctx| {
        ctx.xmm2.f32()[0] = height_over_width;
    })
}

/// Pins the full-screen map's fog-of-war extent to 16:9.
///
/// # How it was found
///
/// With [`crate::fixes::scene::fix_camera_aspect`] applied, opening the
/// full-screen map crashes. The port's crash handler (`FUN_14003aed0`) leaves a
/// minidump in `%TEMP%\Ys8\`: a write AV just past the end of the 1 MB dynamic
/// vertex buffer, in the vertex builder `FUN_14001b9c0`, reached through
/// TexMgr_Draw3DPrims (`FUN_1400066b0`) from the fog-of-war draw in the map HUD
/// function `FUN_1402b2a60`.
/// That function sizes the fog's world rect from GameMain+0x2648, on both
/// axes:
///
/// ```text
/// MOVSS XMM6,[RAX+0x2648]   ; RAX = GameMain
///                           <- hook after load: 16/9
/// LEA   EDX,[R13+0x52]
/// MULSS XMM6,[1.2]
/// ...                       ; half extent = balance row 0x55 * zoom * scale * 0.5 * XMM6
/// ```
///
/// GameMain+0x2648 is camera+0x830 (field camera at GameMain+0x1e18), i.e. the
/// aspect [`crate::fixes::scene::fix_camera_aspect`] widens.
///
/// # Why it works
///
/// `FUN_14027e500` tessellates the explored-cell grid (6.25-unit cells) inside
/// that rect, so the vertex count scales with its area: 4x at 32:9. The builder
/// rolls to a fresh buffer when the next batch does not fit, but writes each
/// batch contiguously, so a batch larger than the buffer overruns it. Vanilla
/// always has 16/9 here, so feeding this one load 16/9 restores the vanilla mesh
/// size, which is also what the map's 16:9 layout expects. The field's other
/// readers, the sun shafts (`FUN_140282000`) and light-direction quads
/// (`FUN_140277b80`), keep the wide aspect.
pub fn fix_map_fog_extent(module: &ModuleInfo) -> bool {
    const FOG_ASPECT_SIG: &str = "F3 0F 10 B0 48 26 00 00    41 8D 55 52    F3 0F 59 35";
    const AFTER_LOAD: usize = 8;

    let sig = SignatureHook { tag: "map_fog_extent", signature: FOG_ASPECT_SIG, offset: AFTER_LOAD };
    inject_hook(true, module, &sig, move |ctx| {
        ctx.xmm6.f32()[0] = 16.0 / 9.0;
    })
}
