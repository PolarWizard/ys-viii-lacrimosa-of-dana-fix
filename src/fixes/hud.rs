//! Keeping the 2D pass in the fit rect, placing world-anchored UI over what it
//! belongs to, and the one 2D element whose geometry depends on the camera
//! aspect: the full-screen map's fog of war.

use crate::fixes::commands;
use crate::utils::{ModuleInfo, SignatureHook, inject_hook, log_error, pattern_scan, rip_target};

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

/// Places world-anchored UI (speech bubbles, damage numbers, overhead gauges,
/// the lock-on reticle, text popups, hit sparks) over the character or point it
/// belongs to.
///
/// # How it was found
///
/// Every one of these is projected on the CPU into the 1920x1080 canvas by one
/// function, `FUN_1401cfed0(out, pos, rect, proj, view, world, useCache)`,
/// mostly through the wrapper `FUN_1401ccbc0`, which passes the rect
/// `{0, 0, 1920, 1080}` and the field camera's matrices. The projector maps NDC
/// onto the rect:
///
/// ```text
/// out.x = (c.x + 1) * (rect.r - rect.l) / 2 + rect.l
/// out.y = (1 - c.y) * (rect.b - rect.t) / 2 + rect.t
/// ```
///
/// The field camera's projection is GameMain+0x1e18. GameMain is cached in a
/// global by `FUN_14024a920`, the one place that loads it from the game object:
///
/// ```text
/// MOV RAX,[RAX+0x251bf8]      ; game object -> GameMain
/// MOV [DAT_1406cac30],RAX     ; <- address read from this store
/// ```
///
/// The projector's other callers pass another rect (camera and AI logic,
/// 480x272) or other matrices (camera framing, the minimap camera at
/// GameMain+0x1f18, the map screen's own camera), and are left alone.
///
/// # Why it works
///
/// With [`crate::fixes::scene::fix_camera_aspect`] the camera spans the whole
/// screen, but the canvas is drawn into the fit rect, so a projected x lands
/// at `o + x * fit_w / 1920` instead of its true screen position (`o` = fit-rect
/// x). Projecting onto `{-s, 0, 1920 + s, 1080}` with `s = o * 1920 / fit_w`
/// cancels that: `o + (-s + (n + 1) / 2 * (1920 + 2s)) * fit_w / 1920 =
/// (n + 1) / 2 * W`. Sizes built around the anchor stay in canvas units. The
/// rect pointer in R8 is swapped for one owned here, so callers' rects (some
/// constants) are never written. Anchors outside the fit rect are clamped to
/// it (bubbles) or clipped by its viewport (gauges, numbers).
pub fn fix_world_anchored_ui(module: &ModuleInfo, region: (i32, i32, i32, i32)) -> bool {
    const GAME_MAIN_STORE_SIG: &str = "48 89 05 ?? ?? ?? ??    0F 57 C9    48 8B 80 F8 1B 25 00    48 89 05 ?? ?? ?? ??";
    const GAME_MAIN_STORE: usize = 17;
    const PROJECT_SIG: &str = "48 8B C4    55    48 8D 68 B9    48 81 EC D0 00 00 00    48 C7 45 0F FE FF FF FF             48 89 58 08    48 89 70 10    48 89 78 18";
    const FIELD_CAMERA: usize = 0x1e18;

    let Some(hit) = pattern_scan(module.address, GAME_MAIN_STORE_SIG) else {
        log_error("world_anchored_ui: GameMain store not found");
        return false;
    };
    let game_main = rip_target(hit + GAME_MAIN_STORE, 3, 7);

    let (x, _, fit_w, _) = region;
    let side = x as f32 * 1920.0 / fit_w as f32;
    let wide_rect: &'static [f32; 4] = Box::leak(Box::new([-side, 0.0, 1920.0 + side, 1080.0]));
    let wide_rect = wide_rect.as_ptr() as u64;

    let sig = SignatureHook { tag: "world_anchored_ui", signature: PROJECT_SIG, offset: 0 };
    inject_hook(true, module, &sig, move |ctx| {
        let rect = unsafe { *(ctx.r8 as *const [f32; 4]) };
        // The wrapper builds r/b as size * (1920/size), so allow float rounding.
        let canvas = rect[0] == 0.0 && rect[1] == 0.0 && (rect[2] - 1920.0).abs() < 0.5 && (rect[3] - 1080.0).abs() < 0.5;
        let field_camera = unsafe { *(game_main as *const usize) } + FIELD_CAMERA;
        if canvas && ctx.r9 as usize == field_camera {
            ctx.r8 = wide_rect;
        }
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
