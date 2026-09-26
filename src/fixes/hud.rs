//! Keeping the 2D pass in the fit rect.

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
