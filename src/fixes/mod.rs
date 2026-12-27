//! Every patch this fix applies, grouped by the part of the game each one
//! touches: the ultrawide and HUD corrections, fixes for the game's own bugs,
//! ray-traced effects, and developer and test tools. The renderer background
//! below is what the ultrawide corrections build on.
//!
//! Reference build: Steam `ys8.exe`, linked 2022-11-07, x86-64, image base
//! `0x140000000`, SHA-256
//! `c1646bb4f552e828616ab09e383a3de5b86f8b7564c938a0a76c52565cc1d687`.
//! `FUN_`/`DAT_` names are Ghidra's default labels for that build. The patches
//! themselves locate their code by signature.
//!
//! # Renderer background
//!
//! * **Deferred command list.** Rendering code never touches the D3D11 context
//!   directly. It records `{u32 size, u32 type, void* payload}` entries through
//!   `FUN_140012180`, and `FUN_14001dd70` replays the list at EndScene, on the
//!   main thread, in record order. A command recorded from a hook executes at
//!   the matching point of the frame.
//! * **The pillarbox is the viewport.** `FUN_1401b3690` computes the largest
//!   centred 16:9 rect in the back buffer, the "fit rect", stored in the PC-port
//!   system object at +0x1c..+0x28. On replay, a pending render-target bind is
//!   resolved in `FUN_1400141d0` from the first non-exempt command after it:
//!   a shader set (type 5), a capture update (9), a texture-address or
//!   alpha-test state (type 2, sub 1/2), or a clear flagged "game area" select
//!   the fit rect, and anything else selects the full target. Nothing is ever
//!   drawn outside the fit rect, so the cleared back buffer shows as bars.
//! * **Fixed 1920x1080 2D canvas.** All 2D (HUD, menus, text, script pictures)
//!   is laid out in canvas units and converted on the CPU as `x/960 - 1`,
//!   `1 - y/540`, i.e. relative to whatever viewport is active. No 2D code
//!   reads the output resolution.
//! * **Three 16:9 locks on the 3D.** The internal render size is clamped to
//!   16:9, the field camera's aspect is a 16/9 immediate, and the composite
//!   (COPY2FULLSCREEN) resolves to the fit rect. DRAW_GAME2D follows without a
//!   bind and inherits that viewport, which is why the vanilla HUD already sits
//!   in a centred 16:9 region.
//!
//! The fixes widen the 3D and leave the 2D in the fit rect: [`resolution`]
//! forces the configured output size, [`scene`] removes the three 16:9 locks,
//! and [`hud`] restores the fit-rect viewport for the 2D pass, opening it to
//! the whole screen only around the world-anchored gauges, damage numbers and
//! sights (or, with `[hud] enable = false`, makes the fit rect span the whole
//! screen). [`cutscenes`] draws the full-canvas cutscene effects across the
//! whole screen. [`commands`] records the viewport commands they rely on.

pub mod active_voice;
pub mod ai;
#[cfg(feature = "autotest")]
pub mod autotest;
pub mod characters;
pub mod combat;
pub mod commands;
pub mod cutscenes;
pub mod diagnostics;
pub mod display;
pub mod events;
pub mod fishing;
pub mod fixed_step;
pub mod full_map;
pub mod gpu;
pub mod grass_shadows;
pub mod grass_sway;
pub mod heap;
pub mod hud;
pub mod input;
pub mod loading;
pub mod menus;
pub mod occlusion;
pub mod pad;
#[cfg(feature = "dev-keys")]
pub mod profile;
pub mod prompts;
pub mod quickboot;
pub mod resolution;
pub mod rt;
pub mod scene;
pub mod settings;
pub mod shadows;
pub mod ssao;
pub mod swap_chain;
pub mod warp_menu;
pub mod window;
