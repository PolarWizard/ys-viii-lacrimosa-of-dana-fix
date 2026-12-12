//! Grass and other group objects cast shadows: they are drawn into the
//! shadow map, a little nearer the sun than they are, so the ground beside
//! them falls in their shadow.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};

use grapnel::Context;
use windows::Win32::UI::Input::KeyboardAndMouse::{GetAsyncKeyState, VK_NUMPAD5};

use crate::fixes::window::game_in_front;
use crate::utils::{ModuleInfo, SignatureHook, find, hook_at, log, read, rip_target, write, write_code};

/// The `JNZ` that skips the group objects in the shadow pass, once found.
static SKIP: AtomicUsize = AtomicUsize::new(0);
/// Whether group objects cast shadows; Numpad 5 switches back to the game's
/// behaviour to compare.
static CAST: AtomicBool = AtomicBool::new(true);
static KEY_DOWN: AtomicBool = AtomicBool::new(false);

const ORIGINAL: [u8; 2] = [0x75, 0x32];
const NOP2: [u8; 2] = [0x66, 0x90];

/// The shadow pass's shader slots: `shdg_vv` (0x3b), the instanced grass
/// shader, and the plain, skinned and UV variants (0x3c..0x41).
const SHADOW_SLOTS: std::ops::RangeInclusive<i32> = 0x3b..=0x41;
const GRASS_SHADOW_SLOT: i32 = 0x3b;
/// The draw record's render context, and the instance stream bound in it.
const CONTEXT: usize = 0x78;
const STREAM: usize = 0x64908;
/// `g_IdentityInstanceVB`, the one-instance stream the game binds for a
/// grass-shader map node drawn without instances.
static IDENTITY: AtomicUsize = AtomicUsize::new(0);
/// `Material_SetShaderConstants`' copy of the draw's projection, above its
/// frame pointer; element 14 is the z translation, 15 the w.
const PROJ: usize = 0x90;
/// How much nearer the sun grass is drawn into the shadow map, in depth
/// units: below the 0.0005 its receivers subtract, so a blade does not
/// shadow itself.
const PUSH: f32 = 0.0004;
/// Group-object shadow draws pushed and dropped, logged every 600 frames.
#[cfg(feature = "autotest")]
static COUNTS: [AtomicUsize; 4] = [const { AtomicUsize::new(0) }; 4];

/// Called once per drawn frame from the main loop, between frames, so the
/// two bytes never change under the draw that runs them.
pub fn poll_key() {
    let down = unsafe { GetAsyncKeyState(i32::from(VK_NUMPAD5.0)) } as u16 & 0x8000 != 0;
    #[cfg(feature = "autotest")]
    let down = down || crate::fixes::autotest::key_down(i32::from(VK_NUMPAD5.0));
    if down && !KEY_DOWN.swap(down, Relaxed) && game_in_front() {
        let cast = !CAST.fetch_xor(true, Relaxed);
        let at = SKIP.load(Relaxed);
        if at != 0 {
            write_code(at, if cast { &NOP2 } else { &ORIGINAL });
        }
        log(&format!("grass shadows: {} (Numpad 5)", if cast { "on" } else { "the game's (none)" }));
    }
    KEY_DOWN.store(down, Relaxed);
    #[cfg(feature = "autotest")]
    if COUNTS[3].fetch_add(1, Relaxed) % 600 == 599 {
        log(&format!(
            "grass shadows: {} grass draws pushed, {} other group-object draws dropped (last slot {:#x}) in 600 frames",
            COUNTS[0].swap(0, Relaxed),
            COUNTS[1].swap(0, Relaxed),
            COUNTS[2].load(Relaxed)
        ));
    }
}

/// Once a shadow draw's projection is final: a group object's grass draw
/// moves `PUSH` nearer the sun, any other group-object draw is dropped.
fn shadow_group_draw(ctx: &mut Context) {
    unsafe {
        let record = ctx.rsi as usize;
        let slot = read::<i32>(record);
        if !CAST.load(Relaxed) || !SHADOW_SLOTS.contains(&slot) {
            return;
        }
        let stream = read::<usize>(read::<usize>(record + CONTEXT) + STREAM);
        if stream == 0 || stream == IDENTITY.load(Relaxed) {
            return; // a map node, not a group object
        }
        let proj = ctx.rbp as usize + PROJ;
        if slot == GRASS_SHADOW_SLOT {
            write(proj + 14 * 4, read::<f32>(proj + 14 * 4) - PUSH * read::<f32>(proj + 15 * 4));
        } else {
            // No instanced shader: every vertex lands on one point, so nothing is drawn.
            write(proj, [0.0f32; 15]);
            write(proj + 15 * 4, 1.0f32);
        }
        #[cfg(feature = "autotest")]
        {
            COUNTS[usize::from(slot != GRASS_SHADOW_SLOT)].fetch_add(1, Relaxed);
            if slot != GRASS_SHADOW_SLOT {
                COUNTS[2].store(slot as usize, Relaxed);
            }
        }
    }
}

/// Draws grass, flowers and the other instanced group objects into the
/// shadow map, pushed toward the sun, so they shade the ground as the map's
/// trees and rocks do.
///
/// # How it was found
///
/// `Map_DrawModels` (0x140284830) runs in both the main pass and the shadow
/// pass (`Pass_ShadowMap` 0x1402988a0 sets `GameMain+0x1dd48` around it), and
/// calls `GroupObj_DrawMap` (0x1404a83d0), which draws the group objects, only
/// in the main pass:
///
/// ```text
/// 140284f8e  CMP  dword [RDI+0x1dd48],0   ; shadow pass?
/// 140284f95  JNZ  140284fc9               ; then skip DRAWMAP_GROUPOBJ
/// ...
/// 140284fb4  CALL GroupObj_DrawMap
/// ```
///
/// `GroupObj_DrawMap` passes `Node_Draw` a node mask, every node in the main
/// pass and only the casts-shadow bit in the shadow pass:
///
/// ```text
/// 1404a84a4  CMP  dword [RBX+0x1dd48],0
/// 1404a84ab  MOV  EAX,0x40000000          ; shadow pass: casts-shadow nodes
/// 1404a84b0  MOV  ECX,0xffffffff
/// 1404a84b9  CMOVZ EAX,ECX                ; main pass: every node
/// ```
///
/// With the `JNZ` gone and the mask left alone, a dump of the shadow map
/// around the party holds no grass at all: the grass nodes do not carry the
/// bit. With the mask at every node, the blades are there, in place,
/// swaying. `Node_Draw` queues these nodes (`Node_QueueForDraw` 0x140372ea0,
/// instance stream included), and `Pass_ShadowMap`'s `DrawQueue_Flush`
/// (0x14037e720) records them with the light's view and projection, so
/// nothing done to `GroupObj_DrawMap`'s own matrices or to the rasterizer
/// state around its call reaches them.
///
/// Yet nothing shows on screen. The receivers, the grass's own pixel shader
/// `00_p` among them, shadow a point when its light-space depth minus 0.0005
/// is at or past the map's depth, and most grass texels in the map sit less
/// than that above the ground under them. Every recorded draw gets its
/// constants from `Material_SetShaderConstants` (0x140308e50), which copies
/// the world, view and projection into the draw's constant buffer and, last,
/// may adjust the projection's z translation; all its paths meet here, with
/// RSI the draw record (its first field the shader slot) and the projection
/// copy at RBP+0x90:
///
/// ```text
/// 1403091f1  MOVSS [RBP+0xc8],XMM1        ; element 14, the z translation
/// 1403091f9  LEA   R8,[RBP-0x10]          <- hook
/// 140309201  MOV   RCX,R15
/// 140309204  CALL  Fog_ComputeDensity
/// ```
///
/// `Shader_SelectSlotVariant` (0x1401c08d0) gives grass (`45_vv`, slot 0x37)
/// the instanced `shdg_vv`, slot 0x3b, in the shadow pass, and every other
/// material one of the shadow slots 0x3c..0x41 (`shdn_vv`, `shdu_vv`,
/// `shdb_vv` and their variants), whose inputs hold no instance data. A map
/// node drawn with the grass shader also gets slot 0x3b; for one drawn
/// without instances `Material_SetShaderConstants` binds the one-instance
/// `g_IdentityInstanceVB` instead:
///
/// ```text
/// 1403093fe  MOV  RCX,[RSI+0x78]          ; the draw's render context
/// 140309402  CALL Gfx_GetInstanceStream   ; its stream, context+0x64908
/// 14030940e  JNZ  ...                     ; one is bound: keep it
/// 14030941c  LEA  R8D,[R14+0x1]
/// 140309420  LEA  RDX,[g_IdentityInstanceVB]
/// 14030942b  CALL Gfx_SetInstanceStream
/// ```
///
/// `GroupObj_DrawMap` binds each batch's instance stream and draws it with
/// the identity world matrix, each instance's placement in the stream; it is
/// the only caller of `Gfx_SetInstanceStream` with a stream of its own, the
/// others being `DrawQueue_Flush`, which replays a queued node's, and the
/// identity fallback above. The
/// light's projection is a scaled orthographic one, [1, 0, 0, 0, 0, 1, 0, 0,
/// 0, 0, 1.0345, 0, 0, 0, -10.345, 300], so the depth is (1.0345 z - 10.345)
/// / 300.
///
/// # Why it works
///
/// The `JNZ` becomes a two-byte NOP and the shadow-pass mask every node, so
/// the shadow pass queues the group objects as the main pass draws them, and
/// the flush draws them from the sun. A shadow-slot draw with its own
/// instance stream bound, neither none nor the identity one, is therefore a
/// group object. For such a draw with
/// `shdg_vv` the hook lowers element 14 by `PUSH` times element 15, the w
/// every vertex gets, so its depth in the map drops by `PUSH`: measured in
/// the map, the grass texels' lead over the ground grows by that amount.
/// Ground just behind a clump then passes the receivers' test and darkens
/// under the game's own filter, soft patches under dense grass; terrain,
/// rocks, characters, trees and grass-shader map nodes keep their depths.
/// `PUSH` stays below the 0.0005 the receivers subtract, so a blade is not
/// shadowed by its own texel, only by blades nearer the sun. Any other group
/// object would draw every instance stacked at its mesh's own origin, as
/// its shader ignores the stream, so the hook zeroes its projection but w
/// and the draw covers no pixel. Only group objects the camera sees cast:
/// `GroupObj_DrawMap` culls them with the camera's matrices in both passes,
/// so grass just off screen casts no shadow and its shadow can appear at
/// the screen's edges as the camera turns. Numpad 5 restores the `JNZ` and
/// stops the hook, which is the game's picture again.
pub fn cast_grass_shadows(module: &ModuleInfo) -> bool {
    const SKIP_SIG: &str = "83 BF 48 DD 01 00 00    75 32    48 8B 8F 00 1E 00 00";
    const MASK_SIG: &str = "83 BB 48 DD 01 00 00    B8 00 00 00 40    B9 FF FF FF FF";
    const PUSH_SIG: &str = "F3 0F 11 8D C8 00 00 00    4C 8D 45 F0    41 8B 56 40    49 8B CF    E8";
    const IDENTITY_SIG: &str = "45 8D 46 01    48 8D 15 ?? ?? ?? ??    48 8B 4E 78    E8";
    let (Some(skip), Some(mask), Some(push), Some(identity)) = (
        find(module, &SignatureHook { tag: "grass shadows (skip)", signature: SKIP_SIG, offset: 7 }),
        find(module, &SignatureHook { tag: "grass shadows (mask)", signature: MASK_SIG, offset: 8 }),
        find(module, &SignatureHook { tag: "grass shadows (push)", signature: PUSH_SIG, offset: 8 }),
        find(module, &SignatureHook { tag: "grass shadows (identity stream)", signature: IDENTITY_SIG, offset: 4 }),
    ) else {
        return false;
    };
    IDENTITY.store(rip_target(identity, 3, 7), Relaxed);
    if !hook_at(module, "grass shadows (push)", push, shadow_group_draw) {
        return false;
    }
    write_code(mask, &[0xff; 4]);
    SKIP.store(skip, Relaxed);
    write_code(skip, &NOP2);
    log(&format!("grass shadows : group objects drawn in the shadow pass @ {}+{:x}", module.name, module.rva(skip)));
    true
}
