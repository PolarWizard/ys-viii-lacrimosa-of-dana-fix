//! Grass and other group objects cast shadows: they are drawn into the
//! shadow map, a little nearer the sun than they are, so the ground beside
//! them falls in their shadow, and the receivers' shadow filter is narrowed
//! so those shadows have an edge.

#[cfg(feature = "autotest")]
use std::sync::atomic::AtomicU32;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering::Relaxed};

use grapnel::Context;
use windows::Win32::UI::Input::KeyboardAndMouse::VK_NUMPAD5;

use crate::fixes::window::{dev_key, game_in_front};
use crate::utils::{ModuleInfo, SignatureHook, find, hook_at, log, read, rip_target, write, write_code};

/// The `JNZ` that skips the group objects in the shadow pass, once found.
static SKIP: AtomicUsize = AtomicUsize::new(0);
/// The immediate `PcSettings_GetShadowFilterParam` (0x1401b58e0) returns for
/// the widest Shadow Filtering setting, once patched in.
static FILTER_AT: AtomicUsize = AtomicUsize::new(0);
/// What Numpad 5 cycles through: `SHARP`, `SOFT` (group objects cast with
/// the game's filter), `NONE` (the game's picture).
static MODE: AtomicU8 = AtomicU8::new(SHARP);
const NONE: u8 = 0;
const SOFT: u8 = 1;
const SHARP: u8 = 2;
/// For the test harness: the mode to switch to between frames, if not 0xff.
#[cfg(feature = "autotest")]
pub static TEST_MODE: AtomicU8 = AtomicU8::new(0xff);
static KEY_DOWN: AtomicBool = AtomicBool::new(false);

const ORIGINAL: [u8; 2] = [0x75, 0x32];
const NOP2: [u8; 2] = [0x66, 0x90];

/// The shadow pass's shader slots: `shdg_vv` (0x3b), the instanced grass
/// shader, and the plain, skinned and UV variants (0x3c..0x41).
const SHADOW_SLOTS: std::ops::RangeInclusive<i32> = 0x3b..=0x41;
const GRASS_SHADOW_SLOT: i32 = 0x3b;
/// The main pass's slot of the grass shader `45_vv`.
const GRASS_SLOT: i32 = 0x37;
/// The draw record's render context, and the instance stream bound in it.
const CONTEXT: usize = 0x78;
const STREAM: usize = 0x64908;
/// `g_IdentityInstanceVB`, the one-instance stream the game binds for a
/// grass-shader map node drawn without instances.
static IDENTITY: AtomicUsize = AtomicUsize::new(0);

/// Finds `g_IdentityInstanceVB` by the `LEA` at 0x140309420 that hands it to
/// `Gfx_SetInstanceStream` (0x14002ce10) in
/// `Material_SetShaderConstants` (0x140308e50).
pub fn find_identity(module: &ModuleInfo) -> bool {
    const IDENTITY_SIG: &str = "45 8D 46 01    48 8D 15 ?? ?? ?? ??    48 8B 4E 78    E8";
    if IDENTITY.load(Relaxed) == 0
        && let Some(identity) = find(module, &SignatureHook { tag: "grass shadows (identity stream)", signature: IDENTITY_SIG, offset: 4 })
    {
        IDENTITY.store(rip_target(identity, 3, 7), Relaxed);
    }
    IDENTITY.load(Relaxed) != 0
}

/// The identity stream's vertex buffer, the first field of
/// `g_IdentityInstanceVB`; 0 while it is not found or not made.
pub fn identity_buffer() -> usize {
    match IDENTITY.load(Relaxed) {
        0 => 0,
        at => unsafe { read::<usize>(at) },
    }
}

/// Whether the group objects are drawn into the shadow map.
pub fn casting() -> bool {
    SKIP.load(Relaxed) != 0 && MODE.load(Relaxed) != NONE
}

/// The copy of the draw's projection in `Material_SetShaderConstants`
/// (0x140308e50), above its frame pointer; element 14 is the z translation, 15
/// the w.
const PROJ: usize = 0x90;
/// The copy of the shadow texture matrix in `Material_SetShaderConstants`
/// (0x140308e50), which takes a world position to the shadow map's UV and
/// depth.
const SHADOW_MATRIX: usize = 0xd0;
/// How much nearer the sun grass is drawn into the shadow map, in depth
/// units. `SOFT_PUSH` is below the 0.0005 its receivers subtract, so a blade
/// does not shadow itself; `SHARP_PUSH` is above it, so the ground at a
/// blade's root is in its shadow.
const SOFT_PUSH: f32 = 0.0004;
const SHARP_PUSH: f32 = 0.0006;
/// How much nearer the sun a group object's grass blade looks itself up in
/// the shadow map in the sharp mode: with the receivers' 0.0005, more than
/// `SHARP_PUSH`, so a blade still does not shadow itself.
const RECV: f32 = 0.0003;
/// The sharp mode's shadow filter value in place of the game's 10.0: the
/// receivers' tap radius is 0.0000974 UV (0.8 texel of an 8192 map, 1.6 of a
/// 16384 one) times this, 2.4 or 4.8 texels at 3.0 against 8 or 16 at 10.0.
const FILTER: f32 = 3.0;
/// For the test harness, the values used in place of `FILTER` (0 keeps the
/// game's), `SHARP_PUSH` and `RECV`, as f32 bits.
#[cfg(feature = "autotest")]
pub static TEST: [AtomicU32; 3] =
    [AtomicU32::new(FILTER.to_bits()), AtomicU32::new(SHARP_PUSH.to_bits()), AtomicU32::new(RECV.to_bits())];
/// Group-object shadow draws pushed and dropped, the last dropped slot, the
/// frame count and the main-pass blade draws offset, logged every 600 frames.
#[cfg(feature = "autotest")]
static COUNTS: [AtomicUsize; 5] = [const { AtomicUsize::new(0) }; 5];

/// `FILTER`, `SHARP_PUSH` and `RECV`, or the harness's values for them.
fn sharp() -> [f32; 3] {
    #[cfg(feature = "autotest")]
    return TEST.each_ref().map(|t| f32::from_bits(t.load(Relaxed)));
    #[cfg(not(feature = "autotest"))]
    [FILTER, SHARP_PUSH, RECV]
}

/// Whether the sharp mode's values apply.
fn sharp_now() -> bool {
    MODE.load(Relaxed) == SHARP
}

/// The shadow filter value the 10.0 case gives now: the sharp mode's, or the
/// game's 10.0. The traced sun shadows read it back from the receivers'
/// constants.
pub fn filter() -> f32 {
    let [filter, ..] = sharp();
    if sharp_now() && filter > 0.0 { filter } else { 10.0 }
}

/// Lowers by `by` the depth (z / w) the row-vector matrix `m` gives every
/// point, whatever its w.
fn lower_depth(m: &mut [f32; 16], by: f32) {
    for row in m.as_chunks_mut::<4>().0 {
        row[2] -= by * row[3];
    }
}

/// Called once per drawn frame from the main loop, between frames, so the
/// patched bytes never change under the draw that runs them.
pub fn poll_key() {
    let down = dev_key(VK_NUMPAD5);
    let mut mode = None;
    if down && !KEY_DOWN.swap(down, Relaxed) && game_in_front() {
        mode = Some(match MODE.load(Relaxed) {
            SHARP => SOFT,
            SOFT => NONE,
            _ => SHARP,
        });
    }
    KEY_DOWN.store(down, Relaxed);
    #[cfg(feature = "autotest")]
    if let wanted @ NONE..=SHARP = TEST_MODE.swap(0xff, Relaxed) {
        mode = Some(wanted);
    }
    if let Some(mode) = mode {
        MODE.store(mode, Relaxed);
        let at = SKIP.load(Relaxed);
        if at != 0 {
            write_code(at, if mode == NONE { &ORIGINAL } else { &NOP2 });
        }
        log(&format!("grass shadows: {} (Numpad 5)", ["the game's (none)", "soft", "sharp"][usize::from(mode)]));
    }
    let at = FILTER_AT.load(Relaxed);
    if at != 0 {
        let wanted = filter();
        if unsafe { read::<f32>(at) } != wanted {
            write_code(at, &wanted.to_le_bytes());
        }
    }
    #[cfg(feature = "autotest")]
    if COUNTS[3].fetch_add(1, Relaxed) % 600 == 599 {
        let [filter, push, recv] = sharp();
        log(&format!(
            "grass shadows: {} grass draws pushed, {} other group-object draws dropped (last slot {:#x}), {} blade draws offset in 600 frames; mode {}, sharp filter {filter} push {push} recv {recv}",
            COUNTS[0].swap(0, Relaxed),
            COUNTS[1].swap(0, Relaxed),
            COUNTS[2].load(Relaxed),
            COUNTS[4].swap(0, Relaxed),
            MODE.load(Relaxed)
        ));
    }
}

/// Once a draw's matrices are final. In the shadow pass a group object's
/// grass draw moves nearer the sun and any other group-object draw is
/// dropped; in the main pass, in the sharp mode, a group object's grass
/// blades look themselves up in the shadow map `RECV` nearer the sun.
fn shadow_group_draw(ctx: &mut Context) {
    unsafe {
        let record = ctx.rsi as usize;
        let slot = read::<i32>(record);
        let mode = MODE.load(Relaxed);
        let [_, sharp_push, recv] = sharp();
        let sharp_mode = sharp_now();
        let blades = sharp_mode && slot == GRASS_SLOT;
        if mode == NONE || !(blades || SHADOW_SLOTS.contains(&slot)) {
            return;
        }
        let stream = read::<usize>(read::<usize>(record + CONTEXT) + STREAM);
        if stream == 0 || stream == IDENTITY.load(Relaxed) {
            return; // a map node, not a group object
        }
        if blades {
            let at = ctx.rbp as usize + SHADOW_MATRIX;
            let mut matrix = read::<[f32; 16]>(at);
            lower_depth(&mut matrix, recv);
            write(at, matrix);
            #[cfg(feature = "autotest")]
            COUNTS[4].fetch_add(1, Relaxed);
            return;
        }
        let proj = ctx.rbp as usize + PROJ;
        if slot == GRASS_SHADOW_SLOT {
            let push = if sharp_mode { sharp_push } else { SOFT_PUSH };
            write(proj + 14 * 4, read::<f32>(proj + 14 * 4) - push * read::<f32>(proj + 15 * 4));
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
/// trees and rocks do, and narrows the shadow filter of every receiver so
/// those shadows keep the blades' shapes.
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
/// `GroupObj_DrawMap` passes `Node_Draw` (0x14037d060) a node mask, every node
/// in the main pass and only the casts-shadow bit in the shadow pass:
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
/// 140309204  CALL  Fog_ComputeDensity      ; 0x140308b30
/// ```
///
/// `Shader_SelectSlotVariant` (0x1401c08d0) gives grass (`45_vv`, slot 0x37)
/// the instanced `shdg_vv`, slot 0x3b, in the shadow pass, and every other
/// material one of the shadow slots 0x3c..0x41 (`shdn_vv`, `shdu_vv`,
/// `shdb_vv` and their variants), whose inputs hold no instance data. A map
/// node drawn with the grass shader also gets slot 0x3b; for one drawn
/// without instances `Material_SetShaderConstants` binds the one-instance
/// `g_IdentityInstanceVB` instead, at 0x14030942b below and the same way at
/// 0x140309999 on its other path:
///
/// ```text
/// 1403093fe  MOV  RCX,[RSI+0x78]          ; the draw's render context
/// 140309402  CALL Gfx_GetInstanceStream   ; 0x140022280, its stream, context+0x64908
/// 14030940e  JNZ  ...                     ; one is bound: keep it
/// 14030941c  LEA  R8D,[R14+0x1]
/// 140309420  LEA  RDX,[g_IdentityInstanceVB]
/// 14030942b  CALL Gfx_SetInstanceStream
/// ```
///
/// `GroupObj_DrawMap` binds each batch's instance stream and draws it with the
/// identity world matrix, each instance's placement in the stream; it is the
/// only caller of `Gfx_SetInstanceStream` (0x14002ce10) with a stream of its
/// own, the others being `DrawQueue_Flush`, which replays a queued node's, and
/// the two identity fallbacks above. The light's projection is a scaled
/// orthographic one, [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1.0345, 0, 0, 0, -10.345,
/// 300], so the depth is (1.0345 z - 10.345) / 300.
///
/// In the main pass the same function copies the shadow texture matrix,
/// `GameMain+0x24b8`, to RBP+0xd0 for every slot that receives shadows,
/// slot 0x37 among them, before all its paths meet at the hook:
///
/// ```text
/// 140309125  MOV   EBX,[RBP+0x1c0]        ; the slot receives shadows
/// 14030912d  JZ    1403090e9
/// 140309134  MOVUPS XMM0,[R15+0x24b8]
/// 14030913c  MOVAPS [RBP+0xd0],XMM0       ; and +0xe0, +0xf0, +0x100
/// 140309198  MOVSS XMM0,[RBP+0x108]       ; element 14: for some scenes the
/// 1403091a0  SUBSS XMM0,XMM1              ;   game lowers it itself
/// 1403091a4  MOVSS [RBP+0x108],XMM0
/// ```
///
/// The receivers' softness is a per-draw float. Their pixel shaders read
/// `cb0[2].w`: 0 takes one tap, 1.0 a small kernel, any other value 16 taps
/// on a spiral, rotated per pixel, of radius 0.0000974 UV times the value,
/// 0.8 texel of an 8192 map per unit of it. `Mesh_BuildDrawConstants`
/// (0x1403040b0) stores it at +0x2c of the pixel constants, from
/// `PcSettings_GetShadowFilterParam` (0x1401b58e0), of which it is the only
/// caller (0x14030465c). That function returns 0, 1.0 or 10.0 for the three
/// Shadow Filtering settings:
///
/// ```text
/// 1401b58e0  MOV   EDX,[RCX+0x38]         ; the setting
/// 1401b58e3  TEST  EDX,EDX
/// 1401b58e5  JZ    1401b5903              ; 0: XORPS XMM0,XMM0; RET
/// 1401b58e7  SUB   EDX,1
/// 1401b58ea  JZ    1401b58fa              ; 1: MOVSS XMM0,[1.0]; RET
/// 1401b58ec  CMP   EDX,1                  <- patch, 10 of these 14 bytes
/// 1401b58ef  JNZ   1401b5906              ; above 2: RET
/// 1401b58f1  MOVSS XMM0,[1405b24a4]       ; 2: 10.0
/// 1401b58f9  RET
/// ```
///
/// # Why it works
///
/// The `JNZ` becomes a two-byte NOP and the shadow-pass mask every node, so the
/// shadow pass queues the group objects as the main pass draws them, and the
/// flush draws them from the sun. A shadow-slot draw with its own instance
/// stream bound, neither none nor the identity one, is therefore a group
/// object. For such a draw with `shdg_vv` the hook lowers element 14 by the
/// push times element 15, the w every vertex gets, so its depth in the map
/// drops by the push: measured in the map, the grass texels' lead over the
/// ground grows by that amount. Ground just behind a clump then passes the
/// receivers' test and darkens; terrain, rocks, characters, trees and
/// grass-shader map nodes keep their depths. `SOFT_PUSH` stays below the 0.0005
/// the receivers subtract, so a blade is not shadowed by its own texel, only by
/// blades nearer the sun, and the ground within that margin of a blade stays
/// lit. `SHARP_PUSH` is above it, so the ground under a blade's texel is
/// shadowed up to the root; the blades would then shadow themselves, so the
/// hook also lowers the depth their own lookup uses by `RECV`: for a main-pass
/// draw with slot 0x37 and its own instance stream it subtracts `RECV` times
/// column 3 (w) of the shadow texture matrix copy from column 2 (z), which
/// lowers z / w by `RECV` for every vertex. A blade is then shadowed only by
/// what lies 0.0005 + `RECV` nearer the sun in the map, more than `SHARP_PUSH`.
/// `PcSettings_GetShadowFilterParam`'s last case becomes
/// `MOV EAX,imm32; MOVD XMM0,EAX; RET`, the immediate a float's bits: `FILTER`
/// in the sharp mode, written with the patch, or 10.0 as before in the other
/// modes; a mode change rewrites it between frames. The 16 taps of every
/// receiver then cover 0.3 of the game's radius, so a shadow's edge is about a
/// third as wide; this holds for every shadow in the map, the trees', rocks'
/// and characters' too, as the ground under grass shares its shaders with the
/// rest of the terrain. The spiral and its per-pixel rotation stay, which the
/// 4x4 alpha dither of the cut-out grass in the map needs. Any other group
/// object would draw every instance stacked at its mesh's own origin, as its
/// shader ignores the stream, so the hook zeroes its projection but w and the
/// draw covers no pixel. Only group objects the camera sees cast:
/// `GroupObj_DrawMap` culls them with the camera's matrices in both passes, so
/// grass just off screen casts no shadow and its shadow can appear at the
/// screen's edges as the camera turns. Numpad 5 goes from this to the soft mode
/// (`SOFT_PUSH`, the game's filter, no receiver offset), then to the game's
/// picture, where the `JNZ` is restored and the hook does nothing.
pub fn cast_grass_shadows(module: &ModuleInfo) -> bool {
    const SKIP_SIG: &str = "83 BF 48 DD 01 00 00    75 32    48 8B 8F 00 1E 00 00";
    const MASK_SIG: &str = "83 BB 48 DD 01 00 00    B8 00 00 00 40    B9 FF FF FF FF";
    const PUSH_SIG: &str = "F3 0F 11 8D C8 00 00 00    4C 8D 45 F0    41 8B 56 40    49 8B CF    E8";
    const FILTER_SIG: &str = "8B 51 38    85 D2    74 1C    83 EA 01    74 0E    83 FA 01    75 15    F3 0F 10 05 ?? ?? ?? ??    C3";
    let (Some(skip), Some(mask), Some(push), Some(last_case)) = (
        find(module, &SignatureHook { tag: "grass shadows (skip)", signature: SKIP_SIG, offset: 7 }),
        find(module, &SignatureHook { tag: "grass shadows (mask)", signature: MASK_SIG, offset: 8 }),
        find(module, &SignatureHook { tag: "grass shadows (push)", signature: PUSH_SIG, offset: 8 }),
        find(module, &SignatureHook { tag: "grass shadows (filter)", signature: FILTER_SIG, offset: 12 }),
    ) else {
        return false;
    };
    if !find_identity(module) || !hook_at(module, "grass shadows (push)", push, shadow_group_draw) {
        return false;
    }
    // MOV EAX,filter(); MOVD XMM0,EAX; RET
    let [a, b, c, d] = filter().to_le_bytes();
    write_code(last_case, &[0xb8, a, b, c, d, 0x66, 0x0f, 0x6e, 0xc0, 0xc3]);
    FILTER_AT.store(last_case + 1, Relaxed);
    write_code(mask, &[0xff; 4]);
    SKIP.store(skip, Relaxed);
    write_code(skip, &NOP2);
    log(&format!("grass shadows: group objects drawn in the shadow pass @ {}+{:x}", module.name, module.rva(skip)));
    true
}

#[cfg(test)]
mod tests {
    use super::lower_depth;

    #[test]
    fn lower_depth_shifts_z_over_w_by_a_constant_under_perspective() {
        // Row vectors: out[c] = sum over r of p[r] * m[r * 4 + c]; w depends on the point.
        let m = [1.0, 0.0, 0.1, 0.2, 0.0, 1.0, 0.3, -0.1, 0.5, 0.0, 1.0345, 0.4, 2.0, 3.0, -10.345, 300.0f32];
        let mut lowered = m;
        lower_depth(&mut lowered, 0.0003);
        let depth = |m: &[f32; 16], p: [f32; 3]| {
            let out = |c: usize| p[0] * m[c] + p[1] * m[4 + c] + p[2] * m[8 + c] + m[12 + c];
            (out(0), out(1), out(2) / out(3), out(3))
        };
        for p in [[0.0, 0.0, 0.0], [120.0, -40.0, 15.0], [-300.0, 250.0, 80.0]] {
            let (before, after) = (depth(&m, p), depth(&lowered, p));
            assert_eq!((before.0, before.1, before.3), (after.0, after.1, after.3));
            assert!((before.2 - after.2 - 0.0003).abs() < 1e-6, "{before:?} {after:?}");
        }
    }
}
