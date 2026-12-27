//! Traced shadows for the game's point lights on the map's 3MAT and BASIC
//! surfaces, its foliage and the characters (`point_light_shadows` in the
//! config's `[ray_tracing]`): the pixel shaders `23_p`, `120_p` to `150_p`,
//! `00_p` and the toon `15_p` and `17_p`, with the sun's shadow map and
//! without it (`r`), are drawn as copies patched to scale each light by its
//! visibility in a per-pixel mask, and the mask is traced before the first
//! such draw of each frame, the fill lights left untraced. In builds with
//! developer keys, Numpad 3 steps through off, traced, and a view of only
//! the light the trace takes away.
//!
//! # How it was found
//!
//! `Cmd05_BindShaderStage` (0x140017ea0) binds the pixel shader of entry
//! `R+0x1ed8` of the shader table `**(R+0x4098)` (0x48 bytes per entry, the
//! file name first, the loaded bytecode's address at +0x38 and its size at
//! +0x40, as `XLibShd_LoadShader` 0x140009f00 stores them), and
//! `Cmd00_DrawIndexed` (0x1400173a0) binds none, so at its draw that entry
//! is the draw's. `Light_CullSortUpload` (0x1401f3120) packs at most 64
//! point lights per frame, and `Mesh_BuildDrawConstants` (0x1403040b0)
//! copies the whole list into every model draw's pixel cb0: the count as a
//! float at +0x1c, then 32 bytes per light from the register the
//! material's shader reads, +0xa0 (cb0[10]) for 3MAT and +0x70 (cb0[7])
//! for BASIC, view position and radius, colour times intensity and falloff
//! exponent. So bit i of a mask means light i in every draw of a frame. By
//! a per-draw occlusion-query census of the main pass's samples, the 3MAT
//! shaders, which are drawn as the patched copies, cover 86 to 98 percent
//! in the Dana-era Sanctuary Crypt rooms (23r_p), 83 in Waterfall Grotto
//! (120r_p, 125r_p), 92 in Castaway Village at night (150_p, 23_p) and 72
//! at the Nameless Coast camp at night (23_p, 150_p; most of the rest is
//! 00_p's instanced foliage, drawn with `45_vv`, and its cut-out leaves).
//! The characters' toon shaders `15_p` and `17_p` (and their `r` kin) hold
//! the light count at cb0 +0x1c and the list from cb0[7], as BASIC; the
//! boned characters draw with `00_p` too.
//! Family 45 draws all the instanced foliage: grass, flowers, ferns,
//! bushes, the jungle's canopy cards and the group objects.
//! Their vertex shaders, `23_vv`, `04_vv`, `45_vv` and their `r` and `u`
//! kin, hold the world, view and projection matrices at the start of their
//! cb0. The game has no depth prepass, and the main pass draws before the
//! HBAO+ command, so the frame's depth is not there to trace from.
//!
//! # Why it works
//!
//! The draw hook of the traced sun shadows calls [`before_draw`] and
//! [`after_draw`] around each replayed draw, before its own swap, which
//! binds copies of the cb0s, and the record hook copies the draws' cb0s;
//! the sun's swap of a shadow-map draw changes only its cb0s and shadow
//! map, so both apply to one draw. A main-pass draw (two targets bound) of
//! a patched shader, by the FNV-1 hash of its bytecode, gets the patched
//! copy, the mask at t8 and the lights' fields at cb2, all three put back
//! after it so the game's state caches hold, if the traced scene holds its
//! mesh whole at the draw's world matrix, if it is foliage (family 45's, or
//! a cut-out leaf the scene holds), or if it is a character's (a skinned
//! family's vertex shader) that the mask pass traced. A draw none of whose
//! lights takes a slot, but in mode 3, is left the game's: the mask would
//! give each of its lights slot 15's 1.0, so it traces only the sun, as a
//! receiver of the sun's shadows. The eye's ray passes
//! see-through and cut-out surfaces, so the mask there is of what lies
//! behind. The foliage reads a mask of its own, a texel per 2 x 2 pixels:
//! where the eye's ray through the texel meets a solid leaf texel (by the
//! leaf's alpha, as the shadow rays test it) before the surface, or passes
//! between the solid texels of a leaf that the ray of a texel beside it
//! meets (the one nearest the eye), the visibility traced from that leaf,
//! averaged over a gaussian of one and a half texels among leaf texels
//! within a tenth of its depth and 0.25 m; else the surface's, over one
//! texel among texels at its depth; with per texel the view depth of the
//! leaf or surface and how far off its plane a unit of view depth in front
//! of it lies, so the patched shader knows how far a pixel stands off what
//! it reads; a foliage pixel takes the mask whole within `FOLIAGE_OFF` of
//! it, and the game's light back over `FOLIAGE_RAMP` beyond. It reads the
//! four texels round its centre, each moved toward the game's light by its
//! own distance so, blended bilinear: read at its own texel, a leaf's
//! shading showed the texels' two-pixel steps, which moved over it as the
//! view turned by half a texel. At the Nameless Coast camp at night
//! (mp1105t2), in a frozen pan of half a pixel a frame, the change at the
//! edges of the light the trace takes away, between frames a pixel apart,
//! is 0.90 levels (3.9 % of edge pixels over 4) against 1.01 (4.5 %) read
//! at the texel and 0.65 (1.8 %) with the foliage the game's; a still view
//! changes by more than 8 levels at 0.045 % of its pixels. A texel casts
//! its leaf's ray at the point the pass before cast one at that lies in it
//! now, moved with the view, and at its centre where there is none; each
//! texel's light weighs in the gaussian by where its ray was cast. Cast at
//! the centres, the rays met other leaf texels in every frame of a turn, a
//! blade's edge, a gap or the card behind, whose light differs, so the
//! foliage's edges sparkled: 16 rays a texel took 25 to 30 % off the
//! picture's change there, 16 rays toward each light from round one leaf
//! texel 10 to 18 %, and casting every kept ray again or giving the texels
//! that hold a surface one constant light nothing. Kept to their points,
//! the rays take 27 to 31 % off it in a turn (2.05 levels to 1.42, 1.76 to
//! 1.27 and 3.43 to 2.49 at yaws 180, 158 and 202) and 20 to 23 % in a tilt,
//! for 0.03 ms at 7680 x 2160; only where a ray is cast is kept, every
//! frame traces what it meets, so no shadow lags its leaf. A leaf turned
//! from a light is traced as one facing it, the game lighting a card
//! through it, and no leaf within `LEAF_REACH` of it blocks it. Traced as
//! the surfaces are (a texel beside a leaf's reading the surface behind,
//! metres back, a leaf turned from a light keeping it, a gaussian of one
//! texel), the leaves of a flowering bush beside the Nameless Coast camp's
//! tent showed specks of 2 to 5 pixels: 3.7 % of its pixels lit and 3.7 %
//! dark against the 9 x 9 round them (in the share of the point lights'
//! light left to a pixel, by more than 0.25), against 0.9 and 0.7 %, and
//! a fern frond beside them 5.7 and 2.4 % against 0.3 and 1.6 %; a static
//! camera over the swaying foliage and an idling character there changed
//! 1.36 levels a frame (the game's picture 0.67) against 1.02. Most of that
//! bush lies in the shadow of the warp crystal before it and of its own
//! leaves, and the ferns of the camp's card field keep 33/40/28 of their
//! 52/55/33 (mean RGB). Where a leaf's ray meets nothing solid, a blade of
//! grass shares the light of the ground it grows from, read soft as it lies
//! behind the blade along the view (per pixel, the ground's shadow edges
//! lay as straight lines across the camp's flower field: fine horizontal
//! structure 4 % above the vertical, against the game's picture; 2 % soft).
//! Before the first patched draw of a frame and camera that is not foliage,
//! a Vulkan submission of its own, after DXVK's work so far, traces the
//! mask, one texel per pixel of the target. Into the scene the last HBAO+
//! command built (in that frame's view space, which the camera's change
//! since is applied to), and the characters as this frame's shadow pass
//! drew them, skinned into a scene of their own, rays from the eye through
//! the centre of each 4 x 4 block find the surface, a character's (either
//! face) if one stands before the static one, ending where the ray leaves
//! the last light's sphere. Per 2 x 2 block, where the four such samples
//! round its centre lie on the plane of the nearest (within 1 cm and a
//! five-hundredth of its distance, normals alike), the block's surface is
//! where its own ray meets that plane, or a character its ray meets before
//! the plane (a blade or a far limb is narrower than the samples' spacing,
//! and a character's draw reads its texel whatever surface the texel
//! holds); elsewhere, at creases and silhouettes, and everywhere in a
//! target of 1440 lines or fewer (where the samples are not cast), its own
//! eye ray finds it. Without the
//! character ray, at Castaway Village at night this saves 0.73 ms of the
//! mask's GPU time at 7680 x 2160 (RTX 5090) against an eye ray per block,
//! and about 550 pixels change by more than 8 levels, fewer than between
//! two shots of the game's own picture (about 800). From each block's
//! surface a ray goes toward each light's centre, the light taken from the
//! draw's own cb0 and moved into the scene's space; the first blocker
//! found ends a ray.
//! Cut-out leaves and cards block where their texture is solid, as for the
//! sun: at the Nameless Coast camp a field of two-sided grass cards (00_p,
//! 716 triangles over 30 x 27 m) shades the boulder from the campfire.
//! Nothing within 1 m of the light blocks it, nor does its body, the static
//! mesh its probe meets first if within that 1 m: the game sets a glow's
//! light just off the mesh that glows, such as a warp crystal, which would
//! otherwise shadow its own light. A body need not be small: at Castaway
//! Village a wall lamp's light is 0.26 m from a mesh of 3345 triangles and
//! 7.8 m holding lamp and wall, which, taken as a blocker, shades the post
//! below the lamp that the game lights. On a static mesh's facet turned
//! from the light, neither its own mesh nor anything within 1 m of the
//! facet blocks it (a leaf's and a character's are below): the
//! game shades by normals smoothed across facets, which still face the
//! light there, so it already darkens the mesh's side away from the light,
//! and a model may lay a second mesh just over the first (at the Nameless
//! Coast camp a boulder facet turned 5 degrees from the campfire meets one
//! 0.33 to 0.43 m along its ray), while other meshes shadow the facet as
//! they do the facets beside it. The lights nearest the eye take the mask's
//! 15 slots of 4 bits, the fills (radius 50 or more) none but in the
//! harness's traced-everything mode; a light in no slot reads the 16th, 15
//! (whole), or 0 in the debug view, which shows only what the trace takes
//! away. The slots are given from the top down, and a pass none of whose
//! lights has a slot under the last three runs its filter on a pipeline
//! compiled for those alone: the stage loops over the slots it carries,
//! and with the sun, a fire and a warp crystal at the Nameless Coast camp
//! it takes 0.24 ms against 0.46 so at 7680 x 2160. Lights at one place
//! with one radius share a slot, traced once, as the stronger of them: a
//! warp crystal holds two, one a fortieth of the other's colour at the
//! Nameless Coast camp, whose own rays, cast where its share alone reached
//! 3 steps, cost the frame 0.44 ms there at 7680 x 2160. A static
//! surface's ray toward a light that stands where it stood is cast only
//! where the pass before did not find the light open with every texel
//! round it agreeing, and at one texel of each 2 x 2 in turn: the static
//! meshes stand where they stood too, and a ray is still cast at those
//! alone that moved or came since, which the scene marks: without it such a
//! mesh's shadow misses three texels in four on its first pass, for a mesh
//! that moves by more than its width a frame on every one. The characters'
//! ray is cast at every texel, at their posed meshes and the rigid ones
//! that move, such as a weapon, or, with none posed, at the scene's. With the scene held the trace takes 1.31 ms
//! against 1.44 at that camp, 0.54 against 0.76 among the Chamber of
//! Stone's nine torches and 1.03 against 1.53 in Castaway Village at night.
//! Each slot's penumbra comes from the light's 5 cm radius: each
//! traced texel's occlusion becomes the mean over the texels at its depth,
//! along the rows, then the columns, by a gaussian whose deviation on the
//! surface is half that radius times the blocker's distance over the
//! light's distance past it, from the blockers whose own such gaussian
//! reaches it, so an edge is hard where its caster meets the surface and
//! as wide in metres at any distance from the eye, a texel among blocked
//! ones stays in full shadow, and a caster thinner than its penumbra
//! shades faintly instead of in grain. A pixel takes the spread value
//! where its deviation is a traced texel or more each way, and below half
//! of one its own, its slot's bits averaged round it, only from pixels at
//! its depth, by a gaussian along each axis of the target whose deviation
//! is 8 mm on the surface's plane, from where the rays one pixel over meet
//! it, but at least half a pixel; by up to two taps each way, a pixel or,
//! along an axis where the gaussian is 1.5 pixels or wider, two apart.
//! Where a block's neighbours within two blocks at its depth hold its bits,
//! its pixels take them as they are. Elsewhere, in a block whose neighbours
//! within two blocks at its depth differ in the sun's bit, every pixel
//! whose filter's deviation is under 2.5 pixels traces the sun again,
//! unless the spread takes it whole at its block, from where its own ray
//! meets its block's plane (or, beside a block at another depth or at a
//! grazing angle, from its own eye ray): the sun's edge then lies where it
//! falls at the pixel, not on the blocks' grid, and a blocker thinner than
//! a block, such as a grass blade, shades the pixels whose rays meet it
//! whichever way the block grid falls on it, where one ray per block meets
//! it or not as the view turns. On a sunlit grass slope under trees
//! (mp1131), in a frozen pan of half a pixel a frame, the shadow's change
//! at its edges between frames a pixel apart is 3.2 levels (25 % of edge
//! pixels over 4) against 6.3 (40 %) tracing only the pixels toward a
//! differing block where the filter is under 1.5 pixels, and 3.4 for the
//! game's shadow map; a still view changes by more than 8 levels at 0.42 %
//! of its pixels, for 0.24 to 0.29 ms more at 7680 x 2160. A block's pixels
//! are traced all or none: where the filter steps two pixels a pixel
//! averages only pixels of its own parity, so a block split in halves by
//! which pixels traced again shows as a one-pixel checker (the Nameless
//! Coast camp's boulder, shaded through a field of grass cards: 2146 pixels
//! over a threshold in a 400 x 360 window, against 172 with a two-pixel
//! gaussian on half-resolution texels). A light that a 64-ray probe finds
//! inside a static mesh, 16 back faces or more within 4 m, is not traced,
//! nor are lights the pixel lies outside of or whose facet is turned more
//! than 30 degrees past edge-on from. Nor is a light whose share there,
//! taken without the facet's cosine, is under 3 steps of the target's
//! colour; from 3 to 6 steps it is traced in a part of the texels that
//! grows with the share, so its shadow fades in rather than stopping at a
//! line. The late passes of the frame, which share its camera, read the
//! same mask, so one submission serves the frame. Later draws whose list
//! differs from the one traced stay the game's. The characters' scene
//! replaces the static scene's skinned instance, of the frame before, in
//! every ray, so a character's shadow and the light on it follow it in the
//! frame it moves; a character draw whose mesh and world matrix the shadow
//! pass did not draw stays the game's. A ray from a character passes the
//! character itself, its group (the draws of one world matrix), as the
//! sun's rays do: at the Nameless Coast camp a character 1.6 m from the
//! campfire shades the side of one 3.2 m away that faces the fire, and on
//! neither does its own body block a ray. A character's facet turned from
//! the light starts its ray toward the light, into its own body, so a
//! sole's ray does not start under the ground. Without the shadow pass's
//! characters (its casters off), the static scene's skinned instance of the
//! frame before stands in, and the characters stay the game's.
//!
//! With the traced sun shadows on, the sun is traced here too, as a light
//! in slot 14 (the point lights then take the 14 nearest): toward the sun a
//! static receiver's shadow matrix gives (the direction along which its UV
//! holds, `sun_direction` in the sun's module), a point 10 km off at which
//! every ray aims. It takes the same eye rays, trace, refinement and
//! filter, but never from a leaf's own surface (no draw reads a leaf's sun
//! bit), is never probed or too faint, and a static facet whose cosine to
//! it is under 0.1 keeps it. The sun's receivers are not foliage, and a
//! foliage draw reads only its own lights' fields: a light in no slot reads
//! slot 15's 15, which the patch keeps 1.0 whatever leaf or surface the
//! texel holds (in mode 3 slot 15 holds 0, which the texel's depth moves
//! toward 1). Its penumbra is spread as the lights' are, from the disc's
//! angular radius (`SUN_RADIUS` there): a deviation of half its tangent
//! times the blocker's distance. Each traced texel also takes the sun's
//! share of the game's shadow map, read as the receivers read it, by that
//! receiver's shadow map, matrix and filter value: the whole answer on such
//! a grazing facet, elsewhere only for casters the scene lacks and a
//! character's body on itself, and each pixel's sun visibility is the
//! lesser of the two. The frame's first static sun receiver traces the
//! mask, with the lights the mask held for its camera; a patched draw whose
//! lights differ traces it again with that draw's lights alone, and the sun
//! until the sun's shadows have taken it. A patched draw before the frame's
//! first receiver, such as a character's where the characters draw first,
//! traces the sun too, by the shadow matrix of the first static receiver
//! among the cb0s the game recorded since its last replay (which hold that
//! receiver's where it records the frame in one piece, and none where it
//! does not) and the map and filter value the last frame's first receiver
//! gave; where the frame's first receiver then gives other inputs, it
//! traces the mask again with its own, so a frame traces the mask once
//! where they hold; after a main pass whose receivers gave none, the next
//! frame takes none. The sun's shadows then only encode slot 14 into the
//! mask their receivers and the characters read.

mod dxbc;

use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::c_void;
use std::mem::ManuallyDrop;
#[cfg(feature = "autotest")]
use std::sync::atomic::{AtomicBool, AtomicU32};
use std::sync::atomic::{AtomicU8, Ordering::Relaxed};
use std::time::{Duration, Instant};

use ash::vk;
use windows::Win32::Graphics::Direct3D11::{
    D3D11_BIND_CONSTANT_BUFFER, D3D11_BUFFER_DESC, D3D11_CPU_ACCESS_WRITE, D3D11_MAP_WRITE_DISCARD, D3D11_MAPPED_SUBRESOURCE, D3D11_USAGE_DYNAMIC,
    ID3D11Buffer, ID3D11Device, ID3D11DeviceContext1, ID3D11PixelShader, ID3D11RenderTargetView, ID3D11ShaderResourceView, ID3D11Texture2D,
};
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_FORMAT_R32_FLOAT, DXGI_FORMAT_R32_UINT, DXGI_FORMAT_R32G32_UINT, DXGI_FORMAT_R32G32B32A32_UINT};
use windows::core::Interface;

use super::super::gpu::{self, Buffer, Res, TopLevel, bytes_of, compute_pipeline, err, image_view, wait};
use super::super::{INTEROP, Interop};
use super::TRACER;
use super::capture::{Draw, Instance, MeshKey, SKINNED_FAMILIES, shader_name};
use super::math::{invert, multiply, wide};
use super::shadow::PRESENTS;
use super::skin::{self, Skins};
use super::tracer::{Image, MAX_INSTANCES, MAX_MOVERS, NEW_MASK, SKINNED_MASK, Surface, glsl_uint};
use crate::utils::{SUMMARY_PERIOD, log, log_error, read, readable};

/// `point.comp` built for each value of its `STAGE`. A driver may compile
/// all of a module before it drops what a specialisation constant rules
/// out: with the stage as such a constant, AMD's takes 5 to 7 s for each
/// pipeline, the smallest stage's too, and with a module per stage 0.1 to
/// 6 s, by the stage's size. NVIDIA's gets [`ALL_STAGES`].
const STAGES: [&[u8]; 7] = [
    include_bytes!("../shaders/point0.spv"),
    include_bytes!("../shaders/point1.spv"),
    include_bytes!("../shaders/point2.spv"),
    include_bytes!("../shaders/point3.spv"),
    include_bytes!("../shaders/point4.spv"),
    include_bytes!("../shaders/point5.spv"),
    include_bytes!("../shaders/point6.spv"),
];

/// `point.comp` built with every stage, picked by constant 0, for NVIDIA's
/// driver. A pipeline's times there can change some seconds into a run, as if
/// the driver swapped compiled versions, and at times stay slow: on an RTX
/// 5090, driver 621.47, the sun's spreads at 7680 x 2160 then took 1.55 ms
/// instead of 0.28, with a module per stage whose shared arrays the stage
/// sized. With this module they stay under 0.35.
const ALL_STAGES: &[u8] = include_bytes!("../shaders/point.spv");

/// The pixel shaders patched, by the FNV-1 64 hash (offset basis 0) of
/// their bytecode: the map's 3MAT family without the sun's shadow map,
/// `23r_p`, `120r_p` to `150r_p`, and with it, `23_p`, `120_p` to `150_p`;
/// the BASIC map shaders `00r_p` and `00_p`; the characters' toon shaders
/// `15_p`, `15r_p`, `17_p` and `17r_p`.
const PATCHED: [u64; 22] = [
    0x1a36_b24c_8cb5_1a4d, // 23r_p
    0x3b41_6260_42af_562e, // 120r_p
    0x5e05_ddbb_2690_ea1d, // 125r_p
    0x8e3d_2773_7312_12c1, // 130r_p
    0x8bd7_0771_1f09_d93d, // 135r_p
    0x1df3_50ce_a05f_3541, // 140r_p
    0xae24_ec65_087a_1092, // 145r_p
    0xfe50_7424_0680_dafc, // 150r_p
    0x5b7c_da1b_0007_85b2, // 23_p
    0x281c_d8c2_79b7_d07f, // 120_p
    0x345d_0908_68ca_ecab, // 125_p
    0xe136_ddd7_82ef_fcd9, // 130_p
    0xefd5_0e10_3fcb_ec44, // 135_p
    0x513f_e291_c86b_7e22, // 140_p
    0xb88f_4a99_3521_ad90, // 145_p
    0x2bb3_1cc4_d70c_46e1, // 150_p
    0xc1fa_dc3c_1ab8_fe22, // 00r_p
    0x24e3_aa74_c4fd_8879, // 00_p
    0x43c2_5160_58d7_f84e, // 15_p
    0x72cf_ac7b_7fa7_7c1b, // 15r_p
    0xa58e_90ab_6506_c917, // 17_p
    0x941e_7c0a_b506_b233, // 17r_p
];
/// The ones of [`PATCHED`] whose lights start at cb0[7]: BASIC and toon.
const BASIC: [u64; 6] = [0xc1fa_dc3c_1ab8_fe22, 0x24e3_aa74_c4fd_8879, 0x43c2_5160_58d7_f84e, 0x72cf_ac7b_7fa7_7c1b, 0xa58e_90ab_6506_c917, 0x941e_7c0a_b506_b233];
/// The texture slot the mask is read at, free in every lit model shader.
const SLOT: u32 = 8;
/// Their pixel cb0: the light count, a float, and the lights, from cb0[10]
/// in 3MAT and cb0[7] in BASIC.
const COUNT: usize = 0x1c;
const LIST: usize = 0xa0;
/// 3MAT's `rimcolor` in its pixel cb0: a colour and an exponent.
const RIM: usize = 0x60;
const BASIC_LIST: usize = 0x70;
const MAX_LIGHTS: usize = 64;
/// The bytes of a pixel shader cb0 copy the draws read: to the end of the
/// longest light list.
const PS_READ: usize = LIST + MAX_LIGHTS * 32;
/// The radius from which a light counts as a fill, left untraced in every
/// mode but traced (1): the designers' broad lights that light caves
/// through their walls.
const FILL_RADIUS: f32 = 50.0;
/// Pixels per texel of the first trace and of the foliage's mask, each way;
/// the mask the others read has a texel per pixel.
const TRACE_SCALE: u32 = 2;
/// The mask's slots of four bits; the last, read by the lights traced in
/// none, holds 15 (all the light), or 0 in the debug mode (3).
const SLOTS: usize = 16;
/// The slot the sun is traced in while [`sun`] holds, the flag that tells
/// the shader so, and how far away it stands (`SUN_FAR` in `point.comp`).
const SUN_SLOT: u32 = 14;
const SUN_FLAG: u32 = 1 << 15;
const SUN_FAR: f32 = 1.0e4;
/// The lowest slot of the filter's pipeline that carries only the last
/// three, the sun's and the two below it (three lights' without the sun):
/// the slots are given from the top down, so it serves a pass with no more
/// lights in slots, such as a camp's fire and warp crystal. The filter
/// loops over the slots it carries, a count the driver compiles it for.
const FEW: u32 = 12;
/// The lights' radius, from which each slot's penumbra is spread; the mask
/// filter's gaussian deviation in metres on the surface's plane, its least
/// deviation in pixels, and the deviation in pixels a hard edge already
/// shows, taken off in quadrature; and the deviation in pixels, on both axes
/// of the target, below which a pixel of a block among blocks whose sun
/// bits differ is traced again on its own (2.5 pixels traces the sun's
/// grass-blade shadows on the sunlit slope of mp1131 per pixel: in a pan of
/// half a pixel a frame their edges change 4.37 levels against 4.34 at 3
/// pixels, and at the Nameless Coast camp at night the pass takes 0.05 ms
/// less). The filter serves the edges whose penumbra is under a traced
/// texel, such as where a caster meets the surface: without it the shadow
/// of the Nameless Coast camp's grass cards on its boulder shows the
/// texels' two-pixel blocks (15886 pixels off by more than 8 levels at
/// 7680 x 2160).
///
/// 8 mm gives the hard shadow edges of Castaway Village at night, about
/// 7.5 m off, about the width a two-pixel gaussian on half-resolution
/// texels gives them. Edges traced at every pixel without filter measure
/// 1.96 pixels for 10-90 % there, the width of a gaussian of 0.77 pixels;
/// none is taken off, so a hard edge is no narrower than 8 mm on the
/// surface.
const LIGHT_SIZE: f32 = 0.05;
const SOFT: f32 = 0.008;
const FLOOR: f32 = 0.5;
const GRID: f32 = 0.0;
const REFINE_BELOW: f32 = 2.5;
/// How far from a light nothing blocks it, how near its probe must meet a
/// static mesh for that mesh to be the light's body, which never blocks it,
/// and how far from a facet turned from the light nothing blocks it. The
/// game sets a light a little off the glowing mesh it stands for: in
/// Waterfall Grotto (mp7471) one sits 0.42 m behind a translucent crystal,
/// which its probe meets with 27 front faces, and a warp crystal's light at
/// the Nameless Coast camp (mp1105t2) 0.43 m from its crystal; rays from
/// the ground round a warp crystal meet it more than 1 m from the light.
/// The corridor lights of mp6522m meet their walls at 2.04 m and the camp's
/// campfire its nearest mesh at 1.9 to 2.0 m, beyond it.
const LIGHT_REACH: f32 = 1.0;
/// How far from a leaf no leaf blocks it: the game lays the cards of a
/// plant or a thatch a few centimetres apart, of one mesh or several, and
/// lights each whole. At the Nameless Coast camp a card of the tent's ridge
/// garland lies 2.5 to 3 cm over the cap of a pole of the tent's other
/// mesh. Farther leaves shade it as other meshes do, its own mesh's
/// included: the tent's two back poles, part of its mesh, lie in its
/// shadow from the campfire (mean R 20 and 24 against 35 and 39 with its
/// own mesh never blocking, 79 and 71 in the game's picture), and a strip
/// of its leaf panel lies in the shadow of its own mesh 26 to 31 cm before
/// it.
const LEAF_REACH: f32 = 0.25;
/// The least share of a light at a point, `pow(1 - d / r, exponent)` times
/// its strongest colour, that is traced there, in steps of the target's
/// 8-bit colour; from it to twice it, a part of the texels that grows with
/// the share traces it, so a shadow fades in where its light grows strong
/// enough to show instead of stopping at an edge.
const LEAST_SHARE: f32 = 3.0 / 255.0;
/// `point.comp`'s flag for the grid's records to be written. Its others,
/// bit 9 (only the eye's rays are traced), bit 10 (every ray finds its
/// nearest blocker), bit 11 (each pixel refined casts its own eye ray),
/// bit 12 (each 2 x 2 block casts its own eye ray), bit 13 (no leaf's own
/// surface is traced), bit 14 (the leaves are filtered and passed as the
/// other surfaces) and bit 16 (only a pixel whose blocks toward it differ
/// traces the sun again), the harness sets through its sixth tuning value.
#[cfg(feature = "autotest")]
const RECORDS_FLAG: u32 = 1 << 8;
/// The harness's flag (bit 17 of the sixth tuning value) that keeps every
/// slot's pipelines with the sun alone or with only the last slots in use,
/// to set them side by side in one boot.
const ALL_SLOTS: u32 = 1 << 17;
/// The harness's flag (bit 18 of the sixth tuning value) that traces the
/// leaves' own surfaces with no point light in a slot, to set both side by
/// side in one boot.
const LEAVES: u32 = 1 << 18;
/// The harness's flag (bit 19 of the sixth tuning value) that patches a draw
/// none of whose lights takes a slot, to set both side by side in one boot.
const PATCH_ALL: u32 = 1 << 19;
/// The harness's flag (bit 20 of the sixth tuning value) that traces no sun
/// before the frame's first receiver gives its inputs.
const TWO_PASSES: u32 = 1 << 20;
/// The harness's flag (bit 21 of the sixth tuning value) that has the
/// foliage read its texel of its mask, not bilinear among the four round it.
const NEAREST: u32 = 1 << 21;
/// `point.comp`'s flag for TRACE to cast the eye's ray for every texel.
const EYE_TEXELS: u32 = 1 << 12;
/// The tallest target that sets `EYE_TEXELS`. The four samples a texel's
/// plane is taken from stand 4 pixels apart, so a static object 2 or 3
/// pixels wide (a rail, a pole, a rope) can lie between two columns of
/// them, and its texels then hold the surface behind it; a texel's own ray
/// meets whatever covers its centre. That width is a far smaller object at
/// 2160 lines than at 1080, and the rays the planes save grow with the
/// target's area, so the lower targets give them up.
const EYE_TEXELS_BELOW: u32 = 1440;
/// The harness's flags (bits 2 and 3 of the sixth tuning value) that cast
/// every ray again whatever the pass before found, and that give each of
/// the lights at one place its own slot, to set each beside the built-in
/// way in one boot.
const TRACE_ALL: u32 = 1 << 2;
const APART: u32 = 1 << 3;
/// `point.comp`'s flag for no leaf's own surface to be traced.
const NO_LEAVES: u32 = 1 << 13;
/// `point.comp`'s flag for REFINE to leave the foliage's mask unwritten,
/// set for a pass of the sun alone: only a patched foliage draw reads that
/// mask, and outside mode 3 and the harness's `PATCH_ALL` a draw is patched
/// only where one of its lights takes a slot, so it never holds the lights
/// of such a pass.
const NO_SOFT: u32 = 1 << 22;
/// `point.comp`'s flag for TRACE to keep what the pass before found open,
/// the bits above it holding the pass's turn; and how far from its place
/// in that pass a light may be found and still count as standing there:
/// room for the arithmetic that brings its place from the frame's view
/// space back to the world, and no more, since a shadow's edge moves by
/// its light's move times the receiver's distance past the blocker over
/// the blocker's from the light, many times the move for a blocker near
/// the light, and only a texel that cast its ray finds the edge. A light
/// that moves is traced in full.
const HELD: u32 = 1 << 23;
const STILL: f32 = 0.001;
/// `point.comp`'s flag for a scene that holds instances the one before it
/// did not, at which the kept rays are still cast.
const CAME: u32 = 1 << 26;
/// How far a foliage pixel may stand off the leaf or surface its texel of
/// the foliage's mask holds, along that one's normal, and still take its
/// mask whole, and over how much farther the game's light comes back to it.
///
/// It serves the foliage whose texel meets no solid leaf, such as the
/// instanced grass the scene does not hold, which reads the surface behind
/// it, metres back at a grazing view: within 0.3 m a blade shares its
/// ground's light, beyond it a plant standing over shadowed ground keeps
/// its own. With every foliage pixel reading the surface behind it (the
/// harness's flag 2), a flowering bush about 1 m tall beside the Nameless
/// Coast camp's tent, whose ground grass cards shadow from the campfire,
/// keeps mean RGB 56.7/59.1/44.0 of its 59.9/61.2/44.8 at 7680x2160.
const FOLIAGE_OFF: f32 = 0.3;
const FOLIAGE_RAMP: f32 = 0.3;
/// The cosine to a light down to which a facet turned from it is traced, 30
/// degrees past edge-on: a smoothed normal that leans less than that off
/// its facet faces away from the light beyond, where the game gives the
/// light no share and the bit changes nothing.
const TURNED: f32 = -0.5;
/// The harness's records: a grid of 16 x 9 samples, two words of header and
/// two per light for up to eight lights each, after the lights, what their
/// probes met and their slots.
const RECORDS: usize = 16 * 9;
const RECORD_WORDS: usize = 2 + 2 * 8;
const PROBED: usize = 16 + 2 * MAX_LIGHTS * 16;
const LIGHT_SLOTS: usize = PROBED + MAX_LIGHTS * 16;
const PIXELS: usize = LIGHT_SLOTS + MAX_LIGHTS * 4;
const POSED: usize = PIXELS + 16;
const SHADOW: usize = POSED + 16;
const BEFORE: usize = SHADOW + 80;
const LIGHTS_BYTES: usize = BEFORE + 64 + MAX_LIGHTS * 4;

/// For the test harness, as f32 bits, NaN keeping the built-in value: the
/// light size, the filter's deviation, the light reach, the turned facets'
/// cosine, the least share, flags (a number: bit 0 leaves the foliage the
/// game's, bit 1 traces no leaf's or character's own surface and leaves the
/// characters and the cut-out leaves the game's, bits 9 to 14 and 16 are
/// `point.comp`'s, 17 to 21 this file's (`ALL_SLOTS` to `NEAREST`), the
/// rest are ignored), the foliage's offset and ramp, the filter's least
/// deviation, the deviation below which edges are traced per pixel, a hard
/// edge's deviation and how far from a leaf no leaf blocks it, in place of
/// `LIGHT_SIZE`, `SOFT`, `LIGHT_REACH`, `TURNED`, `LEAST_SHARE`, none,
/// `FOLIAGE_OFF`, `FOLIAGE_RAMP`, `FLOOR`, `REFINE_BELOW`, `GRID` and
/// `LEAF_REACH`; whether the next mask pass logs its grid's records, and
/// the pixel they centre on plus one (0 spreads them over the target).
#[cfg(feature = "autotest")]
pub static TEST_TUNE: [AtomicU32; 12] = [const { AtomicU32::new(u32::MAX) }; 12];
#[cfg(feature = "autotest")]
pub static TEST_RECORDS: AtomicBool = AtomicBool::new(false);
#[cfg(feature = "autotest")]
pub static TEST_RECORDS_AT: [AtomicU32; 2] = [const { AtomicU32::new(0) }; 2];

/// The light size, the filter's deviation, the light reach, the turned
/// facets' cosine, the least share, the harness's flags, the foliage's
/// offset and ramp, the filter's least deviation, the deviation below which
/// edges are traced per pixel, a hard edge's deviation and how far from a
/// leaf no leaf blocks it.
fn tune() -> [f32; 12] {
    let built = [LIGHT_SIZE, SOFT, LIGHT_REACH, TURNED, LEAST_SHARE, 0.0, FOLIAGE_OFF, FOLIAGE_RAMP, FLOOR, REFINE_BELOW, GRID, LEAF_REACH];
    #[cfg(feature = "autotest")]
    return std::array::from_fn(|i| Some(f32::from_bits(TEST_TUNE[i].load(Relaxed))).filter(|v| !v.is_nan()).unwrap_or(built[i]));
    #[cfg(not(feature = "autotest"))]
    built
}

/// The modes: off; traced; traced with the fills left out; only the light
/// a ray finds blocked; every light whole (the patched shaders, drawing as the
/// game's). Numpad 3 steps through off, fills left out and the blocked
/// light; the others are the harness's.
pub(super) const OFF: u8 = 0;
const TRACED: u8 = 1;
const FILLS_UNTRACED: u8 = 2;
const BLOCKED_VIEW: u8 = 3;
#[cfg(feature = "dev-keys")]
const KEYED: [u8; 3] = [OFF, FILLS_UNTRACED, BLOCKED_VIEW];
const NAMES: [&str; 5] = ["off", "traced", "traced, fills untraced", "only the light the trace takes away", "every light whole"];

/// The mode, the config's, switched with Numpad 3 and by the harness.
pub static MODE: AtomicU8 = AtomicU8::new(OFF);

/// Sets the mode from the config's switch: traced with the fills left out,
/// or off.
pub(super) fn switch_on(points: bool) {
    MODE.store(if points { FILLS_UNTRACED } else { OFF }, Relaxed);
}

/// Whether the light mask is traced, for the point lights or the sun, so
/// the draws are captured and the constants copied: never without the draw
/// hooks that put the game's shader and t8 back.
pub fn on() -> bool {
    (MODE.load(Relaxed) != OFF || sun()) && super::shadow::installed()
}

/// Whether the sun is traced here: with the traced sun shadows on, whose
/// receivers read it.
pub(super) fn sun() -> bool {
    super::shadow::on()
}

/// Whether the last mask pass traced characters.
pub(super) fn posed() -> bool {
    MASKER.with(|m| m.try_borrow().ok().is_some_and(|m| m.as_ref().is_some_and(|m| m.groups[m.next ^ 1] != 0)))
}

/// Whether the characters the last mask pass traced hold a draw of `mesh`
/// with the world matrix `world`.
pub(super) fn holds(mesh: MeshKey, world: &[f32]) -> bool {
    MASKER.with(|m| m.try_borrow().ok().and_then(|m| m.as_ref().map(|m| m.posed[m.next ^ 1].skins.holds(mesh, world)))).unwrap_or(false)
}

/// For the test harness: the draw of `mesh` among the characters the last
/// mask pass traced whose world matrix is nearest `world`.
#[cfg(feature = "autotest")]
pub(super) fn nearest(mesh: MeshKey, world: &[f32]) -> Option<(f32, [f32; 3])> {
    MASKER.with(|m| m.try_borrow().ok().and_then(|m| m.as_ref().and_then(|m| m.posed[m.next ^ 1].skins.nearest(mesh, world))))
}

/// The mask's image and its DXVK surface, if this frame's mask for
/// `camera`, at Present count `presents`, holds the sun and covers a target
/// of `target` pixels; the mask may then trace again without the sun.
pub(super) fn sun_mask(presents: u32, camera: &[u32; 32], target: (u32, u32)) -> Option<(vk::ImageView, super::super::Lent)> {
    if !WINDOW.with(|w| w.borrow().sun && w.borrow().camera == Some((presents, *camera))) {
        return None;
    }
    let mask = MASKER.with(|m| m.try_borrow().ok()?.as_ref()?.mask.as_ref().filter(|mask| mask.size == target).map(|mask| (mask.image.view, mask.image.surface.lent())));
    WINDOW.with(|w| w.borrow_mut().sun_used |= mask.is_some());
    mask
}

/// A static sun receiver's shadow map, shadow matrix and shadow filter
/// value.
pub(super) type SunInputs = (ID3D11Texture2D, [f32; 16], f32);

/// The sun's shadow map the main pass's receivers read, and the shadow
/// matrix it is read by, as the frame's mask took them: in the frame whose
/// HBAO+ command runs, which [`after_main_pass`] has noted. None where that
/// main pass traced no mask, with the casters off, or the sun not traced.
pub(super) fn sun_map() -> Option<(ID3D11Texture2D, [f32; 16])> {
    WINDOW.with(|w| {
        let w = w.borrow();
        let (map, shadow, _) = w.sun_inputs.as_ref().filter(|_| sun() && w.camera.is_some_and(|c| Some(c.0) == w.opened))?;
        Some((map.clone(), *shadow))
    })
}

/// Switches the mode and the sun shadows off, after an error: with either
/// on, [`on`] holds and every draw would run the failed pass again.
pub(super) fn off() {
    MODE.store(OFF, Relaxed);
    super::shadow::off();
}

/// Per entry of the game's shader table: 0 not seen yet, 1 a vertex shader
/// [`copies_vertex`] holds, 2 one it does not.
static COPIED: [AtomicU8; 0x240] = [const { AtomicU8::new(0) }; 0x240];

/// Whether the vertex shader at `index` of renderer `r`'s table is one the
/// patched pixel shaders are drawn with, whose cb0 the record hook copies
/// (the sun's receivers, `23_vv` and `04_vv`, are copied anyway): the
/// grass's `45_vv` and `45r_vv` among them, and the skinned families'.
pub(super) unsafe fn copies_vertex(r: usize, index: i32) -> bool {
    let Some(seen) = usize::try_from(index).ok().and_then(|i| COPIED.get(i)) else { return false };
    match seen.load(Relaxed) {
        1 => return true,
        2 => return false,
        _ => {}
    }
    let name = unsafe { shader_name(r, index as usize) };
    let digits = name.iter().take_while(|c| c.is_ascii_digit()).count();
    let copied = SKINNED_FAMILIES.contains(&&name[..digits])
        || [&b"23r_vv.shd\0"[..], b"23ur_vv.shd\0", b"04r_vv.shd\0", b"04ur_vv.shd\0", b"45_vv.shd\0", b"45r_vv.shd\0"].iter().any(|n| name.starts_with(n));
    seen.store(if copied { 1 } else { 2 }, Relaxed);
    copied
}

/// FNV-1, 64-bit, from 0, as the shader hashes above are taken.
fn fnv(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0u64, |h, &b| h.wrapping_mul(0x0000_0100_0000_01b3) ^ u64::from(b))
}

/// The traced state between two HBAO+ commands.
#[derive(Default)]
struct Window {
    opened: Option<u32>,
    /// The Present count and camera the mask was traced for, and the light
    /// count and list it was traced with.
    camera: Option<(u32, [u32; 32])>,
    lights: Vec<u8>,
    /// Whether that mask holds the sun in `SUN_SLOT`, whether the sun's
    /// shadows took it from there, and the sun's inputs for that camera.
    sun: bool,
    sun_used: bool,
    sun_inputs: Option<SunInputs>,
    /// The inputs taken for the camera before any receiver gave its own,
    /// whether its first receiver has given them, and the last such
    /// receiver's inputs, dropped after a main pass that had none.
    guessed: Option<SunInputs>,
    checked: bool,
    last: Option<SunInputs>,
    target: Option<(usize, (u32, u32))>,
    swapped: u32,
    vanilla: u32,
    /// Patched draws the scene does not hold whole, left the game's.
    unheld: u32,
    /// The foliage's and the characters' draws drawn patched.
    foliage: u32,
    characters: u32,
    passes: u32,
    submit: Duration,
    logged: Option<Instant>,
}

/// The mask: D3D11 textures the patched shaders read, written through their
/// Vulkan images, a texel per pixel for the draws the scene holds whole and
/// one per traced texel for the foliage, and their views; the image the
/// trace writes its slots' bits, depths, slopes and normals to; the
/// per-pixel bits and depths the filter reads; the eye's samples; the
/// foliage's own surfaces' bits, depths and slopes per traced texel; and the
/// constant buffers of the lights' fields, for the draws the scene holds
/// whole and for the foliage.
struct Mask {
    image: Image,
    soft: Image,
    srvs: [ID3D11ShaderResourceView; 2],
    traced: Image,
    eyes: Image,
    /// Per traced texel, the sun's share of the shadow map.
    share: Image,
    /// The images one path alone reads, as [`PARTS`] lists them: whole
    /// while their group is, else a texel each, which the shader never
    /// reads; per group, whether it is whole and the Present count of the
    /// last pass that took it.
    parts: [Image; 8],
    whole: [bool; 4],
    taken: [u32; 4],
    fields: [ID3D11Buffer; 2],
    size: (u32, u32),
}

impl Mask {
    /// Every image of the mask, the parts last.
    fn images(&self) -> impl Iterator<Item = &Image> {
        [&self.image, &self.traced, &self.eyes, &self.soft, &self.share].into_iter().chain(&self.parts)
    }

    /// Frees the images' views and lets go of their textures, the views of
    /// those and the constant buffers; the GPU must be done with every pass
    /// that reads or writes them.
    unsafe fn destroy(self, d: &ash::Device) {
        for image in self.images() {
            unsafe { d.destroy_image_view(image.view, None) };
        }
    }
}

/// The images one path of the pass alone reads: per image its group (0
/// every slot's path, 1 its leaves', 2 the sun's alone, 3 its leaves'), its
/// binding in `point.comp`, its size (0 a texel per traced texel, 1 two
/// side by side, 2 a texel per pixel) and its formats. Every slot's: each
/// slot's occlusion spread along the rows and its deviation (`spread`),
/// each blocked slot's deviation, then each slot's visibility spread along
/// both axes and the part the pixels take, with the depth and the share
/// (`penumbra`), the per-pixel bits, depths and shares the filter reads
/// (`fine`), and the foliage's own surfaces' bits, depths, slopes and where
/// their rays were cast (`leafy`). The sun's alone: the same as its bytes, a
/// word per texel each, and `leafy` as two words.
const PARTS: [(usize, u32, u8, DXGI_FORMAT, vk::Format); 8] = [
    (0, 10, 1, DXGI_FORMAT_R32G32B32A32_UINT, vk::Format::R32G32B32A32_UINT),
    (0, 11, 0, DXGI_FORMAT_R32G32B32A32_UINT, vk::Format::R32G32B32A32_UINT),
    (0, 3, 2, DXGI_FORMAT_R32G32_UINT, vk::Format::R32G32_UINT),
    (1, 7, 0, DXGI_FORMAT_R32G32B32A32_UINT, vk::Format::R32G32B32A32_UINT),
    (2, 12, 0, DXGI_FORMAT_R32_UINT, vk::Format::R32_UINT),
    (2, 13, 0, DXGI_FORMAT_R32_UINT, vk::Format::R32_UINT),
    (2, 14, 2, DXGI_FORMAT_R32_UINT, vk::Format::R32_UINT),
    (3, 15, 0, DXGI_FORMAT_R32G32_UINT, vk::Format::R32G32_UINT),
];

/// How many frames a group of [`PARTS`] stays whole after the last pass
/// that took it: one frame's passes can take either path, and a light
/// crossing the edge of its reach switches between them, so freeing them at
/// once would make them again frame after frame, each time waiting for the
/// passes in flight.
const KEEP: u32 = 120;

/// Part `k` of [`PARTS`] for a target of `size`, whole or a texel.
fn part(d: &ash::Device, device: &ID3D11Device, k: usize, whole: bool, size: (u32, u32)) -> Res<Image> {
    let (_, _, shape, format, vk_format) = PARTS[k];
    let traced = (size.0.div_ceil(TRACE_SCALE), size.1.div_ceil(TRACE_SCALE));
    let (w, h) = match (whole, shape) {
        (false, _) => (1, 1),
        (true, 0) => traced,
        (true, 1) => (2 * traced.0, traced.1),
        _ => size,
    };
    Image::new(d, device, w, h, format, vk_format)
}

/// For the harness: the mask's images' size and which groups of [`PARTS`]
/// are whole.
#[cfg(feature = "autotest")]
fn log_mask(mask: &Mask) {
    use windows::Win32::Graphics::Direct3D11::D3D11_TEXTURE2D_DESC;

    let bytes = mask.images().map(|i| {
        let mut desc = D3D11_TEXTURE2D_DESC::default();
        unsafe { i.texture.GetDesc(&mut desc) };
        let texel = match desc.Format {
            DXGI_FORMAT_R32G32B32A32_UINT => 16,
            DXGI_FORMAT_R32G32_UINT => 8,
            _ => 4,
        };
        u64::from(desc.Width) * u64::from(desc.Height) * texel
    });
    log(&format!("rt: point mask images {:.1} MiB, whole {:?}", bytes.sum::<u64>() as f64 / f64::from(1 << 20), mask.whole));
}

/// The mask pass's objects, made once; two submissions' worth, used in
/// turn.
struct Masker {
    device: ash::Device,
    accel: ash::khr::acceleration_structure::Device,
    memory: vk::PhysicalDeviceMemoryProperties,
    /// Per slot, the characters its pass traces, as the frame draws them.
    posed: [Posed; 2],
    layout: vk::PipelineLayout,
    /// The trace, the probe, the filter, the refinement, the eye's samples
    /// and the spread along x and y, by `point.comp`'s `STAGE`: carrying
    /// every slot, the sun's alone, and every slot but for the filter's,
    /// which carries those from [`FEW`] up (`FIRST`).
    pipelines: [[vk::Pipeline; 7]; 3],
    /// The last pass that carried the lights' slots, whose answers the
    /// mask's images hold, and how many such passes there were.
    history: Option<History>,
    turn: u32,
    sets: [vk::DescriptorSet; 2],
    cmds: [vk::CommandBuffer; 2],
    fences: [vk::Fence; 2],
    in_flight: [bool; 2],
    /// Each slot's lights, host-visible.
    lights: [Buffer; 2],
    /// Per slot, the shadow map's view for the pass in flight and the map,
    /// held until it is done; the map's sampler.
    shadow_views: [Option<(vk::ImageView, ID3D11Texture2D)>; 2],
    sampler: vk::Sampler,
    next: usize,
    mask: Option<Mask>,
    /// `STAMPS` timestamps per slot, their valid bits, ms per tick, and the
    /// GPU time of the characters' build, the probe, the eye's samples, the
    /// trace, the spread, the refinement and the filter and the count of the
    /// passes since the last log line.
    stamps: vk::QueryPool,
    stamp_mask: u64,
    tick_ms: f64,
    gpu_ms: [f64; 7],
    timed: u32,
    /// The enclosed lights' bits the last settled pass's probe found.
    enclosed: u64,
    /// Per slot, whether its pass wrote the harness's records.
    #[cfg(feature = "autotest")]
    records: [bool; 2],
    /// Per slot, its pass's lights' count.
    count: [usize; 2],
    /// Per slot, the device address of its characters' groups, 0 for none.
    groups: [vk::DeviceAddress; 2],
    /// The last records pass's lights, what their probes met, their slots
    /// and its records, logged at the next HBAO+ command, where the scene
    /// can name the meshes.
    #[cfg(feature = "autotest")]
    taken: Option<Taken>,
}

/// A pass that carried the lights' slots: the world to its clip space, whose
/// w is the view depth; per light in a slot, the slot, its place in the
/// world and the distance from it within which its share was twice the
/// least traced or more, so that every texel there traced it; its Present
/// count; and the target's size, the mode and the tuning values its
/// answers depend on.
struct History {
    clip: [f64; 16],
    lights: Vec<(u32, [f64; 3], f32)>,
    presents: u32,
    key: [u32; 7],
}

/// A records pass's lights (eight floats each, in the scene's space), what
/// their probes met, their slots and the records' words.
#[cfg(feature = "autotest")]
struct Taken {
    lights: Vec<[f32; 8]>,
    probed: Vec<[u32; 4]>,
    slots: Vec<u32>,
    words: Vec<u32>,
}

/// The texels a work group of the spread takes along its axis
/// (`point.comp`'s `GROUP`).
const SPREAD_GROUP: u32 = 64;

/// Timestamps per mask pass: its start and the end of each of its seven parts.
const STAMPS: u32 = 8;

/// `Params` in `point.comp`.
#[repr(C)]
#[derive(Clone, Copy)]
struct Params {
    unproject: [f32; 16],
    eye: [f32; 4],
    info: [u32; 4],
    lights: [u32; 2],
    records: [u32; 2],
    tune: [f32; 4],
}

// SAFETY: 32 four-byte values in its 128 bytes.
unsafe impl gpu::Plain for Params {}
const _: () = assert!(size_of::<Params>() == 128);

// `point.comp` holds these under its own names: the sun's slot, which
// `shadow_encode.comp` reads as bits 24 to 27 of the mask's y; the slots;
// the spread's group; the records' grid and lights; the `Lights` arrays
// the offsets above are laid from; the flags set here; and the bits a
// character's and a leaf's surface take above every instance id. Each
// check is a const of its own: one const's evaluation may take only so
// many steps (`long_running_const_eval`), and `glsl_uint` walks the source
// a byte at a time, so the checks together would near that limit.
const POINT_COMP: &str = include_str!("../shaders/point.comp");
const _: () = assert!(glsl_uint(POINT_COMP, "SUN_SLOT = ") == SUN_SLOT && glsl_uint(include_str!("../shaders/shadow_encode.comp"), ".y >> ") == 4 * (SUN_SLOT - 8));
const _: () = assert!(glsl_uint(POINT_COMP, "SLOTS = ") as usize == SLOTS && glsl_uint(POINT_COMP, "GROUP = ") == SPREAD_GROUP);
const _: () = assert!(glsl_uint(POINT_COMP, "GRID_X = ") * glsl_uint(POINT_COMP, "GRID_Y = ") == RECORDS as u32 && 2 + 2 * glsl_uint(POINT_COMP, "RECORD_LIGHTS = ") == RECORD_WORDS as u32);
const _: () = assert!(glsl_uint(POINT_COMP, "vec4 light[") as usize == 2 * MAX_LIGHTS && glsl_uint(POINT_COMP, "uvec4 probed[") as usize == MAX_LIGHTS && 4 * glsl_uint(POINT_COMP, "uvec4 slots[") as usize == MAX_LIGHTS);
const _: () = assert!(1 << glsl_uint(POINT_COMP, "EYE_TEXELS = 1u << ") == EYE_TEXELS && 1 << glsl_uint(POINT_COMP, "NO_LEAVES = 1u << ") == NO_LEAVES && 1 << glsl_uint(POINT_COMP, "SUN = 1u << ") == SUN_FLAG);
const _: () = assert!(1 << glsl_uint(POINT_COMP, "NO_SOFT = 1u << ") == NO_SOFT && 1 << glsl_uint(POINT_COMP, "HELD = 1u << ") == HELD && 1 << glsl_uint(POINT_COMP, "CAME = 1u << ") == CAME);
const _: () = assert!(glsl_uint(POINT_COMP, "NEW_INSTANCES = ") == NEW_MASK as u32);
#[cfg(feature = "autotest")]
const _: () = assert!(1 << glsl_uint(POINT_COMP, "RECORDS = 1u << ") == RECORDS_FLAG);
const MOVERS: u32 = glsl_uint(POINT_COMP, "MOVERS = ");
const _: () = assert!(MAX_INSTANCES <= MOVERS && MOVERS + MAX_MOVERS as u32 <= glsl_uint(POINT_COMP, "CHARACTER = ") && MAX_INSTANCES <= glsl_uint(POINT_COMP, "LEAF = "));
// The sun's distance, and the `Lights` members after `slots`, whose sizes
// `POSED`, `SHADOW` and `LIGHTS_BYTES` add: `glsl_uint` stops the build
// where a key is missing.
const _: () = assert!(glsl_uint(POINT_COMP, "SUN_FAR = 1.0e") == 4 && SUN_FAR == 1.0e4);
const _: (u32, u32, u32, u32, u32) =
    (glsl_uint(POINT_COMP, "vec4 pixels;"), glsl_uint(POINT_COMP, "uvec4 posed;"), glsl_uint(POINT_COMP, "mat4 toShadow;"), glsl_uint(POINT_COMP, "vec4 sunMap;"), glsl_uint(POINT_COMP, "mat4 before;"));
const _: () = assert!(4 * glsl_uint(POINT_COMP, "vec4 within[") as usize == MAX_LIGHTS);

/// A pixel shader table entry's bytecode address and, if it is one of
/// [`PATCHED`], its patched copy and where its cb0's lights start.
type Seen = (usize, Option<(ID3D11PixelShader, usize)>);
/// The game's pixel shader, t8 view and cb2, put back after a draw.
type Bound = (Option<ID3D11PixelShader>, Option<ID3D11ShaderResourceView>, Option<ID3D11Buffer>);

// The main thread's; never dropped, as at exit the D3D11 objects may
// outlive DXVK's device.
thread_local! {
    static WINDOW: ManuallyDrop<RefCell<Window>> = ManuallyDrop::new(RefCell::new(Window::default()));
    static MASKER: ManuallyDrop<RefCell<Option<Masker>>> = const { ManuallyDrop::new(RefCell::new(None)) };
    /// Per pixel shader table entry: the bytecode address it was seen with
    /// and its patched copy, if it is one of [`PATCHED`].
    static SHADERS: ManuallyDrop<RefCell<HashMap<i32, Seen>>> = ManuallyDrop::new(RefCell::new(HashMap::new()));
    /// The game's pixel shader and t8 view, put back after the draw.
    static PENDING: ManuallyDrop<RefCell<Option<Bound>>> = const { ManuallyDrop::new(RefCell::new(None)) };
    /// The shadow pass's skinned draws, for the passes of the frame whose
    /// Present count they hold.
    static CASTERS: ManuallyDrop<RefCell<(u32, Vec<Draw>)>> = const { ManuallyDrop::new(RefCell::new((0, Vec::new()))) };
}

thread_local! {
    /// The poses the shadow pass drew the scene's movers at in the frame of
    /// the Present count.
    static RIGID: RefCell<(u32, Vec<Instance>)> = const { RefCell::new((0, Vec::new())) };
}

/// Keeps `pose`, where renderer `r`'s shadow pass draws one of the scene's
/// movers, for the passes of its frame.
pub(super) fn cast_rigid(r: usize, pose: Instance) {
    let presents = unsafe { read::<u32>(r + PRESENTS) };
    RIGID.with(|c| {
        let (at, now) = &mut *c.borrow_mut();
        if *at != presents {
            now.clear();
            *at = presents;
        }
        now.push(pose);
    });
}

/// Keeps `draw`, a skinned draw of renderer `r`'s shadow pass, for the
/// passes of its frame, which trace the characters for the point lights and
/// the sun.
pub(super) fn cast(r: usize, draw: Draw) {
    let presents = unsafe { read::<u32>(r + PRESENTS) };
    CASTERS.with(|c| {
        let (at, draws) = &mut *c.borrow_mut();
        if *at != presents {
            draws.clear();
            *at = presents;
        }
        draws.push(draw);
    });
}

/// The shadow pass's skinned draws of the frame of Present count
/// `presents`.
fn casters(presents: u32) -> Vec<Draw> {
    CASTERS.with(|c| {
        let (at, draws) = &*c.borrow();
        if *at == presents { draws.clone() } else { Vec::new() }
    })
}

/// While nothing is traced or the pass is off, lets go of the shadow pass's
/// draws, and of the characters each slot's last pass traced once that pass
/// is done: both hold the game's buffers.
pub(super) fn release_characters() {
    CASTERS.with(|c| c.borrow_mut().1.clear());
    MASKER.with(|m| {
        let Ok(mut m) = m.try_borrow_mut() else { return };
        let Some(masker) = m.as_mut() else { return };
        for i in 0..masker.posed.len() {
            if masker.settle(i).is_ok() {
                masker.posed[i].skins.release();
            }
        }
    });
}

/// The characters as a slot's pass traces them: the shadow pass's skinned
/// draws, skinned into a bottom level of their own, and a top level holding
/// it and the movers, built from the `count` instances in `instance`. They are rebuilt once the
/// slot's pass that binds them is done.
struct Posed {
    skins: Skins,
    tlas: TopLevel,
    instance: Buffer,
    count: u32,
    /// The box that holds their triangles, which their skinning widens from
    /// the movers' `least`: its least and its greatest corner, four words
    /// each, in device memory.
    bounds: Buffer,
    least: [[i32; 4]; 2],
}

impl Posed {
    fn new(d: &ash::Device, accel: &ash::khr::acceleration_structure::Device, memory: &vk::PhysicalDeviceMemoryProperties) -> Res<Self> {
        let mut skins = Skins::new(d, "shadow pass")?;
        let tlas = TopLevel::new(d, accel, memory, 1 + MAX_MOVERS as u32, "create the characters' top level")?;
        let instance = Buffer::new(d, memory, 64 * (1 + MAX_MOVERS as u64), vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR, true)?;
        let bounds = Buffer::new(d, memory, 32, vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST, false)?;
        skins.bounds = bounds.address;
        Ok(Posed { skins, tlas, instance, count: 1, bounds, least: [[i32::MAX; 4], [i32::MIN; 4]] })
    }

    /// Lays out `casters`, seen with `view`, and the `movers`, as
    /// [`super::tracer::Tracer::moved`] gives them, for the slot's next pass:
    /// the device address of the casters' groups, 0 with nothing to trace.
    /// Without casters the movers are traced alone, under an address no ray
    /// reads a group from, but not where the scene's skinned instance has to
    /// stand in for the characters, as `stand_in` says.
    #[expect(clippy::too_many_arguments)]
    fn prepare(&mut self, d: &ash::Device, accel: &ash::khr::acceleration_structure::Device, memory: &vk::PhysicalDeviceMemoryProperties, casters: Vec<Draw>, movers: &[(vk::AccelerationStructureInstanceKHR, [f32; 6])], stand_in: bool, view: &[f32; 16]) -> Res<vk::DeviceAddress> {
        // Only the slot's own pass traces them, and the caller waited for it.
        let address = self.skins.prepare(d, accel, memory, casters, view, &|| Ok(()))?;
        if address.is_none() && (stand_in || movers.is_empty()) {
            return Ok(0);
        }
        let out = self.instance.mapped as *mut vk::AccelerationStructureInstanceKHR;
        self.count = 0;
        if let Some(address) = address {
            unsafe { out.write(skin::instance(address)) };
            self.count = 1;
        }
        self.least = [[i32::MAX; 4], [i32::MIN; 4]];
        for (k, &(mut instance, bounds)) in movers.iter().take(MAX_MOVERS).enumerate() {
            instance.instance_custom_index_and_mask = vk::Packed24_8::new(MOVERS + k as u32, SKINNED_MASK);
            unsafe { out.add(self.count as usize).write(instance) };
            self.count += 1;
            for axis in 0..3 {
                let row = &instance.transform.matrix[4 * axis..];
                let [low, high] = [f32::min as fn(f32, f32) -> f32, f32::max].map(|end| {
                    let at: f32 = row[3] + (0..3).map(|i| end(row[i] * bounds[i], row[i] * bounds[i + 3])).sum::<f32>();
                    let bits = at.to_bits() as i32;
                    bits ^ (bits >> 31) & i32::MAX
                });
                self.least[0][axis] = self.least[0][axis].min(low);
                self.least[1][axis] = self.least[1][axis].max(high);
            }
        }
        Ok(if address.is_some() { self.skins.groups() } else { self.bounds.address })
    }

    /// Frees them; the GPU must be done with them.
    unsafe fn destroy(self, d: &ash::Device, accel: &ash::khr::acceleration_structure::Device) {
        unsafe {
            self.skins.destroy(d, accel);
            self.tlas.destroy(d, accel);
            self.instance.destroy(d);
            self.bounds.destroy(d);
        }
    }
}

impl Masker {
    // shortcut: objects made before a failing step are not freed, a one-off leak when the pass cannot start.
    fn new(d: &ash::Device, accel: &ash::khr::acceleration_structure::Device, memory: &vk::PhysicalDeviceMemoryProperties, vk_: &Interop) -> Res<Self> {
        use vk::DescriptorType as T;
        let stage = vk::ShaderStageFlags::COMPUTE;
        let binding = |binding, ty| vk::DescriptorSetLayoutBinding::default().binding(binding).descriptor_type(ty).descriptor_count(1).stage_flags(stage);
        let bindings = [
            binding(0, T::ACCELERATION_STRUCTURE_KHR),
            binding(1, T::STORAGE_IMAGE),
            binding(2, T::STORAGE_IMAGE),
            binding(3, T::STORAGE_IMAGE),
            binding(4, T::STORAGE_IMAGE),
            binding(5, T::STORAGE_IMAGE),
            binding(6, T::ACCELERATION_STRUCTURE_KHR),
            binding(7, T::STORAGE_IMAGE),
            binding(8, T::STORAGE_IMAGE),
            binding(9, T::COMBINED_IMAGE_SAMPLER),
            binding(10, T::STORAGE_IMAGE),
            binding(11, T::STORAGE_IMAGE),
            binding(12, T::STORAGE_IMAGE),
            binding(13, T::STORAGE_IMAGE),
            binding(14, T::STORAGE_IMAGE),
            binding(15, T::STORAGE_IMAGE),
        ];
        let set_layout = unsafe { d.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings), None) }
            .map_err(err("point descriptor set layout"))?;
        let sizes = [(T::ACCELERATION_STRUCTURE_KHR, 4), (T::STORAGE_IMAGE, 26), (T::COMBINED_IMAGE_SAMPLER, 2)]
            .map(|(ty, descriptor_count)| vk::DescriptorPoolSize { ty, descriptor_count });
        let pool = unsafe { d.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(2).pool_sizes(&sizes), None) }
            .map_err(err("point descriptor pool"))?;
        let sets = unsafe { d.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&[set_layout; 2])) }
            .map_err(err("point descriptor set"))?;
        let push = [vk::PushConstantRange { stage_flags: stage, offset: 0, size: size_of::<Params>() as u32 }];
        let layout = unsafe { d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&[set_layout]).push_constant_ranges(&push), None) }
            .map_err(err("point pipeline layout"))?;
        let instance = vk_.load_instance();
        let device = unsafe { instance.get_physical_device_properties(vk_.physical_device) };
        const NVIDIA: u32 = 0x10de;
        // The sun's spreads run in rows and columns of 64, the rest in 8 x 8.
        let pipeline = |stage: usize, first: u32| {
            let entries = [0, 1, 2, 3, 4].map(|id| vk::SpecializationMapEntry { constant_id: id, offset: id * 4, size: 4 });
            let group: [u32; 2] = match stage {
                5 => [SPREAD_GROUP, 1],
                6 => [1, SPREAD_GROUP],
                _ => [8, 8],
            };
            let data = [(stage as u32).to_le_bytes(), TRACE_SCALE.to_le_bytes(), group[0].to_le_bytes(), group[1].to_le_bytes(), first.to_le_bytes()].concat();
            let code = if device.vendor_id == NVIDIA { ALL_STAGES } else { STAGES[stage] };
            compute_pipeline(d, layout, code, Some(&vk::SpecializationInfo::default().map_entries(&entries).data(&data)), "point pipeline")
        };
        // A creation that takes seconds is a compile, one that takes
        // milliseconds a load from the driver's cache. Neither tells how fast
        // the pipelines run: see [`ALL_STAGES`].
        let started = Instant::now();
        // A thread each: the game waits for the slowest instead of their sum.
        let pipeline = &pipeline;
        let (made, few) = std::thread::scope(|s| {
            let sets = [0, SUN_SLOT].map(|first| std::array::from_fn::<_, 7, _>(|stage| s.spawn(move || pipeline(stage, first))));
            let few = s.spawn(move || pipeline(2, FEW));
            (sets.map(|threads| threads.map(|t| t.join().unwrap())), few.join().unwrap())
        });
        let mut pipelines = [[vk::Pipeline::null(); 7]; 3];
        for (pipeline, made) in pipelines.as_flattened_mut().iter_mut().zip(made.into_iter().flatten()) {
            *pipeline = made?;
        }
        // Of the stages the filter gains most from carrying few slots, and
        // with the spreads and the refinement compiled so too the driver
        // holds 32 MiB more of the GPU's memory in most runs.
        pipelines[2] = pipelines[0];
        pipelines[2][2] = few?;
        log(&format!("rt: point pipelines made in {} ms", started.elapsed().as_millis()));
        let command_pool = unsafe {
            d.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(vk_.queue_family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER), None)
        }
        .map_err(err("point command pool"))?;
        let cmds = unsafe { d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(command_pool).command_buffer_count(2)) }
            .map_err(err("point command buffer"))?;
        let fence = || unsafe { d.create_fence(&vk::FenceCreateInfo::default(), None) }.map_err(err("point fence"));
        let buffer = || Buffer::new(d, memory, (LIGHTS_BYTES + RECORDS * RECORD_WORDS * 16) as u64, vk::BufferUsageFlags::STORAGE_BUFFER, true);
        let stamps = unsafe { d.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(2 * STAMPS), None) }
            .map_err(err("point timestamps"))?;
        let tick_ms = f64::from(device.limits.timestamp_period) / 1e6;
        let families = unsafe { instance.get_physical_device_queue_family_properties(vk_.physical_device) };
        let bits = families.get(vk_.queue_family as usize).map_or(0, |f| f.timestamp_valid_bits);
        let clamp = vk::SamplerAddressMode::CLAMP_TO_EDGE;
        let sampler = unsafe { d.create_sampler(&vk::SamplerCreateInfo::default().address_mode_u(clamp).address_mode_v(clamp), None) }
            .map_err(err("point sampler"))?;
        Ok(Masker {
            device: d.clone(),
            accel: accel.clone(),
            memory: *memory,
            posed: [Posed::new(d, accel, memory)?, Posed::new(d, accel, memory)?],
            layout,
            pipelines,
            history: None,
            turn: 0,
            sets: [sets[0], sets[1]],
            cmds: [cmds[0], cmds[1]],
            fences: [fence()?, fence()?],
            in_flight: [false; 2],
            lights: [buffer()?, buffer()?],
            shadow_views: [None, None],
            sampler,
            next: 0,
            mask: None,
            stamps,
            stamp_mask: u64::MAX.checked_shr(64u32.saturating_sub(bits)).unwrap_or(0),
            tick_ms,
            gpu_ms: [0.0; 7],
            timed: 0,
            enclosed: 0,
            #[cfg(feature = "autotest")]
            records: [false; 2],
            count: [0; 2],
            groups: [0; 2],
            #[cfg(feature = "autotest")]
            taken: None,
        })
    }

    /// Waits for slot `i`'s pass, if any, and takes its GPU time and the
    /// enclosed lights its probe found.
    fn settle(&mut self, i: usize) -> Res<()> {
        if !self.in_flight[i] {
            return Ok(());
        }
        let d = &self.device;
        wait(d, self.fences[i], "point wait")?;
        if let Some((view, _map)) = self.shadow_views[i].take() {
            unsafe { d.destroy_image_view(view, None) };
        }
        unsafe { d.reset_fences(&[self.fences[i]]) }.map_err(err("point reset fence"))?;
        self.in_flight[i] = false;
        let mut ticks = [0u64; STAMPS as usize];
        if unsafe { d.get_query_pool_results(self.stamps, STAMPS * i as u32, &mut ticks, vk::QueryResultFlags::TYPE_64) }.is_ok() {
            for (stage, ms) in self.gpu_ms.iter_mut().enumerate() {
                *ms += (ticks[stage + 1].wrapping_sub(ticks[stage]) & self.stamp_mask) as f64 * self.tick_ms;
            }
            self.timed += 1;
        }
        self.enclosed = unsafe { read::<u64>(self.lights[i].mapped) };
        #[cfg(feature = "autotest")]
        if std::mem::take(&mut self.records[i]) {
            let (at, n) = (self.lights[i].mapped, self.count[i]);
            // SAFETY: the buffer holds the lights, what each light's probe met, their slots and the records, and the pass is done.
            self.taken = Some(unsafe {
                Taken {
                    lights: std::slice::from_raw_parts((at + 16) as *const [f32; 8], n).to_vec(),
                    probed: std::slice::from_raw_parts((at + PROBED) as *const [u32; 4], n).to_vec(),
                    slots: std::slice::from_raw_parts((at + LIGHT_SLOTS) as *const u32, n).to_vec(),
                    words: std::slice::from_raw_parts((at + LIGHTS_BYTES) as *const u32, RECORDS * RECORD_WORDS * 4).to_vec(),
                }
            });
        }
        Ok(())
    }

    /// The masks for a target of `target`'s size, a texel per pixel and the
    /// foliage's a texel per `TRACE_SCALE` x `TRACE_SCALE` pixels, the image
    /// traced into, as the foliage's, and the eye's samples, one per two
    /// traced texels each way, made again when it changes; the fields'
    /// constant buffers; and the groups of [`PARTS`] the pass at Present
    /// count `presents` takes (`want`) made whole, and those no pass took for
    /// [`KEEP`] frames made a texel.
    fn ensure_mask(&mut self, device: &ID3D11Device, target: (u32, u32), want: [bool; 4], presents: u32) -> Res<()> {
        if let Some(mask) = self.mask.as_mut().filter(|m| m.size == target) {
            for g in 0..4 {
                if want[g] {
                    mask.taken[g] = presents;
                }
            }
            let change: [bool; 4] = std::array::from_fn(|g| if mask.whole[g] { presents.wrapping_sub(mask.taken[g]) > KEEP } else { want[g] });
            if !change.contains(&true) {
                return Ok(());
            }
            // DXVK does not see the passes, so they must be done before an image goes.
            self.settle(0)?;
            self.settle(1)?;
            self.history = None;
            let mask = self.mask.as_mut().unwrap();
            // All made before any goes, so an error leaves the images and `whole` in step.
            let mut made = Vec::new();
            for k in (0..PARTS.len()).filter(|&k| change[PARTS[k].0]) {
                match part(&self.device, device, k, !mask.whole[PARTS[k].0], target) {
                    Ok(new) => made.push((k, new)),
                    Err(e) => {
                        for (_, new) in made {
                            unsafe { self.device.destroy_image_view(new.view, None) };
                        }
                        return Err(e);
                    }
                }
            }
            for (k, new) in made {
                let old = std::mem::replace(&mut mask.parts[k], new);
                unsafe { self.device.destroy_image_view(old.view, None) };
            }
            for g in 0..4 {
                mask.whole[g] ^= change[g];
            }
            #[cfg(feature = "autotest")]
            log_mask(mask);
            return Ok(());
        }
        // DXVK does not see the passes, so they must be done before the mask goes:
        // its own, and the traced sun shadows', which read it with the sun on.
        self.settle(0)?;
        self.settle(1)?;
        super::shadow::settle_all()?;
        self.history = None;
        if let Some(old) = self.mask.take() {
            unsafe { old.destroy(&self.device) };
        }
        // Each view made, with its texture, so that a later step's error frees
        // the views before the textures go.
        let mut made = Vec::new();
        let built = (|| -> Res<Mask> {
            let mut keep = |image: Res<Image>| image.inspect(|i| made.push((i.view, i.texture.clone())));
            let image = keep(Image::new(&self.device, device, target.0, target.1, DXGI_FORMAT_R32G32_UINT, vk::Format::R32G32_UINT))?;
            let (w, h) = (target.0.div_ceil(TRACE_SCALE), target.1.div_ceil(TRACE_SCALE));
            let traced = keep(Image::new(&self.device, device, w, h, DXGI_FORMAT_R32G32B32A32_UINT, vk::Format::R32G32B32A32_UINT))?;
            let soft = keep(Image::new(&self.device, device, w, h, DXGI_FORMAT_R32G32B32A32_UINT, vk::Format::R32G32B32A32_UINT))?;
            let share = keep(Image::new(&self.device, device, w, h, DXGI_FORMAT_R32_FLOAT, vk::Format::R32_SFLOAT))?;
            let eyes = keep(Image::new(&self.device, device, w.div_ceil(2), h.div_ceil(2), DXGI_FORMAT_R32G32B32A32_UINT, vk::Format::R32G32B32A32_UINT))?;
            let mut parts = Vec::with_capacity(PARTS.len());
            for k in 0..PARTS.len() {
                parts.push(keep(part(&self.device, device, k, want[PARTS[k].0], target))?);
            }
            let parts: [Image; 8] = parts.try_into().map_err(|_| "point mask parts".to_string())?;
            let view = |texture| {
                let mut srv = None;
                unsafe { device.CreateShaderResourceView(texture, None, Some(&mut srv)) }.map_err(|e| format!("CreateShaderResourceView: {e}"))?;
                srv.ok_or_else(|| "CreateShaderResourceView gave no view".to_string())
            };
            let srvs = [view(&image.texture)?, view(&soft.texture)?];
            let desc = D3D11_BUFFER_DESC {
                ByteWidth: (MAX_LIGHTS * 16) as u32,
                Usage: D3D11_USAGE_DYNAMIC,
                BindFlags: D3D11_BIND_CONSTANT_BUFFER.0 as u32,
                CPUAccessFlags: D3D11_CPU_ACCESS_WRITE.0 as u32,
                ..Default::default()
            };
            let buffer = || {
                let mut fields = None;
                unsafe { device.CreateBuffer(&desc, None, Some(&mut fields)) }.map_err(|e| format!("CreateBuffer: {e}"))?;
                fields.ok_or_else(|| "CreateBuffer gave no buffer".to_string())
            };
            let fields = [buffer()?, buffer()?];
            Ok(Mask { image, soft, srvs, traced, eyes, share, parts, whole: want, taken: [presents; 4], fields, size: target })
        })();
        let mask = built.inspect_err(|_| {
            for &(view, _) in &made {
                unsafe { self.device.destroy_image_view(view, None) };
            }
        })?;
        log(&format!("rt: point light mask {}x{}", target.0, target.1));
        #[cfg(feature = "autotest")]
        log_mask(&mask);
        self.mask = Some(mask);
        Ok(())
    }

    /// Takes `now`, the pass about to run, as the history, and gives what
    /// that pass keeps of the one before, if that was this frame's or the
    /// last one's with `now`'s settings: the scene's space (`from_scene` to
    /// the world) to its clip space, and per light of `lights` (in the
    /// scene's space, with their `slots`) the distance within which every
    /// texel traced it then, less how far it has moved since, 0 where its
    /// slot held no light within [`STILL`] of it.
    fn keep(&mut self, now: History, lights: &[[f32; 8]], slots: &[u32; MAX_LIGHTS], from_scene: &[f64; 16]) -> Option<([f32; 16], [f32; MAX_LIGHTS])> {
        let before = self.history.replace(now)?;
        let now = self.history.as_ref()?;
        if before.key != now.key || now.presents.wrapping_sub(before.presents) > 1 {
            return None;
        }
        let mut within = [0.0; MAX_LIGHTS];
        for (i, (l, &slot)) in lights.iter().zip(slots).enumerate().take(MAX_LIGHTS) {
            let at = transform([l[0], l[1], l[2]].map(f64::from), from_scene);
            if let Some((_, was, traced)) = before.lights.iter().find(|(s, _, _)| *s == slot) {
                let moved = (0..3).map(|k| (at[k] - was[k]).powi(2)).sum::<f64>().sqrt() as f32;
                if moved <= STILL {
                    within[i] = traced - moved;
                }
            }
        }
        Some((multiply(from_scene, &before.clip).map(|x| x as f32), within))
    }

    /// Traces the mask by `params` with the first [`MAX_LIGHTS`] of `lights`
    /// (eight floats each, in the scene's space), their `slots`, the
    /// filter's `pixels` and how far from a leaf no leaf blocks it (the
    /// fourth of `pixels`), and the shadow pass's skinned draws `casters`
    /// skinned into the scene's space, the view space of `view`, in a
    /// submission of its own, after DXVK's work so far, with the `movers`
    /// beside them, `stand_in` whether `scene` holds a skinned instance;
    /// with the sun,
    /// reading its shadow map `sun.0` by the scene's space to the map's
    /// (`sun.1`) and the map's filter value and character lift (`sun.2`); by
    /// the pipelines of `family`: 0 every slot's, 1 the sun's alone, where
    /// no other light has a slot, 2 every slot's but for the filter of those
    /// from [`FEW`] up; keeping of the pass before what `before` holds, as
    /// [`Masker::keep`] gives it.
    /// Returns the CPU time of the flush and the submit.
    #[expect(clippy::too_many_arguments)]
    fn pass(
        &mut self,
        vk_: &Interop,
        mut params: Params,
        lights: &[[f32; 8]],
        slots: &[u32; MAX_LIGHTS],
        pixels: [f32; 4],
        scene: vk::AccelerationStructureKHR,
        view: &[f32; 16],
        casters: Vec<Draw>,
        movers: &[(vk::AccelerationStructureInstanceKHR, [f32; 6])],
        stand_in: bool,
        sun: Option<(&ID3D11Texture2D, [f32; 16], [f32; 4])>,
        family: usize,
        before: Option<([f32; 16], [f32; MAX_LIGHTS])>,
    ) -> Res<Duration> {
        let i = self.next;
        self.next ^= 1;
        self.settle(i)?;
        let groups = self.posed[i].prepare(&self.device, &self.accel, &self.memory, casters, movers, stand_in, view)?;
        self.groups[i] = self.posed[i].skins.groups();
        let buffer = &self.lights[i];
        let n = lights.len().min(MAX_LIGHTS);
        // SAFETY: the buffer's lights take bytes 16 to `PROBED`, room for `MAX_LIGHTS`, and slot `i`'s pass is done.
        unsafe {
            std::ptr::write_bytes(buffer.mapped as *mut u8, 0, 16);
            std::ptr::copy_nonoverlapping(lights.as_ptr() as *const u8, (buffer.mapped + 16) as *mut u8, n * 32);
            std::ptr::write((buffer.mapped + LIGHT_SLOTS) as *mut [u32; MAX_LIGHTS], *slots);
            std::ptr::write((buffer.mapped + PIXELS) as *mut [f32; 4], pixels);
            std::ptr::write((buffer.mapped + POSED) as *mut [u64; 2], [groups, self.posed[i].bounds.address]);
            if let Some((clip, within)) = before {
                std::ptr::write((buffer.mapped + BEFORE) as *mut [f32; 16], clip);
                std::ptr::write((buffer.mapped + BEFORE + 64) as *mut [f32; MAX_LIGHTS], within);
            }
            if let Some((_, to_shadow, map)) = sun {
                std::ptr::write((buffer.mapped + SHADOW) as *mut [f32; 16], to_shadow);
                std::ptr::write((buffer.mapped + SHADOW + 64) as *mut [f32; 4], map);
            }
        }
        // The shadow map's depth aspect, as the receivers read it.
        let map = match sun {
            Some((texture, _, _)) => {
                let surface = unsafe { Surface::of(texture) }?;
                if !surface.usage.contains(vk::ImageUsageFlags::SAMPLED) {
                    return Err("the shadow map's image cannot be sampled".into());
                }
                let view = image_view(&self.device, surface.image, surface.format, surface.aspects() & !vk::ImageAspectFlags::STENCIL, 0, "point shadow map view")?;
                // One left here is of a pass that was never submitted.
                if let Some((old, _map)) = self.shadow_views[i].replace((view, texture.clone())) {
                    unsafe { self.device.destroy_image_view(old, None) };
                }
                let (layout, lent) = surface.sampled();
                Some((view, layout, lent))
            }
            None => None,
        };
        #[cfg(feature = "autotest")]
        if TEST_RECORDS.swap(false, Relaxed) {
            unsafe {
                std::ptr::write_bytes((buffer.mapped + LIGHTS_BYTES) as *mut u8, 0, RECORDS * RECORD_WORDS * 16);
                std::ptr::write((buffer.mapped + 8) as *mut [u32; 2], TEST_RECORDS_AT.each_ref().map(|a| a.load(Relaxed)));
            }
            params.info[2] |= RECORDS_FLAG;
        }
        #[cfg(feature = "autotest")]
        {
            self.records[i] = params.info[2] & RECORDS_FLAG != 0;
        }
        self.count[i] = n;
        params.info[3] = n as u32;
        params.lights = [buffer.address as u32, (buffer.address >> 32) as u32];
        let d = &self.device;
        let mask = self.mask.as_ref().ok_or_else(|| "no mask".to_string())?;
        let (set, cmd) = (self.sets[i], self.cmds[i]);
        let posed = &self.posed[i];
        // Without characters the scene stands in, as the shader reads none.
        let (tlas, characters) = ([scene], [if groups != 0 { posed.tlas.structure } else { scene }]);
        let mut structures = vk::WriteDescriptorSetAccelerationStructureKHR::default().acceleration_structures(&tlas);
        let mut posed_structures = vk::WriteDescriptorSetAccelerationStructureKHR::default().acceleration_structures(&characters);
        let info = |view| [vk::DescriptorImageInfo { sampler: vk::Sampler::null(), image_view: view, image_layout: vk::ImageLayout::GENERAL }];
        let (image, traced, eyes, soft, share) = (info(mask.image.view), info(mask.traced.view), info(mask.eyes.view), info(mask.soft.view), info(mask.share.view));
        let parts = mask.parts.each_ref().map(|p| info(p.view));
        // Without the sun the map is not read: the share stands in.
        let (map_view, map_layout, map_lent) = map.unwrap_or((mask.share.view, vk::ImageLayout::GENERAL, None));
        let sampled = [vk::DescriptorImageInfo { sampler: self.sampler, image_view: map_view, image_layout: map_layout }];
        let storage = |binding, image_info| vk::WriteDescriptorSet::default().dst_set(set).dst_binding(binding).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(image_info);
        let mut writes = vec![
            vk::WriteDescriptorSet::default().dst_set(set).dst_binding(0).descriptor_type(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR).descriptor_count(1).push_next(&mut structures),
            vk::WriteDescriptorSet::default().dst_set(set).dst_binding(6).descriptor_type(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR).descriptor_count(1).push_next(&mut posed_structures),
            storage(1, &image),
            storage(2, &traced),
            storage(4, &eyes),
            storage(5, &soft),
            storage(8, &share),
            vk::WriteDescriptorSet::default().dst_set(set).dst_binding(9).descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER).image_info(&sampled),
        ];
        writes.extend(PARTS.iter().zip(&parts).map(|(p, image_info)| storage(p.1, image_info)));
        let mut lent: Vec<_> = mask.images().map(|i| i.surface.lent()).collect();
        lent.extend(map_lent);
        let (all, compute) = (vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::COMPUTE_SHADER);
        unsafe {
            d.update_descriptor_sets(&writes, &[]);
            d.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty()).map_err(err("reset"))?;
            d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).map_err(err("begin"))?;
            let first = STAMPS * i as u32;
            d.cmd_reset_query_pool(cmd, self.stamps, first, STAMPS);
            // After the draws that read the last mask.
            gpu::barrier(d, cmd, all, compute);
            Interop::relayout(d, cmd, &lent, false);
            d.cmd_write_timestamp(cmd, vk::PipelineStageFlags::BOTTOM_OF_PIPE, self.stamps, first);
            // The characters, skinned and built before the rays meet them,
            // their box the movers' before the skinning widens it: its
            // corners' words order as the floats they hold.
            if groups != 0 {
                let barrier = |src, dst| gpu::barrier(d, cmd, src, dst);
                d.cmd_update_buffer(cmd, posed.bounds.buffer, 0, bytes_of(&posed.least));
                posed.skins.record(d, &self.accel, cmd, &barrier);
                posed.tlas.build(&self.accel, cmd, posed.instance.address, posed.count);
                barrier(vk::PipelineStageFlags::ACCELERATION_STRUCTURE_BUILD_KHR, compute);
            }
            d.cmd_write_timestamp(cmd, vk::PipelineStageFlags::BOTTOM_OF_PIPE, self.stamps, first + 1);
            d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, self.layout, 0, &[set], &[]);
            d.cmd_push_constants(cmd, self.layout, vk::ShaderStageFlags::COMPUTE, 0, bytes_of(&params));
            let [trace, probe, filter, refine, eye, spread_x, spread_y] = self.pipelines[family];
            // The probe: a work group per light.
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, probe);
            d.cmd_dispatch(cmd, self.count[i] as u32, 1, 1);
            gpu::barrier(d, cmd, compute, compute);
            d.cmd_write_timestamp(cmd, vk::PipelineStageFlags::BOTTOM_OF_PIPE, self.stamps, first + 2);
            // The eye's samples, one per two traced texels each way, unless
            // every texel casts its own eye ray and TRACE reads none; the
            // trace, the spread along x and y, the refinement and the filter
            // per traced texel.
            let traced = (mask.size.0.div_ceil(TRACE_SCALE), mask.size.1.div_ceil(TRACE_SCALE));
            let sampled = (traced.0.div_ceil(2), traced.1.div_ceil(2));
            let groups = |(w, h): (u32, u32)| (w.div_ceil(8), h.div_ceil(8));
            let spread = [(spread_x, (traced.0.div_ceil(SPREAD_GROUP), traced.1)), (spread_y, (traced.0, traced.1.div_ceil(SPREAD_GROUP)))];
            let samples = if params.info[2] & EYE_TEXELS != 0 { &[][..] } else { &[(eye, groups(sampled))][..] };
            let stages = [(3, samples), (4, &[(trace, groups(traced))]), (5, &spread), (6, &[(refine, groups(traced))]), (7, &[(filter, groups(traced))])];
            for (stamp, dispatches) in stages {
                for &(pipeline, (x, y)) in dispatches {
                    d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
                    d.cmd_dispatch(cmd, x, y, 1);
                    gpu::barrier(d, cmd, compute, compute);
                }
                d.cmd_write_timestamp(cmd, vk::PipelineStageFlags::BOTTOM_OF_PIPE, self.stamps, first + stamp);
            }
            Interop::relayout(d, cmd, &lent, true);
            gpu::barrier(d, cmd, compute, all);
            // The probe's enclosed bits, which `settle` reads.
            gpu::barrier(d, cmd, compute, vk::PipelineStageFlags::HOST);
            d.end_command_buffer(cmd).map_err(err("end"))?;
        }
        let (submitted, cpu) = vk_.submit_after_dxvk(d, cmd, self.fences[i], &lent);
        submitted.map_err(err("point submit"))?;
        self.in_flight[i] = true;
        Ok(cpu)
    }
}

/// Waits for every mask pass in flight: they trace the top level the HBAO+
/// command built last.
pub(super) fn settle_all() -> Res<()> {
    MASKER.with(|m| {
        let mut m = m.try_borrow_mut().map_err(|_| "point masker in use".to_string())?;
        let Some(masker) = m.as_mut() else { return Ok(()) };
        masker.settle(0).and_then(|()| masker.settle(1))
    })
}

/// Settles the passes that are done, without waiting for the others.
pub(super) fn settle_done() {
    MASKER.with(|m| {
        let Ok(mut m) = m.try_borrow_mut() else { return };
        let Some(masker) = m.as_mut() else { return };
        for i in 0..2 {
            if unsafe { masker.device.get_fence_status(masker.fences[i]) } == Ok(true) {
                let _ = masker.settle(i);
            }
        }
    });
}

/// Frees the mask's view and the lights' buffers, after an error of the
/// tracer's or the pass's; the GPU must be done with every pass.
// shortcut: the pipelines, pool, layouts, fences and query pool are not freed, a one-off leak after an error.
pub(super) unsafe fn release() {
    let masker = MASKER.with(|m| m.try_borrow_mut().ok().and_then(|mut m| m.take()));
    if let Some(masker) = masker {
        unsafe {
            if let Some(mask) = masker.mask {
                mask.destroy(&masker.device);
            }
            masker.device.destroy_sampler(masker.sampler, None);
            for (view, _map) in masker.shadow_views.into_iter().flatten() {
                masker.device.destroy_image_view(view, None);
            }
            for posed in masker.posed {
                posed.destroy(&masker.device, &masker.accel);
            }
            for buffer in masker.lights {
                buffer.destroy(&masker.device);
            }
        }
    }
}

/// The patched copy of the pixel shader at `index` of renderer `r`'s table,
/// made the first time it is met with its bytecode, and where its cb0's
/// lights start.
unsafe fn patched_shader(r: usize, index: i32, context: &ID3D11DeviceContext1) -> Option<(ID3D11PixelShader, usize)> {
    let entry = unsafe { read::<usize>(read::<usize>(r + 0x4098)) } + usize::try_from(index).ok()? * 0x48;
    let (code, size) = unsafe { (read::<usize>(entry + 0x38), read::<i32>(entry + 0x40)) };
    SHADERS.with(|s| {
        let mut s = s.borrow_mut();
        if let Some((seen, shader)) = s.get(&index)
            && *seen == code
        {
            return shader.clone();
        }
        let bytes = (code != 0 && size > 32 && readable(code, size as usize)).then(|| unsafe { std::slice::from_raw_parts(code as *const u8, size as usize) });
        let shader = bytes.filter(|b| PATCHED.contains(&fnv(b))).and_then(|bytes| {
            let name = unsafe { shader_name(r, index as usize) };
            let name = String::from_utf8_lossy(&name[..name.iter().position(|&c| c == 0).unwrap_or(name.len())]).into_owned();
            let Some(patched) = dxbc::patch(bytes, SLOT) else {
                log_error(&format!("rt: point lights: pixel shader {name} ({:016x}) has no light loop to patch", fnv(bytes)));
                return None;
            };
            let device = unsafe { context.GetDevice() }.ok()?;
            let mut shader = None;
            match unsafe { device.CreatePixelShader(&patched, None, Some(&mut shader)) } {
                Ok(()) => log(&format!("rt: point lights: pixel shader {name} ({:016x}) patched, {} bytes to {}", fnv(bytes), bytes.len(), patched.len())),
                Err(e) => log_error(&format!("rt: point lights: CreatePixelShader for the patched {name}: {e}")),
            }
            shader.map(|shader| (shader, if BASIC.contains(&fnv(bytes)) { BASIC_LIST } else { LIST }))
        });
        s.insert(index, (code, shader.clone()));
        shader
    })
}

/// Before a replayed draw of renderer `r`: binds the patched copy of a
/// patched shader and the mask, tracing the mask first where the frame's
/// camera has none.
pub(super) unsafe fn before_draw(r: usize, payload: usize) -> Res<()> {
    unsafe {
        let raw = read::<usize>(r + 0x1cd8) as *mut c_void;
        let Some(context) = ID3D11DeviceContext1::from_raw_borrowed(&raw) else { return Ok(()) };
        // With the point lights off no copy is bound, so none is made.
        let patched = (MODE.load(Relaxed) != OFF).then(|| patched_shader(r, read::<i32>(r + 0x1ed8), context)).flatten();
        // A static receiver of the sun's shadow map, whose inputs the sun
        // takes, until this frame's mask holds the sun and a receiver has
        // given its inputs (those taken before any did wait for the first
        // to check them), or gave it to the sun's shadows: past that its
        // cb0s are not even looked up.
        let presents = read::<u32>(r + PRESENTS);
        let receiver = sun()
            && super::shadow::receives_sun(r)
            && !WINDOW.with(|w| {
                let w = w.borrow();
                (w.sun && w.checked || w.sun_used) && w.camera.is_some_and(|c| c.0 == presents)
            });
        if patched.is_none() && !receiver {
            return Ok(());
        }
        let mut targets = [None, None];
        context.OMGetRenderTargets(Some(&mut targets), None);
        let [Some(colour), Some(_)] = &targets else { return Ok(()) };
        let sun_inputs = |vs: &[u8], ps: &[u8]| if receiver { super::shadow::sun_inputs(context, vs, ps) } else { None };
        // The cb0 copies' bytes, read here out of the copies' lock, which `ensure_written` takes.
        let (mut vs_bytes, mut ps_bytes) = ([0; super::shadow::VS_READ], [0; PS_READ]);
        // A sun receiver the point lights do not patch traces the sun.
        let Some((patched, at)) = patched else {
            if let Some((vs, ps)) = super::shadow::bound_copies(context, &mut vs_bytes, &mut ps_bytes).filter(|(vs, _)| vs.len() >= 192)
                && let Some(inputs) = sun_inputs(vs, ps)
            {
                let m: [f32; 48] = std::array::from_fn(|i| f32::from_le_bytes(vs[i * 4..i * 4 + 4].try_into().unwrap()));
                ensure_written(context, colour, &m, presents, None, true, Some(inputs))?;
            }
            return Ok(());
        };
        let vanilla = || WINDOW.with(|w| w.borrow_mut().vanilla += 1);
        let Some((vs, ps)) = super::shadow::bound_copies(context, &mut vs_bytes, &mut ps_bytes).filter(|(vs, ps)| vs.len() >= 192 && ps.len() >= at) else {
            vanilla();
            return Ok(());
        };
        let inputs = sun_inputs(vs, ps);
        let count = (f32::from_le_bytes(ps[COUNT..COUNT + 4].try_into().unwrap()) as usize).min(MAX_LIGHTS);
        let Some(list) = ps.get(at..at + count * 32) else {
            vanilla();
            return Ok(());
        };
        let m: [f32; 48] = std::array::from_fn(|i| f32::from_le_bytes(vs[i * 4..i * 4 + 4].try_into().unwrap()));
        // Each light of a draw that `takes_slot` takes one as `slots()` gives them.
        let mode = MODE.load(Relaxed);
        if mode != BLOCKED_VIEW && tune()[5] as u32 & PATCH_ALL == 0 && !list.as_chunks::<32>().0.iter().any(|l| takes_slot(mode, f32::from_le_bytes(l[12..16].try_into().unwrap()))) {
            if let Some(inputs) = inputs {
                ensure_written(context, colour, &m, presents, None, true, Some(inputs))?;
            }
            return Ok(());
        }
        // Only draws the scene holds whole, by mesh and world matrix; the
        // foliage, family 45's and the cut-out leaves the scene holds, whose
        // patched shader takes the mask of the first solid leaf texel the
        // eye's ray meets, or of the surface behind, only near the surface
        // it was traced at; and the characters the mask pass traced as the
        // shadow pass drew them.
        let key: MeshKey = (read::<usize>(payload + 0x18), read::<usize>(payload + 0x10), read::<u32>(payload));
        let world: [u32; 16] = std::array::from_fn(|i| m[i].to_bits());
        let held = TRACER.with(|t| {
            let t = t.try_borrow();
            t.ok().and_then(|t| t.as_ref().and_then(|t| t.kept.get(&(key, world)).filter(|_| t.meshes.contains_key(&key)).map(|kept| kept.0.leaf.is_some())))
        });
        let whole = held == Some(false);
        let foliage = !whole && foliage_patched() && (held == Some(true) && own_surfaces() || super::capture::foliage(r));
        let character = !whole && !foliage && own_surfaces() && super::capture::skinned(r) && super::capture::instance_stream(r).is_none();
        if !whole && !foliage && !character {
            WINDOW.with(|w| w.borrow_mut().unheld += 1);
            return Ok(());
        }
        // A foliage draw does not trace the mask: it takes the frame's mask
        // only where its constants hold the camera it was traced for.
        if !ensure_written(context, colour, &m, presents, Some((&ps[COUNT..COUNT + 4], list)), !foliage, inputs)? {
            vanilla();
            return Ok(());
        }
        if character && !holds(key, &m[..16]) {
            WINDOW.with(|w| w.borrow_mut().unheld += 1);
            return Ok(());
        }
        // After the mask is traced: such a draw may be the frame's first.
        if at == LIST && glows(ps) {
            vanilla();
            return Ok(());
        }
        let bound = MASKER.with(|m| m.borrow().as_ref().and_then(|m| m.mask.as_ref().map(|mask| (mask.srvs[usize::from(foliage)].clone(), mask.fields[usize::from(foliage)].clone()))));
        let Some((srv, fields)) = bound else { return Ok(()) };
        let mut shader = None;
        context.PSGetShader(&mut shader, None, None);
        let mut view = [None];
        context.PSGetShaderResources(SLOT, Some(&mut view));
        let mut buffer = [None];
        context.PSGetConstantBuffers(dxbc::FIELDS, Some(&mut buffer));
        context.PSSetShader(&patched, None);
        context.PSSetShaderResources(SLOT, Some(&[Some(srv)]));
        context.PSSetConstantBuffers(dxbc::FIELDS, Some(&[Some(fields)]));
        let ([view], [buffer]) = (view, buffer);
        PENDING.with(|p| *p.borrow_mut() = Some((shader, view, buffer)));
        WINDOW.with(|w| {
            let w = &mut *w.borrow_mut();
            w.swapped += 1;
            w.foliage += u32::from(foliage);
            w.characters += u32::from(character);
        });
        Ok(())
    }
}

/// Whether a 3MAT draw with pixel cb0 `ps` is the glowing globe of a lamp,
/// which is left the game's light: by its `rimcolor`, a colour over 0.5 with
/// an exponent under 0.2.
///
/// # How it was found
///
/// In the Sanctuary Crypt of Dana's era (mp6519m) a lamp's globe, 3.5 m wide
/// in its cage, showed the cage's bars in the light of a lamp 10 m away. The
/// 3MAT shaders add `(L + P - L * P) * rimcolor.rgb * sat(1 - N.V) ^
/// rimcolor.w` to a surface, L the sun's colour and P the point lights' sum
/// (`23_p` 89-94), and `Mesh_BuildDrawConstants` (0x1403040b0) copies the
/// material's second constant to `rimcolor` at cb0 +0x60, with no colour
/// where the material turns the rim off. The globe's is (0.545, 1, 0.727)
/// with exponent 0.1. Of the 28,596 3MAT materials in the game's models, 57
/// pass this test, all with that value, on the lamps of 16 of the crypt's
/// maps: globes 0.7 to 3.5 m wide and tubes of 2.5 m. The nearest others are
/// the cloth of burning torch heads, (1, 0.45, 0.132) with 0.3, and crystals
/// of (0.234, 0.234, 0.909) with 0.5; no other colour under 0.2 is over 0.24.
///
/// # Why it works
///
/// With an exponent that low nearly the whole globe adds P as its glow, not
/// only its edge, so the mask's shadows would lie on the glow itself. The
/// cage and the lamp's foot are other materials, and the globe stays in the
/// traced scene, so what they receive and all of them cast is unchanged.
fn glows(ps: &[u8]) -> bool {
    let [r, g, b, exponent] = std::array::from_fn(|i| f32::from_le_bytes(ps[RIM + i * 4..RIM + i * 4 + 4].try_into().unwrap()));
    exponent < 0.2 && r.max(g).max(b) > 0.5
}

/// Puts back what [`before_draw`] swapped.
pub(super) unsafe fn after_draw(r: usize) {
    let Some((shader, view, buffer)) = PENDING.with(|p| p.borrow_mut().take()) else { return };
    unsafe {
        let raw = read::<usize>(r + 0x1cd8) as *mut c_void;
        let Some(context) = ID3D11DeviceContext1::from_raw_borrowed(&raw) else { return };
        context.PSSetShader(shader.as_ref(), None);
        context.PSSetShaderResources(SLOT, Some(&[view]));
        context.PSSetConstantBuffers(dxbc::FIELDS, Some(&[buffer]));
    }
}

/// A point `p` times the row-vector matrix `m`.
pub(super) fn transform(p: [f64; 3], m: &[f64; 16]) -> [f64; 3] {
    std::array::from_fn(|j| (0..3).map(|i| p[i] * m[i * 4 + j]).sum::<f64>() + m[12 + j])
}

/// Whether a light of radius `radius` may take a slot in `mode`: in every
/// mode but traced, only one under `FILL_RADIUS`.
fn takes_slot(mode: u8, radius: f32) -> bool {
    mode == TRACED || radius < FILL_RADIUS
}

/// The slot of each light of `list` (eight floats each, in view space) in
/// `mode` that the pass traces it in, and each light's field as the patched
/// shaders read it from cb2: the word (bit 5) and the shift (bits 0-4) of
/// its four bits. The lights that may be traced, in every mode but traced
/// (1) those under `FILL_RADIUS`, take the slots nearest the eye first, the
/// nearest point of their reach, from the slot below the last down, all
/// but [`SUN_SLOT`] with the `sun`; the rest share the last slot. Of the
/// lights at one place with one radius, within a centimetre, such as the
/// two of a warp crystal, only the one traced farthest out by the least
/// share `least` takes a slot and is traced, and the others read its slot:
/// their rays would be its rays (with `apart`, each takes its own).
fn slots(list: &[[f32; 8]], mode: u8, sun: bool, least: f32, apart: bool) -> ([u32; MAX_LIGHTS], [[u32; 4]; MAX_LIGHTS]) {
    // The part of its radius out to which a light's share is `least` or more.
    let traced = |l: &[f32; 8]| 1.0 - (least / l[4].max(l[5]).max(l[6]).max(1.0e-9)).powf(1.0 / l[7].max(1.0e-3));
    let lead = |i: usize| {
        let same = |j: &usize| if apart { *j == i } else { (0..4).all(|k| (list[i][k] - list[*j][k]).abs() <= 0.01) };
        (0..list.len()).filter(same).max_by(|&a, &b| traced(&list[a]).total_cmp(&traced(&list[b])).then(b.cmp(&a))).unwrap_or(i)
    };
    let mut order: Vec<(f32, usize)> = list
        .iter()
        .enumerate()
        .filter(|&(i, l)| takes_slot(mode, l[3]) && lead(i) == i)
        .map(|(i, l)| (((l[0] * l[0] + l[1] * l[1] + l[2] * l[2]).sqrt() - l[3]).max(0.0), i))
        .collect();
    order.sort_by(|a, b| a.0.total_cmp(&b.0));
    let top = SLOTS - 2 - usize::from(sun);
    let mut slots = [(SLOTS - 1) as u32; MAX_LIGHTS];
    for (rank, &(_, i)) in order.iter().take(top + 1).enumerate() {
        if let Some(s) = slots.get_mut(i) {
            *s = (top - rank) as u32;
        }
    }
    let fields = std::array::from_fn(|i| {
        let s = if i < list.len() { slots[lead(i).min(MAX_LIGHTS - 1)] } else { (SLOTS - 1) as u32 };
        [((s >> 3) << 5) | ((s & 7) * 4), 0, 0, 0]
    });
    (slots, fields)
}

/// Whether the mask holds the lights for a draw to `colour` with vertex cb0
/// `m` (world, view, projection) and, if it is a patched one, light count
/// and list `lights`, at a Present count of `presents`, and the sun where
/// it is traced and the draw, a static sun receiver, gives its `inputs`:
/// if `trace`, traces it first when it was not traced for this frame and
/// camera, or traced without those lights or the sun, and writes the lights'
/// fields through `context`. Traced again for a draw's lights, the mask
/// holds that draw's lights alone, and the sun until the sun's shadows have
/// taken it; traced again for the sun, it keeps the lights it held.
unsafe fn ensure_written(
    context: &ID3D11DeviceContext1,
    colour: &ID3D11RenderTargetView,
    m: &[f32; 48],
    presents: u32,
    lights: Option<(&[u8], &[u8])>,
    trace: bool,
    inputs: Option<SunInputs>,
) -> Res<bool> {
    let camera: [u32; 32] = std::array::from_fn(|i| m[16 + i].to_bits());
    MASKER.with(|slot| {
        let mut slot = slot.borrow_mut();
        WINDOW.with(|w| unsafe {
            let w = &mut *w.borrow_mut();
            let Some(target) = super::shadow::open_target(w.opened, presents, &mut w.target, colour)? else { return Ok(false) };
            let same = w.camera == Some((presents, camera)) && slot.as_ref().is_some_and(|s| s.mask.as_ref().is_some_and(|mask| mask.size == target));
            if !same {
                w.guessed = w.last.as_ref().filter(|_| tune()[5] as u32 & TWO_PASSES == 0).zip(super::shadow::frame_shadow()).map(|((map, _, filter), shadow)| (map.clone(), shadow, *filter));
                (w.sun_used, w.sun_inputs, w.checked) = (false, w.guessed.clone(), false);
            }
            if let Some(i) = inputs {
                if !w.checked {
                    w.checked = true;
                    if let Some(g) = &w.guessed {
                        let differ = [g.0.as_raw() != i.0.as_raw(), g.1.map(f32::to_bits) != i.1.map(f32::to_bits), g.2.to_bits() != i.2.to_bits()];
                        if differ.contains(&true) {
                            w.sun = false;
                            #[cfg(feature = "autotest")]
                            log(&format!("rt: point lights: the first receiver's sun inputs differ from those taken (map, matrix, filter): {differ:?}"));
                        }
                    }
                    w.last = Some(i.clone());
                }
                w.sun_inputs = Some(i);
            }
            // Where the sun's encoded mask would not fit, its receivers keep the game's map.
            let want_sun = sun() && super::shadow::mask_fits(target.0, target.1) && !w.sun_used && w.sun_inputs.is_some();
            let held = lights.is_none_or(|(count, list)| w.lights.len() == count.len() + list.len() && w.lights.starts_with(count) && w.lights.ends_with(list));
            if same && held && (w.sun || !want_sun) {
                return Ok(true);
            }
            // Three passes: the late passes', and the main pass's once for
            // its lights and once for the sun. A call without lights, a sun
            // receiver's, has nothing to trace while the sun is not wanted.
            if !trace || w.passes >= 3 || (lights.is_none() && !want_sun) {
                return Ok(same && held);
            }
            let key = lights.map_or_else(|| if same { w.lights.clone() } else { vec![0; 4] }, |(count, list)| [count, list].concat());
            let list = &key[4..];
            let movers = RIGID.with(|c| {
                let (at, now) = &*c.borrow();
                let now = if *at == presents { now.as_slice() } else { &[] };
                TRACER.with(|t| t.try_borrow_mut().ok().and_then(|mut t| t.as_mut().map(|t| t.moved(now)))).unwrap_or_default()
            });
            let Some((made, tlas, scene_view, records, came, stand_in)) = TRACER.with(|t| {
                t.try_borrow().ok().and_then(|t| t.as_ref().map(|t| (slot.is_none().then(|| (t.device.clone(), t.accel.clone(), t.memory)), t.tlas.structure, t.camera.map(|c| c.0), t.records.address, t.came, t.skins.groups() != 0)))
            }) else {
                return Ok(false);
            };
            let Some(scene_view) = scene_view else { return Ok(false) };
            let vk_ = INTEROP.get().ok_or_else(|| "no DXVK interop".to_string())?;
            if let Some((d, accel, memory)) = made {
                *slot = Some(Masker::new(&d, &accel, &memory, vk_)?);
            }
            let masker = slot.as_mut().unwrap();
            let posed_view = scene_view;
            let (view, scene_view) = (wide(&m[16..32]), wide(&scene_view));
            let (Some(unproject), Some(camera_to_world)) = (invert(&multiply(&view, &wide(&m[32..48]))), invert(&view)) else { return Ok(false) };
            let unproject = multiply(&unproject, &scene_view);
            let to_scene = multiply(&camera_to_world, &scene_view);
            let eye = transform([0.0; 3], &to_scene);
            let viewed: Vec<[f32; 8]> =
                list.as_chunks::<32>().0.iter().map(|l| std::array::from_fn(|i| f32::from_le_bytes(l[i * 4..i * 4 + 4].try_into().unwrap()))).collect();
            let mut lights: Vec<[f32; 8]> = viewed
                .iter()
                .map(|f| {
                    let p = transform([f[0], f[1], f[2]].map(f64::from), &to_scene);
                    [p[0] as f32, p[1] as f32, p[2] as f32, f[3], f[4], f[5], f[6], f[7]]
                })
                .collect();
            let mode = MODE.load(Relaxed);
            // The sun: toward it, after the point lights, the last of which it
            // takes the place of when they fill the list; the scene's space to
            // its shadow map's, and the tangent of its angular radius.
            let sun_inputs = w.sun_inputs.as_ref().filter(|_| want_sun);
            let toward = sun_inputs.and_then(|(_, shadow, _)| super::shadow::toward_sun(shadow, &posed_view));
            let to_shadow = sun_inputs.zip(invert(&scene_view)).map(|((map, shadow, filter), from_scene)| {
                let to_shadow = multiply(&from_scene, &wide(shadow)).map(|x| x as f32);
                (map, to_shadow, [*filter, super::shadow::CHARACTER_LIFT, toward.map_or(0.0, |t| t.1), 0.0])
            });
            let toward = toward.filter(|_| to_shadow.is_some());
            let [size, soft, reach, turned, least, flags, foliage_off, foliage_ramp, floor, refine, grid, leaf_reach] = tune();
            let (mut slots, fields) = slots(&viewed, mode, toward.is_some(), least, flags as u32 & APART != 0);
            let slotted = slots[..viewed.len().min(MAX_LIGHTS)].iter().any(|&s| s < (SLOTS - 1) as u32);
            if let Some((dir, _)) = toward {
                let at = lights.len().min(MAX_LIGHTS - 1);
                lights.truncate(at);
                lights.push([dir[0], dir[1], dir[2], -2.0 * SUN_FAR, 0.0, 0.0, 0.0, 0.0]);
                slots[at] = SUN_SLOT;
            }
            // The leaves' own surfaces serve only a point light in a slot, or mode 3's view of slot 15.
            let leafy = own_surfaces() && mode != OFF && (slotted || mode == BLOCKED_VIEW || flags as u32 & LEAVES != 0);
            let mut params = Params {
                unproject: unproject.map(|x| x as f32),
                eye: [eye[0] as f32, eye[1] as f32, eye[2] as f32, turned],
                info: [
                    target.0,
                    target.1,
                    u32::from(mode) | (flags as u32 & !0x1ff & !SUN_FLAG & !NO_SOFT & !(HELD | 3 << 24 | CAME)) | if leafy { 0 } else { NO_LEAVES } | if target.1 <= EYE_TEXELS_BELOW { EYE_TEXELS } else { 0 } | if toward.is_some() { SUN_FLAG } else { 0 },
                    // The lights' count, which the pass sets.
                    0,
                ],
                lights: [0; 2],
                records: [records as u32, (records >> 32) as u32],
                tune: [size, soft, least, reach],
            };
            let device = colour.GetDevice().map_err(|e| format!("GetDevice: {e}"))?;
            let sun = to_shadow.filter(|_| toward.is_some());
            let alone = sun.is_some() && slots[..lights.len().min(MAX_LIGHTS)].iter().all(|&s| s >= SUN_SLOT) && params.info[2] & ALL_SLOTS == 0;
            if alone && mode != BLOCKED_VIEW && flags as u32 & PATCH_ALL == 0 {
                params.info[2] |= NO_SOFT;
            }
            let leaves = params.info[2] & NO_LEAVES == 0;
            masker.ensure_mask(&device, target, [!alone, !alone && leaves, alone, alone && leaves], presents)?;
            let few = slots[..lights.len().min(MAX_LIGHTS)].iter().all(|&s| s >= FEW);
            let family = if alone { 1 } else if few && params.info[2] & ALL_SLOTS == 0 { 2 } else { 0 };
            // A pass that writes every texel's answers for the lights' slots
            // keeps the open ones of the pass before, where each light and
            // the view's surfaces are found again; the harness's records and
            // nearest blockers need every ray. The sun's own pass leaves the
            // other slots open in what it writes.
            let mut before = None;
            if alone {
                masker.history = None;
            } else if let Some(from_scene) = invert(&scene_view) {
                let traced = |l: &[f32; 8]| {
                    let strongest = l[4].max(l[5]).max(l[6]);
                    if strongest > 2.0 * least { l[3] * (1.0 - (2.0 * least / strongest).powf(1.0 / l[7].max(1.0e-3))) } else { 0.0 }
                };
                let slotted = lights.iter().zip(&slots).filter(|(l, s)| **s < (SLOTS - 1) as u32 && l[3] > 0.0);
                // The clip's w is the view depth, positive ahead.
                let ahead = if m[32 + 11] < 0.0 { -1.0 } else { 1.0 };
                let now = History {
                    clip: multiply(&view, &wide(&m[32..48])).map(|x| x * ahead),
                    lights: slotted.map(|(l, &s)| (s, transform([l[0], l[1], l[2]].map(f64::from), &from_scene), traced(l))).collect(),
                    presents,
                    key: [target.0, target.1, u32::from(mode), reach.to_bits(), turned.to_bits(), least.to_bits(), flags as u32],
                };
                before = masker.keep(now, &lights, &slots, &from_scene).filter(|_| matches!(mode, TRACED | FILLS_UNTRACED) && flags as u32 & (TRACE_ALL | 3 << 9) == 0);
                masker.turn = masker.turn.wrapping_add(1);
                if before.is_some() {
                    params.info[2] |= HELD | (masker.turn & 3) << 24 | if came { CAME } else { 0 };
                }
            }
            if let Some(mask) = &masker.mask {
                write_fields(context, mask, fields, foliage_off, foliage_ramp, flags as u32 & NEAREST != 0)?;
            }
            let casters = if own_surfaces() { casters(presents) } else { Vec::new() };
            w.submit += masker.pass(vk_, params, &lights, &slots, [floor, refine, grid, leaf_reach], tlas, &posed_view, casters, &movers, stand_in, sun, family, before)?;
            w.passes += 1;
            w.camera = Some((presents, camera));
            w.lights = key;
            w.sun = sun.is_some();
            Ok(true)
        })
    })
}

/// Writes the lights' `fields` into `mask`'s constant buffers through
/// `context`, the foliage's with its offset `foliage_off` and ramp
/// `foliage_ramp`, read at its own texel if `nearest`. The fields hold in
/// `cb2[0].w` the mask's texels per pixel, and in `cb2[1].yz` the offset to
/// the point among them the pixel's centre falls on and the part of the way
/// to the next texel it takes: the others' read their texel, a texel per
/// pixel; the foliage's read bilinear among the four texels round it (the
/// harness's NEAREST flag: its texel), and hold in `cb2[0].yz` the scale and
/// offset that turn its distance off a texel's surface into the part of the
/// light given back, which the others' give none.
unsafe fn write_fields(context: &ID3D11DeviceContext1, mask: &Mask, mut fields: [[u32; 4]; MAX_LIGHTS], foliage_off: f32, foliage_ramp: f32, nearest: bool) -> Res<()> {
    fields[0][3] = 1.0f32.to_bits();
    let ramp = foliage_ramp.max(1.0e-3);
    let mut foliage = fields;
    foliage[0][1] = (1.0 / ramp).to_bits();
    foliage[0][2] = (-foliage_off / ramp).to_bits();
    foliage[0][3] = (1.0 / TRACE_SCALE as f32).to_bits();
    if !nearest {
        foliage[1][1] = (-0.5f32).to_bits();
        foliage[1][2] = 1.0f32.to_bits();
    }
    for (buffer, fields) in mask.fields.iter().zip([fields, foliage]) {
        let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
        unsafe {
            context.Map(buffer, 0, D3D11_MAP_WRITE_DISCARD, 0, Some(&mut mapped)).map_err(|e| format!("Map: {e}"))?;
            std::ptr::write(mapped.pData as *mut [[u32; 4]; MAX_LIGHTS], fields);
            context.Unmap(buffer, 0);
        }
    }
    Ok(())
}

/// In builds with developer keys, Numpad 3 steps through the keyed modes.
#[cfg(feature = "dev-keys")]
fn poll_keys() {
    use windows::Win32::UI::Input::KeyboardAndMouse::VK_NUMPAD3;

    use crate::fixes::window::DevKey;

    static KEY: DevKey = DevKey::new(VK_NUMPAD3);
    if KEY.pressed() {
        let next = KEYED.iter().position(|&m| m == MODE.load(Relaxed)).map_or(0, |i| (i + 1) % KEYED.len());
        let mode = KEYED.get(next).copied().unwrap_or(OFF);
        MODE.store(mode, Relaxed);
        log(&format!("rt: point light shadows (Numpad 3): {}", name(mode)));
    }
}

/// Called at the HBAO+ command of `renderer`, once the main pass is drawn:
/// polls the developer keys, logs the tallies once a summary period, lets
/// the next frame trace its mask and, after a frame that traced none, makes
/// the groups of [`PARTS`] no pass took for [`KEEP`] frames a texel.
pub fn after_main_pass(renderer: usize) {
    #[cfg(feature = "dev-keys")]
    poll_keys();
    #[cfg(feature = "autotest")]
    if let Some(taken) = MASKER.with(|m| m.borrow_mut().as_mut().and_then(|m| m.taken.take())) {
        log_taken(renderer, &taken);
    }
    let passes = WINDOW.with(|w| {
        let w = &mut *w.borrow_mut();
        if on() && w.logged.is_none_or(|t| t.elapsed() >= SUMMARY_PERIOD) {
            // A summary period in, with shaders drawn and none of them one
            // of `PATCHED` (another build of the game, or replaced shaders):
            // said once, as nothing else in the log tells it.
            static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            let unknown = SHADERS.with(|s| if s.borrow().values().all(|(_, patched)| patched.is_none()) { s.borrow().len() } else { 0 });
            if w.logged.is_some() && MODE.load(Relaxed) != OFF && unknown != 0 && !SAID.swap(true, Relaxed) {
                log_error(&format!("rt: point lights: none of the {unknown} pixel shaders drawn so far is one this build patches, so no point light is shadowed"));
            }
            w.logged = Some(Instant::now());
            let (stages, enclosed) = MASKER.with(|m| {
                let mut m = m.borrow_mut();
                m.as_mut().map_or(([0.0; 7], 0), |m| {
                    let stages = m.gpu_ms.map(|ms| ms / f64::from(m.timed.max(1)));
                    (m.gpu_ms, m.timed) = ([0.0; 7], 0);
                    (stages, m.enclosed)
                })
            });
            let gpu: f64 = stages.iter().sum();
            let enclosed: Vec<u32> = (0..64).filter(|i| enclosed >> i & 1 != 0).collect();
            log(&format!(
                "rt: light mask (point lights {}): {} draws patched ({} of foliage, {} of characters), {} left the game's ({} not held by the scene), {} mask passes, submit {} us, {gpu:.3} ms GPU per pass (characters {:.3}, probe {:.3}, eye {:.3}, trace {:.3}, spread {:.3}, refine {:.3}, filter {:.3}), lights left untraced as enclosed {enclosed:?}",
                name(MODE.load(Relaxed)),
                w.swapped,
                w.foliage,
                w.characters,
                w.vanilla + w.unheld,
                w.unheld,
                w.passes,
                w.submit.as_micros(),
                stages[0],
                stages[1],
                stages[2],
                stages[3],
                stages[4],
                stages[5],
                stages[6]
            ));
        }
        let passes = w.passes;
        (w.swapped, w.foliage, w.characters, w.vanilla, w.unheld, w.passes, w.submit) = (0, 0, 0, 0, 0, 0, Duration::ZERO);
        w.opened = Some(unsafe { read::<u32>(renderer + PRESENTS) });
        // A main pass none of whose receivers gave sun inputs (the shadow
        // casters off, no sun receiver) leaves the next frame none to take.
        if !w.checked {
            w.last = None;
        }
        // The camera stays: the late passes read the mask the main pass traced for their frame.
        w.target = None;
        passes
    });
    // Off, the shadow pass's draws and the characters the last passes traced
    // would hold the game's buffers: let go of the draws now and of the
    // characters once those passes are done. The mask's images go then too,
    // once the sun's passes, which read them, are done as well.
    if !on() {
        release_characters();
        MASKER.with(|m| {
            let Ok(mut m) = m.try_borrow_mut() else { return };
            let Some(masker) = m.as_mut() else { return };
            if masker.mask.is_some()
                && masker.settle(0).and_then(|()| masker.settle(1)).is_ok()
                && super::shadow::settle_all().is_ok()
                && let Some(mask) = masker.mask.take()
            {
                unsafe { mask.destroy(&masker.device) };
            }
        });
    } else if passes == 0 {
        // Only a pass makes a group a texel again, and a frame whose light
        // lists hold no light that takes a slot, without sun inputs, runs none.
        let shrunk = MASKER.with(|m| {
            let Ok(mut m) = m.try_borrow_mut() else { return Ok(()) };
            let Some(masker) = m.as_mut() else { return Ok(()) };
            let Some(mask) = &masker.mask else { return Ok(()) };
            let size = mask.size;
            let device = unsafe { mask.image.texture.GetDevice() }.map_err(|e| format!("GetDevice: {e}"))?;
            masker.ensure_mask(&device, size, [false; 4], unsafe { read::<u32>(renderer + PRESENTS) })
        });
        if let Err(e) = shrunk {
            fail(&e);
        }
    }
}

/// Whether the foliage's draws are drawn patched: but for the harness's
/// flag 1.
fn foliage_patched() -> bool {
    tune()[5] as u32 & 1 == 0
}

/// Whether the foliage's and the characters' own surfaces are traced, and the
/// characters and the cut-out leaves drawn patched: but for the harness's
/// flag 2.
fn own_surfaces() -> bool {
    tune()[5] as u32 & 2 == 0
}

/// Mode `mode`'s name.
fn name(mode: u8) -> &'static str {
    NAMES.get(usize::from(mode)).copied().unwrap_or("?")
}

/// Logs a records pass of renderer `r`: per light its place in the world,
/// radius, colour times intensity, exponent and slot, what its probe met
/// and whether that is its body, then the records, then the meshes that
/// block the lights in them.
#[cfg(feature = "autotest")]
fn log_taken(r: usize, taken: &Taken) {
    let reach = tune()[2];
    // The scene's space is the view space of its frame.
    let to_world = TRACER.with(|t| t.try_borrow().ok().and_then(|t| t.as_ref().and_then(|t| t.camera.map(|c| c.0))))
        .and_then(|v| invert(&v.map(f64::from)));
    for (light, ((l, &[id, custom, t, faces]), slot)) in taken.lights.iter().zip(&taken.probed).zip(&taken.slots).enumerate() {
        let at = to_world.map_or([f64::NAN; 3], |m| transform([l[0], l[1], l[2]].map(f64::from), &m));
        let mut line = format!(
            "rt: point light {light}: world ({:.2}, {:.2}, {:.2}) r {:.1} colour ({:.3}, {:.3}, {:.3}) exponent {:.2} slot {slot}",
            at[0], at[1], at[2], l[3], l[4], l[5], l[6], l[7]
        );
        if id != 0 {
            let (text, size) = describe(r, custom, false);
            let body = f32::from_bits(t) < reach;
            line += &format!(
                "; probe: nearest instance {} custom {custom} at {:.3}, {} back and {} front faces{}; mesh: {text}, largest extent {size:.2?}",
                id - 1,
                f32::from_bits(t),
                faces & 0xff,
                faces >> 8 & 0xff,
                if body { ", its body" } else { "" },
            );
        }
        log(&line);
    }
    let blockers = log_records(&taken.words);
    for (custom, leaf) in blockers {
        log(&format!("rt: point blocker custom {custom}{}: {}", if leaf { " (leaf)" } else { "" }, describe(r, custom, leaf).0));
    }
}

/// The mesh scene `t` holds at custom index `custom`, a leaf's record or a
/// static mesh's, the first draw placing it, and that placement's least and
/// greatest corners in the world.
#[cfg(feature = "autotest")]
fn placed(t: &super::tracer::Tracer, custom: u32, leaf: bool) -> Option<(MeshKey, &super::capture::Draw, [f64; 3], [f64; 3])> {
    let (key, mesh) = if leaf {
        let vertices = t.recorded.get(custom as usize).map(|record| record.vertices);
        t.meshes.iter().find(|(_, m)| vertices.is_some() && m.copy.as_ref().map(|l| l.2) == vertices)
    } else {
        t.meshes.iter().find(|(_, m)| t.placed_meshes.get(custom as usize) == Some(&m.index))
    }?;
    let draw = t.kept.iter().find(|((k, _), _)| k == key).map(|(_, (draw, ..))| draw)?;
    let b = mesh.bounds?;
    let world: [f64; 16] = std::array::from_fn(|i| f64::from(draw.matrices[i]));
    let corners = (0..8).map(|c| transform([b[if c & 1 == 0 { 0 } else { 3 }], b[if c & 2 == 0 { 1 } else { 4 }], b[if c & 4 == 0 { 2 } else { 5 }]].map(f64::from), &world));
    let (lo, hi) = corners.fold(([f64::MAX; 3], [f64::MIN; 3]), |(lo, hi), p| (std::array::from_fn(|i| lo[i].min(p[i])), std::array::from_fn(|i| hi[i].max(p[i]))));
    Some((*key, draw, lo, hi))
}

/// What the scene holds as the mesh of custom index `custom`, a leaf's
/// record or a static mesh's: its triangles and placements, the first one's
/// bounds in the world, and that draw's pixel shader and state; and its
/// largest extent along a world axis.
#[cfg(feature = "autotest")]
fn describe(r: usize, custom: u32, leaf: bool) -> (String, Option<f32>) {
    if custom & super::tracer::SKINNED_INDEX != 0 {
        return ("the characters".to_string(), None);
    }
    TRACER.with(|t| {
        let Ok(t) = t.try_borrow() else { return ("scene in use".to_string(), None) };
        let Some(t) = t.as_ref() else { return ("no scene".to_string(), None) };
        let Some((key, draw, lo, hi)) = placed(t, custom, leaf) else { return ("no such mesh, or not placed".to_string(), None) };
        let placements = t.kept.keys().filter(|(k, _)| *k == key).count();
        let name = usize::try_from(draw.ps).map_or([0; 0x20], |ps| unsafe { shader_name(r, ps) });
        let name = String::from_utf8_lossy(&name[..name.iter().position(|&c| c == 0).unwrap_or(name.len())]).into_owned();
        let size = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
        let text = format!(
            "{} triangles, {placements} placements, world ({:.2}, {:.2}, {:.2}) to ({:.2}, {:.2}, {:.2}), size ({:.2}, {:.2}, {:.2}); pixel shader {name}, alpha cut {:?}, leafy {}, a leaf {}, two-sided {}, {} grouped",
            key.2 / 3,
            lo[0], lo[1], lo[2], hi[0], hi[1], hi[2], size[0], size[1], size[2],
            draw.texture.as_ref().map(|t| t.1),
            draw.leafy,
            draw.leaf.is_some(),
            draw.two_sided,
            draw.group.as_ref().map_or(0, Vec::len)
        );
        (text, Some(size.into_iter().fold(0.0, f64::max) as f32))
    })
}

/// Logs the harness's records of a mask pass, `words` as `point.comp`
/// writes them: per grid sample its pixel, the eye's hit (instance id + 1,
/// bit 16 set on a leaf, bit 15 on a character, whose group is below it;
/// triangle, distance, facet normal) and per light in range its index, why
/// it was kept or that it was blocked, the blocker (instance id + 1,
/// triangle, custom index, front face, leaf, character: then the group + 1
/// in place of the instance) and the light's distance, radius, cosine to
/// the facet and the blocker's distance. Returns the static and leaf
/// blockers' custom indices and whether each is a leaf.
#[cfg(feature = "autotest")]
fn log_records(words: &[u32]) -> Vec<(u32, bool)> {
    let mut blockers = Vec::new();
    let f = |w: u32| f32::from_bits(w);
    for record in words.as_chunks::<{ RECORD_WORDS * 4 }>().0 {
        let (Some(head), Some(surface)) = (record.get(..4), record.get(4..8)) else { continue };
        let count = (head[0] >> 16) as usize;
        if head[2] == 0 {
            continue;
        }
        let seen = head[2] - 1;
        let eye = match seen {
            s if s & 0x1_0000 != 0 => format!("leaf instance {}", s & 0xffff),
            s if s & 0x8000 != 0 => format!("character group {}", s & 0x7fff),
            s => format!("instance {s}"),
        };
        let mut line = format!(
            "rt: point record at ({}, {}): eye {eye} triangle {} t {:.3} n ({:.3}, {:.3}, {:.3})",
            head[0] & 0xffff,
            head[1],
            head[3],
            f(surface[0]),
            f(surface[1]),
            f(surface[2]),
            f(surface[3])
        );
        for &[a, id, triangle, custom, distance, radius, cosine, t] in record.get(8..).unwrap_or(&[]).as_chunks::<8>().0.iter().take(count) {
            // Kept: 1 enclosed, 2 in no slot, 4 turned away, 8 too faint.
            let kept = (a >> 8) & 0xf;
            let what = if a >> 12 & 1 != 0 && a >> 15 & 1 != 0 {
                format!("blocked by character group {} at {:.3}", id.wrapping_sub(1), f(t))
            } else if a >> 12 & 1 != 0 {
                let leaf = a >> 14 & 1 != 0;
                if !blockers.contains(&(custom, leaf)) {
                    blockers.push((custom, leaf));
                }
                format!(
                    "blocked by instance {}{} triangle {triangle} custom {custom}{} {} at {:.3}",
                    id.wrapping_sub(1),
                    if id.wrapping_sub(1) == seen & 0xffff && seen & 0x8000 == 0 { " (its own)" } else { "" },
                    if leaf { " leaf" } else { "" },
                    if a >> 13 & 1 != 0 { "front" } else { "back" },
                    f(t)
                )
            } else if kept != 0 {
                format!("kept {kept:#x}")
            } else {
                "open".to_string()
            };
            // The sun's map share: in place of the distance, the share; of the
            // radius, the map's occluders' distance; where the scene leaves it
            // open, of the blocker, the map's own share, its occluders' offset
            // in texels and w; bit 17 a ray found them the scene's, bit 18
            // pushed grass.
            if a >> 16 & 1 != 0 {
                let map = if a >> 12 & 1 == 0 { format!(" map {:.3} offset {:.2} texels w {:.1}", f(id), f(triangle), f(custom)) } else { String::new() };
                let scene = if a >> 17 & 1 != 0 { " scene's" } else if a >> 18 & 1 != 0 { " pushed grass" } else { "" };
                line += &format!("; sun cos {:.3} {what}, share {:.3} occluders at {:.3}{map}{scene}", f(cosine), f(distance), f(radius));
                continue;
            }
            line += &format!("; light {} d {:.2} r {:.1} cos {:.3} {what}", a & 0xff, f(distance), f(radius), f(cosine));
        }
        log(&line);
    }
    blockers
}

/// Logs an error of the mask pass, switches the point lights, and the sun
/// on their path, off and frees both masks once their passes are done.
/// Called between draws, with neither masker borrowed and nothing of theirs
/// bound; a later switch back on makes them again.
pub(super) fn fail(e: &str) {
    log_error(&format!("rt: point-light and sun shadows off: {e}"));
    off();
    // A pass that cannot be waited for may still use them, so they stay.
    if settle_all().is_ok() && super::shadow::settle_all().is_ok() {
        unsafe {
            release();
            super::shadow::release();
        }
    }
}
