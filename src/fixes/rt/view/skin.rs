//! Skinned meshes, such as characters, in the traced scene: the bone
//! palettes the game uploads for them are copied as it records them.
//!
//! # How it was found
//!
//! `Material_SetShaderConstants` (0x140308e50, the model draw's vertex
//! constant hook, called from `Mesh_RecordDraw` 0x14001d010) records cb0 with
//! `Gfx_RecordSetCB` and then, for a mesh with bones, uploads its palette
//! with `Gfx_UploadCB(R, 5, 1, palette, (bones + 1) * 64)` (0x14002b800,
//! `(R, stage, slot, source, size)`): one row-vector affine 4x4 matrix per
//! bone, from plain heap memory. `Gfx_UploadCB` keeps the stage in `R13D`,
//! the slot in `R15D`, the source in `R14` and the size in `EDI`, loads the
//! ring buffer `g_CurCB` (an `ID3D11Buffer*`) into `RBP` and the first
//! constant (write offset / 16, 0 without constant-buffer offsetting) into
//! `EBX`, and copies the palette into the mapped ring with `memcpy`; right
//! after that call (+0x175, ys8.exe+0x2b975) it records command 4 with
//! `{RBP, slot, count, stage, EBX}`. `Cmd04_SetCB` (0x140018f00) binds that
//! payload with `VSSetConstantBuffers1(slot, 1, buffer, first, count)`, so
//! at the draw the context's cb1 is exactly `(RBP, EBX)` of the upload. The
//! only other uploads to stage 5 slot 1 come from `Mesh_UploadVSConstants`
//! (0x140010170), the engine default that hook replaces. The ring is 16
//! buffers of 1 MB (0x140012560), mapped with `WRITE_DISCARD` in turn by
//! `Gfx_RotateCB`, so a (buffer, first constant) pair comes back only after
//! about 16 MB of constants, several frames.
//!
//! # Why it works
//!
//! The palette is copied from its heap source at the moment the game copies
//! it into the ring, before the ring is unmapped, and kept under the same
//! (buffer, first constant) key the draw binds as cb1, as cb0's matrices are
//! kept. Each copy carries the traced frame it was made in, and copies more
//! than eight traced frames old are dropped, so a key the ring hands out
//! again never finds a stale palette and the map stays small.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::Relaxed};
use std::sync::{Arc, LazyLock, Mutex};

use grapnel::Context;

use super::{lock, log, tracing};
use crate::utils::{ModuleInfo, SignatureHook, find, hook_at};

/// Whether skinned meshes join the traced scene, switched with Numpad 1.
pub static SKINNED: AtomicBool = AtomicBool::new(true);

/// The palettes' largest size: 256 bones, the vertex shaders' `uBone[256]`.
const MAX_PALETTE: u32 = 256 * 64;

/// Traced frames a palette copy stays for.
const PALETTE_FRAMES: u32 = 8;

/// The traced frame count, which stamps each palette copy.
static GENERATION: AtomicU32 = AtomicU32::new(0);

/// Each bone palette uploaded, by (ring buffer, first constant), with the
/// generation it was copied in: rows of four floats, four per bone.
type Palette = Arc<[[f32; 4]]>;
type Palettes = HashMap<(usize, u32), (u32, Palette)>;
static PALETTES: LazyLock<Mutex<Palettes>> = LazyLock::new(Default::default);

/// Palettes copied since the last traced frame, and their size range in
/// bytes.
static RECORDED: AtomicU32 = AtomicU32::new(0);
static LARGEST: AtomicU32 = AtomicU32::new(0);
static SMALLEST: AtomicU32 = AtomicU32::new(u32::MAX);

/// For the test harness: the last frame's palettes copied and the largest
/// one's size in bytes.
#[cfg(feature = "autotest")]
pub static LAST_PALETTES: AtomicU32 = AtomicU32::new(0);
#[cfg(feature = "autotest")]
pub static LAST_PALETTE_BYTES: AtomicU32 = AtomicU32::new(0);

/// Copies a bone palette as `Gfx_UploadCB` copies it into the ring.
unsafe fn record(ctx: &Context) {
    if !tracing() || !SKINNED.load(Relaxed) || ctx.r13 as u32 != 5 || ctx.r15 as u32 != 1 {
        return;
    }
    let size = ctx.rdi as u32;
    if !(64..=MAX_PALETTE).contains(&size) || !size.is_multiple_of(64) {
        return;
    }
    let mut rows = vec![[0f32; 4]; size as usize / 16];
    unsafe { std::ptr::copy_nonoverlapping(ctx.r14 as *const u8, rows.as_mut_ptr().cast::<u8>(), size as usize) };
    let generation = GENERATION.load(Relaxed);
    lock(&PALETTES).insert((ctx.rbp as usize, ctx.rbx as u32), (generation, rows.into()));
    RECORDED.fetch_add(1, Relaxed);
    LARGEST.fetch_max(size, Relaxed);
    SMALLEST.fetch_min(size, Relaxed);
}

/// Starts a traced frame: counts the palettes copied since the last, and
/// drops the copies too old to be drawn.
pub(super) fn next_frame() {
    let (count, largest, smallest) = (RECORDED.swap(0, Relaxed), LARGEST.swap(0, Relaxed), SMALLEST.swap(u32::MAX, Relaxed));
    #[cfg(feature = "autotest")]
    {
        LAST_PALETTES.store(count, Relaxed);
        LAST_PALETTE_BYTES.store(largest, Relaxed);
    }
    let generation = GENERATION.fetch_add(1, Relaxed).wrapping_add(1);
    lock(&PALETTES).retain(|_, (made, _)| generation.wrapping_sub(*made) < PALETTE_FRAMES);
    static LOGGED: AtomicBool = AtomicBool::new(false);
    if count > 0 && (!LOGGED.swap(true, Relaxed) || generation.is_multiple_of(1800)) {
        log(&format!("rt: bone palettes {count}/frame, {smallest}..{largest} B"));
    }
}

/// Hooks `Gfx_UploadCB` right after it copies constants into the ring.
pub(super) fn hook(module: &ModuleInfo) -> bool {
    // MOVSXD R8,EDI; MOV RDX,R14; SHR EBX,4; CALL memcpy; then the hooked
    // MOVSXD RDX,[R12+0x644d8].
    const UPLOAD_CB_SIG: &str = "4C 63 C7    49 8B D6    C1 EB 04    E8 ?? ?? ?? ??    49 63 94 24 D8 44 06 00";
    let tag = "rt (bone palettes)";
    let Some(at) = find(module, &SignatureHook { tag, signature: UPLOAD_CB_SIG, offset: 0xe }) else { return false };
    hook_at(module, tag, at, |ctx| unsafe { record(ctx) })
}
