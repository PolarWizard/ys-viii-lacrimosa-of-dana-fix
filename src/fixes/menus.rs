//! Menus.

use std::sync::OnceLock;

use crate::utils::{ModuleInfo, SignatureHook, detour_at, find, hook_at, log_error, pattern_scan_all, rip_target};

/// `FUN_1400b9390(menu, layer)`: the journal's page-curl draw.
type PageCurlFn = unsafe extern "system" fn(u64, u64);

static PAGE_CURL: OnceLock<PageCurlFn> = OnceLock::new();
/// The output-width global and the 16:9 width the curl is shown instead.
static CURL_WIDTH: OnceLock<(usize, i32)> = OnceLock::new();

unsafe extern "system" fn page_curl(menu: u64, layer: u64) {
    let (Some(original), Some(&(global, width))) = (PAGE_CURL.get(), CURL_WIDTH.get()) else {
        return;
    };
    let output_width = global as *mut i32;
    unsafe {
        let saved = output_width.read();
        output_width.write(width);
        original(menu, layer);
        output_width.write(saved);
    }
}

/// Draws the journal's page turn as on a 16:9 screen, so the page does not
/// show squashed and repeated on wider ones.
///
/// # How it was found
///
/// The journal (adventure diary, menu type 9, `mdiary.rsb` -> `dir_book.rsb`)
/// turns pages with a curl: the RSF op `FUN_1400b91b0` (cases 7/8) calls
/// `FUN_1400b9390`, which composites the page captured in the RSF render
/// targets `_dcap1`/`_dcap2` (CRsfMgr+0xbb8/+0xbc0). Creation, binding and the
/// curl all size themselves from the output size (`DAT_14068d034` x
/// `DAT_14068d038`):
///
/// ```text
/// FUN_1400cacc0 (create, lazily on first use):
///   MOV  EAX,[height]
///   MOV  ECX,[width]           <- hook after: ECX = 16:9 width
/// FUN_1400c9f60 (bind; RBX = renderer):
///   CALL FUN_1401c22f0         ; bind as a canvas-mode target
///   ...
///   MOV  EAX,[height]
///   XOR  R8D,R8D
///   MOV  R9D,[width]           <- hook after: R9D = 16:9 width, canvas scale
///   ...
///   CALL FUN_1403a5570         ; viewport (0, 0, width, height)
/// FUN_1400b9390 (curl):
///   scale = width / 1920       ; one scale for both axes
///   v = (scale * canvas_y + offset) / capture height
/// ```
///
/// # Why it works
///
/// The curl's single scale equals height / 1080 only at the 16:9 width; wider,
/// v runs past 1 (to 2 at 32:9) and the wrapping sampler repeats the page at
/// half height. Creating and binding the captures at height * 16 / 9 and
/// showing the curl that width, swapped into the global for the duration of
/// the call (the curl reads it 18 times), reproduces the 16:9 layout exactly.
/// The bind (`FUN_140013d70` through `FUN_1401c22f0`) sets the converters'
/// divisor (R+0x64498) to the target's width but the canvas scale R+0x644e8 to
/// 1920 / screen width, so the hook also sets that scale to 1920 / the 16:9
/// width; the next screen bind recomputes it. The curl is drawn in the fit
/// rect, which has that size.
pub fn fix_journal_page_turn(module: &ModuleInfo, h: i32) -> bool {
    const CREATE_SIG: &str = "8B 05 ?? ?? ?? ??    8B 0D ?? ?? ?? ??    89 45 20    89 45 50    48 8D 05";
    const CREATE_WIDTH_LOAD: usize = 6;
    const AFTER_CREATE_LOADS: usize = 12;
    const BIND_SIG: &str = "8B 05 ?? ?? ?? ??    45 33 C0    44 8B 0D ?? ?? ?? ??    33 D2    48 8B CB    89 44 24 20    E8";
    const AFTER_BIND_LOADS: usize = 16;
    const CANVAS_SCALE_X: usize = 0x644e8;
    const CURL_SIG: &str =
        "48 8B C4    55    56    57    41 54    41 55    41 56    41 57    48 8D A8 98 FD FF FF    48 81 EC 30 03 00 00";

    let create = SignatureHook { tag: "journal_page_turn (create)", signature: CREATE_SIG, offset: 0 };
    let bind = SignatureHook { tag: "journal_page_turn (bind)", signature: BIND_SIG, offset: AFTER_BIND_LOADS };
    let curl = SignatureHook { tag: "journal_page_turn (curl)", signature: CURL_SIG, offset: 0 };
    let (Some(create_at), Some(bind_at), Some(curl_at)) = (find(module, &create), find(module, &bind), find(module, &curl))
    else {
        return false;
    };
    let width = h * 16 / 9;
    if !(hook_at(module, create.tag, create_at + AFTER_CREATE_LOADS, move |ctx| ctx.rcx = width as u64)
        && hook_at(module, bind.tag, bind_at, move |ctx| {
            ctx.r9 = width as u64;
            unsafe { *((ctx.rbx as usize + CANVAS_SCALE_X) as *mut f32) = 1920.0 / width as f32 };
        }))
    {
        return false;
    }
    let _ = CURL_WIDTH.set((rip_target(create_at + CREATE_WIDTH_LOAD, 2, 6), width));
    let Some(original) = detour_at(module, curl.tag, curl_at, page_curl as *const u8) else {
        return false;
    };
    let _ = PAGE_CURL.set(unsafe { std::mem::transmute::<usize, PageCurlFn>(original) });
    true
}

/// Gives the world map the 16:9 aspect of the region it is drawn in.
///
/// # How it was found
///
/// The world map menu (warp map) builds its perspective in `FUN_1403169d0`
/// from the output size, and its mouse-picking projection in `FUN_14030f290`
/// from the internal render size (`DAT_1406ca9c0`/`DAT_1406ca9c4`), with the
/// same instruction sequence:
///
/// ```text
/// MOVD     XMM2,[width]
/// CVTDQ2PS XMM2,XMM2
/// MOVD     XMM0,[height]
/// CVTDQ2PS XMM0,XMM0
/// DIVSS    XMM2,XMM0           ; aspect = width / height
///                              <- hook
/// MOVSS    XMM1,[fov]
/// ...
/// CALL     FUN_1401cef80       ; perspective(fov, aspect, near, far)
/// ```
///
/// # Why it works
///
/// The map is drawn in the fit rect, which is 16:9, so an aspect of
/// width / height (3.56 at 32:9) squeezed it 2x horizontally, and picking used
/// the same wrong projection. Setting XMM2 to 16/9 at both sites matches the
/// region; the map's markers are projected with the same matrices and follow.
pub fn fix_world_map_aspect(module: &ModuleInfo) -> bool {
    const ASPECT_SIG: &str =
        "66 0F 6E 15 ?? ?? ?? ??    0F 5B D2    66 0F 6E 05 ?? ?? ?? ??    0F 5B C0    F3 0F 5E D0    F3 0F 10 0D";
    const AFTER_DIVIDE: usize = 26;

    let sites = pattern_scan_all(module.address, ASPECT_SIG);
    if sites.len() != 2 {
        log_error(&format!("world_map_aspect: expected 2 perspective sites, found {}", sites.len()));
        return false;
    }
    sites.into_iter().all(|site| {
        hook_at(module, "world_map_aspect", site + AFTER_DIVIDE, |ctx| {
            ctx.xmm2.f32()[0] = 16.0 / 9.0;
        })
    })
}
