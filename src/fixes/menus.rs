//! Menus.

use std::sync::OnceLock;

use crate::fixes::commands::CANVAS_SCALE;
use crate::utils::{ModuleInfo, SignatureHook, detour_at, find, hook_at, rip_target};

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
/// width; the next screen bind recomputes it. With the centred HUD the curl
/// is drawn in the fit rect, which has that size; with `[hud] enable = false`
/// it stretches with the rest of the 2D.
pub fn fix_journal_page_turn(module: &ModuleInfo, h: i32) -> bool {
    const CREATE_SIG: &str = "8B 05 ?? ?? ?? ??    8B 0D ?? ?? ?? ??    89 45 20    89 45 50    48 8D 05";
    const CREATE_WIDTH_LOAD: usize = 6;
    const AFTER_CREATE_LOADS: usize = 12;
    const BIND_SIG: &str = "8B 05 ?? ?? ?? ??    45 33 C0    44 8B 0D ?? ?? ?? ??    33 D2    48 8B CB    89 44 24 20    E8";
    const AFTER_BIND_LOADS: usize = 16;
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
            unsafe { *((ctx.rbx as usize + CANVAS_SCALE) as *mut f32) = 1920.0 / width as f32 };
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
