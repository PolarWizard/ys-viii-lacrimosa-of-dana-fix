//! The resolution the game renders at.

use crate::utils::{ModuleInfo, SignatureHook, inject_hook, log};

/// Forces the configured output resolution, overriding `settings.ini`.
///
/// # How it was found
///
/// `ResolutionWidth` has a single xref, in the settings loader `FUN_1401afbb0`
/// (`GetPrivateProfileIntA("Settings", "ResolutionWidth", ...)`), which stores
/// width/height at PC-system +0xe0/+0xe4. Its only caller is the graphics init
/// `FUN_140023350`, which immediately fetches the settings block
/// (`FUN_1401af650`: `return this + 0xd8`, so width/height sit at block
/// +0x8/+0xc) and derives the frame size from it:
///
/// ```text
/// CALL FUN_1401afbb0          ; parse settings.ini
/// ...
/// CALL <PC-system getter>
/// MOV  RCX,RAX
/// CALL FUN_1401af650          ; RAX = settings block
///                             <- hook
/// LEA  RDX,[RSP+0x78]
/// MOV  RCX,RAX
/// CALL FUN_1401b5910          ; internal render size from block+0x8/+0xc
/// MOV  EAX,[RSP+0x78]
/// MOV  [DAT_14068d03c],EAX
/// ```
///
/// # Why it works
///
/// Nothing has consumed the two fields yet, and every size the frame depends on
/// is derived from them afterwards: the internal render size (next call), the
/// swap-chain globals `DAT_14068d034/038` (set from the block a few
/// instructions later), the startup window-mode apply `FUN_1401b2d60` (window
/// and back-buffer size, all window modes), and the second render-size
/// computation in `FUN_1401c3f60`, which runs after graphics init returns. The
/// hook fires once, during startup.
pub fn force_resolution(module: &ModuleInfo, w: u32, h: u32) -> bool {
    const SETTINGS_FETCH_SIG: &str = "E8 ?? ?? ?? ??    48 8B C8    E8 ?? ?? ?? ??    48 8D 54 24 ??    48 8B C8    \
         E8 ?? ?? ?? ??    8B 44 24 ??    89 05 ?? ?? ?? ??";
    const AFTER_FETCH: usize = 13;

    let sig = SignatureHook { tag: "force_resolution", signature: SETTINGS_FETCH_SIG, offset: AFTER_FETCH };
    inject_hook(true, module, &sig, move |ctx| {
        let settings = ctx.rax as usize;
        unsafe {
            *((settings + 0x8) as *mut u32) = w;
            *((settings + 0xc) as *mut u32) = h;
        }
        log(&format!("force_resolution: rendering at {w}x{h}"));
    })
}
