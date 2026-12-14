//! Button prompts.

use crate::utils::{ModuleInfo, SignatureHook, inject_hook, log_error, pattern_scan, rip_target};

/// GuideType values: the `pspbtn.itp` row blocks for Xbox and PlayStation glyphs.
static XBOX: u32 = 2;
static PLAYSTATION: u32 = 1;

/// Shows Xbox or PlayStation pad prompts to match the connected controller.
///
/// # How it was found
///
/// Pad glyphs come from `pspbtn.itp`, 64-px cells in row blocks: rows 0-3
/// PlayStation, 4-7 Xbox, 8-11 numbered buttons. The block is the PC setting
/// GuideType (1, 2, 0; settings.ini, default 1), read only through
/// `FUN_1401af8a0`, `MOV EAX,[RCX+0xf8]; RET`, with RCX = the PC settings
/// object. Its 20 call sites, in 10 functions, include the pad glyph drawer
/// `FUN_1402de0a0`, inline text icons (`FUN_1401de750`, `FUN_1401e4650`), help
/// pictures (`FUN_1400d2c20`, `FUN_140450bd0`), the button remap
/// `FUN_1400e8110` and the Settings page.
///
/// DirectInput opens the first game controller (`FUN_140028010`, reconnect
/// `FUN_140019800`) and classifies it by product name in the input manager at
/// CGlobal+0x16b2d0, clearing both flags when the device is lost:
///
/// ```text
/// strstr(name, "XBOX") || strstr(name, "Xbox")  -> byte +0x16b2d1 = 1
/// else strstr(name, "Wireless Controller")      -> byte +0x16b2d2 = 1  ; DualShock 4, DualSense
/// ```
///
/// CGlobal is reached through the global the keyboard/pad switch in
/// `FUN_1401d44d0` loads:
///
/// ```text
/// MOV RAX,[DAT_1406ca9d0]
/// MOV byte ptr [RAX+0x16b2d0],0x1   ; a pad button was pressed
/// ```
///
/// # Why it works
///
/// The hook sits on the getter's entry. For a classified pad it points RCX at
/// a value owned here, so the `MOV` returns 2 or 1 and every prompt follows the
/// controller, while the stored setting (and settings.ini) keep the player's
/// choice. Other pads keep the setting, e.g. 0 for numbered glyphs that follow
/// a custom mapping. Keyboard prompts are chosen before GuideType is read, so
/// the keyboard/pad switch is unchanged. A controller exposed through Steam
/// Input is named as an Xbox 360 pad and gets Xbox prompts.
pub fn match_controller(module: &ModuleInfo) -> bool {
    const CGLOBAL_LOAD_SIG: &str = "48 8B 05 ?? ?? ?? ??    C6 80 D0 B2 16 00 01";
    const GUIDE_TYPE_SIG: &str = "8B 81 F8 00 00 00    C3";
    const PAD_FLAGS: usize = 0x16b2d1;
    const GUIDE_TYPE: u64 = 0xf8;

    let Some(hit) = pattern_scan(module.address, CGLOBAL_LOAD_SIG) else {
        log_error("prompts: keyboard/pad switch not found");
        return false;
    };
    let cglobal_slot = rip_target(hit, 3, 7);
    let xbox = &raw const XBOX as u64 - GUIDE_TYPE;
    let playstation = &raw const PLAYSTATION as u64 - GUIDE_TYPE;

    let sig = SignatureHook { tag: "prompts", signature: GUIDE_TYPE_SIG, offset: 0 };
    inject_hook(true, module, &sig, move |ctx| {
        let cglobal = unsafe { *(cglobal_slot as *const usize) };
        // Settings screens can read GuideType before CGlobal exists.
        if cglobal == 0 {
            return;
        }
        let [xbox_pad, playstation_pad] = unsafe { *((cglobal + PAD_FLAGS) as *const [u8; 2]) };
        if xbox_pad != 0 {
            ctx.rcx = xbox;
        } else if playstation_pad != 0 {
            ctx.rcx = playstation;
        }
    })
}
