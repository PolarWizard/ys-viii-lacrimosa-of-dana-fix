//! How characters show when the camera comes near them.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

use windows::Win32::UI::Input::KeyboardAndMouse::VK_HOME;

use crate::fixes::window::{dev_key, game_in_front};
use crate::utils::{ModuleInfo, SignatureHook, detour_at, find, log};

/// Whether characters stay drawn near the camera; Home switches back to the
/// game's fades to compare.
static KEEP: AtomicBool = AtomicBool::new(true);
static KEY_DOWN: AtomicBool = AtomicBool::new(false);

type ForcedFadeFn = unsafe extern "system" fn(usize) -> u64;
static FORCED_FADE: OnceLock<ForcedFadeFn> = OnceLock::new();

const NEAR_FADE: usize = 0xcdc;
const FORCE_FADE_OUT: usize = 0xf0c;

/// Called once per drawn frame from the main loop: Home, edge-triggered with
/// the game window in front, switches between kept and the game's fades.
pub fn poll_key() {
    let down = dev_key(VK_HOME);
    if down && !KEY_DOWN.swap(down, Relaxed) && game_in_front() {
        let keep = !KEEP.fetch_xor(true, Relaxed);
        log(&format!("characters: near fade {} (Home)", if keep { "off" } else { "the game's" }));
    }
    KEY_DOWN.store(down, Relaxed);
}

unsafe extern "system" fn forced_fade(actor: usize) -> u64 {
    unsafe {
        if KEEP.load(Relaxed) && *((actor + FORCE_FADE_OUT) as *const u8) == 0 {
            let alpha = (actor + NEAR_FADE) as *mut f32;
            *alpha = (*alpha + 0.2).clamp(0.0, 1.0);
            return 1;
        }
        FORCED_FADE.get().map_or(0, |original| original(actor))
    }
}

/// Keeps characters drawn when the camera comes near them, instead of fading
/// them out while it is still clear of their body, and keeps a party member
/// drawn when it stands between the camera and the leader.
///
/// # How it was found
///
/// Every character's step calls virtual slot 33 (+0x108), whose variants fade
/// the near-fade alpha (+0xcdc, 0..1, 0.2 per step) out while the camera is
/// "near" and back in otherwise. `CCharMgr::UpdateNearFade` (0x140220b60;
/// NPCs and ordinary monsters) fades within 1.5 x the character's size of the
/// eye, `CPlayer::UpdateNearFade` (0x140220c70) also fades a party member
/// standing between the camera and the leader at any distance, and some large
/// monsters use 0.35 x size. All of them first call
/// `Actor_UpdateNearFadeForcedOnly` (0x140220ea0) and return if it does:
///
/// ```text
/// CMP  byte [RCX+0xf0c],0      ; CWK_FORCECLIP_ON: script fade-out
/// JZ   not_forced
/// ...                          ; alpha -= 0.2, return 1
/// not_forced:
/// TEST [CGame+0x2ebbb0],0x8000
/// JNZ  fade_in
/// CMP  byte [RCX+0xf0b],0      ; CWK_NEARCLIP_OFF: script near-fade off
/// JNZ  fade_in
/// XOR  AL,AL                   ; return 0: the caller runs its own test
/// RET
/// fade_in:                     ; alpha += 0.2, return 1
/// ```
///
/// The other 32 overrides (bosses and large monsters) fade only while the eye
/// is inside one of the body's part boxes, and do not call it.
///
/// # Why it works
///
/// The detour answers as if every character had its near fade turned off by
/// script: the alpha climbs back to 1 and the caller skips its own test. A
/// script fade-out (+0xf0c) still goes through the game's function.
pub fn keep_near_characters(module: &ModuleInfo) -> bool {
    const FORCED_FADE_SIG: &str = "80 B9 0C 0F 00 00 00    74 12    F3 0F 10 89 DC 0C 00 00    F3 0F 5C 0D ?? ?? ?? ??    EB 2F    \
         48 8B 05 ?? ?? ?? ??    F7 80 B0 BB 2E 00 00 80 00 00    75 0C";
    let sig = SignatureHook { tag: "characters (near fade)", signature: FORCED_FADE_SIG, offset: 0 };
    let Some(at) = find(module, &sig) else { return false };
    let Some(original) = detour_at(module, sig.tag, at, forced_fade as *const u8) else { return false };
    let _ = FORCED_FADE.set(unsafe { std::mem::transmute::<usize, ForcedFadeFn>(original) });
    true
}
