//! XInput controllers.

use crate::fixes::window::game_in_front;
use crate::utils::{ModuleInfo, SignatureHook, find, hook_at, log, log_error, pattern_scan, pattern_scan_all, read, write_code};

/// Gives pad rumble the strength the game asks for, instead of a scrambled
/// value that is close only at full strength.
///
/// # How it was found
///
/// `FUN_140030130` sets the rumble of the first connected XInput pad through
/// `FUN_140409e60`, which clamps both motor strengths to 0..1, scales them
/// by 65535.0 (`DAT_1405a8cec`, read from the exe), stores the 16-bit
/// results, then multiplies each by 0x101, the factor that widens an 8-bit
/// value to 16 bits (the function prints "USHRT_MAX = %d" and
/// "UCHAR_MAX = %d" just before), and sends the low 16 bits to
/// `XInputSetState`:
///
/// ```text
/// MULSS     XMM8,[DAT_1405a8cec]          ; 65535.0
/// MULSS     XMM7,[DAT_1405a8cec]
/// CVTTSS2SI EAX,XMM8 / MOV [DAT_14070579c],AX
/// CVTTSS2SI EAX,XMM7 / MOV [DAT_14070579e],AX
/// ...
/// MOVZX     EDX,word ptr [DAT_14070579c]  ; sig start, 0x140409fdd
/// MOV       ECX,0x101                     <- MOV ECX,0x1
/// MOVZX     EAX,CX
/// IMUL      EDX,EAX
/// MOVZX     EAX,CX
/// MOVZX     ECX,word ptr [DAT_14070579e]
/// IMUL      ECX,EAX
/// ...       store DX and CX back, CALL XInputSetState
/// ```
///
/// Truncated to 16 bits, `v * 0x101` is `(v + (v << 8)) mod 65536`. Full
/// strength (65535) comes out as 65279, close to right, but 0.1 (6553) comes
/// out as 45721, about 70%, and 0.5 (32767) as 32511. `FUN_14040ab50`
/// re-sends the stored words while the effect lasts.
///
/// # Why it works
///
/// With the immediate 1, both multiplies keep their value, so the motors get
/// `strength * 65535`, the 0..65535 range `XINPUT_VIBRATION` takes, and the
/// re-sent words match. The stop path (the separate `XInputSetState` with
/// zero speeds at 0x14040a047) and the DirectInput
/// force-feedback effect, which `FUN_140030130` sets from the clamped
/// floats, are unchanged. Nothing here depends on the aspect ratio.
pub fn fix_rumble_strength(module: &ModuleInfo) -> bool {
    const WIDEN_SIG: &str = "0F B7 15 ?? ?? ?? ??    B9 01 01 00 00    0F B7 C1    0F AF D0";
    const IMM_OFFSET: usize = 8;

    let Some(hit) = pattern_scan(module.address, WIDEN_SIG) else {
        log_error("pad (rumble strength): 0x101 widening not found");
        return false;
    };
    write_code(hit + IMM_OFFSET, &1u32.to_le_bytes());
    log(&format!("pad (rumble strength): widening removed @ {}+{:x}", module.name, module.rva(hit)));
    true
}

/// Counts LT and RT as pressed only past XInput's trigger threshold of 30
/// (`XINPUT_GAMEPAD_TRIGGER_THRESHOLD`), so a trigger that rests slightly
/// above zero no longer holds its action down.
///
/// # How it was found
///
/// `FUN_14001eb40` (`Input_ReadPad`) turns the triggers of all four XInput
/// slots into the button bits 0x80 (right) and 0x40 (left). It is the
/// game's only read of an XInput trigger: the other `XInputGetState` callers,
/// `FUN_14040abd0` and the co-op reads in `FUN_140288610`, test buttons
/// only.
///
/// ```text
/// CALL XInputGetState(slot, &state)   ; XINPUT_STATE at RSP+0x70
/// TEST EAX,EAX / JNZ next
///                                     ; sig start, 0x1400200eb
/// CMP  byte ptr [RSP+0x77],R14B       ; bRightTrigger, R14 = 0   <- CMP byte ptr [RSP+0x77],0x1E
/// JZ   +3                                                        <- JBE +3
/// OR   EBX,R15D                       ; right-trigger bit
/// CMP  byte ptr [RSP+0x76],R14B       ; bLeftTrigger             <- CMP byte ptr [RSP+0x76],0x1E
/// JZ   +3                                                        <- JBE +3
/// OR   EBX,0x40                       ; left-trigger bit
/// ```
///
/// # Why it works
///
/// Each 5-byte `CMP` against the zero register becomes a 5-byte `CMP`
/// against the immediate 30, and each `JZ` the 2-byte `JBE`, so a bit is set
/// only for a trigger value above 30, the test Microsoft's XInput guide
/// gives. Every instruction keeps its length, so both branch targets
/// (0x1400200f5 and 0x1400200ff) still start instructions. A full pull reads
/// 255, so every normal press still counts. The stack offsets of the two
/// trigger bytes are wildcarded in the signature and copied into the new
/// `CMP`s. Nothing here depends on the aspect ratio.
pub fn apply_trigger_threshold(module: &ModuleInfo) -> bool {
    const TRIGGER_TEST_SIG: &str = "44 38 74 24 ??    74 03    41 0B DF    44 38 74 24 ??    74 03    83 CB 40";
    const XINPUT_GAMEPAD_TRIGGER_THRESHOLD: u8 = 30;
    const JBE_SHORT: u8 = 0x76;

    let Some(hit) = pattern_scan(module.address, TRIGGER_TEST_SIG) else {
        log_error("pad (trigger threshold): trigger tests not found");
        return false;
    };
    for test in [hit, hit + 10] {
        let disp = unsafe { read::<u8>(test + 4) };
        write_code(test, &[0x80, 0x7C, 0x24, disp, XINPUT_GAMEPAD_TRIGGER_THRESHOLD, JBE_SHORT]);
    }
    log(&format!("pad (trigger threshold): threshold 30 @ {}+{:x}", module.name, module.rva(hit)));
    true
}

/// Gives the second co-op player's sticks the XInput default dead zone, 7849
/// of 32768 (24%), instead of 12800 (39%) that left them at three quarters of
/// the first player's speed.
///
/// # How it was found
///
/// With a partner pad connected, the stick getters `FUN_1401d48c0`,
/// `FUN_1401d49c0` (left X, Y), `FUN_1401d4ad0`, `FUN_1401d4c10` (left X, Y
/// with the d-pad) and `FUN_1401d5f40`, `FUN_1401d6040` (right X, Y) read the
/// partner's raw stick from the XINPUT_STATE at CGame+0x2e620c. Each takes
/// its magnitude, removes a dead zone and divides by a constant:
///
/// ```text
/// MOVSX R8D,word ptr [RCX+0x2e6214]  ; sThumbLX (+0x2e6216 LY, +0x2e6218 RX, +0x2e621a RY)
/// MOV   EAX,R8D / CDQ / XOR EAX,EDX / SUB EAX,EDX   ; |x|
/// LEA   ECX,[RAX-0x3200]             ; sig start      <- LEA ECX,[RAX-0x1EA9]
/// MOV   EAX,0x13e22cbd               ; x / 206.6 (or its negation)
/// ```
///
/// The dead zone is 0x3200 = 12800, and the scale tops out at 96, where the
/// first player's values are rescaled past their dead zone to 127. The six
/// getters are the only code with this `LEA`.
///
/// # Why it works
///
/// The dead zone immediate becomes -7849, so a deflection past 24% moves the
/// partner, and a full deflection reaches 120.
/// Only the 32-bit immediate changes, so every instruction keeps its length.
/// Nothing here depends on the aspect ratio.
pub fn match_partner_dead_zone(module: &ModuleInfo) -> bool {
    const DEAD_ZONE_SIG: &str = "8D 88 00 CE FF FF";
    const XINPUT_GAMEPAD_LEFT_THUMB_DEADZONE: i32 = 7849;
    const GETTERS: usize = 6;

    let sites = pattern_scan_all(module.address, DEAD_ZONE_SIG);
    if sites.len() != GETTERS {
        log_error(&format!("pad (partner dead zone): found {} sites, expected {GETTERS}", sites.len()));
        return false;
    }
    for &site in &sites {
        write_code(site + 2, &(-XINPUT_GAMEPAD_LEFT_THUMB_DEADZONE).to_le_bytes());
    }
    log(&format!("pad (partner dead zone): {GETTERS} sticks set to 7849 @ {}+{:x}", module.name, module.rva(sites[0])));
    true
}

/// Ignores the second co-op player's pad while another application's window
/// is in front.
///
/// # How it was found
///
/// `FUN_140288610` (`GameMain_Update`) reads the partner pad every update in
/// co-op. With a partner slot set it reads that slot:
///
/// ```text
/// MOV  ECX,[R14+0x2e6230]            ; partner slot
/// LEA  RDX,[R14+0x2e620c]            ; XINPUT_STATE
/// CALL XInputGetState
/// TEST byte ptr [R14+0x2e6210],0x10  ; sig +0xc: buttons, Start   <- hook
/// JZ   done
/// TEST byte ptr [R14+0x2e6220],0x10  ; previous state
/// ```
///
/// Without one (slot -1) it polls all four slots into an array at
/// `DAT_1406cb4c0` for a Start press, which makes that pad the partner:
///
/// ```text
/// CALL XInputGetState                ; slot EDI, state R12+RBX
/// TEST byte ptr [R12+RBX+0x4],0x10   ; join sig +0x5: Start    <- hook
/// LEA  RAX,[IMAGE_DOS_HEADER]
/// JZ   next
/// TEST byte ptr [RAX+RBX+0x6cb484],0x10  ; previous state
/// ```
///
/// The first player's pad goes through the pad merger, which stops reading
/// while another window is in front; these reads have no such gate, so the
/// partner keeps playing, and a Start press joins one, from the background.
///
/// # Why it works
///
/// Before each Start test, a hook clears the buttons, both triggers and the
/// four sticks of the state just read (CGame+0x2e6210..0x2e621b, or
/// R12+RBX+0x4..0xf) when the foreground window is not this process's, so
/// the pad reads as released and no press edge forms, Start included. R14 is
/// the CGame object; R12 and RBX survive the call. Back in front, the next
/// read fills them again. Nothing here depends on the aspect ratio.
pub fn ignore_partner_unfocused(module: &ModuleInfo) -> bool {
    const PARTNER_READ_SIG: &str = "49 8D 96 0C 62 2E 00    E8 ?? ?? ?? ??    41 F6 86 10 62 2E 00 10    0F 84 ?? ?? ?? ??    41 F6 86 20 62 2E 00 10";
    const AFTER_READ: usize = 12;
    const JOIN_READ_SIG: &str = "E8 ?? ?? ?? ??    41 F6 44 1C 04 10    48 8D 05 ?? ?? ?? ??    74 1C    F6 84 18 ?? ?? ?? ?? 10";
    const AFTER_JOIN_READ: usize = 5;
    const GAMEPAD: usize = 0x2e6210;
    const GAMEPAD_IN_STATE: usize = 4;
    const GAMEPAD_LEN: usize = 12;

    let tag = "pad (partner background input)";
    let (Some(partner), Some(join)) = (
        find(module, &SignatureHook { tag, signature: PARTNER_READ_SIG, offset: AFTER_READ }),
        find(module, &SignatureHook { tag, signature: JOIN_READ_SIG, offset: AFTER_JOIN_READ }),
    ) else {
        return false;
    };
    hook_at(module, tag, partner, |ctx| {
        if !game_in_front() {
            unsafe { std::ptr::write_bytes((ctx.r14 as usize + GAMEPAD) as *mut u8, 0, GAMEPAD_LEN) };
        }
    }) && hook_at(module, tag, join, |ctx| {
        if !game_in_front() {
            let state = (ctx.r12 + ctx.rbx) as usize;
            unsafe { std::ptr::write_bytes((state + GAMEPAD_IN_STATE) as *mut u8, 0, GAMEPAD_LEN) };
        }
    })
}
