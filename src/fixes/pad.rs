//! XInput controllers.

use crate::utils::{ModuleInfo, log, log_error, pattern_scan, write_code};

/// Gives pad rumble the strength the game asks for, instead of a value that
/// is right only at full strength.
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
/// Truncated to 16 bits, `v * 0x101` is `(v + (v << 8)) mod 65536`. Only
/// 65535 (full strength) survives: 0.1 (6553) comes out as 45721, about 70%,
/// and 0.5 (32767) as 32511. `FUN_14040ab50` re-sends the stored words while
/// the effect lasts.
///
/// # Why it works
///
/// With the immediate 1, both multiplies keep their value, so the motors get
/// `strength * 65535`, the 0..65535 range `XINPUT_VIBRATION` takes, and the
/// re-sent words match. Full strength, the stop path (the separate
/// `XInputSetState` with zero speeds at 0x14040a047) and the DirectInput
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
