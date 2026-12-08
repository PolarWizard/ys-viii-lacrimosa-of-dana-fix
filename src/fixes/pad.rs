//! XInput controllers.

use crate::utils::{ModuleInfo, log, log_error, pattern_scan, read, write_code};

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
