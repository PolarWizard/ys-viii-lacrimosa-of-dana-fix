//! The one engine function the fixes call: the render-command recorder.
//!
//! # How it was found
//!
//! The game's viewport setter `FUN_1403a5570(renderer, l, t, r, b)` stores the
//! rect in the renderer and then records the command:
//!
//! ```text
//! MOV  [RCX+0x64498],EAX   ; viewport width  (divisor in the 2D NDC conversion)
//! ...
//! MOV  EDX,0xd             ; command type: viewport
//! MOV  [RCX+0x6449c],EAX   ; viewport height (divisor in the 2D NDC conversion)
//! LEA  R8D,[RDX+0x3]       ; payload size 0x10
//! CALL FUN_140012180       ; record(renderer, type, size, &{l, t, r, b})
//! ```
//!
//! On replay, type 0xd is `RSSetScissorRects` + `RSSetViewports({l, t, r-l,
//! b-t, 0, 1})`.
//!
//! # Why the recorder and not the setter
//!
//! The setter's width/height stores change the divisor in the 2D conversion
//! (`x * (1920/output_w) / (+0x64498 / 2) - 1`) for everything recorded after
//! it. The recorder only appends the entry: for type 0xd it has no side
//! effects, and `FUN_140012280` copies the payload into the list's own arena,
//! so a stack payload is fine.

use std::sync::OnceLock;

use crate::utils::{ModuleInfo, log, log_error, pattern_scan, rip_target};

/// `FUN_140012180(renderer, type, size, payload)`.
type RecordCommandFn = unsafe extern "C" fn(renderer: usize, kind: i32, size: u32, payload: *const i32);

static RECORD_COMMAND: OnceLock<RecordCommandFn> = OnceLock::new();

/// Resolves the recorder from the `CALL rel32` at the end of the viewport
/// setter. The recorder's own prologue is too generic to sign; the setter's
/// tail (type 0xd, the height store, size `0xd + 3`) is unique.
pub fn init(module: &ModuleInfo) -> bool {
    const RECORDER_CALL_SIG: &str = "BA 0D 00 00 00    89 81 ?? ?? ?? ??    44 8D 42 03    E8 ?? ?? ?? ??";
    const CALL_OFFSET: usize = 15;

    let Some(hit) = pattern_scan(module.address, RECORDER_CALL_SIG) else {
        log_error("commands: recorder not found");
        return false;
    };
    let recorder = rip_target(hit + CALL_OFFSET, 1, 5);
    let _ = RECORD_COMMAND.set(unsafe { std::mem::transmute::<usize, RecordCommandFn>(recorder) });
    log(&format!("commands: recorder @ {}+{:x}", module.name, module.rva(recorder)));
    true
}

/// Records a viewport command for `(x, y, w, h)` into `renderer`'s command list.
pub fn record_viewport(renderer: usize, x: i32, y: i32, w: i32, h: i32) {
    let Some(record) = RECORD_COMMAND.get() else { return };
    let payload = [x, y, x + w, y + h];
    unsafe { record(renderer, 0xd, size_of_val(&payload) as u32, payload.as_ptr()) };
}
