//! What the game reports when something goes wrong: the engine's own
//! warnings, the dump its crash handler writes, and a dump of a panic in
//! this fix's hooks.

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::fs::File;
use std::os::windows::io::AsRawHandle;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Mutex, PoisonError};
use std::time::{Duration, Instant};

use windows::Win32::System::LibraryLoader::{GetModuleHandleW, GetProcAddress};
use windows::Win32::System::Threading::{GetCurrentProcess, GetCurrentProcessId};
use windows::core::{s, w};

use crate::utils::{ModuleInfo, SignatureHook, find, hook_at, log, log_error, read, readable, write_code};

/// The longest message written, in bytes, and the longest string read for it.
const MAX_LINE: usize = 512;
/// The type of every dump: `MiniDumpWithDataSegs | MiniDumpWithUnloadedModules
/// | MiniDumpWithIndirectlyReferencedMemory | MiniDumpWithThreadInfo`
/// (see [`write_full_crash_dumps`]).
const DUMP_TYPE: u32 = 0x1061;
/// Lines written for one format before the repeat summary takes over.
const FIRST_LINES: u32 = 5;
/// After the first lines, the shortest time between two lines of one format.
const REPEAT_INTERVAL: Duration = Duration::from_secs(5);

/// How often one format has been logged.
struct Repeats {
    written: u32,
    calls: u32,
    last: Instant,
}

impl Repeats {
    fn new(now: Instant) -> Self {
        Self { written: 0, calls: 0, last: now }
    }

    /// Counts a call at `now`. Returns how many calls the line to write now
    /// stands for, or `None` to stay quiet.
    fn admit(&mut self, now: Instant) -> Option<u32> {
        self.calls = self.calls.saturating_add(1);
        if self.written >= FIRST_LINES && now.duration_since(self.last) < REPEAT_INTERVAL {
            return None;
        }
        self.written = self.written.saturating_add(1);
        self.last = now;
        Some(std::mem::take(&mut self.calls))
    }
}

/// Every message seen so far, keyed by its format's address in the exe, or
/// by its call site for a format built at run time.
static SEEN: Mutex<BTreeMap<u64, Repeats>> = Mutex::new(BTreeMap::new());

/// The C string at `ptr`, at most `max` bytes of it, or `None` if its first
/// byte is unreadable. Each page is checked before it is read, so the string
/// stops at the first unreadable page.
fn read_c_string(ptr: usize, max: usize) -> Option<Vec<u8>> {
    let mut out = Vec::new();
    for i in 0..max {
        let at = ptr.checked_add(i)?;
        if (i == 0 || at % 0x1000 == 0) && !readable(at, 1) {
            return (i > 0).then_some(out);
        }
        match unsafe { read::<u8>(at) } {
            0 => break,
            b => out.push(b),
        }
    }
    Some(out)
}

/// Formats `format` with the two conversions the engine's messages use:
/// `%d` and `%s` take the next of `args` (RDX, R8, R9 at the call), past
/// which they print `?`; `%%` is a `%`, and any other `%` is copied as it is.
/// `string` reads the C string behind a `%s` pointer. Output stops at
/// [`MAX_LINE`] bytes.
fn format_printf(format: &[u8], args: &[u64], string: impl Fn(u64) -> Option<Vec<u8>>) -> Vec<u8> {
    let mut out = Vec::new();
    let mut args = args.iter().copied();
    let mut i = 0;
    while i < format.len() && out.len() < MAX_LINE {
        let piece = match (format[i], format.get(i + 1)) {
            (b'%', Some(b'%')) => b"%".to_vec(),
            (b'%', Some(&conversion @ (b'd' | b's'))) => match (conversion, args.next()) {
                (_, None) => b"?".to_vec(),
                (b'd', Some(v)) => (v as i32).to_string().into_bytes(),
                (_, Some(0)) => b"(null)".to_vec(),
                (_, Some(v)) => string(v).unwrap_or_else(|| format!("(bad pointer {v:#x})").into_bytes()),
            },
            (byte, _) => {
                out.push(byte);
                i += 1;
                continue;
            }
        };
        out.extend_from_slice(&piece);
        i += 2;
    }
    out.truncate(MAX_LINE);
    out
}

/// `bytes` as one log line: tabs and line breaks become spaces, other bytes
/// outside printable ASCII (Shift-JIS text, binary garbage) become `\xNN`.
fn printable(bytes: &[u8]) -> String {
    let mut line = String::new();
    for &b in bytes {
        match b {
            b'\n' | b'\r' | b'\t' => line.push(' '),
            0x20..=0x7e => line.push(b as char),
            _ => line.push_str(&format!("\\x{b:02X}")),
        }
    }
    line.trim().to_string()
}

/// Writes the engine's own warnings into this fix's log: the first five
/// lines of each message, then at most one line per message every 5
/// seconds, with the number of calls it stands for.
///
/// # How it was found
///
/// `FUN_14029b670` has 946 call sites in 561 functions. Each passes a message
/// about something the engine gave up on: "tex load over", "mem tarine",
/// "CNode::AddCue() : COMMON_MAXCUE tarin.", "invalid fish id: %d",
/// "cannot loadobj %s". The shipped build compiled its body out:
///
/// ```text
/// MOV  [RSP+0x10],RDX     ; spill the variadic registers
/// MOV  [RSP+0x18],R8
/// MOV  [RSP+0x20],R9
/// SUB  RSP,0x18
/// ADD  RSP,0x18
/// RET
/// ```
///
/// The spills mark a variadic printf-style function: the format in RCX, the
/// arguments in RDX, R8, R9, then on the stack. The literal formats use only
/// `%d` and `%s`, at most three per message. 112 call sites pass a string
/// the caller built on its own stack, and two in the model loaders
/// (0x14038badc, 0x14038f70a) pass a node or motion name right after "node
/// over". The allocator `FUN_1403c9110`
/// passes "mem tarine" when its 3000 MB arena has no free block of the size
/// asked for, and RDX still holds that size at the call (`MOV RDX,RDI` for
/// the empty `FUN_1403c9500` just before it).
///
/// # Why it works
///
/// A hook on the entry sees the caller's registers: the format in RCX and
/// arguments 1-3 in RDX, R8 and R9, all that a message passes. The formatter
/// fills `%d` and `%s` from them in order and copies any other `%` as it is.
/// It checks each page of the format and of a `%s` string with
/// `VirtualQuery` before reading it, and stops at 512 bytes, so a stray `%`
/// in a built string prints garbage instead of crashing. The body stays
/// empty, so the game runs as before.
/// Messages are counted by format address, so a message fired every frame
/// costs one line per 5 seconds. A format outside the exe image (built on
/// the stack, or a name passed as the format after "node over") is
/// counted by the return address at `[RSP]` instead, so the count stays
/// bounded by the call sites. It applies at every aspect ratio: the
/// messages have nothing to do with the output size.
pub fn log_engine_messages(module: &ModuleInfo) -> bool {
    const LOG_PRINT_SIG: &str = "48 89 54 24 10    4C 89 44 24 18    4C 89 4C 24 20    48 83 EC 18    48 83 C4 18    C3";

    let tag = "diagnostics (engine log)";
    let Some(entry) = find(module, &SignatureHook { tag, signature: LOG_PRINT_SIG, offset: 0 }) else {
        return false;
    };
    let base = module.address.0 as usize;
    // SizeOfImage, at +0x50 in the PE32+ optional header.
    let image = base..base + unsafe { read::<u32>(base + read::<u32>(base + 0x3c) as usize + 0x50) } as usize;
    hook_at(module, tag, entry, move |ctx| {
        // A format built at run time has no fixed address: its call site stands in for it.
        let key = if image.contains(&(ctx.rcx as usize)) { ctx.rcx } else { unsafe { read::<u64>(ctx.rsp as usize) } };
        let now = Instant::now();
        let mut seen = SEEN.lock().unwrap_or_else(PoisonError::into_inner);
        let Some(calls) = seen.entry(key).or_insert_with(|| Repeats::new(now)).admit(now) else { return };
        drop(seen);
        let Some(format) = read_c_string(ctx.rcx as usize, MAX_LINE) else {
            log(&format!("engine: unreadable format pointer {:#x}", ctx.rcx));
            return;
        };
        let mut text = format_printf(&format, &[ctx.rdx, ctx.r8, ctx.r9], |ptr| read_c_string(ptr as usize, MAX_LINE));
        if format == b"mem tarine" {
            text.extend_from_slice(format!(" ({} bytes asked for)", ctx.rdx).as_bytes());
        }
        let mut line = format!("engine: {}", printable(&text));
        if calls > 1 {
            line.push_str(&format!(" ({calls} calls since the last line)"));
        }
        log(&line);
    })
}

/// Makes the game's crash dumps hold the memory the crashing code was using,
/// not only the stacks.
///
/// # How it was found
///
/// The game's unhandled-exception filter `FUN_14003aed0` writes
/// `%TEMP%\Ys8\<name>-<date>-<time>-<pid>-<tid>.dmp`, then shows "Ys 8 has
/// crashed" with no error code. Its dump type is an immediate:
///
/// ```text
/// MOV  R9D,0x1            ; DumpType = MiniDumpWithDataSegs  <- 0x1061
/// MOV  R8,RSI             ; the .dmp file
/// MOV  EDX,EDI            ; process id
/// MOV  RCX,RAX            ; process handle
/// CALL MiniDumpWriteDump
/// ```
///
/// `MiniDumpWithDataSegs` holds the thread stacks, the module list and the
/// modules' data sections. The game's objects live in its heap arena, so a
/// dump shows where the game crashed but not the objects involved.
///
/// # Why it works
///
/// 0x1061 is `MiniDumpWithDataSegs | MiniDumpWithUnloadedModules |
/// MiniDumpWithIndirectlyReferencedMemory | MiniDumpWithThreadInfo`. The
/// indirectly referenced memory is the memory around every pointer found on
/// a thread's stack, which takes in the heap objects the crashing code was
/// using. The dump grows from about 1 MB to a few MB. It leaves out
/// `MiniDumpWithProcessThreadData` and `MiniDumpWithHandleData`: the first
/// adds the environment block and command line, the second handle names with
/// user-profile paths, and the crash handler copies the dump folder's path to
/// the clipboard (`SetClipboardData` in `FUN_14003aed0`) for the player to
/// send the dump on. The immediate is read only while the game crashes, so
/// play is unaffected. It applies at every aspect ratio.
pub fn write_full_crash_dumps(module: &ModuleInfo) -> bool {
    const DUMP_TYPE_SIG: &str = "41 B9 01 00 00 00    4C 8B C6    8B D7    48 8B C8    E8";
    const IMMEDIATE: usize = 2;

    let tag = "diagnostics (crash dumps)";
    let Some(immediate) = find(module, &SignatureHook { tag, signature: DUMP_TYPE_SIG, offset: IMMEDIATE }) else {
        return false;
    };
    write_code(immediate, &DUMP_TYPE.to_le_bytes());
    log(&format!("{tag} : dump type {DUMP_TYPE:#x} @ {}+{:x}", module.name, module.rva(immediate)));
    true
}

/// Writes a minidump of this process to `path`, of the crash dumps' type,
/// for a panic in a hook. Only the first panic writes it: the abort that
/// follows panics again ("panic in a function that cannot unwind") and runs
/// the panic hook a second time.
///
/// A panic cannot unwind out of the `extern` function a hook runs in, so
/// Rust aborts with `__fastfail`, which skips every exception handler: the
/// game's crash filter `FUN_14003aed0` never runs and writes no dump of its
/// own. `MiniDumpWriteDump` comes from the `dbghelp.dll` that ys8.exe
/// imports, so nothing is loaded while the process is failing.
pub fn dump_panic(path: &Path) {
    static WRITTEN: AtomicBool = AtomicBool::new(false);
    if WRITTEN.swap(true, Relaxed) {
        return;
    }
    match write_dump(path) {
        Ok(()) => log_error(&format!("panic: wrote {}", path.display())),
        Err(e) => log_error(&format!("panic: no dump written: {e}")),
    }
}

/// Writes a minidump of this process, every thread's stack included.
pub fn write_dump(path: &Path) -> Result<(), String> {
    type MiniDumpWriteDump =
        unsafe extern "system" fn(isize, u32, isize, u32, *const c_void, *const c_void, *const c_void) -> i32;
    let dbghelp = unsafe { GetModuleHandleW(w!("dbghelp.dll")) }.map_err(|e| e.to_string())?;
    let write = unsafe { GetProcAddress(dbghelp, s!("MiniDumpWriteDump")) }.ok_or("no MiniDumpWriteDump")?;
    let write: MiniDumpWriteDump = unsafe { std::mem::transmute(write) };
    let file = File::create(path).map_err(|e| e.to_string())?;
    let ok = unsafe {
        write(GetCurrentProcess().0 as isize, GetCurrentProcessId(), file.as_raw_handle() as isize, DUMP_TYPE, std::ptr::null(), std::ptr::null(), std::ptr::null())
    };
    if ok == 0 { Err("MiniDumpWriteDump failed".into()) } else { Ok(()) }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Formats `format` with `args` as the variadic slots and `strings` as
    /// the only readable `%s` pointers (pointer `i + 1` is `strings[i]`).
    fn fmt(format: &str, args: &[u64], strings: &[&str]) -> String {
        let read = |p: u64| strings.get((p as usize).wrapping_sub(1)).map(|s| s.as_bytes().to_vec());
        String::from_utf8(format_printf(format.as_bytes(), args, read)).unwrap()
    }

    #[test]
    fn formats_the_conversions_the_engine_uses() {
        assert_eq!(fmt("invalid fish id: %d\n", &[(-7i32) as u32 as u64], &[]), "invalid fish id: -7\n");
        assert_eq!(fmt("Attach node is not found!! %s -> %s[%s]", &[1, 2, 3], &["a", "b", "c"]), "Attach node is not found!! a -> b[c]");
        assert_eq!(fmt("buffer %d, size =%d bytes", &[3, 4096], &[]), "buffer 3, size =4096 bytes");
        assert_eq!(fmt("100%%", &[], &[]), "100%");
    }

    #[test]
    fn reads_no_more_arguments_than_the_format_asks_for() {
        assert_eq!(fmt("%d %n%s %%", &[1, 1, 2], &["x", "y"]), "1 %nx %");
    }

    #[test]
    fn survives_bad_input() {
        assert_eq!(fmt("%s|%s", &[0, 99], &[]), "(null)|(bad pointer 0x63)");
        assert_eq!(fmt("%d and %d", &[5], &[]), "5 and ?");
        assert_eq!(fmt("%y %", &[], &[]), "%y %");
        assert_eq!(fmt("%5", &[], &[]), "%5");
        let long = "x".repeat(2 * MAX_LINE);
        assert_eq!(fmt("%s%s", &[1, 1], &[&long]).len(), MAX_LINE);
    }

    #[test]
    fn printable_escapes_what_is_not_ascii() {
        assert_eq!(printable(b"\n\n\nonmem tarin\n\n"), "onmem tarin");
        assert_eq!(printable(b"a\tb\x83\x47"), "a b\\x83G");
    }

    #[test]
    fn repeats_write_the_first_lines_then_one_per_interval() {
        let t0 = Instant::now();
        let mut r = Repeats::new(t0);
        for _ in 0..FIRST_LINES {
            assert_eq!(r.admit(t0), Some(1));
        }
        assert_eq!(r.admit(t0), None);
        assert_eq!(r.admit(t0 + REPEAT_INTERVAL / 2), None);
        assert_eq!(r.admit(t0 + REPEAT_INTERVAL), Some(3));
        assert_eq!(r.admit(t0 + REPEAT_INTERVAL), None);
    }

    #[test]
    fn read_c_string_stops_at_nul_and_cap() {
        let s = b"hello\0world";
        assert_eq!(read_c_string(s.as_ptr() as usize, 64), Some(b"hello".to_vec()));
        assert_eq!(read_c_string(s.as_ptr() as usize, 3), Some(b"hel".to_vec()));
        assert_eq!(read_c_string(0x10, 64), None);
    }
}
