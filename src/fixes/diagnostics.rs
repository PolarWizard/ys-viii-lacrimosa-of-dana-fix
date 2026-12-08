//! What the game reports when something goes wrong: the engine's own
//! warnings and the dump its crash handler writes.

use std::collections::BTreeMap;
use std::sync::{Mutex, PoisonError};
use std::time::{Duration, Instant};

use crate::utils::{ModuleInfo, SignatureHook, find, hook_at, log, read, readable, write_code};

/// The longest message written, in bytes, and the longest string read for it.
const MAX_LINE: usize = 512;
/// The most variadic arguments read for one message.
const MAX_ARGS: usize = 16;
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

/// Formats `format` like the CRT's `printf`, closely enough for a log line.
///
/// `arg` yields the next variadic argument as its raw 64-bit slot and is
/// called only for a conversion that consumes one; `string` reads the C
/// string behind a `%s` pointer. Output stops at [`MAX_LINE`] bytes.
fn format_printf(
    format: &[u8],
    mut arg: impl FnMut() -> Option<u64>,
    string: impl Fn(u64) -> Option<Vec<u8>>,
) -> Vec<u8> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < format.len() && out.len() < MAX_LINE {
        let start = i;
        i += 1;
        if format[start] != b'%' {
            out.push(format[start]);
            continue;
        }
        let (mut left, mut zero) = (false, false);
        while let Some(&flag @ (b'-' | b'0' | b'+' | b' ' | b'#')) = format.get(i) {
            left |= flag == b'-';
            zero |= flag == b'0';
            i += 1;
        }
        let number = |i: &mut usize, arg: &mut dyn FnMut() -> Option<u64>| -> Option<usize> {
            if format.get(*i) == Some(&b'*') {
                *i += 1;
                return arg().map(|v| (v as i32).unsigned_abs() as usize);
            }
            let digits = format[*i..].iter().take_while(|b| b.is_ascii_digit()).count();
            let value = std::str::from_utf8(&format[*i..*i + digits]).ok()?.parse().ok();
            *i += digits;
            value
        };
        let width = number(&mut i, &mut arg).unwrap_or(0).min(MAX_LINE);
        let precision = if format.get(i) == Some(&b'.') {
            i += 1;
            Some(number(&mut i, &mut arg).unwrap_or(0).min(MAX_LINE))
        } else {
            None
        };
        // Integer size in bits; `l` is 32-bit on Windows.
        let mut bits = 32;
        loop {
            match format.get(i..) {
                Some([b'h', b'h', ..]) => (bits, i) = (8, i + 2),
                Some([b'I', b'6', b'4', ..]) => (bits, i) = (64, i + 3),
                Some([b'I', b'3', b'2', ..]) => (bits, i) = (32, i + 3),
                Some([b'h', ..]) => (bits, i) = (16, i + 1),
                Some([b'l', b'l', ..]) => (bits, i) = (64, i + 2),
                Some([b'q' | b'j' | b'z' | b't' | b'I', ..]) => (bits, i) = (64, i + 1),
                Some([b'l' | b'L' | b'w', ..]) => i += 1,
                _ => break,
            }
        }
        let Some(&conversion) = format.get(i) else {
            out.extend_from_slice(&format[start..]);
            break;
        };
        i += 1;
        let sign_extend = |v: u64| ((v << (64 - bits)) as i64) >> (64 - bits);
        let zero_extend = |v: u64| if bits == 64 { v } else { v & ((1 << bits) - 1) };
        let piece = match conversion {
            b'%' => b"%".to_vec(),
            b'n' => {
                // Consumes its pointer; never writes through it.
                arg();
                continue;
            }
            b'd' | b'i' | b'u' | b'x' | b'X' | b'o' | b'c' | b'p' | b's' | b'S' | b'f' | b'F' | b'e' | b'E'
            | b'g' | b'G' | b'a' | b'A' => match arg() {
                None => b"?".to_vec(),
                Some(v) => match conversion {
                    b'd' | b'i' => sign_extend(v).to_string().into_bytes(),
                    b'u' => zero_extend(v).to_string().into_bytes(),
                    b'x' => format!("{:x}", zero_extend(v)).into_bytes(),
                    b'X' => format!("{:X}", zero_extend(v)).into_bytes(),
                    b'o' => format!("{:o}", zero_extend(v)).into_bytes(),
                    b'c' => vec![v as u8],
                    b'p' => format!("{v:016X}").into_bytes(),
                    // shortcut: `%ls` and `%S` wide strings are read as narrow ones and
                    // print their first character; decode UTF-16 if one shows up.
                    b's' | b'S' if v == 0 => b"(null)".to_vec(),
                    b's' | b'S' => match string(v) {
                        Some(mut s) => {
                            s.truncate(precision.unwrap_or(MAX_LINE));
                            s
                        }
                        None => format!("(bad pointer {v:#x})").into_bytes(),
                    },
                    b'f' | b'F' => format!("{:.*}", precision.unwrap_or(6), f64::from_bits(v)).into_bytes(),
                    b'e' | b'E' => format!("{:.*e}", precision.unwrap_or(6), f64::from_bits(v)).into_bytes(),
                    _ => f64::from_bits(v).to_string().into_bytes(),
                },
            },
            _ => format[start..i].to_vec(),
        };
        let pad = width.saturating_sub(piece.len());
        let numeric = !matches!(conversion, b's' | b'S' | b'c' | b'%');
        if left {
            out.extend_from_slice(&piece);
            out.resize(out.len() + pad, b' ');
        } else if zero && numeric {
            let sign = usize::from(piece.first() == Some(&b'-'));
            out.extend_from_slice(&piece[..sign]);
            out.resize(out.len() + pad, b'0');
            out.extend_from_slice(&piece[sign..]);
        } else {
            out.resize(out.len() + pad, b' ');
            out.extend_from_slice(&piece);
        }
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
/// A hook on the entry sees the caller's registers and stack: arguments 1-3
/// are RDX, R8 and R9, and argument n > 3 is at `[RSP + 0x28 + 8*(n-4)]`
/// above the return address. The formatter reads an argument only for a
/// conversion that consumes one, and at most 16 of them. It checks each page
/// of the format and of a `%s` string with `VirtualQuery` before reading it,
/// and stops at 512 bytes, so a stray `%` in a built string prints garbage
/// instead of crashing. The body stays empty, so the game runs as before.
/// Messages are counted by format address, so a message fired every frame
/// costs one line per 5 seconds. A format outside the exe image (built on
/// the stack, or a name passed as the format after "node over") is
/// counted by the return address at `[RSP]` instead, so the count stays
/// bounded by the call sites. It applies at every aspect ratio: the
/// messages have nothing to do with the output size.
pub fn log_engine_messages(module: &ModuleInfo) -> bool {
    const LOG_PRINT_SIG: &str = "48 89 54 24 10    4C 89 44 24 18    4C 89 4C 24 20    48 83 EC 18    48 83 C4 18    C3";
    const STACK_ARGS: usize = 0x28;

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
        let registers = [ctx.rdx, ctx.r8, ctx.r9];
        let stack = ctx.rsp as usize + STACK_ARGS;
        let mut next = 0;
        let arg = || {
            let n = next;
            next += 1;
            match n {
                0..3 => Some(registers[n]),
                _ if n < MAX_ARGS => {
                    let at = stack + (n - 3) * 8;
                    readable(at, 8).then(|| unsafe { read::<u64>(at) })
                }
                _ => None,
            }
        };
        let mut text = format_printf(&format, arg, |ptr| read_c_string(ptr as usize, MAX_LINE));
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
/// MOV  R9D,0x1            ; DumpType = MiniDumpWithDataSegs  <- 0x1165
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
/// 0x1165 is `MiniDumpWithDataSegs | MiniDumpWithHandleData |
/// MiniDumpWithUnloadedModules | MiniDumpWithIndirectlyReferencedMemory |
/// MiniDumpWithProcessThreadData | MiniDumpWithThreadInfo`. The indirectly
/// referenced memory is the memory around every pointer found on a thread's
/// stack, which takes in the heap objects the crashing code was using. The
/// dump grows from about 1 MB to a few MB. The immediate is read only while
/// the game crashes, so play is unaffected. It applies at every aspect
/// ratio.
pub fn write_full_crash_dumps(module: &ModuleInfo) -> bool {
    const DUMP_TYPE_SIG: &str = "41 B9 01 00 00 00    4C 8B C6    8B D7    48 8B C8    E8";
    const IMMEDIATE: usize = 2;
    const DUMP_TYPE: u32 = 0x1165;

    let tag = "diagnostics (crash dumps)";
    let Some(immediate) = find(module, &SignatureHook { tag, signature: DUMP_TYPE_SIG, offset: IMMEDIATE }) else {
        return false;
    };
    write_code(immediate, &DUMP_TYPE.to_le_bytes());
    log(&format!("{tag} : dump type {DUMP_TYPE:#x} @ {}+{:x}", module.name, module.rva(immediate)));
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Formats `format` with `args` as the variadic slots and `strings` as
    /// the only readable `%s` pointers (pointer `i + 1` is `strings[i]`).
    fn fmt(format: &str, args: &[u64], strings: &[&str]) -> String {
        let mut it = args.iter().copied();
        let read = |p: u64| strings.get((p as usize).wrapping_sub(1)).map(|s| s.as_bytes().to_vec());
        String::from_utf8(format_printf(format.as_bytes(), || it.next(), read)).unwrap()
    }

    #[test]
    fn formats_the_conversions_the_engine_uses() {
        assert_eq!(fmt("invalid fish id: %d\n", &[(-7i32) as u32 as u64], &[]), "invalid fish id: -7\n");
        assert_eq!(fmt("Attach node is not found!! %s -> %s[%s]", &[1, 2, 3], &["a", "b", "c"]), "Attach node is not found!! a -> b[c]");
        assert_eq!(fmt("buffer %d, size =%d bytes", &[3, 4096], &[]), "buffer 3, size =4096 bytes");
        assert_eq!(fmt("100%%", &[], &[]), "100%");
    }

    #[test]
    fn formats_widths_lengths_and_floats() {
        assert_eq!(fmt("[%5d|%-5d|%05d|%05d]", &[42, 42, 42, (-42i64) as u64], &[]), "[   42|42   |00042|-0042]");
        assert_eq!(fmt("%x %X %08x", &[0xbeef, 0xbeef, 0xff], &[]), "beef BEEF 000000ff");
        assert_eq!(fmt("%lld %I64d %hd %hhu %ld", &[u64::MAX, u64::MAX, 0x1_ffff, 0x1ff, 0xffff_ffff], &[]), "-1 -1 -1 255 -1");
        assert_eq!(fmt("%u", &[u64::MAX], &[]), "4294967295");
        assert_eq!(fmt("%p", &[0x1406f6a30], &[]), "00000001406F6A30");
        assert_eq!(fmt("%.2f %f", &[1.5f64.to_bits(), 2.0f64.to_bits()], &[]), "1.50 2.000000");
        assert_eq!(fmt("%*d|%.*s", &[4, 7, 2, 1], &["abcdef"]), "   7|ab");
        assert_eq!(fmt("%c%c", &[b'o' as u64, b'k' as u64], &[]), "ok");
    }

    #[test]
    fn reads_no_more_arguments_than_the_format_asks_for() {
        let mut calls = 0;
        let out = format_printf(b"%d %n%s %%", || { calls += 1; Some(1) }, |_| Some(b"x".to_vec()));
        assert_eq!(out, b"1 x %");
        assert_eq!(calls, 3);
    }

    #[test]
    fn survives_bad_input() {
        assert_eq!(fmt("%s|%s", &[0, 99], &[]), "(null)|(bad pointer 0x63)");
        assert_eq!(fmt("%d and %d", &[5], &[]), "5 and ?");
        assert_eq!(fmt("%y %", &[], &[]), "%y %");
        assert_eq!(fmt("%5", &[], &[]), "%5");
        let long = "x".repeat(2 * MAX_LINE);
        assert_eq!(fmt("%s%s", &[1, 1], &[&long]).len(), MAX_LINE);
        assert_eq!(fmt(&format!("%{}d", usize::MAX), &[1], &[]).len(), MAX_LINE);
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
