//! `settings.ini`, where the PC port keeps its display, language, prompt and
//! graphics options.

use std::ffi::{CStr, c_char};
use std::sync::{Mutex, OnceLock, PoisonError};

use windows::Win32::System::LibraryLoader::GetModuleFileNameA;
use windows::Win32::System::Threading::GetCurrentThreadId;

use crate::utils::{
    ModuleInfo, SignatureHook, detour_at, find, find_import, hook_at, log, log_error, read, rip_target, write,
    write_code,
};

/// `FUN_140303900(game)`: merges progress into the system save and writes it.
type SystemSaveFn = unsafe extern "system" fn(game: usize);
/// `FUN_1400304a0()`: the PC-system singleton.
type PcSystemFn = unsafe extern "system" fn() -> usize;
/// `FUN_1401b31d0(pc_system)`: writes settings.ini.
type SaveSettingsFn = unsafe extern "system" fn(pc_system: usize);
/// `WritePrivateProfileSectionA`.
type WriteSectionFn = unsafe extern "system" fn(app: *const c_char, text: *const c_char, file: *const c_char) -> i32;

/// The game's own routines, resolved before the detour goes in.
struct Game {
    main_thread: u32,
    pc_system: PcSystemFn,
    save_settings: SaveSettingsFn,
}

static GAME: OnceLock<Game> = OnceLock::new();
static SYSTEM_SAVE: OnceLock<SystemSaveFn> = OnceLock::new();
static WRITE_SECTION: OnceLock<WriteSectionFn> = OnceLock::new();
/// The section, file and text of the last write that succeeded.
static LAST_WRITE: Mutex<[Vec<u8>; 3]> = Mutex::new([Vec::new(), Vec::new(), Vec::new()]);
/// The settings block the writer refreshes: PC-system +0xd8..+0xf0.
const SETTINGS_BLOCK: usize = 0xd8;

/// Runs the system save, then, on the main thread, writes settings.ini and
/// puts the settings block back as it was.
unsafe extern "system" fn system_save(game: usize) {
    unsafe { SYSTEM_SAVE.get().unwrap()(game) };
    let g = GAME.get().unwrap();
    if unsafe { GetCurrentThreadId() } == g.main_thread {
        unsafe {
            let pc_system = (g.pc_system)();
            let block = read::<[u8; 0x18]>(pc_system + SETTINGS_BLOCK);
            (g.save_settings)(pc_system);
            write(pc_system + SETTINGS_BLOCK, block);
        }
    }
}

/// The PC-system singleton, once `save_with_system_save` found it.
#[cfg(feature = "autotest")]
pub fn pc_system() -> Option<usize> {
    GAME.get().map(|g| unsafe { (g.pc_system)() })
}

/// The double-NUL-terminated list of strings at `ptr`, without the final NUL.
///
/// # Safety
///
/// `ptr` must point at such a list.
unsafe fn multi_string<'a>(ptr: *const c_char) -> &'a [u8] {
    let mut len = 0;
    while unsafe { read::<[u8; 2]>(ptr as usize + len) } != [0, 0] {
        len += 1;
    }
    unsafe { std::slice::from_raw_parts(ptr as *const u8, len + 1) }
}

/// Writes the section unless the same text already went to the same file.
/// An autotest build writes nothing: the harness sets options in memory
/// (Shadow Filtering at PC-system +0x110, Ambient Occlusion at +0x124) that
/// are not the user's, and the save guard sees neither this file nor this
/// call, which opens it inside kernel32.
unsafe extern "system" fn write_section(app: *const c_char, text: *const c_char, file: *const c_char) -> i32 {
    let parts = unsafe { [CStr::from_ptr(app).to_bytes(), CStr::from_ptr(file).to_bytes(), multi_string(text)] };
    let mut last = LAST_WRITE.lock().unwrap_or_else(PoisonError::into_inner);
    if last.iter().map(Vec::as_slice).eq(parts) {
        return 1;
    }
    if cfg!(feature = "autotest") {
        log(&format!("autotest: refused WritePrivateProfileSectionA {}", unsafe { CStr::from_ptr(file) }.to_string_lossy()));
        *last = parts.map(<[u8]>::to_vec);
        return 1;
    }
    let written = unsafe { WRITE_SECTION.get().unwrap()(app, text, file) };
    if written != 0 {
        log(&format!("settings : wrote {}", unsafe { CStr::from_ptr(file) }.to_string_lossy()));
        *last = parts.map(<[u8]>::to_vec);
    }
    written
}

/// Writes settings.ini every time the game writes its system save, so an
/// option change survives a crash, a kill or a shutdown, not only a clean quit.
///
/// # How it was found
///
/// `WritePrivateProfileSectionA` has one caller, `FUN_1401b31d0`, which stores
/// the window rect, size and mode into the settings block at PC-system +0xd8
/// and writes every option as the `[Settings]` section. Its only reached
/// caller is the window procedure's `WM_CLOSE` case:
///
/// ```text
/// CALL FUN_1400304a0      ; the PC-system singleton
/// MOV  RCX,RAX
/// CALL FUN_1401b31d0      ; write settings.ini
/// CALL FUN_140039df0      ; write the system save
/// MOV  EDX,0x9
/// ```
///
/// The Options page changes PC-system fields only, so a process that ends
/// without `WM_CLOSE` (Steam's Stop, Task Manager, a crash, a Windows shutdown,
/// which the window procedure does not handle) loses every change, and the
/// game starts with the defaults of a missing settings.ini: PlayStation
/// prompts, English voices, every effect on.
///
/// The system save `FUN_140303900(game)` runs when a menu closes
/// (`FUN_1402966e0` tail-jumps to it), on the script command that saves,
/// after a load, while returning to the title, and from the save state machine
/// `FUN_1401b6920`. That state machine also runs on the loading screen's
/// worker thread.
///
/// # Why it works
///
/// The detour runs the system save, then the game's own writer on the
/// PC-system singleton, both resolved from the `WM_CLOSE` calls above. It
/// writes only on the thread that runs the window procedure, where `WM_CLOSE`
/// writes: this hook is installed from `DllMain` on the process's first
/// thread, the thread on which `WinMain` creates the window and runs the frame
/// loop. The writer also copies the window rect, size, mode, VSync and
/// `RenderRes` into the settings block at PC-system +0xd8..+0xf0, as it does
/// at close. The detour puts those 0x18 bytes back afterwards: `FUN_140291820`
/// reads `RenderRes` (+0x14) from the block whenever a game starts from the
/// title and turns it into the anti-aliasing strength at GameMain+0x19a948
/// (read by `FUN_14027cf10`), which must keep matching the render targets
/// built at startup. The detoured `WritePrivateProfileSectionA` skips a write
/// whose section, file and text match the last one, compared in place, so the
/// system save that `FUN_14028ff30` repeats every frame while returning to the
/// title costs no disk write and no allocation. It applies at every aspect
/// ratio.
pub fn save_with_system_save(module: &ModuleInfo) -> bool {
    const SYSTEM_SAVE_SIG: &str = "48 89 6C 24 10    48 89 74 24 18    57    48 81 EC 70 06 00 00    33 ED    48 39 A9";
    const CLOSE_SAVE_SIG: &str = "E8 ?? ?? ?? ??    48 8B C8    E8 ?? ?? ?? ??    E8 ?? ?? ?? ??    BA 09 00 00 00";
    const SAVE_SETTINGS_CALL: usize = 8;

    let tag = "settings (written with the system save)";
    let (Some(system_save_fn), Some(close)) = (
        find(module, &SignatureHook { tag, signature: SYSTEM_SAVE_SIG, offset: 0 }),
        find(module, &SignatureHook { tag, signature: CLOSE_SAVE_SIG, offset: 0 }),
    ) else {
        return false;
    };
    let Some(slot) = find_import(module, tag, "KERNEL32.dll", "WritePrivateProfileSectionA") else {
        return false;
    };
    let _ = GAME.set(Game {
        main_thread: unsafe { GetCurrentThreadId() },
        pc_system: unsafe { std::mem::transmute::<usize, PcSystemFn>(rip_target(close, 1, 5)) },
        save_settings: unsafe {
            std::mem::transmute::<usize, SaveSettingsFn>(rip_target(close + SAVE_SETTINGS_CALL, 1, 5))
        },
    });
    // The original must be in place before the slot sends calls to the hook.
    let _ = WRITE_SECTION.set(unsafe { std::mem::transmute::<usize, WriteSectionFn>(read::<usize>(slot)) });
    write_code(slot, &(write_section as WriteSectionFn as usize).to_le_bytes());
    log(&format!("{tag} : Hooked import WritePrivateProfileSectionA @ {}+{:x}", module.name, module.rva(slot)));
    let Some(original) = detour_at(module, tag, system_save_fn, system_save as *const u8) else {
        return false;
    };
    let _ = SYSTEM_SAVE.set(unsafe { std::mem::transmute::<usize, SystemSaveFn>(original) });
    true
}

/// Reads and writes settings.ini in the exe's folder, whatever folder the
/// game was started from.
///
/// # How it was found
///
/// The loader `FUN_1401afbb0` and the writer `FUN_1401b31d0` both build the
/// path from `GetCurrentDirectoryA`, then format it with the same string:
///
/// ```text
/// CALL [GetCurrentDirectoryA]   ; into a MAX_PATH buffer
/// LEA  R8,[RBP+buffer]
///                               <- hook (both functions)
/// LEA  RDX,["%s\settings.ini"]
/// LEA  RCX,[path]
/// CALL <sprintf>                ; FUN_1401aeef0 bounded to 260, or wsprintfA
/// ```
///
/// The game's data loads from the exe's folder (`GetModuleFileNameA`), so a
/// launcher or shortcut that starts it in another folder runs normally but
/// reads and writes a settings.ini of its own there.
///
/// # Why it works
///
/// At both hooks R8 holds the directory buffer about to be formatted. The
/// hook copies the exe's folder into it, so both functions use
/// `<exe folder>\settings.ini`. The folder comes from `GetModuleFileNameA`, in
/// the same ANSI code page `GetCurrentDirectoryA` uses. A folder longer than
/// 246 characters would overflow the 260-byte path, so it leaves the fix off.
/// The save files still follow the game's own paths. It applies at every
/// aspect ratio.
pub fn keep_beside_exe(module: &ModuleInfo) -> bool {
    const LOAD_DIR_SIG: &str = "48 8D 55 ??    B9 04 01 00 00    FF 15 ?? ?? ?? ??    4C 8D 45 ??    48 8D 15";
    const SAVE_DIR_SIG: &str = "89 83 EC 00 00 00    FF 15 ?? ?? ?? ??    4C 8D 85 ?? ?? ?? ??    48 8D 15";
    const AT_FORMAT: usize = 19;
    const MAX_DIR: usize = 260 - "\\settings.ini".len() - 1;

    let tag = "settings (beside the exe)";
    let mut path = [0u8; 260];
    let len = unsafe { GetModuleFileNameA(None, &mut path) } as usize;
    let dir_len = path[..len].iter().rposition(|&b| b == b'\\');
    // A full buffer means a truncated path.
    let Some(dir_len) = dir_len.filter(|&n| n <= MAX_DIR && len < path.len()) else {
        log_error(&format!("{tag} : exe folder unusable: {}", String::from_utf8_lossy(&path[..len])));
        return false;
    };
    let mut dir = path[..dir_len].to_vec();
    dir.push(0);
    let (Some(load), Some(save)) = (
        find(module, &SignatureHook { tag, signature: LOAD_DIR_SIG, offset: AT_FORMAT }),
        find(module, &SignatureHook { tag, signature: SAVE_DIR_SIG, offset: AT_FORMAT }),
    ) else {
        return false;
    };
    log(&format!("{tag} : {}\\settings.ini", String::from_utf8_lossy(&dir[..dir_len])));
    [load, save].into_iter().all(|site| {
        let dir = dir.clone();
        hook_at(module, tag, site, move |ctx| unsafe {
            std::ptr::copy_nonoverlapping(dir.as_ptr(), ctx.r8 as *mut u8, dir.len());
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multi_string_stops_at_the_double_nul() {
        let list = b"a=1\0b=2\0\0junk";
        assert_eq!(unsafe { multi_string(list.as_ptr() as *const c_char) }, b"a=1\0b=2\0");
        let single = b"a=1\r\nb=2\r\n\0\0";
        assert_eq!(unsafe { multi_string(single.as_ptr() as *const c_char) }, b"a=1\r\nb=2\r\n\0");
    }
}
