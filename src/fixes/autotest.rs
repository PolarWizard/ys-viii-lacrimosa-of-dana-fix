//! Test-only remote control, built with the `autotest` cargo feature and
//! never shipped. Lines appended to `%TEMP%\ys8-autotest\autotest.in` drive a
//! virtual pad and keys, the ray-traced modes and screenshots, one command
//! at a time; each is logged as `autotest: #n` before and `autotest: #n done`
//! after. The game cannot write anything under its save folders.
//!
//! Commands: `press <buttons> [ms]`, `hold <buttons>`, `stick <lx> <ly> <rx>
//! <ry>`, `key <vk> [ms]`, `wait <ms>`, `shot <name> [frames] [x y w h]`,
//! `aoshow 0|1|2|3|4` (scene, occlusion alone, frames averaged, points held,
//! HBAO+ alone), `aofull 0|1` (1: every occlusion ray at every point), `pos <x> <y>
//! <z>` (moves Adol within the map), `map` and `worldmap` (ask the field to open the
//! area map or the world map; `key 0x1b 50` closes either), `pan <degrees per frame>`, `yaw <degrees>`, `state`,
//! `shadowmap <name> [side]` (the shadow map's 24-bit depth around Adol),
//! `filter 0|1|2` (the shadow filter in memory, PC-system +0x110; put the
//! setting back before the session ends), `aoopt 0|1|2` (the Ambient
//! Occlusion option in memory, PC-system +0x124: off, SSAO, HBAO+; put it
//! back to 2 before the session ends), `shsoft <degrees>` (the traced sun
//! shadows' soft radius, 0 hard-edged),
//! `dump <name>` (a minidump of every thread), `log <text>`, `quit`. Buttons are XInput masks (A 0x1000,
//! B 0x2000, X 0x4000, Y 0x8000, Start 0x10, Back 0x20, d-pad 1/2/4/8).

use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::Duration;

use windows::Win32::Foundation::{SetLastError, WIN32_ERROR};
use windows::Win32::Graphics::Direct3D11::{
    D3D11_BOX, D3D11_CPU_ACCESS_READ, D3D11_MAP_READ, D3D11_MAPPED_SUBRESOURCE, D3D11_TEXTURE2D_DESC,
    D3D11_USAGE_STAGING, ID3D11Texture2D,
};
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_FORMAT_B8G8R8A8_UNORM_SRGB, DXGI_FORMAT_B8G8R8X8_UNORM,
    DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, DXGI_FORMAT_R10G10B10A2_UNORM,
};
use windows::Win32::Graphics::Dxgi::IDXGISwapChain;
use windows::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};
use windows::Win32::System::Threading::{GetCurrentProcess, GetCurrentProcessId, TerminateProcess};
use windows::core::{s, w};
use windows::core::Interface;

use crate::utils::{ModuleInfo, find_import, log, log_error, read, write, write_code};

/// `XINPUT_STATE`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Pad {
    packet: u32,
    buttons: u16,
    left_trigger: u8,
    right_trigger: u8,
    sticks: [i16; 4],
}

static PAD: Mutex<Pad> = Mutex::new(Pad { packet: 0, buttons: 0, left_trigger: 0, right_trigger: 0, sticks: [0; 4] });
static KEYS: [AtomicBool; 256] = [const { AtomicBool::new(false) }; 256];
/// The field camera's yaw goal turn per frame, in degrees, as `f32` bits.
static PAN: AtomicU32 = AtomicU32::new(0);
static CGLOBAL: AtomicUsize = AtomicUsize::new(0);
static MOVE_TO: Mutex<Option<[f32; 3]>> = Mutex::new(None);

/// `[CGlobal+0x172178]` is CGame; its scene state at +0x251bf0 is 0x20 in
/// gameplay, and GameMain is at +0x251bf8. The field camera is
/// GameMain+0x1e18; `Camera_UpdateManualFollow` eases its yaw toward the goal
/// at +0xb7c (degrees), and its pitch toward the goal at +0xb80, which it
/// eases back only while Adol moves. Adol is the actor at CGame+0x2e61f8,
/// placed at +0x400.
const CGAME: usize = 0x172178;
const SCENE_STATE: usize = 0x251bf0;
const GAME_MAIN: usize = 0x251bf8;
const YAW_GOAL: usize = 0x1e18 + 0xb7c;
const PITCH_GOAL: usize = 0x1e18 + 0xb80;
const LEADER: usize = 0x2e61f8;
/// GameMain's open requests, which the field update (`GameMain_Update`,
/// 0x140288610) takes like the bound key and then clears: the area map and
/// the world map.
const AREA_MAP_REQUEST: usize = 0x181600;
const WORLD_MAP_REQUEST: usize = 0x181610;

/// CGame and GameMain while in gameplay; none before the first frame
/// publishes CGlobal.
fn in_game(cglobal: usize) -> Option<(usize, usize)> {
    if cglobal == 0 {
        return None;
    }
    let cgame = unsafe { read::<usize>(cglobal + CGAME) };
    if cgame == 0 || unsafe { read::<i32>(cgame + SCENE_STATE) } != 0x20 {
        return None;
    }
    let game_main = unsafe { read::<usize>(cgame + GAME_MAIN) };
    (game_main != 0).then_some((cgame, game_main))
}

/// On the main thread before every frame: turns the camera by the pan.
pub fn frame(cglobal: usize) {
    CGLOBAL.store(cglobal, Relaxed);
    if let Some(at) = MOVE_TO.lock().unwrap().take()
        && let Some((cgame, _)) = in_game(cglobal)
    {
        let leader = unsafe { read::<usize>(cgame + LEADER) };
        if leader != 0 {
            unsafe { write(leader + 0x400, at) };
        }
    }
    let pan = f32::from_bits(PAN.load(Relaxed));
    if pan != 0.0 && let Some((_, game_main)) = in_game(cglobal) {
        let goal = game_main + YAW_GOAL;
        unsafe { write(goal, read::<f32>(goal) + pan) };
    }
}
static ORIGINALS: OnceLock<[usize; 8]> = OnceLock::new();

/// A pending screenshot burst, filled one frame per `Present`.
struct Burst {
    prefix: PathBuf,
    frames: usize,
    region: Option<[u32; 4]>,
    staged: Vec<ID3D11Texture2D>,
}

static BURST: Mutex<Option<Burst>> = Mutex::new(None);
static WRITTEN: Mutex<Vec<(PathBuf, Vec<u8>)>> = Mutex::new(Vec::new());
/// A pending shadow-map dump: the file and the side of the square around Adol.
static SHADOW_DUMP: Mutex<Option<(PathBuf, u32)>> = Mutex::new(None);

/// Whether the virtual keyboard holds `key` down.
pub fn key_down(key: i32) -> bool {
    KEYS.get(key as usize).is_some_and(|k| k.load(Relaxed))
}

fn original<T>(i: usize) -> T {
    unsafe { std::mem::transmute_copy(&ORIGINALS.get().unwrap()[i]) }
}

unsafe extern "system" fn xinput_get_state(index: u32, state: *mut Pad) -> u32 {
    if index == 0 {
        unsafe { *state = *PAD.lock().unwrap() };
        return 0;
    }
    unsafe { original::<unsafe extern "system" fn(u32, *mut Pad) -> u32>(0)(index, state) }
}

fn wide(p: *const u16) -> String {
    if p.is_null() {
        return String::new();
    }
    let len = (0..32768).take_while(|&i| unsafe { *p.add(i) } != 0).count();
    String::from_utf16_lossy(unsafe { std::slice::from_raw_parts(p, len) })
}

fn narrow(p: *const u8) -> String {
    if p.is_null() {
        return String::new();
    }
    unsafe { std::ffi::CStr::from_ptr(p as *const std::ffi::c_char) }.to_string_lossy().into_owned()
}

fn is_save(path: &str) -> bool {
    let path = path.to_ascii_lowercase();
    path.contains("savedata") || path.contains("savefile")
}

fn refuse(op: &str, path: &str) {
    log(&format!("autotest: refused {op} {path}"));
    unsafe { SetLastError(WIN32_ERROR(5)) };
}

/// Any access but reading, or any disposition but opening an existing file.
fn writes(access: u32, disposition: u32) -> bool {
    const READ_ONLY: u32 = 0x8000_0000 | 0x1 | 0x8 | 0x80 | 0x2_0000 | 0x10_0000;
    access & !READ_ONLY != 0 || disposition != 3
}

type CreateFileW = unsafe extern "system" fn(*const u16, u32, u32, *const c_void, u32, u32, isize) -> isize;
type CreateFileA = unsafe extern "system" fn(*const u8, u32, u32, *const c_void, u32, u32, isize) -> isize;

unsafe extern "system" fn create_file_w(
    p: *const u16, access: u32, share: u32, sa: *const c_void, disposition: u32, flags: u32, template: isize,
) -> isize {
    let path = wide(p);
    if is_save(&path) && writes(access, disposition) {
        refuse("CreateFileW", &path);
        return -1;
    }
    unsafe { original::<CreateFileW>(1)(p, access, share, sa, disposition, flags, template) }
}

unsafe extern "system" fn create_file_a(
    p: *const u8, access: u32, share: u32, sa: *const c_void, disposition: u32, flags: u32, template: isize,
) -> isize {
    let path = narrow(p);
    if is_save(&path) && writes(access, disposition) {
        refuse("CreateFileA", &path);
        return -1;
    }
    unsafe { original::<CreateFileA>(2)(p, access, share, sa, disposition, flags, template) }
}

unsafe extern "system" fn move_file_ex_w(from: *const u16, to: *const u16, flags: u32) -> i32 {
    if is_save(&wide(from)) || is_save(&wide(to)) {
        refuse("MoveFileExW", &format!("{} -> {}", wide(from), wide(to)));
        return 0;
    }
    unsafe { original::<unsafe extern "system" fn(*const u16, *const u16, u32) -> i32>(3)(from, to, flags) }
}

unsafe extern "system" fn copy_file_w(from: *const u16, to: *const u16, fail: i32) -> i32 {
    if is_save(&wide(to)) {
        refuse("CopyFileW", &wide(to));
        return 0;
    }
    unsafe { original::<unsafe extern "system" fn(*const u16, *const u16, i32) -> i32>(4)(from, to, fail) }
}

unsafe extern "system" fn delete_file_w(p: *const u16) -> i32 {
    if is_save(&wide(p)) {
        refuse("DeleteFileW", &wide(p));
        return 0;
    }
    unsafe { original::<unsafe extern "system" fn(*const u16) -> i32>(5)(p) }
}

unsafe extern "system" fn remove_directory_w(p: *const u16) -> i32 {
    if is_save(&wide(p)) {
        refuse("RemoveDirectoryW", &wide(p));
        return 0;
    }
    unsafe { original::<unsafe extern "system" fn(*const u16) -> i32>(6)(p) }
}

unsafe extern "system" fn set_file_attributes_w(p: *const u16, attributes: u32) -> i32 {
    if is_save(&wide(p)) {
        refuse("SetFileAttributesW", &wide(p));
        return 0;
    }
    unsafe { original::<unsafe extern "system" fn(*const u16, u32) -> i32>(7)(p, attributes) }
}

/// Puts the virtual pad and the save guard in the game's import table and
/// starts reading commands from `%TEMP%\ys8-autotest\autotest.in`, emptied
/// first; screenshots go beside it. Fails, leaving nothing hooked, unless
/// every guarded import is found.
pub fn install(module: &ModuleInfo) -> bool {
    let tag = "autotest";
    let hooks: [(&str, &str, usize); 8] = [
        ("XINPUT9_1_0.dll", "XInputGetState", xinput_get_state as *const () as usize),
        ("KERNEL32.dll", "CreateFileW", create_file_w as *const () as usize),
        ("KERNEL32.dll", "CreateFileA", create_file_a as *const () as usize),
        ("KERNEL32.dll", "MoveFileExW", move_file_ex_w as *const () as usize),
        ("KERNEL32.dll", "CopyFileW", copy_file_w as *const () as usize),
        ("KERNEL32.dll", "DeleteFileW", delete_file_w as *const () as usize),
        ("KERNEL32.dll", "RemoveDirectoryW", remove_directory_w as *const () as usize),
        ("KERNEL32.dll", "SetFileAttributesW", set_file_attributes_w as *const () as usize),
    ];
    let mut slots = [0; 8];
    for (slot, (dll, name, _)) in slots.iter_mut().zip(hooks) {
        let Some(at) = find_import(module, tag, dll, name) else { return false };
        *slot = at;
    }
    let _ = ORIGINALS.set(slots.map(|slot| unsafe { read::<usize>(slot) }));
    for (slot, (_, name, hook)) in slots.into_iter().zip(hooks) {
        write_code(slot, &hook.to_le_bytes());
        log(&format!("{tag} : Hooked import {name} @ {}+{:x}", module.name, module.rva(slot)));
    }
    let dir = std::env::temp_dir().join("ys8-autotest");
    let _ = std::fs::create_dir_all(&dir);
    let commands = dir.join("autotest.in");
    if let Err(e) = std::fs::write(&commands, "") {
        log_error(&format!("autotest: cannot empty {}: {e}", commands.display()));
        return false;
    }
    std::thread::spawn(move || run(&commands, &dir));
    true
}

fn number(s: Option<&str>, default: i64) -> i64 {
    let Some(s) = s else { return default };
    let parsed = match s.strip_prefix("0x") {
        Some(hex) => i64::from_str_radix(hex, 16),
        None => s.parse(),
    };
    parsed.unwrap_or(default)
}

fn set_pad(change: impl FnOnce(&mut Pad)) {
    let mut pad = PAD.lock().unwrap();
    change(&mut pad);
    pad.packet = pad.packet.wrapping_add(1);
}

fn sleep(ms: i64) {
    std::thread::sleep(Duration::from_millis(ms.max(0) as u64));
}

fn run(commands: &Path, shots: &Path) {
    let mut done = 0;
    loop {
        sleep(30);
        let Ok(text) = std::fs::read_to_string(commands) else { continue };
        // Only lines ended by a newline are complete.
        let lines: Vec<&str> = text.split_inclusive('\n').filter(|l| l.ends_with('\n')).map(str::trim).collect();
        done = done.min(lines.len());
        for line in &lines[done..] {
            done += 1;
            log(&format!("autotest: #{done} {line}"));
            execute(line, shots);
            log(&format!("autotest: #{done} done"));
        }
    }
}

fn execute(line: &str, shots: &Path) {
    let mut words = line.split_whitespace();
    let command = words.next().unwrap_or("");
    let args: Vec<&str> = words.collect();
    let arg = |i: usize, default: i64| number(args.get(i).copied(), default);
    match command {
        "press" => {
            set_pad(|p| p.buttons = arg(0, 0) as u16);
            sleep(arg(1, 120));
            set_pad(|p| p.buttons = 0);
            sleep(120);
        }
        "hold" => set_pad(|p| p.buttons = arg(0, 0) as u16),
        "stick" => set_pad(|p| p.sticks = [0, 1, 2, 3].map(|i| arg(i, 0).clamp(-32768, 32767) as i16)),
        "key" => {
            let key = (arg(0, 0) as usize).min(255);
            KEYS[key].store(true, Relaxed);
            sleep(arg(1, 120));
            KEYS[key].store(false, Relaxed);
            sleep(120);
        }
        "wait" => sleep(arg(0, 0)),
        "shadowmap" => {
            let path = shots.join(args.first().copied().unwrap_or("shadow")).with_extension("raw");
            *SHADOW_DUMP.lock().unwrap() = Some((path, arg(1, 1024).clamp(16, 8192) as u32));
            for _ in 0..500 {
                sleep(20);
                if SHADOW_DUMP.lock().unwrap().is_none() {
                    break;
                }
            }
        }
        "filter" => match super::settings::pc_system() {
            Some(pc) => unsafe { write(pc + 0x110, arg(0, 2) as i32) },
            None => log_error("autotest: no PC system"),
        },
        "aoopt" => match super::settings::pc_system() {
            Some(pc) => unsafe { write(pc + 0x124, arg(0, 2) as i32) },
            None => log_error("autotest: no PC system"),
        },
        "shscale" => {
            use super::rt::view::shadow as s;
            let f = |i: usize| args.get(i).and_then(|x| x.parse::<f32>().ok()).unwrap_or(0.0).to_bits();
            s::TEST_SCALE.store(f(0), Relaxed);
            s::TEST_RADIUS.store(f(1), Relaxed);
        }
        "shsoft" => match args.first().and_then(|x| x.parse::<f32>().ok()) {
            Some(radius) => super::rt::view::shadow::TEST_SOFT.store(radius.to_bits(), Relaxed),
            None => log_error("autotest: shsoft <sun radius in degrees, 0 hard>"),
        },
        "grass" => {
            use super::grass_shadows as g;
            let value = args.get(1).and_then(|x| x.parse::<f32>().ok()).unwrap_or(0.0);
            match args.first().copied() {
                Some("mode") => g::TEST_MODE.store(arg(1, 2) as u8, Relaxed),
                Some("filter") => g::TEST[0].store(value.to_bits(), Relaxed),
                Some("push") => g::TEST[1].store(value.to_bits(), Relaxed),
                Some("recv") => g::TEST[2].store(value.to_bits(), Relaxed),
                _ => log_error("autotest: grass mode|filter|push|recv <value>"),
            }
        }
        "aoshow" => super::rt::view::SHOW_OCCLUSION.store(arg(0, 1) as u32, Relaxed),
        "aofull" => super::rt::view::FULL_RAYS.store(arg(0, 1) as u32, Relaxed),
        "shot" => {
            let region = (args.len() >= 6).then(|| [2, 3, 4, 5].map(|i| arg(i, 0) as u32));
            let frames = arg(1, 1).clamp(1, 64) as usize;
            let prefix = shots.join(args.first().copied().unwrap_or("shot"));
            *BURST.lock().unwrap() = Some(Burst { prefix, frames, region, staged: Vec::new() });
            // A burst is written once its last frame is copied.
            for _ in 0..1000 {
                sleep(20);
                if BURST.lock().unwrap().is_none() {
                    break;
                }
            }
            for (path, bytes) in WRITTEN.lock().unwrap().drain(..) {
                if let Err(e) = std::fs::write(&path, bytes) {
                    log_error(&format!("autotest: cannot write {}: {e}", path.display()));
                }
            }
        }
        "pan" => PAN.store(args.first().and_then(|s| s.parse::<f32>().ok()).unwrap_or(0.0).to_bits(), Relaxed),
        "pos" => {
            let at = [0, 1, 2].map(|i| args.get(i).and_then(|s| s.parse::<f32>().ok()));
            if let [Some(x), Some(y), Some(z)] = at {
                *MOVE_TO.lock().unwrap() = Some([x, y, z]);
            }
        }
        "map" | "worldmap" => {
            let request = if command == "map" { AREA_MAP_REQUEST } else { WORLD_MAP_REQUEST };
            match in_game(CGLOBAL.load(Relaxed)) {
                Some((_, game_main)) => unsafe { write(game_main + request, 1i32) },
                None => log_error("autotest: not in gameplay"),
            }
        }
        "yaw" => {
            if let Some((_, game_main)) = in_game(CGLOBAL.load(Relaxed)) {
                unsafe { write(game_main + YAW_GOAL, arg(0, 0) as f32) };
            }
        }
        "pitch" => {
            if let Some((_, game_main)) = in_game(CGLOBAL.load(Relaxed)) {
                unsafe { write(game_main + PITCH_GOAL, arg(0, 0) as f32) };
            }
        }
        "state" => {
            let cglobal = CGLOBAL.load(Relaxed);
            let cgame = if cglobal == 0 { 0 } else { unsafe { read::<usize>(cglobal + CGAME) } };
            let state = if cgame == 0 { -1 } else { unsafe { read::<i32>(cgame + SCENE_STATE) } };
            let mut line = format!("autotest: scene state {state:#x}");
            if let Some((cgame, game_main)) = in_game(cglobal) {
                let leader = unsafe { read::<usize>(cgame + LEADER) };
                if leader != 0 {
                    let at = unsafe { read::<[f32; 3]>(leader + 0x400) };
                    line += &format!(", Adol at {at:?}");
                }
                line += &format!(", yaw goal {}", unsafe { read::<f32>(game_main + YAW_GOAL) });
                let view = &super::rt::view::LAST_MAX_DEPTH;
                line += &format!(
                    ", AO max depth {}, {} instances ({} kept undrawn), {} stale draws dropped, {} cut-out draws left out",
                    f32::from_bits(view.load(Relaxed)),
                    super::rt::view::LAST_INSTANCES.load(Relaxed),
                    super::rt::view::LAST_KEPT.load(Relaxed),
                    super::rt::view::LAST_DROPPED.load(Relaxed),
                    super::rt::view::LAST_CUT_OUT.load(Relaxed)
                );
                let [measure, blas, tlas, ao, filter, composite, save, cpu, sync, wait] = super::rt::timing::LAST_MS.each_ref().map(|t| f32::from_bits(t.load(Relaxed)));
                line += &format!(
                    ", rt gpu ms: measure {measure:.3} blas {blas:.3} tlas {tlas:.3} ao {ao:.3} filter {filter:.3} composite {composite:.3} save {save:.3}, rt cpu {cpu:.3} ms (GPU wait {wait:.3}, DXVK sync {sync:.3})"
                );
                use super::rt::view::skin;
                line += &format!(
                    ", {} bone palettes (largest {} B), {} skinned draws ({} vertices), {} skinned draws skipped",
                    skin::LAST_PALETTES.load(Relaxed),
                    skin::LAST_PALETTE_BYTES.load(Relaxed),
                    skin::LAST_SKINNED.load(Relaxed),
                    skin::LAST_SKIN_VERTICES.load(Relaxed),
                    skin::LAST_SKIN_SKIPPED.load(Relaxed)
                );
                use super::rt::view::water as w;
                line += &format!(
                    ", water: {} draws ({} placed, {} unbuilt, {} stale), {} passes ({:.3} ms gpu), {} pixels, {} hits ({} off screen), {} sky",
                    w::LAST_WATER_DRAWS.load(Relaxed),
                    w::LAST_WATER_PLACED.load(Relaxed),
                    w::LAST_WATER_UNBUILT.load(Relaxed),
                    w::LAST_WATER_STALE.load(Relaxed),
                    w::LAST_WATER_PASSES.load(Relaxed),
                    f32::from_bits(super::rt::timing::LAST_WATER_MS.load(Relaxed)),
                    w::LAST_WATER_PIXELS.load(Relaxed),
                    w::LAST_WATER_HITS.load(Relaxed),
                    w::LAST_WATER_OFFSCREEN.load(Relaxed),
                    w::LAST_WATER_MISSES.load(Relaxed)
                );
                use super::rt::view::shadow as s;
                let mask = s::LAST_SHADOW_MASK.load(Relaxed);
                line += &format!(
                    ", shadows: {} swapped ({} at t2), {} vanilla, mask {}x{}, {} mask passes, submit {}us, gpu {}us",
                    s::LAST_SHADOW_SUBSTITUTED.load(Relaxed),
                    s::LAST_SHADOW_AT_T2.load(Relaxed),
                    s::LAST_SHADOW_VANILLA.load(Relaxed),
                    mask >> 16,
                    mask & 0xffff,
                    s::LAST_SHADOW_PASSES.load(Relaxed),
                    s::LAST_SHADOW_SUBMIT_US.load(Relaxed),
                    s::LAST_SHADOW_GPU_US.load(Relaxed)
                );
            }
            log(&line);
        }
        "dump" => {
            let path = shots.join(format!("{}.dmp", args.first().copied().unwrap_or("hang")));
            match dump(&path) {
                Ok(()) => log(&format!("autotest: wrote {}", path.display())),
                Err(e) => log_error(&format!("autotest: dump failed: {e}")),
            }
        }
        "log" => {}
        "quit" => unsafe {
            let _ = TerminateProcess(GetCurrentProcess(), 0);
        },
        _ => log_error(&format!("autotest: unknown command {line}")),
    }
}

/// Writes a minidump of this process, every thread's stack included.
fn dump(path: &Path) -> Result<(), String> {
    use std::os::windows::io::AsRawHandle;
    type MiniDumpWriteDump =
        unsafe extern "system" fn(isize, u32, isize, u32, *const c_void, *const c_void, *const c_void) -> i32;
    let dbghelp = unsafe { LoadLibraryW(w!("dbghelp.dll")) }.map_err(|e| e.to_string())?;
    let write = unsafe { GetProcAddress(dbghelp, s!("MiniDumpWriteDump")) }.ok_or("no MiniDumpWriteDump")?;
    let write: MiniDumpWriteDump = unsafe { std::mem::transmute(write) };
    let file = std::fs::File::create(path).map_err(|e| e.to_string())?;
    // MiniDumpWithThreadInfo | MiniDumpWithDataSegs
    let ok = unsafe {
        write(GetCurrentProcess().0 as isize, GetCurrentProcessId(), file.as_raw_handle() as isize, 0x1001, std::ptr::null(), std::ptr::null(), std::ptr::null())
    };
    if ok == 0 { Err("MiniDumpWriteDump failed".into()) } else { Ok(()) }
}

/// Before `IDXGISwapChain::Present`: copies the back buffer for a pending
/// burst, and once it has every frame, maps them into bitmaps.
pub fn present(chain: *mut c_void) {
    if let Some((path, side)) = SHADOW_DUMP.lock().unwrap().take() {
        match dump_shadow_map(&path, side) {
            Ok(line) => log(&format!("autotest: {line}")),
            Err(e) => log_error(&format!("autotest: shadow map dump failed: {e}")),
        }
    }
    let mut burst = BURST.lock().unwrap();
    let Some(b) = burst.as_mut() else { return };
    let Some(chain) = (unsafe { IDXGISwapChain::from_raw_borrowed(&chain) }) else { return };
    let result: windows::core::Result<()> = (|| unsafe {
        let buffer: ID3D11Texture2D = chain.GetBuffer(0)?;
        let device = buffer.GetDevice()?;
        let context = device.GetImmediateContext()?;
        let mut desc = D3D11_TEXTURE2D_DESC::default();
        buffer.GetDesc(&mut desc);
        let [x, y, w, h] = b.region.unwrap_or([0, 0, desc.Width, desc.Height]);
        let (w, h) = (w.min(desc.Width.saturating_sub(x)), h.min(desc.Height.saturating_sub(y)));
        let staging_desc = D3D11_TEXTURE2D_DESC {
            Width: w,
            Height: h,
            MipLevels: 1,
            ArraySize: 1,
            Usage: D3D11_USAGE_STAGING,
            BindFlags: 0,
            CPUAccessFlags: D3D11_CPU_ACCESS_READ.0 as u32,
            MiscFlags: 0,
            ..desc
        };
        let mut staging = None;
        device.CreateTexture2D(&staging_desc, None, Some(&mut staging))?;
        let staging = staging.unwrap();
        let region = D3D11_BOX { left: x, top: y, front: 0, right: x + w, bottom: y + h, back: 1 };
        context.CopySubresourceRegion(&staging, 0, 0, 0, 0, &buffer, 0, Some(&region));
        b.staged.push(staging);
        if b.staged.len() < b.frames {
            return Ok(());
        }
        let mut written = WRITTEN.lock().unwrap();
        for (i, staged) in b.staged.iter().enumerate() {
            let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
            context.Map(staged, 0, D3D11_MAP_READ, 0, Some(&mut mapped))?;
            let rows = std::slice::from_raw_parts(mapped.pData as *const u8, (mapped.RowPitch * h) as usize);
            let bitmap = bmp(rows, mapped.RowPitch as usize, w as usize, h as usize, desc.Format);
            context.Unmap(staged, 0);
            let name = format!("{}_{i:02}.bmp", b.prefix.display());
            match bitmap {
                Some(bitmap) => written.push((PathBuf::from(name), bitmap)),
                None => log_error(&format!("autotest: back buffer format {:?} not supported", desc.Format)),
            }
        }
        Ok(())
    })();
    if let Err(e) = result {
        log_error(&format!("autotest: screenshot failed: {e}"));
        *burst = None;
    } else if burst.as_ref().is_some_and(|b| b.staged.len() >= b.frames) {
        *burst = None;
    }
}

/// Writes the 24-bit depth of the shadow map, one little-endian `u32` per
/// texel, in a `side` x `side` square centred on Adol's shadow-map texel.
/// The shadow map is CGame+0x251bb8's render target; its depth buffer is
/// record+0x10 and that buffer's view +0x20. The light's view and projection
/// are GameMain+0x1da94 and +0x1dad4 (row-vector).
fn dump_shadow_map(path: &Path, side: u32) -> Result<String, String> {
    let (cgame, game_main) = in_game(CGLOBAL.load(Relaxed)).ok_or("not in gameplay")?;
    unsafe {
        let record = read::<usize>(cgame + 0x251bb8);
        let depth = if record == 0 { 0 } else { read::<usize>(record + 0x10) };
        let view = if depth == 0 { 0 } else { read::<usize>(depth + 0x20) } as *mut c_void;
        let view = windows::Win32::Graphics::Direct3D11::ID3D11DepthStencilView::from_raw_borrowed(&view).ok_or("no shadow map")?;
        let texture: ID3D11Texture2D = view.GetResource().and_then(|r| r.cast()).map_err(|e| e.to_string())?;
        let mut desc = D3D11_TEXTURE2D_DESC::default();
        texture.GetDesc(&mut desc);
        let leader = read::<usize>(cgame + LEADER);
        let at = if leader == 0 { [0.0; 3] } else { read::<[f32; 3]>(leader + 0x400) };
        let lv = read::<[f32; 16]>(game_main + 0x1da94);
        let lp = read::<[f32; 16]>(game_main + 0x1dad4);
        let mul = |v: [f32; 4], m: &[f32; 16]| -> [f32; 4] { std::array::from_fn(|c| (0..4).map(|r| v[r] * m[r * 4 + c]).sum()) };
        let clip = mul(mul([at[0], at[1], at[2], 1.0], &lv), &lp);
        let (u, v, z) = (clip[0] / clip[3] * 0.5 + 0.5, 0.5 - clip[1] / clip[3] * 0.5, clip[2] / clip[3]);
        let side = side.min(desc.Width).min(desc.Height);
        let cx = ((u * desc.Width as f32) as i64 - side as i64 / 2).clamp(0, (desc.Width - side) as i64) as u32;
        let cy = ((v * desc.Height as f32) as i64 - side as i64 / 2).clamp(0, (desc.Height - side) as i64) as u32;
        let device = texture.GetDevice().map_err(|e| e.to_string())?;
        let context = device.GetImmediateContext().map_err(|e| e.to_string())?;
        let staging_desc = D3D11_TEXTURE2D_DESC {
            Usage: D3D11_USAGE_STAGING,
            BindFlags: 0,
            CPUAccessFlags: D3D11_CPU_ACCESS_READ.0 as u32,
            MiscFlags: 0,
            ..desc
        };
        let mut staging = None;
        device.CreateTexture2D(&staging_desc, None, Some(&mut staging)).map_err(|e| e.to_string())?;
        let staging = staging.ok_or("no staging texture")?;
        context.CopyResource(&staging, &texture);
        let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
        context.Map(&staging, 0, D3D11_MAP_READ, 0, Some(&mut mapped)).map_err(|e| e.to_string())?;
        let mut out = Vec::with_capacity((side * side * 4) as usize);
        for y in cy..cy + side {
            let row = (mapped.pData as *const u8).add(y as usize * mapped.RowPitch as usize) as *const u32;
            for x in cx..cx + side {
                out.extend_from_slice(&(*row.add(x as usize) & 0xff_ffff).to_le_bytes());
            }
        }
        context.Unmap(&staging, 0);
        std::fs::write(path, out).map_err(|e| e.to_string())?;
        Ok(format!(
            "shadow map {}x{} {:?}: {side}x{side} at ({cx}, {cy}) -> {}; Adol {at:?} at uv ({u}, {v}) depth {z}; light view {lv:?} proj {lp:?}",
            desc.Width, desc.Height, desc.Format, path.display()
        ))
    }
}

/// A top-down 32-bit BMP of `w` x `h` pixels in `format`, from rows `pitch`
/// bytes apart.
fn bmp(rows: &[u8], pitch: usize, w: usize, h: usize, format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT) -> Option<Vec<u8>> {
    let size = 54 + w * h * 4;
    let mut out = Vec::with_capacity(size);
    out.extend_from_slice(b"BM");
    out.extend_from_slice(&(size as u32).to_le_bytes());
    out.extend_from_slice(&[0; 4]);
    out.extend_from_slice(&54u32.to_le_bytes());
    out.extend_from_slice(&40u32.to_le_bytes());
    out.extend_from_slice(&(w as i32).to_le_bytes());
    out.extend_from_slice(&(-(h as i32)).to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&32u16.to_le_bytes());
    out.extend_from_slice(&[0; 24]);
    for y in 0..h {
        let row = &rows[y * pitch..y * pitch + w * 4];
        for px in row.as_chunks::<4>().0 {
            let bgra = match format {
                DXGI_FORMAT_R8G8B8A8_UNORM | DXGI_FORMAT_R8G8B8A8_UNORM_SRGB => [px[2], px[1], px[0], 255],
                DXGI_FORMAT_B8G8R8A8_UNORM | DXGI_FORMAT_B8G8R8A8_UNORM_SRGB | DXGI_FORMAT_B8G8R8X8_UNORM => {
                    [px[0], px[1], px[2], 255]
                }
                DXGI_FORMAT_R10G10B10A2_UNORM => {
                    let v = u32::from_le_bytes([px[0], px[1], px[2], px[3]]);
                    let c = |shift: u32| ((v >> shift & 0x3ff) >> 2) as u8;
                    [c(20), c(10), c(0), 255]
                }
                _ => return None,
            };
            out.extend_from_slice(&bgra);
        }
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_save_writes_are_refused() {
        assert!(is_save(r"C:\Games\Ys VIII\savedata\steamsave\data0255\SAVEDATA.DAT"));
        assert!(is_save("savedata/steamsave/data0001/savedata.dat"));
        assert!(!is_save("settings.ini"));
        // GENERIC_READ, OPEN_EXISTING
        assert!(!writes(0x8000_0000, 3));
        // GENERIC_WRITE, CREATE_ALWAYS; GENERIC_READ, OPEN_ALWAYS; DELETE
        assert!(writes(0x4000_0000, 2));
        assert!(writes(0x8000_0000, 4));
        assert!(writes(0x1_0000, 3));
    }

    #[test]
    fn bitmap_swaps_red_and_blue() {
        let bitmap = bmp(&[1, 2, 3, 4, 9, 9, 9, 9], 8, 1, 1, DXGI_FORMAT_R8G8B8A8_UNORM).unwrap();
        assert_eq!(bitmap.len(), 58);
        assert_eq!(&bitmap[54..], &[3, 2, 1, 255]);
    }
}
