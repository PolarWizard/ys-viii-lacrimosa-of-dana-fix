//! Quick start, `[quick_start]` in the config, and always in builds with the
//! `quickboot` cargo feature. On launch the DLC check runs without its
//! loading screen, the logo movie and the publisher logo are skipped, and
//! the first title screen loads the autosave (slot 255) as if the player had
//! chosen Load and picked it in the dialog, without the dialog. Saves are
//! only read, through the game's own load path; when the autosave is missing,
//! has the wrong size, or fails the game's checks, the title menu stays.
//! Any key on the title, and every later visit to it, leaves the game alone.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};

use grapnel::Context;

use crate::fixes::commands::CGAME;
use crate::utils::{ModuleInfo, SignatureHook, find, hook_at, log, log_error, log_warn, read, write, write_code};

// CGlobal: the path root object, whose root string is at +0x62e.
const PATH_ROOT: usize = 0x10 + 0x62e;
// CGame: the save worker's operation byte (0 load, 1 delete), the scene
// state, the publisher logo and the title objects.
const SAVE_OP: usize = 0x18;
const SCENE_STATE: usize = 0x251bf0;
const TITLE: usize = 0x2f2050;
const LOGO: usize = 0x2f2058;
// The title object: updates since it opened, and what its post step starts
// (1 loads the save in CGame+8).
const TITLE_UPDATES: usize = 0x4fc;
const TITLE_NEXT: usize = 0x510;

const LOGO_SHOWN: i32 = 3;
const LOGO_DONE: i32 = 5;
const TITLE_OPENING: i32 = 6;
const TITLE_LOAD: i32 = 0xb;
/// The title menu accepts a confirm from this many updates on.
const TITLE_MIN_UPDATES: i32 = 6;

// The mode and slot of `SaveData_RequestLoad` (0x140039120), the 6th and 7th
// arguments, on the stack.
const MODE_ARG: usize = 0x28;
const SLOT_ARG: usize = 0x30;
const DIALOG_MODE: i32 = 2;
const NO_SLOT: i32 = -1;
/// A mode other than the dialog's; the autosave writer passes 4.
const NAMED_MODE: i32 = 4;
/// The autosave's slot, `data0255`.
const AUTOSAVE_SLOT: i32 = 0xff;
/// `SAVEDATA.DAT` is always this size; the dialog rejects any other.
const SAVE_SIZE: u64 = 0xc8000;

/// A 5-byte NOP over a `CALL rel32`.
const NOP5: [u8; 5] = [0x0F, 0x1F, 0x44, 0x00, 0x00];

/// From a complete install until the first title screen is reached or left.
static ARMED: AtomicBool = AtomicBool::new(false);
/// The title is in its load step because of us; the next load request is ours.
static FORCE: AtomicBool = AtomicBool::new(false);
static CGLOBAL: AtomicUsize = AtomicUsize::new(0);
static EXE_DIR: OnceLock<PathBuf> = OnceLock::new();

/// Skips the DLC check's loading screen and the logo movie and hooks the
/// title's load request. Fails, changing nothing, unless all three sites are
/// found. The publisher logo and the title are handled by [`frame`], which
/// runs from fixed_step's limiter hook.
///
/// # DLC check screen
///
/// How it was found: `App_Setup_CreateGame` (0x1401c4b20) ends by setting the
/// least loading time CGame+0x2ec580 to 45 frames and starting a loading
/// screen, `Loading_Start(CGame, 0, 1)` (0x1401c0830), the one that shows
/// "Checking downloadable content"; it then reads the DLC info of
/// `YS08JPDLC00N0000` to `0199` (`Dlc_GetAddContInfo` 0x14030a310), mounts the
/// owned packs (0x1402fed20) and calls `Loading_Stop` (0x1401c00d0). That
/// sleeps until 45 * 100 / 3 = 1500 ms have passed since the start, then waits
/// for the loading thread's fade-out. The signature is the store of 45 and the
/// `Loading_Start` (0x1401c0830) call after it.
///
/// Why it works: the call becomes a NOP, so no loading thread starts and the
/// loading flag CGame+0x2ec584 stays clear; `Loading_Stop` does nothing
/// without that flag. The DLC info and the packs are read and mounted as
/// before, only without the screen and its 1.5 s floor.
///
/// # Logo movie
///
/// How it was found: `App_Run` (0x1401c4910) calls
/// `Movie_Open(CGlobal, "logo", 1, 2, 4, -1)` (0x1401c6d80) once, at
/// 0x1401c49dc just before the main loop; the signature is that call with its
/// argument setup.
///
/// Why it works: the call becomes a NOP, so no movie object is made. That is
/// the state `Movie_Open` (0x1401c6d80) leaves itself when it cannot open the
/// file: no movie at CGlobal+0x16bbb0, no BGM, no fade. The playback state then
/// reads as finished, and the boot scene goes straight on to the publisher
/// logo. The opening movie the idle title plays and script movies are other
/// calls.
///
/// # Load request
///
/// How it was found: `SaveSlot_LoadSelect` (0x1401bbf90), which the title
/// calls in its load step, ends with `SaveData_RequestLoad(..., mode 2,
/// slot -1)` (0x140039120, called at 0x1401bc0ee); the signature is that call
/// with its argument stores, hooked at 0x1401bc0e3, after the mode and slot
/// are on the stack. RBX holds CGame.
///
/// Why it works: with a slot of 0 or more and a mode other than 2, the
/// request names that slot itself (`data%04d`) and opens no dialog, the shape
/// the autosave writer uses with mode 4 and slot 255. The save worker then
/// opens that slot's `SAVEDATA.DAT` for reading, checks its checksum and
/// hands it to the title exactly as after a pick in the dialog. Only a
/// request the frame step forced, in the title's load step, with the load
/// operation selected and the stock arguments, is changed.
pub fn install(module: &ModuleInfo) -> bool {
    const MOVIE_SIG: &str = "41 B9 02 00 00 00    C7 44 24 28 FF FF FF FF    48 8D 15 ?? ?? ?? ??    \
         0F 29 B4 24 ?? ?? ?? ??    48 8B CF    C7 44 24 20 04 00 00 00    45 8D 41 FF    E8 ?? ?? ?? ??";
    const LOAD_SIG: &str = "4C 8D 4C 24 50    48 8B 53 08    41 B8 00 80 0C 00    C7 44 24 30 FF FF FF FF    \
         C7 44 24 28 02 00 00 00    8B 48 18    C7 44 24 20 01 00 00 00    E8 ?? ?? ?? ??";
    const DLC_SCREEN_SIG: &str = "C7 80 80 C5 2E 00 2D 00 00 00    33 D2    44 8D 42 01    48 8B 8E 78 21 17 00    \
         E8 ?? ?? ?? ??    48 8B 8E 78 21 17 00    48 81 C1 18 06 2F 00";
    let tag = "quick start";
    let site = |signature, offset| find(module, &SignatureHook { tag, signature, offset });
    let (Some(dlc_screen), Some(movie), Some(load)) = (site(DLC_SCREEN_SIG, 0x17), site(MOVIE_SIG, 0x2c), site(LOAD_SIG, 0x1f)) else {
        return false;
    };
    let _ = EXE_DIR.set(Path::new(&module.path).parent().map(Path::to_path_buf).unwrap_or_default());
    if !hook_at(module, tag, load, at_load_request) {
        return false;
    }
    write_code(dlc_screen, &NOP5);
    log(&format!("{tag}: Skipped the DLC check's loading screen @ {}+{:x}", module.name, module.rva(dlc_screen)));
    write_code(movie, &NOP5);
    log(&format!("{tag}: Skipped the logo movie @ {}+{:x}", module.name, module.rva(movie)));
    ARMED.store(true, Relaxed);
    true
}

/// `<exe dir>/savedata/steamsave/data0255/SAVEDATA.DAT`.
fn autosave_path() -> PathBuf {
    EXE_DIR.get().cloned().unwrap_or_default().join("savedata/steamsave/data0255/SAVEDATA.DAT")
}

/// Why the autosave cannot be loaded, if it cannot; a size query only.
fn autosave_missing(path: &Path) -> Option<String> {
    match std::fs::metadata(path) {
        Ok(m) if m.len() == SAVE_SIZE => None,
        Ok(m) => Some(format!("it is {:#x} bytes, not {SAVE_SIZE:#x}", m.len())),
        Err(e) => Some(e.to_string()),
    }
}

/// The game's own path root, for the log.
fn game_root(cglobal: usize) -> String {
    let root = unsafe { read::<[u8; 0x104]>(cglobal + PATH_ROOT) };
    let len = root.iter().position(|&b| b == 0).unwrap_or(root.len());
    String::from_utf8_lossy(&root[..len]).into_owned()
}

/// On the main thread before every frame: ends the publisher logo at once,
/// then sends the first title into its load step. fixed_step's limiter hook
/// calls it, and [`install`] is called only once that hook is in, so the DLC
/// screen and the logo movie are never skipped without it.
///
/// How it was found: the scene state at CGame+0x251bf0 is 3 while the logo
/// shows, and the logo's update writes 5 when the logo has faded out; the
/// logo's post step then frees it and opens the title in state 6. The title
/// menu's Load item writes title+0x510 = 1 and state 0xb, and state 0xb selects
/// the load operation and calls `SaveSlot_LoadSelect` (0x1401bbf90).
///
/// Why it works: both writes are the ones the game's own code makes, on the
/// thread that runs the scenes, between two frames. The title is sent on
/// only after the updates the menu waits for before it takes a confirm, and
/// only from state 6, so any key the player presses there (state 7) stops
/// it. After the first title nothing is written again.
pub fn frame(cglobal: usize) {
    CGLOBAL.store(cglobal, Relaxed);
    let cgame = unsafe { read::<usize>(cglobal + CGAME) };
    if cgame == 0 {
        return;
    }
    let state = unsafe { read::<i32>(cgame + SCENE_STATE) };
    if state != TITLE_LOAD && FORCE.swap(false, Relaxed) {
        log("quick start: the title left its load step before the request, nothing forced");
    }
    if !ARMED.load(Relaxed) {
        return;
    }
    match state {
        // The logo scene: what its update does when the logo has finished.
        LOGO_SHOWN if unsafe { read::<usize>(cgame + LOGO) } != 0 => {
            unsafe { write(cgame + SCENE_STATE, LOGO_DONE) };
            log("quick start: skipped the publisher logo");
        }
        0..=LOGO_DONE => {}
        TITLE_OPENING => {
            let title = unsafe { read::<usize>(cgame + TITLE) };
            if title == 0 || unsafe { read::<i32>(title + TITLE_UPDATES) } < TITLE_MIN_UPDATES {
                return;
            }
            ARMED.store(false, Relaxed);
            let path = autosave_path();
            if let Some(why) = autosave_missing(&path) {
                log_warn(&format!(
                    "quick start: title menu kept, cannot use {} ({why}); game root {}",
                    path.display(),
                    game_root(cglobal)
                ));
                return;
            }
            // What the menu's Load item writes.
            unsafe {
                write(title + TITLE_NEXT, 1i32);
                write(cgame + SCENE_STATE, TITLE_LOAD);
            }
            FORCE.store(true, Relaxed);
            log(&format!("quick start: loading {}", path.display()));
        }
        _ => {
            ARMED.store(false, Relaxed);
            log(&format!("quick start: the title went on by itself (state {state:#x}), standing down"));
        }
    }
}

/// Before `SaveData_RequestLoad` (0x140039120) in
/// `SaveSlot_LoadSelect` (0x1401bbf90): names the autosave instead of opening
/// the dialog, for the request [`frame`] forced.
fn at_load_request(ctx: &mut Context) {
    if !FORCE.swap(false, Relaxed) {
        return;
    }
    let cgame = ctx.rbx as usize;
    let args = ctx.rsp as usize;
    let cglobal = CGLOBAL.load(Relaxed);
    let (ours, state, op, mode, slot) = unsafe {
        (
            cglobal != 0 && read::<usize>(cglobal + CGAME) == cgame,
            read::<i32>(cgame + SCENE_STATE),
            read::<u8>(cgame + SAVE_OP),
            read::<i32>(args + MODE_ARG),
            read::<i32>(args + SLOT_ARG),
        )
    };
    if !ours || state != TITLE_LOAD || op != 0 || mode != DIALOG_MODE || slot != NO_SLOT {
        log_error(&format!(
            "quick start: load request left to the dialog (CGame match {ours}, state {state:#x}, operation {op}, mode {mode}, slot {slot})"
        ));
        return;
    }
    unsafe {
        write(args + MODE_ARG, NAMED_MODE);
        write(args + SLOT_ARG, AUTOSAVE_SLOT);
    }
    log(&format!("quick start: requested slot {AUTOSAVE_SLOT} without the dialog"));
}
