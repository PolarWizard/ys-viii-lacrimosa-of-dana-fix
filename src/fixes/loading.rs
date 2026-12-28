//! Loading screens.

use windows::Win32::Foundation::HANDLE;
use windows::Win32::System::Threading::WaitForSingleObject;

use crate::fixes::commands;
use crate::utils::{ModuleInfo, SignatureHook, find, inject_hook, read, write_code};

/// Draws the loading screen across the whole screen: the last frame,
/// captured in full by [`crate::fixes::scene::capture_full_screen`], shown 1:1
/// as it darkens to black or fades to white.
///
/// # How it was found
///
/// A zone change starts a loading screen: `FUN_140026b50` captures the screen
/// into its own buffer (R+0x648e0, texture `_lcstex` R+0x648e8) and starts a
/// worker thread that calls `FUN_140026610` every 5 ms while the main thread
/// loads. Each call binds the screen and draws the capture as a 1920x1080
/// sprite, darkened over 15 frames (or overlaid with a white rect fading in,
/// in the white-transition mode), then presents. The loading icon and tips
/// follow in a second block with a bind of their own. RBX holds the renderer:
///
/// ```text
/// MOV  RCX,RBX
/// LEA  EDX,[RSI+0x19]          ; op 0x19: bind the screen
/// CALL FUN_14002d430
///                              <- hook
/// LEA  EDX,[RSI+0x7]           ; op 7, then op 0 (4), then the sprite
/// ```
///
/// # Why it works
///
/// A viewport command recorded right after the bind is the first command
/// after it, so the bind takes the full-target branch and the command sets
/// `(0, 0, w, h)`: the capture and the white rect span the screen, and the
/// capture maps back 1:1. The block ends there; the icon and tips block binds
/// again and resolves to the fit rect as before.
pub fn widen_loading_screen(module: &ModuleInfo, w: i32, h: i32) -> bool {
    const SCREEN_BIND_SIG: &str = "33 F6    45 33 C9    45 33 C0    89 74 24 20    48 8B CB    8D 56 19    E8 ?? ?? ?? ??    \
         45 33 C9    89 74 24 20    45 33 C0    8D 56 07";
    const AFTER_BIND: usize = 23;

    let sig = SignatureHook { tag: "loading (full screen)", signature: SCREEN_BIND_SIG, offset: AFTER_BIND };
    inject_hook(module, &sig, move |ctx| {
        commands::record_viewport(ctx.rbx as usize, 0, 0, w, h);
    })
}

/// Makes the loading thread's stop wait until the thread has exited, so
/// that only one loading thread ever runs.
///
/// # How it was found
///
/// The game's crash dumps from about 3 s after launch, in vanilla and modded
/// builds alike, show a loading thread (`FUN_140030550`) that called address
/// 0 from 0x140030635. The thread loops under the lock at R+0x64620 over the
/// callback slot R+0x64618: -1 asks it to stop, so it cleans up and writes 0;
/// anything else it calls. After the lock is released it sleeps 5 ms and
/// loops while the slot is non-zero:
///
/// ```text
///         MOV  RAX,[RSI+0x64618]
///         CMP  RAX,-1
///         JNZ  call
///         CALL FUN_14001ea90          ; stop: clean up
///         MOV  [RSI+0x64618],RBP      ; slot = 0
///         JMP  release
/// call:   CALL RAX                    ; 0x140030635
/// release: ...                        ; unlock, Sleep(5)
///         CMP  [RSI+0x64618],RBP
///         JNZ  loop
/// ```
///
/// The stop, `FUN_140026920`, writes -1, polls until the slot leaves -1 and
/// then until `GetExitCodeThread` succeeds, which it does at once while the
/// thread still runs (it reports STILL_ACTIVE), and closes the handle:
///
/// ```text
///         MOV  RCX,[RBX+0x648d8]
///         LEA  RDX,[RSP+0x50]
///         CALL [GetExitCodeThread]
///         TEST EAX,EAX
///         JNZ  close
///         ...                         ; Sleep(5), poll again
/// close:  MOV  RCX,[RBX+0x648d8]      <- hook (0x1400269a3)
///         CALL [CloseHandle]
/// ```
///
/// At start-up the game's setup stops the loading screen (`FUN_1401c00d0`,
/// called at 0x1401c5deb) and starts the next one right after
/// (`FUN_1401c0830`, 0x1401c5e25), whose callback can reach the slot while
/// the old thread is still in its 5 ms sleep. The old thread then sees a non-zero
/// slot and keeps looping, so two threads serve one slot. At the next stop
/// one of them writes 0 and the other, next under the lock, calls it.
///
/// # Why it works
///
/// Once the slot reads 0 the thread only unlocks, sleeps 5 ms and leaves its
/// loop, since nothing writes the slot before the stop returns. Waiting on
/// its handle before the close therefore returns within a few milliseconds,
/// and the next start finds no thread left to adopt its callback. The wait is
/// capped at 2 s so that a thread stuck in a callback cannot hang the game.
pub fn wait_for_loading_thread(module: &ModuleInfo) -> bool {
    const CLOSE_SIG: &str = "48 8B 8B D8 48 06 00    FF 15 ?? ?? ?? ??    33 ED    48 39 AB E0 48 06 00";
    /// R+0x648d8: the loading thread's handle.
    const THREAD: usize = 0x648d8;

    let sig = SignatureHook { tag: "loading (thread stop)", signature: CLOSE_SIG, offset: 0 };
    inject_hook(module, &sig, |ctx| unsafe {
        let thread = read::<usize>(ctx.rbx as usize + THREAD);
        WaitForSingleObject(HANDLE(thread as *mut _), 2000);
    })
}

/// Shows no tip on loading screens, as if the game's "Loading Screen Tips"
/// option were set to Remove.
///
/// # How it was found
///
/// `Loading_Start` (`FUN_1401c0830`) takes its tip from `FUN_1402e8dc0`,
/// called nowhere else, which returns -1 for none before it looks at the list:
///
/// ```text
///         CMP  dword [RAX+0x2c6a80],0   ; tips ruled out, RAX = CGame
///         JNZ  none
///         CMP  dword [RAX+0x2c7244],0   ; a tip whatever the option says
///         JNZ  pick
///         CMP  byte [RAX+0x250168],0    ; the option
///         JZ   none                     <- patched (0x1402e8de9)
/// pick:   MOVSXD RAX,[RCX+0x1c]
/// ```
///
/// # Why it works
///
/// The jump becomes unconditional, so the option reads as Remove. The option
/// itself is part of the save and is not written. A screen without a tip has
/// no tip to fade in or to hold for reading, and `Loading_Stop` takes its
/// short path ([`drop_minimum_time`]).
pub fn skip_tips(module: &ModuleInfo) -> bool {
    const TIPS_OPTION_SIG: &str = "80 B8 ?? ?? ?? 00 00    0F 84 ?? ?? ?? ??    48 63 41 1C";
    /// Past the compare, the jump: `JZ rel32` to `NOP; JMP rel32`, which end
    /// at the same address.
    const JUMP: usize = 7;

    let sig = SignatureHook { tag: "loading (tips)", signature: TIPS_OPTION_SIG, offset: JUMP };
    let Some(at) = find(module, &sig) else { return false };
    write_code(at, &[0x90, 0xE9]);
    true
}

/// Ends a loading screen without a tip as soon as the load is done, instead
/// of holding it until 300 ms have passed.
///
/// # How it was found
///
/// `Loading_Start` (`FUN_1401c0830`) stores the time at CGame+0x2ec57c and
/// picks a tip into CGame+0x2ec568, -1 for none. `Loading_Stop`
/// (`FUN_1401c00d0`), which the first frame after the load calls, sleeps
/// until a least time has passed since then: 45 frames of a 30 FPS second
/// (CGame+0x2ec580, 1500 ms) with a tip, 300 ms without:
///
/// ```text
///         MOV  EAX,[RBX+0x2ec568]     ; the tip
///         MOV  ECX,300                <- patched (0x1401c0119)
///         SHR  EDX,1                  ; 45 * 100 / 3
///         TEST EAX,EAX
///         CVTTSD2SI R8,XMM0           ; ms since Loading_Start
///         CMOVS EDX,ECX               ; no tip
///         CMP  R8D,EDX
///         JNC  done
///         ...                         ; Sleep(EDX - R8D)
/// ```
///
/// There is no tip while the game's "Loading Screen Tips" option
/// (CGame+0x250168) is off, and never when a save is loaded or a battle
/// retried: `Game_LoadFromSaveImage` (`FUN_1402f5970`) sets the flag
/// that rules tips out (CGame+0x2c6a80) around its `Loading_Start`.
///
/// # Why it works
///
/// `Loading_Stop` runs once the load has returned, so the sleep waits for
/// nothing. With a least time of 0 the unsigned compare never sleeps. The
/// loading thread is stopped and the 5-frame cross-fade into the new scene
/// (`FUN_1400168c0`) started as before, so the picture still blends over. A
/// screen with a tip keeps its own time, in which the tip fades in and is
/// read.
pub fn drop_minimum_time(module: &ModuleInfo) -> bool {
    const LEAST_TIME_SIG: &str = "B9 ?? ?? 00 00    D1 EA    85 C0    F2 4C 0F 2C C0    0F 48 D1    44 3B C2";
    /// Past the opcode, the milliseconds.
    const IMMEDIATE: usize = 1;

    let sig = SignatureHook { tag: "loading (minimum time)", signature: LEAST_TIME_SIG, offset: IMMEDIATE };
    let Some(at) = find(module, &sig) else { return false };
    #[cfg(feature = "autotest")]
    probe::install(module, at);
    write_code(at, &0u32.to_le_bytes());
    true
}

/// Test builds only: logs how long each loading screen worked, waited and
/// took to close, and puts the game's 300 ms back on request.
#[cfg(feature = "autotest")]
pub mod probe {
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
    use std::time::Instant;

    use crate::utils::{ModuleInfo, SignatureHook, inject_hook, lock, log, read, write_code};

    static LEAST_TIME: AtomicUsize = AtomicUsize::new(0);
    /// When the screen started, and when its load was done.
    static SCREEN: Mutex<Option<(Instant, Instant)>> = Mutex::new(None);

    pub fn set_least_time(ms: u32) {
        let at = LEAST_TIME.load(Relaxed);
        if at != 0 {
            write_code(at, &ms.to_le_bytes());
        }
    }

    pub(super) fn install(module: &ModuleInfo, least_time: usize) {
        LEAST_TIME.store(least_time, Relaxed);
        let hook = |signature| SignatureHook { tag: "loading (probe)", signature, offset: 0 };
        // Where the start time is stored: the function's entry is another fix's hook.
        inject_hook(module, &hook("89 83 7C C5 2E 00"), |_| *lock(&SCREEN) = Some((Instant::now(), Instant::now())));
        inject_hook(module, &hook("6B 8B 80 C5 2E 00 64"), |_| {
            if let Some(screen) = lock(&SCREEN).as_mut() {
                screen.1 = Instant::now();
            }
        });
        inject_hook(module, &hook("C6 83 84 C5 2E 00 00 48 83 C4 20 5B"), move |ctx| {
            let Some((start, loaded)) = lock(&SCREEN).take() else { return };
            let ms = |d: std::time::Duration| d.as_secs_f32() * 1000.0;
            log(&format!(
                "autotest: LOADING work {:.1} ms, held and closed {:.1} ms, on screen {:.1} ms, tip {}, least time {}",
                ms(loaded - start),
                ms(loaded.elapsed()),
                ms(start.elapsed()),
                unsafe { read::<i32>(ctx.rbx as usize + 0x2ec568) },
                unsafe { read::<u32>(least_time) },
            ));
        });
    }
}
