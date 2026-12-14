//! Loading screens.

use windows::Win32::Foundation::HANDLE;
use windows::Win32::System::Threading::WaitForSingleObject;

use crate::fixes::commands;
use crate::utils::{ModuleInfo, SignatureHook, inject_hook, read};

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
