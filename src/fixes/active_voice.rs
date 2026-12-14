//! Active voice: the voiced party chatter that slides in at the top right of
//! the field and leaves on its own.

use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Mutex, PoisonError};
use std::time::{Duration, Instant};

use crate::utils::{ModuleInfo, SignatureHook, find, hook_at, read, write};

/// Set on the game thread while lines are on screen but the popup is no
/// longer updated; the sound thread pauses or resumes the voices to match.
static PAUSE: AtomicBool = AtomicBool::new(false);
/// What the sound thread last applied, and when it turned the voices down
/// for a pause whose `Stop` is still due; used only on that thread.
static APPLIED: Mutex<(bool, Option<Instant>)> = Mutex::new((false, None));
/// How long a paused voice plays on at volume 0 before `Stop`: two of
/// XAudio2's 10 ms processing passes, so the volume ramp has played first.
const RAMP: Duration = Duration::from_millis(20);

/// CGame's GameMain pointer, and GameMain's active-voice popup.
const GAME_MAIN: usize = 0x251bf8;
const POPUP: usize = 0x1c198;
/// Popup updates left before its voices stop.
const HOLD: usize = 0x1d8;
/// The popup's line slots; a slot shows a line while its text pointer at +0
/// is set.
const SLOTS: usize = 8;
const SLOT_SIZE: usize = 0x38;
/// The id every popup voice carries.
const VOICE_ID: i32 = 0x2000_0000;
/// The sound backend's 128 channels and their XAudio2 source voices.
const CHANNELS: usize = 128;
const CHANNEL_TABLE: usize = 0x2ab80;
const CHANNEL_SIZE: usize = 0xd8;
const CHANNEL_IDS: usize = 0x30;
const CHANNEL_ID_COUNT: usize = 0x40;
const SOURCE_VOICES: usize = 0x156e8;
/// `IXAudio2Voice::SetVolume (volume, operation set)`, and
/// `IXAudio2SourceVoice::Start` and `Stop (flags, operation set)`.
const SET_VOLUME: usize = 0x60;
const START: usize = 0x98;
const STOP: usize = 0xa0;
/// The journal voice list's event bit in the Rsf manager's flags, and the BGM
/// level its stop restores, in the manager's work block (-1: none).
const RSF_FLAGS: usize = 0x14;
const VOICE_EVENT: u32 = 0x100_0000;
const SAVED_BGM: usize = 0x386ac;

/// On the game thread, before the popup's hold tick.
unsafe fn tick_hold(popup: usize) {
    let hold = unsafe { read::<i32>(popup + HOLD) };
    if hold > 0 {
        PAUSE.store(false, Relaxed);
    }
    if hold == 1 {
        unsafe { pause_if_shown(popup) };
    }
}

/// On the game thread, at the start of a loading screen.
unsafe fn loading_starts(game: usize) {
    let game_main = unsafe { read::<usize>(game + GAME_MAIN) };
    if game_main != 0 {
        unsafe { pause_if_shown(game_main + POPUP) };
    }
}

/// Asks for the voices to pause, and empties the hold so the game's tick
/// does not stop them, while a slot shows a line.
unsafe fn pause_if_shown(popup: usize) {
    if (0..SLOTS).any(|i| unsafe { read::<usize>(popup + i * SLOT_SIZE) } != 0) {
        unsafe { write(popup + HOLD, 0i32) };
        PAUSE.store(true, Relaxed);
    }
}

/// On the game thread, where the journal's voice list tests its event bit: a
/// play (mode 1) that finds no event of its own while a chatter line is
/// paused sets the bit, with no BGM level to restore, so the game stops
/// 0x20000000 first as it does for a play during an event.
unsafe fn voice_list_plays(mode: i32, rsf: usize, work: usize) {
    let flags = unsafe { read::<u32>(rsf + RSF_FLAGS) };
    if mode == 1 && flags & VOICE_EVENT == 0 && PAUSE.load(Relaxed) {
        unsafe { write(work + SAVED_BGM, -1i32) };
        unsafe { write(rsf + RSF_FLAGS, flags | VOICE_EVENT) };
    }
}

/// On the sound thread, at every reap (once per pass, and again whenever the
/// sample cache reaps to make room): a pause turns the voices down and stops
/// them once the ramp to silence has played; a resume starts them and turns
/// them back up. A repeated call within a pass finds nothing to change.
unsafe fn apply(sound: usize) {
    let pause = PAUSE.load(Relaxed);
    let mut applied = APPLIED.lock().unwrap_or_else(PoisonError::into_inner);
    if applied.0 != pause {
        *applied = (pause, pause.then(Instant::now));
        for voice in unsafe { voices(sound) } {
            if !pause {
                unsafe { call(voice, START, 0u32) };
            }
            unsafe { call(voice, SET_VOLUME, if pause { 0.0f32 } else { 1.0 }) };
        }
    } else if applied.1.is_some_and(|at| at.elapsed() >= RAMP) {
        applied.1 = None;
        for voice in unsafe { voices(sound) } {
            unsafe { call(voice, STOP, 0u32) };
        }
    }
}

/// The source voices of the channels that carry a popup voice.
unsafe fn voices(sound: usize) -> impl Iterator<Item = usize> {
    (0..CHANNELS).filter_map(move |i| {
        let voice = unsafe { read::<usize>(sound + SOURCE_VOICES + i * 8) };
        let channel = sound + CHANNEL_TABLE + i * CHANNEL_SIZE;
        let ids = unsafe { read::<[i32; 4]>(channel + CHANNEL_IDS) };
        let count = unsafe { read::<i32>(channel + CHANNEL_ID_COUNT) }.clamp(0, 4) as usize;
        (voice != 0 && ids[..count].contains(&VOICE_ID)).then_some(voice)
    })
}

/// Calls the source voice's method at `offset` as `(value, operation set 0)`.
unsafe fn call<T>(voice: usize, offset: usize, value: T) {
    let method = unsafe { read::<usize>(read::<usize>(voice) + offset) };
    let method = unsafe { std::mem::transmute::<usize, unsafe extern "system" fn(usize, T, u32) -> i32>(method) };
    unsafe { method(voice, value, 0) };
}

/// Pauses the voice of a chatter line while a menu, a yes/no prompt or a
/// loading screen holds the line on screen, and resumes it where it stopped
/// when the line moves on again, instead of cutting the voice or letting it
/// run ahead, which leaves the rest of the line's text in silence.
///
/// # How it was found
///
/// The popup object GameMain+0x1c198 holds 8 line slots of 0x38 bytes: text
/// +0x00, voice id +0x14, display timer +0x20 (frames at 30 Hz, the voice's
/// length plus a margin, set by `ActiveVoice_PushLine` 0x14033a500) and slide
/// +0x24. `ActiveVoicePopup_UpdateFaces` (0x14034a840) counts each timer
/// down, starts the voice through `Sound_PlaySe` (0x140356ad0) with the id
/// 0x20000000 when the slide reaches 10, frees a slot when its timer runs
/// out, and sets the hold +0x1d8 to 3 whenever a slot shows text.
/// It runs only from the field update of `GameMain_Update` (0x140288610,
/// call at +0x186c), which the camp menu and events skip, and from the map
/// screen's `FullMap_UpdateInput` (0x140279c40, call at +0x178), while
/// `GameMain_Update` calls `ActiveVoicePopup_TickShownHold` (0x14034bd10)
/// every update:
///
/// ```text
/// MOV  EAX,dword ptr [RCX+0x1d8]
/// TEST EAX,EAX
/// JLE  return
/// SUB  EAX,0x1
/// MOV  dword ptr [RCX+0x1d8],EAX
/// JNZ  return
/// ...                                ; Sound_StopById(sound, 0x20000000, 150)
/// ```
///
/// So 3 updates after the popup stops being updated, every popup voice is
/// stopped, while the slots keep their text and timers frozen; when the field
/// update resumes, the timers run on and the rest of the line shows in
/// silence. A zone change goes through `Loading_Start` (0x1401c0830), and the
/// loading screen runs no `GameMain_Update` at all: the hold never runs out,
/// the voice plays on behind the loading screen while the timers stand still,
/// and it has ended before the line's text has. `Modal_YesNo` (0x1403262b0,
/// GameMain in RCX), the yes/no prompt of the map's warps, the quick warps,
/// the event skip and the scripts' `YesNoMenu`, runs its own frame loop
/// without `GameMain_Update` too, so there the voice runs ahead the same way.
///
/// The sound thread `Thread_SeSignal` (0x14041a790) owns the channels: each
/// pass (at least every 16 ms) calls `SoundChannel_ReapFinished` (0x140416d00),
/// which destroys the source voice (`+0x156e8[i]`) of a channel with no buffer
/// queued; `SeCache_MakeRoom` (0x1404172e0) and `SeCache_EvictOne`
/// (0x14041a390) call it too, on the same thread, before they free sample
/// memory for a load. A channel (+0x2ab80, 0xd8 each) keeps the ids of its
/// request at +0x30, their count at +0x40. The game itself never calls `Stop`
/// or `SetVolume` on these voices: it sets their level through
/// `SetOutputMatrix` (`XAudio2_UpdateChannelOutputMatrix` 0x14041c680) and
/// stops them with a fade of that level and `DestroyVoice` (`SoundChannel_Stop`
/// 0x14041faf0). A loopback capture of a test tone played through the same
/// `xaudio2_7.dll` shows that `Stop` and `Start` cut the output at the start of
/// a 10 ms processing pass with no ramp (one-sample steps of up to 0.9 of the
/// tone's peak), also when a `SetVolume` lands in the same pass, while
/// `SetVolume` alone ramps linearly to the new level over the first 48 samples
/// (1 ms) of the next pass. The voice lines are 24-bit PCM that peaks at 0.4 to
/// 0.7 of full scale within a word, so a bare `Stop` or `Start` mid-word steps
/// by that much and clicks.
///
/// The journal's voice list, `RsfNative_148_VoiceListPlay` (0x1400e2e50; mode 1
/// plays the selected entry, 0 polls, -1 stops), plays its entries through
/// `Sound_PlaySe` with the same id 0x20000000, then lowers the BGM 3 levels,
/// saves the old level at +0x386ac of the Rsf manager's work block
/// (`[CRsfMgr+0xbb0]`, zeroed by `CRsfMgr_Open` 0x1400c31c0) and sets bit
/// 0x1000000 of the manager's flags +0x14. Only with that bit set does it look
/// at the sound: a poll returns the entry as still playing while
/// `SoundEfx_IsIdPlaying` (0x140353c70) finds 0x20000000 on a channel whose
/// voice still has a buffer queued, and otherwise, as does a play or a stop, it
/// calls `RsfVoiceEvent_Stop` (0x1400c6670), which clears the bit, calls
/// `Sound_StopById(0x20000000, 150)`, restores the saved BGM level unless it is
/// -1 and then sets it to -1, so +0x386ac holds the 0 of `CRsfMgr_Open` only
/// until the first stop. At that test of the bit (0x1400e2ed8) EBX holds the
/// mode, R8 the manager and R9 the work block. The first play, with the bit
/// clear, stops nothing, and the list item (`item_dtt.rsb`) marks the entry
/// while the polls return it. A stopped voice keeps its buffer, so a paused
/// chatter voice left beside that play keeps the entry marked and the BGM
/// lowered after the entry's voice has ended, until another entry plays or the
/// list closes.
///
/// # Why it works
///
/// A hook on the tick's first instruction lets the hold run out without the
/// stop while a slot still shows text, and asks for a pause instead; hooks on
/// the first instructions of `Loading_Start` and `Modal_YesNo` do the same at
/// once. The next tick that finds the hold set again (the popup was updated)
/// asks for the voices back. A hook on the reap's first instruction, on the
/// sound thread that creates and destroys the source voices, acts on every
/// channel carrying 0x20000000 when the request changes: a pause calls
/// `SetVolume(0)` and, on its first reap 20 ms (two processing passes) later,
/// `Stop`; a resume calls `Start` and `SetVolume(1)`, which ramps up from 0. So
/// the voice fades out and in over 1 ms instead of stepping. A stopped source
/// voice keeps its buffer and position, so the reap leaves it alone and `Start`
/// continues the line from where it was stopped, in step with its frozen timer.
/// A popup that ran out (no slot with text) still stops its voices through the
/// game's own call, and whatever stops 0x20000000 voices (a script's
/// `ActiveVoiceStop`, loading a save, returning to the title, the voice list's
/// stop) fades and destroys a paused one as it does a playing one.
///
/// A hook on the voice list's test of its bit, after the list's own checks
/// passed, sets the bit and -1 as the saved level when a play finds the bit
/// clear while a chatter line is paused. The game then takes its own path for
/// a play during an event: `RsfVoiceEvent_Stop` destroys the paused voice,
/// as the hold's stop would have when the menu opened, and leaves the BGM
/// level alone (until the first stop since `CRsfMgr_Open` the work block
/// holds 0, which would otherwise be restored as a level), the entry plays
/// and sets the bit again, and its polls see only its voice.
pub fn resume_after_pause(module: &ModuleInfo) -> bool {
    const HOLD_SIG: &str = "8B 81 D8 01 00 00    85 C0    7E 29    83 E8 01    89 81 D8 01 00 00    75 1E    \
         48 8B 89 C0 01 00 00    BA 00 00 00 20";
    const LOAD_SIG: &str = "48 89 5C 24 08    48 89 74 24 10    57    48 83 EC 20    80 B9 84 C5 2E 00 00";
    const YES_NO_SIG: &str = "48 8B C4    48 89 48 08    57    41 54    41 55    41 56    41 57    48 81 EC 90 00 00 00    \
         48 C7 40 B8 FE FF FF FF";
    const REAP_SIG: &str = "48 89 5C 24 08    48 89 6C 24 10    48 89 74 24 18    57    41 56    41 57    48 83 EC 40    \
         4C 8B F9    48 8D B1 31 AC 02 00    48 8D B9 E8 56 01 00";
    const VOICE_LIST_SIG: &str = "41 F7 40 14 00 00 00 01    74 ??    85 DB    75 ??    48 8D 88 88 89 27 00    BA 00 00 00 20";

    let tag = "active voice (pause)";
    let site = |signature| find(module, &SignatureHook { tag, signature, offset: 0 });
    let (Some(reap), Some(voice_list), Some(hold), Some(load), Some(yes_no)) =
        (site(REAP_SIG), site(VOICE_LIST_SIG), site(HOLD_SIG), site(LOAD_SIG), site(YES_NO_SIG))
    else {
        return false;
    };
    // The reap and the voice list go first: the others take the game's stop away and rely on them.
    hook_at(module, tag, reap, |ctx| unsafe { apply(ctx.rcx as usize) })
        && hook_at(module, tag, voice_list, |ctx| unsafe {
            voice_list_plays(ctx.rbx as i32, ctx.r8 as usize, ctx.r9 as usize)
        })
        && hook_at(module, tag, hold, |ctx| unsafe { tick_hold(ctx.rcx as usize) })
        && hook_at(module, tag, load, |ctx| unsafe { loading_starts(ctx.rcx as usize) })
        && hook_at(module, tag, yes_no, |ctx| unsafe { pause_if_shown(ctx.rcx as usize + POPUP) })
}
