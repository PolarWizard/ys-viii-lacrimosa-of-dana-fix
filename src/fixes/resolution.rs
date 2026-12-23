//! The resolution the game renders at, and where its window opens.

use std::sync::OnceLock;

use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Gdi::{MONITOR_DEFAULTTONULL, MonitorFromRect};
use windows::Win32::UI::WindowsAndMessaging::{
    AdjustWindowRect, GetSystemMetrics, SM_CXMAXTRACK, SM_CXSCREEN, SM_CYMAXTRACK, SM_CYSCREEN, WINDOW_STYLE,
};

use crate::utils::{ModuleInfo, SignatureHook, detour_at, find, inject_hook, log, log_warn, read, write};

/// Forces the configured output resolution, overriding `settings.ini`.
///
/// # How it was found
///
/// `ResolutionWidth` has a single xref, in the settings loader `FUN_1401afbb0`
/// (`GetPrivateProfileIntA("Settings", "ResolutionWidth", ...)`), which stores
/// width/height at PC-system +0xe0/+0xe4. Its only caller is the graphics init
/// `FUN_140023350`, which immediately fetches the settings block
/// (`FUN_1401af650`: `return this + 0xd8`, so width/height sit at block
/// +0x8/+0xc) and derives the frame size from it:
///
/// ```text
/// CALL FUN_1401afbb0          ; parse settings.ini
/// ...
/// CALL <PC-system getter>
/// MOV  RCX,RAX
/// CALL FUN_1401af650          ; RAX = settings block
///                             <- hook
/// LEA  RDX,[RSP+0x78]
/// MOV  RCX,RAX
/// CALL FUN_1401b5910          ; internal render size from block+0x8/+0xc
/// MOV  EAX,[RSP+0x78]
/// MOV  [DAT_14068d03c],EAX
/// ```
///
/// # Why it works
///
/// Nothing has consumed the two fields yet, and every size the frame depends on
/// is derived from them afterwards: the internal render size (next call), the
/// swap-chain globals `DAT_14068d034/038` (set from the block a few
/// instructions later), the startup window-mode apply `FUN_1401b2d60` (window
/// and back-buffer size, all window modes), and the second render-size
/// computation in `FUN_1401c3f60`, which runs after graphics init returns. The
/// hook fires once, during startup.
pub fn force_resolution(module: &ModuleInfo, w: u32, h: u32) -> bool {
    const SETTINGS_FETCH_SIG: &str = "E8 ?? ?? ?? ??    48 8B C8    E8 ?? ?? ?? ??    48 8D 54 24 ??    48 8B C8    \
         E8 ?? ?? ?? ??    8B 44 24 ??    89 05 ?? ?? ?? ??";
    const AFTER_FETCH: usize = 13;

    let sig = SignatureHook { tag: "resolution", signature: SETTINGS_FETCH_SIG, offset: AFTER_FETCH };
    inject_hook(module, &sig, move |ctx| {
        let settings = ctx.rax as usize;
        unsafe {
            write(settings + 0x8, w);
            write(settings + 0xc, h);
        }
        log(&format!("resolution: rendering at {w}x{h}"));
    })
}

/// The largest texture side a feature level 11_0 device accepts
/// (`D3D11_REQ_TEXTURE2D_U_OR_V_DIMENSION`).
const MAX_TEXTURE_SIDE: i32 = 16384;

/// `size` scaled down by one factor so that neither side exceeds
/// [`MAX_TEXTURE_SIDE`]; unchanged if neither does.
fn cap_to_texture_limit(size: [i32; 2]) -> [i32; 2] {
    let longest = size[0].max(size[1]);
    if longest <= MAX_TEXTURE_SIDE {
        return size;
    }
    size.map(|side| (i64::from(side) * i64::from(MAX_TEXTURE_SIDE) / i64::from(longest)) as i32)
}

/// `FUN_1401b5910(settings, out)`: writes the internal render size to `out`
/// and returns `out`.
type RenderSizeFn = unsafe extern "system" fn(usize, *mut [i32; 2]) -> *mut [i32; 2];

static RENDER_SIZE: OnceLock<RenderSizeFn> = OnceLock::new();

/// Runs the game's render-size computation, then caps its result.
unsafe extern "system" fn render_size(settings: usize, out: *mut [i32; 2]) -> *mut [i32; 2] {
    let out = unsafe { RENDER_SIZE.get().unwrap()(settings, out) };
    let size = unsafe { *out };
    let capped = cap_to_texture_limit(size);
    if capped != size {
        log_warn(&format!(
            "resolution (render size cap): {}x{} exceeds {MAX_TEXTURE_SIDE} per side, rendering at {}x{}",
            size[0], size[1], capped[0], capped[1]
        ));
        unsafe { *out = capped };
    }
    out
}

/// Caps the internal 3D render size at 16384 pixels per side, keeping its
/// aspect.
///
/// # How it was found
///
/// `FUN_1401b5910` computes the internal render size: the settings block's
/// width and height (+0x8/+0xc) times the RenderRes factor (+0x14: 0.5, 1,
/// 1.5 or 2), then the 16:9 clamp. It has no upper bound. Its callers are the
/// graphics init `FUN_140023350` (which stores the result in
/// `DAT_14068d03c`/`DAT_14068e0e0`, the size of the scene render targets),
/// `FUN_1401c3df0` and `FUN_1401c3f60`, all during startup. Its entry:
///
/// ```text
/// MOV   RAX,[RCX+0x8]         ; width and height     <- detour
/// MOV   R8,RDX                ; out
/// MOVSD XMM1,[1.0]
/// MOV   [RDX],RAX
/// MOV   EDX,[RCX+0x14]        ; RenderRes
/// TEST  EDX,EDX
/// ```
///
/// The device is created at feature level 11_0 only (`D3D11CreateDevice` at
/// 0x1400236a2 with one level, 0xb000), whose textures are at most 16384 per
/// side, so a 10240x2880 output at RenderRes 2.0 asks for 20480x5760 render
/// targets that `CreateTexture2D` rejects.
///
/// # Why it works
///
/// The detour runs the original, then scales both sides by
/// 16384 / (longest side) in integer arithmetic: the longest side becomes
/// exactly 16384 and the aspect holds to within one pixel, so the camera
/// aspect still matches. Sizes up to 16384 per side are returned unchanged.
/// It applies at every aspect ratio: at 16:9 and narrower the clamp lowers
/// only the height, so any output wider than 8192 pixels at RenderRes 2.0
/// exceeds the limit, and above 16:9 [`crate::fixes::scene::unclamp_render_size`]
/// keeps both sides.
pub fn cap_render_size(module: &ModuleInfo) -> bool {
    const RENDER_SIZE_SIG: &str = "48 8B 41 08    4C 8B C2    F2 0F 10 0D ?? ?? ?? ??    48 89 02    8B 51 14    85 D2";

    let tag = "resolution (render size cap)";
    let Some(entry) = find(module, &SignatureHook { tag, signature: RENDER_SIZE_SIG, offset: 0 }) else {
        return false;
    };
    let Some(original) = detour_at(module, tag, entry, render_size as *const u8) else {
        return false;
    };
    let _ = RENDER_SIZE.set(unsafe { std::mem::transmute::<usize, RenderSizeFn>(original) });
    true
}

/// The top-left corner that centres a `size` window on a `screen`-sized
/// primary monitor, as the settings loader computes it, but never negative.
fn centered(screen: (i32, i32), size: (i32, i32)) -> (i32, i32) {
    (((screen.0 - size.0) / 2).max(0), ((screen.1 - size.1) / 2).max(0))
}

/// The settings block's window modes (+0x10).
const WINDOWED: u8 = 0;
const BORDERLESS: u8 = 2;

/// The mode and position for a window that nobody has placed: one at `at`,
/// where the settings loader centres its own 1280x720. Borderless if the
/// window with its frame, `framed`, is over `limit`, the largest Windows
/// allows, else centred for its own `size`. None for a window placed anywhere
/// else.
fn unplaced(at: (i32, i32), screen: (i32, i32), size: (i32, i32), framed: (i32, i32), limit: (i32, i32)) -> Option<(u8, (i32, i32))> {
    if at != ((screen.0 - 1280) / 2, (screen.1 - 720) / 2) {
        None
    } else if framed.0 > limit.0 || framed.1 > limit.1 {
        Some((BORDERLESS, at))
    } else {
        Some((WINDOWED, centered(screen, size)))
    }
}

/// Moves a saved window position that lies on no monitor to the centre of
/// the primary monitor, and opens a window that nobody has placed centred for
/// its real size, or borderless if it does not fit the screen.
///
/// # How it was found
///
/// The settings loader `FUN_1401afbb0` first sets a default position that
/// centres its default 1280x720 window on the primary monitor,
/// `(GetSystemMetrics(SM_CXSCREEN) - w) / 2` and the same for y, then
/// overwrites it with `WindowPosX`/`WindowPosY` from settings.ini at
/// PC-system +0xd8/+0xdc, without a range check. The window
/// is created at `CW_USEDEFAULT` and placed once, at startup, by
/// `FUN_14002ade0`, which reads the settings block (PC-system +0xd8:
/// position at +0x0/+0x4, size at +0x8/+0xc, mode at +0x10) and passes it to
/// the display-mode apply `FUN_1401b2d60`:
///
/// ```text
/// CALL  <settings block getter>
/// MOV   RBX,RAX               ; RBX = settings block
/// CALL  <PC-system getter>
///                             <- hook
/// MOV   ECX,[RBX+0x4]         ; y
/// MOVZX EDX,byte ptr [RBX+0x10] ; mode
/// MOV   R9D,[RBX+0xc]         ; h
/// MOV   R8D,[RBX+0x8]         ; w
/// ...
/// MOV   ECX,[RBX]             ; x
/// CALL  FUN_1401b2d60
/// ```
///
/// In windowed mode `FUN_1401b2d60` hands x and y to `SetWindowPos`
/// unchanged, except that it replaces a negative coordinate with the
/// window's current one (PC-system +0x3c/+0x40, from `GetWindowRect`),
/// which at startup is the creation position. A position saved on a monitor
/// that is no longer connected therefore opens the window where it cannot
/// be seen.
///
/// The loader's defaults are mode 0 (windowed), 1280x720 and the position
/// centred for that size. [`force_resolution`] replaces only the size, so
/// with no settings.ini a window as large as the monitor opens with its
/// corner near the middle, at 1080,360 on 3440x1440. `FUN_1401b2d60` frames
/// it with `AdjustWindowRect` (style 0x80cf0000), and Windows shrinks a
/// framed window over `SM_CXMAXTRACK` x `SM_CYMAXTRACK`. The title screen
/// (`FUN_140359bd0` case 6, through `FUN_1401b37f0`) then takes the shrunken
/// client size as the output size.
///
/// # Why it works
///
/// Before the block is read, the hook asks `MonitorFromRect` with
/// `MONITOR_DEFAULTTONULL` whether the window rect (saved position, client
/// size) touches any monitor. If none, it writes into the block the
/// position the loader's centring formula gives for the window's size,
/// raised to 0 when the window is larger than the screen, since a negative
/// coordinate would keep the creation position. A windowed position that is
/// exactly the loader's default for 1280x720 was chosen by nobody: there
/// the hook writes the position centred for the real size, or mode 2 if the
/// framed window is over the limit, which gives a borderless window over the
/// whole monitor. Any other position on a monitor is left alone. The write
/// lasts for this start only: on exit
/// `FUN_1401b31d0` saves the window's real position from `GetWindowRect`.
/// The size at +0x8/+0xc is already the one [`force_resolution`] forces:
/// the graphics init it hooks runs earlier in startup. Exclusive and
/// borderless modes ignore the position. It applies at every aspect ratio,
/// as the position does not depend on it.
pub fn restore_window_position(module: &ModuleInfo) -> bool {
    const BLOCK_READS_SIG: &str = "8B 4B 04    0F B6 53 10    44 8B 4B 0C    44 8B 43 08";

    let sig = SignatureHook { tag: "resolution (window position)", signature: BLOCK_READS_SIG, offset: 0 };
    inject_hook(module, &sig, |ctx| {
        let block = ctx.rbx as usize;
        let [x, y, w, h] = unsafe { read::<[i32; 4]>(block) };
        let screen = unsafe { (GetSystemMetrics(SM_CXSCREEN), GetSystemMetrics(SM_CYSCREEN)) };
        if unsafe { read::<u8>(block + 0x10) } == WINDOWED {
            let mut frame = RECT { left: 0, top: 0, right: w, bottom: h };
            let _ = unsafe { AdjustWindowRect(&mut frame, WINDOW_STYLE(0x80cf0000), false) };
            let framed = (frame.right - frame.left, frame.bottom - frame.top);
            let limit = unsafe { (GetSystemMetrics(SM_CXMAXTRACK), GetSystemMetrics(SM_CYMAXTRACK)) };
            match unplaced((x, y), screen, (w, h), framed, limit) {
                Some((BORDERLESS, _)) => {
                    unsafe { write(block + 0x10, BORDERLESS) };
                    log(&format!("resolution (window position): a {w}x{h} window does not fit the screen, starting borderless"));
                    return;
                }
                Some((_, (cx, cy))) if (cx, cy) != (x, y) => {
                    unsafe { write(block, [cx, cy]) };
                    log(&format!("resolution (window position): opening the {w}x{h} window at {cx},{cy}"));
                    return;
                }
                _ => {}
            }
        }
        let rect = RECT { left: x, top: y, right: x.saturating_add(w), bottom: y.saturating_add(h) };
        if !unsafe { MonitorFromRect(&rect, MONITOR_DEFAULTTONULL) }.is_invalid() {
            return;
        }
        let (cx, cy) = centered(screen, (w, h));
        unsafe { write(block, [cx, cy]) };
        log_warn(&format!("resolution (window position): {x},{y} is on no monitor, opening the window at {cx},{cy}"));
    })
}
