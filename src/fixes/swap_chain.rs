//! A flip-model swap chain, with tearing allowed while VSync is off in a
//! window.

use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock, PoisonError};

use grapnel::{Context, InlineHook};
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::Win32::Graphics::Dxgi::{
    DXGI_FEATURE_PRESENT_ALLOW_TEARING, DXGI_PRESENT, DXGI_PRESENT_ALLOW_TEARING, DXGI_SWAP_CHAIN_DESC,
    DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING, DXGI_SWAP_EFFECT_FLIP_DISCARD, IDXGIFactory, IDXGIFactory5, IDXGISwapChain,
};
use windows::core::{BOOL, HRESULT, Interface};

use crate::utils::{ModuleInfo, SignatureHook, find, hook_at, log, log_error, log_warn, read, write};

const BUFFERS: u32 = 3;
const DESC_SIZE: usize = size_of::<DXGI_SWAP_CHAIN_DESC>();
const ALLOW_TEARING: u32 = DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING.0 as u32;
/// `IDXGISwapChain::Present` in the swap chain's vtable.
const PRESENT_SLOT: usize = 8;

type PresentFn = unsafe extern "system" fn(*mut c_void, u32, DXGI_PRESENT) -> HRESULT;

/// The creation call's arguments and the game's own description, from the
/// hook before the call to the one after it.
struct Creation {
    factory: usize,
    device: usize,
    desc: usize,
    out: usize,
    original: [u8; DESC_SIZE],
}

static CREATION: Mutex<Option<Creation>> = Mutex::new(None);
/// Flags the swap chain was created with that `ResizeBuffers` must repeat.
static RESIZE_FLAGS: AtomicU32 = AtomicU32::new(0);
/// The game's swap chain, once created with tearing allowed.
static CHAIN: AtomicUsize = AtomicUsize::new(0);
static PRESENT: OnceLock<PresentFn> = OnceLock::new();

fn tearing_supported(factory: &IDXGIFactory) -> bool {
    let mut allow = BOOL::default();
    let checked = factory.cast::<IDXGIFactory5>().is_ok_and(|factory| {
        let (data, size) = (&mut allow as *mut BOOL as *mut c_void, size_of::<BOOL>() as u32);
        unsafe { factory.CheckFeatureSupport(DXGI_FEATURE_PRESENT_ALLOW_TEARING, data, size) }.is_ok()
    });
    checked && allow.as_bool()
}

/// Before `IDXGIFactory::CreateSwapChain` (RCX factory, RDX device, R8
/// description, R9 out): asks for a flip-model chain.
fn before_create(ctx: &mut Context) {
    let desc_at = ctx.r8 as usize;
    let original = unsafe { read::<[u8; DESC_SIZE]>(desc_at) };
    let raw = ctx.rcx as *mut c_void;
    let tearing = unsafe { IDXGIFactory::from_raw_borrowed(&raw) }.is_some_and(tearing_supported);
    let mut desc = unsafe { read::<DXGI_SWAP_CHAIN_DESC>(desc_at) };
    desc.BufferCount = BUFFERS;
    desc.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
    desc.SampleDesc = DXGI_SAMPLE_DESC { Count: 1, Quality: 0 };
    if tearing {
        desc.Flags |= ALLOW_TEARING;
    }
    unsafe { write(desc_at, desc) };
    *CREATION.lock().unwrap_or_else(PoisonError::into_inner) = Some(Creation {
        factory: ctx.rcx as usize,
        device: ctx.rdx as usize,
        desc: desc_at,
        out: ctx.r9 as usize,
        original,
    });
}

/// After the call (EAX = its result): on failure, the game's own chain; on
/// success with tearing, the Present detour.
fn after_create(ctx: &mut Context) {
    let Some(creation) = CREATION.lock().unwrap_or_else(PoisonError::into_inner).take() else {
        return;
    };
    let hr = HRESULT(ctx.rax as i32);
    if hr.is_err() {
        unsafe { write(creation.desc, creation.original) };
        let raw = creation.factory as *mut c_void;
        let retry = unsafe { IDXGIFactory::from_raw_borrowed(&raw) }.map_or(hr, |factory| unsafe {
            (Interface::vtable(factory).CreateSwapChain)(
                factory.as_raw(),
                creation.device as *mut c_void,
                creation.desc as *const DXGI_SWAP_CHAIN_DESC,
                creation.out as *mut *mut c_void,
            )
        });
        log_warn(&format!(
            "swap chain: flip model refused ({:#010x}); the game's own swap chain: {:#010x}",
            hr.0 as u32, retry.0 as u32
        ));
        ctx.rax = u64::from(retry.0 as u32);
        return;
    }
    let desc = unsafe { read::<DXGI_SWAP_CHAIN_DESC>(creation.desc) };
    let tearing = desc.Flags & ALLOW_TEARING != 0;
    log(&format!(
        "swap chain: flip model, {} buffers, tearing {}",
        desc.BufferCount,
        if tearing { "allowed while VSync is off in a window" } else { "not supported" }
    ));
    if !tearing {
        return;
    }
    RESIZE_FLAGS.store(ALLOW_TEARING, Relaxed);
    let chain = unsafe { read::<usize>(creation.out) };
    let present_at = unsafe { read::<usize>(read::<usize>(chain) + PRESENT_SLOT * 8) };
    match InlineHook::install(present_at as *mut u8, present as *const u8) {
        Ok(hook) => {
            let _ = PRESENT.set(unsafe { std::mem::transmute::<usize, PresentFn>(hook.original::<usize>()) });
            CHAIN.store(chain, Relaxed);
            log(&format!("swap chain : Detoured IDXGISwapChain::Present @ {present_at:#x}"));
        }
        Err(e) => log_error(&format!("swap chain : Failed to detour IDXGISwapChain::Present @ {present_at:#x}: {e}")),
    }
}

/// Whether the swap chain is not in exclusive fullscreen.
fn windowed(chain: *mut c_void) -> bool {
    let mut fullscreen = BOOL::default();
    unsafe { IDXGISwapChain::from_raw_borrowed(&chain) }
        .is_some_and(|chain| unsafe { chain.GetFullscreenState(Some(&mut fullscreen), None) }.is_ok())
        && !fullscreen.as_bool()
}

/// `IDXGISwapChain::Present`: the game's chain, with VSync off in a window,
/// may tear.
unsafe extern "system" fn present(chain: *mut c_void, sync: u32, flags: DXGI_PRESENT) -> HRESULT {
    let flags = if sync == 0 && chain as usize == CHAIN.load(Relaxed) && windowed(chain) {
        DXGI_PRESENT(flags.0 | DXGI_PRESENT_ALLOW_TEARING.0)
    } else {
        flags
    };
    #[cfg(feature = "autotest")]
    super::autotest::present(chain);
    let original = *PRESENT.get().expect("swap chain: Present detour called before its install finished");
    unsafe { original(chain, sync, flags) }
}

/// Before `ResizeBuffers` (EDX count, [RSP+0x28] flags): keeps the count and
/// the creation flags.
fn at_resize(ctx: &mut Context) {
    ctx.rdx = 0;
    let flags = ctx.rsp as usize + 0x28;
    unsafe { write(flags, read::<u32>(flags) | RESIZE_FLAGS.load(Relaxed)) };
}

/// Creates the swap chain in the flip model, `DXGI_SWAP_EFFECT_FLIP_DISCARD`
/// with 3 buffers, with `DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING` when the system
/// supports it, so a borderless window is presented without DWM's extra
/// copy and can use independent flip and variable refresh. With VSync off in
/// a window, Present allows tearing. If the flip model is refused, the game's
/// own swap chain is created instead.
///
/// # How it was found
///
/// `FUN_1400156d0`, called once from the graphics init `FUN_140023350`,
/// fills a `DXGI_SWAP_CHAIN_DESC` at RBP-0x19 and creates the chain into
/// R+0x1ce8 (RDI):
///
/// ```text
/// 0x1400157c7  MOV  qword [RBP+0x0f],2     ; BufferCount 2
/// 0x1400157f3  MOV  qword [RBP-0x09],0x1c  ; R8G8B8A8_UNORM
/// 0x1400157ff  MOV  [RBP+0x03],ESI         ; samples: 1 (the MSAA check
///                                          ;   in FUN_140023350 starts at 1)
/// 0x140015802  MOV  [RBP+0x0b],0x20        ; RENDER_TARGET_OUTPUT
/// 0x14001580d  MOV  [RBP+0x23],R15D        ; SwapEffect 0, DISCARD
/// 0x140015811  MOV  RAX,[RCX]              <- before
/// 0x140015814  CALL [RAX+0x50]             ; CreateSwapChain(device, desc, out)
/// 0x140015817  TEST EAX,EAX / JNS          <- after
/// ```
///
/// Flags are 0 and Windowed is 1: R+0x64484, which would change both, is
/// never written. The only other users of the chain and its back-buffer view
/// R+0x1cf0 are:
///
/// - the Present op (0x26 in `FUN_1400180c0`): `GetResource` on that view,
///   `CopySubresourceRegion` of the game's screen texture `R+0x1d10[i]` into
///   it, then `Present(VSync != 0, 0)` at 0x140018864, on the main thread and
///   on the loading thread;
/// - `FUN_14002a820`, the resize: `ResizeTarget`, release of the view,
///   `ResizeBuffers` at 0x14002aa53 (EDX = ESI = 2, flags
///   `ALLOW_MODE_SWITCH` at [RSP+0x28]; ESI is reused afterwards as a loop
///   count), `SetFullscreenState(mode == 1)`, `GetBuffer(0)` and a new view.
///
/// The view is never bound for drawing: the scene, the HUD and the screen
/// captures draw into R+0x1d00 (textures with the back buffer's format and
/// the window's size), so the copy is the back buffer's only use.
///
/// Both signatures match once in `.text`, and no branch lands inside the
/// bytes a hook replaces.
///
/// # Why it works
///
/// - Creation: the hook before the call changes the description in place:
///   3 buffers, `FLIP_DISCARD`, one sample, and `ALLOW_TEARING` when
///   `IDXGIFactory5::CheckFeatureSupport` reports it. The flip model accepts
///   R8G8B8A8_UNORM and a copy into buffer 0, which D3D11 keeps pointing at
///   the current back buffer, and every frame copies a whole image, so
///   `FLIP_DISCARD`'s undefined contents after Present are never shown. If
///   the call fails (no flip model before Windows 10), the hook after it puts
///   the game's description back and calls `CreateSwapChain` again, and the
///   game carries on with that result.
/// - Resize: EDX = 0 keeps the buffer count the chain was created with, and
///   the creation's `ALLOW_TEARING` is added to the flags, as
///   `ResizeBuffers` requires.
/// - Present: with tearing allowed, the function in the chain's Present slot
///   is detoured. For the game's chain, with sync interval 0 and
///   `GetFullscreenState` reporting a window, it adds
///   `DXGI_PRESENT_ALLOW_TEARING`, which exclusive fullscreen forbids. Other
///   chains and VSync on pass through unchanged.
pub fn use_flip_model(module: &ModuleInfo) -> bool {
    const CREATE_SIG: &str = "C7 45 0B 20 00 00 00    4C 89 75 17    44 89 7D 23    48 8B 01    FF 50 50    \
         85 C0 79 16";
    const RESIZE_SIG: &str = "4C 8B 50 68    BE 02 00 00 00    89 74 24 28    8B 45 50    89 44 24 20    45 8B CC    \
         45 8B C5    8B D6    48 8B CB    41 FF D2";
    const BEFORE_CREATE: usize = 0xf;
    const AFTER_CREATE: usize = 0x15;
    const AT_RESIZE: usize = 0x1f;

    let tag = "swap chain";
    let site = |signature| find(module, &SignatureHook { tag, signature, offset: 0 });
    let (Some(create), Some(resize)) = (site(CREATE_SIG), site(RESIZE_SIG)) else {
        return false;
    };
    // The resize and the after-call hook go in first, so a failure leaves the description alone.
    hook_at(module, tag, resize + AT_RESIZE, at_resize)
        && hook_at(module, tag, create + AFTER_CREATE, after_create)
        && hook_at(module, tag, create + BEFORE_CREATE, before_create)
}
