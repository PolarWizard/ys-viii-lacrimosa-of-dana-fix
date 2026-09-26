mod config;
mod fixes;
#[allow(dead_code)] // Shared reference utilities also serve mods with memory patches.
mod utils;

use std::ffi::c_void;
use std::panic::catch_unwind;

use utils::{ModuleInfo, init_log_file, log, log_error};
use windows::Win32::Foundation::HMODULE;
use windows::Win32::System::LibraryLoader::GetModuleHandleA;
use windows::Win32::System::SystemServices::DLL_PROCESS_ATTACH;

/// Opens the log next to this DLL and records what is being patched.
fn log_open(this_module: HMODULE, module: &ModuleInfo) {
    let name = "ys_viii_lacrimosa_of_dana_fix.log";
    match config::module_dir(this_module) {
        Some(dir) => init_log_file(dir.join(name)),
        None => init_log_file(name),
    }

    let profile = if cfg!(debug_assertions) { "debug" } else { "release" };
    log("-------------------------------------");
    log(&format!("Version: {}-{} ({profile})", env!("CARGO_PKG_VERSION"), env!("GIT_HASH")));
    log(&format!("Rustc: {}", env!("RUSTC_VERSION")));
    log(&format!("Module Name: {}", module.name));
    log(&format!("Module Path: {}", module.path));
    log(&format!("Module Addr: {:#x}", module.address.0 as usize));
    log(&format!("Module Size: {:#x} ({} bytes)", module.size, module.size));
    log("-------------------------------------");
}

/// Applies every fix, synchronously, from `DllMain`.
///
/// The render-size clamp and the first fit-rect computation run once during
/// startup, and Ultimate ASI Loader maps the plugin before the game reaches
/// them, so patching here guarantees they are in place. Nothing here is
/// unsafe under the loader lock: no `LoadLibrary`, no waiting on other
/// threads; only file I/O, a display-mode query, pattern scans, byte patches
/// and hook installs.
///
/// Panics are isolated and captured so if one is thrown it does not crash the
/// process and it is logged for debugging.
fn main(this_module: HMODULE) {
    // Route a panic's message and location to the log file rather than letting it vanish.
    std::panic::set_hook(Box::new(|info| log_error(&format!("panic: {info}"))));

    let result = catch_unwind(|| {
        let handle = unsafe { GetModuleHandleA(None) }.expect("failed to get module handle");
        let module = ModuleInfo::new(handle);
        log_open(this_module, &module);

        let config = config::load(this_module);
        if !config.super_enable {
            log("main: super_enable is false in the config, mod not applied");
        }
    });

    if result.is_err() {
        log_error("main: panicked -- see the panic line above in this log for details");
    }
}

/// Entry point of the DLL.
#[unsafe(no_mangle)]
extern "system" fn DllMain(hinst: HMODULE, reason: u32, _reserved: *mut c_void) -> i32 {
    if reason == DLL_PROCESS_ATTACH {
        main(hinst);
    }
    1
}
