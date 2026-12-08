//! The graphics adapter.

use std::ffi::c_void;
use std::sync::OnceLock;

use windows::Win32::Graphics::Dxgi::{
    CreateDXGIFactory1, DXGI_ADAPTER_FLAG_SOFTWARE, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IDXGIAdapter1, IDXGIFactory6,
};
use windows::core::{HRESULT, Interface};

use crate::utils::{ModuleInfo, find_import, log, log_warn, read, write_code};

/// `D3D11CreateDevice`, with every pointer argument passed through untyped.
type CreateDeviceFn = unsafe extern "system" fn(
    *mut c_void,
    i32,
    *mut c_void,
    u32,
    *const c_void,
    u32,
    u32,
    *mut c_void,
    *mut c_void,
    *mut c_void,
) -> HRESULT;

static CREATE_DEVICE: OnceLock<CreateDeviceFn> = OnceLock::new();

/// `D3D_DRIVER_TYPE_UNKNOWN`, required with an explicit adapter.
const DRIVER_TYPE_UNKNOWN: i32 = 0;

/// The first adapter in high-performance order and its name, or why there is
/// none.
fn high_performance_adapter() -> Result<(IDXGIAdapter1, String), String> {
    let factory: IDXGIFactory6 = unsafe { CreateDXGIFactory1() }.map_err(|e| format!("no IDXGIFactory6: {e}"))?;
    let adapter: IDXGIAdapter1 = unsafe { factory.EnumAdapterByGpuPreference(0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE) }
        .map_err(|e| format!("no adapter: {e}"))?;
    let desc = unsafe { adapter.GetDesc1() }.map_err(|e| format!("no adapter description: {e}"))?;
    let len = desc.Description.iter().position(|&c| c == 0).unwrap_or(desc.Description.len());
    let name = format!(
        "{} ({} MB dedicated)",
        String::from_utf16_lossy(&desc.Description[..len]),
        desc.DedicatedVideoMemory >> 20
    );
    if desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0 {
        return Err(format!("{name} is a software adapter"));
    }
    Ok((adapter, name))
}

/// Creates the device on the high-performance adapter when the caller names
/// none, else, or if that fails, makes the call unchanged.
#[allow(clippy::too_many_arguments)]
unsafe extern "system" fn create_device(
    adapter: *mut c_void,
    driver_type: i32,
    software: *mut c_void,
    flags: u32,
    levels: *const c_void,
    num_levels: u32,
    sdk: u32,
    device: *mut c_void,
    level: *mut c_void,
    context: *mut c_void,
) -> HRESULT {
    let original = CREATE_DEVICE.get().unwrap();
    if adapter.is_null() {
        match high_performance_adapter() {
            Ok((gpu, name)) => {
                let hr = unsafe {
                    original(gpu.as_raw(), DRIVER_TYPE_UNKNOWN, software, flags, levels, num_levels, sdk, device, level, context)
                };
                if hr.is_ok() {
                    log(&format!("display (GPU): created the device on {name}"));
                    return hr;
                }
                log_warn(&format!("display (GPU): {name} failed ({:#010x}), using the default adapter", hr.0 as u32));
            }
            Err(why) => log_warn(&format!("display (GPU): {why}, using the default adapter")),
        }
    }
    unsafe { original(adapter, driver_type, software, flags, levels, num_levels, sdk, device, level, context) }
}

/// Creates the D3D11 device on the high-performance GPU, so a laptop with
/// integrated and dedicated graphics renders on the dedicated one.
///
/// # How it was found
///
/// The graphics init `FUN_140023350` creates the device once, through the
/// import thunk `FUN_1404cc88c` (`JMP [D3D11.DLL!D3D11CreateDevice]`):
///
/// ```text
/// MOV  dword ptr [RSP+0x28],0x1        ; one feature level
/// XOR  R9D,R9D                         ; Flags = 0
/// XOR  R8D,R8D                         ; Software = NULL
/// LEA  EDX,[R13+0x1]                   ; DriverType = HARDWARE
/// MOV  dword ptr [RBP+0x40190],0xb000  ; the level: 11_0
/// XOR  ECX,ECX                         ; pAdapter = NULL
/// ...
/// CALL FUN_1404cc88c                   ; at 0x1400236a2
/// ```
///
/// With no adapter, D3D11 takes the first adapter in DXGI's default order,
/// which on a hybrid laptop is the integrated GPU unless a driver profile or
/// the Windows graphics setting for the exe says otherwise. The exe has no
/// export table, so it exports neither `NvOptimusEnablement` nor
/// `AmdPowerXpressRequestHighPerformance`, and it never enumerates adapters
/// for the device. The swap chain follows the device: `FUN_1400156d0` takes
/// its factory from the device (`IDXGIDevice::GetAdapter`, then
/// `GetParent(IDXGIFactory)`).
///
/// # Why it works
///
/// The imported slot is redirected, so only the game's own call is affected.
/// When it passes no adapter, the hook asks an `IDXGIFactory6` for adapter 0
/// in `DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE` order and creates the device on
/// it, with `D3D_DRIVER_TYPE_UNKNOWN` as D3D11 requires for an explicit
/// adapter. With one GPU that is the same adapter the default order gives.
/// `FUN_14002a820` still reads the display-mode list from adapter 0 of its
/// own `CreateDXGIFactory` factory, as before. If there is no
/// `IDXGIFactory6` (Windows 10 before 1803), adapter 0 is a software
/// adapter, or creating the device on it fails, the hook makes the original
/// call unchanged. The log names the adapter it used.
pub fn prefer_high_performance_gpu(module: &ModuleInfo) -> bool {
    let tag = "display (GPU)";
    let Some(slot) = find_import(module, tag, "d3d11.dll", "D3D11CreateDevice") else {
        return false;
    };
    // The original must be in place before the slot sends calls to the hook.
    let _ = CREATE_DEVICE.set(unsafe { std::mem::transmute::<usize, CreateDeviceFn>(read::<usize>(slot)) });
    write_code(slot, &(create_device as CreateDeviceFn as usize).to_le_bytes());
    log(&format!("{tag} : Hooked import D3D11CreateDevice @ {}+{:x}", module.name, module.rva(slot)));
    true
}
