//! User-facing settings, loaded once from a TOML file next to this DLL.

use std::fs;
use std::path::PathBuf;

use serde::Deserialize;
use windows::Win32::Foundation::HMODULE;
use windows::Win32::Graphics::Gdi::{DEVMODEW, ENUM_CURRENT_SETTINGS, EnumDisplaySettingsW};
use windows::core::PCWSTR;

use crate::utils::{log, log_error, log_warn, module_path};

const FILE_NAME: &str = "ys_viii_lacrimosa_of_dana_fix.toml";

#[derive(Deserialize, Debug)]
#[serde(default)]
pub struct Config {
    pub super_enable: bool,
    pub resolution: ResolutionConfig,
    pub field_of_view: FieldOfViewConfig,
    pub hud: HudConfig,
    pub decoupled_rendering: DecoupledRenderingConfig,
    pub run_in_background: RunInBackgroundConfig,
    pub quick_start: QuickStartConfig,
    pub fast_loading: FastLoadingConfig,
    pub reactive_grass: ReactiveGrassConfig,
    pub ray_tracing: RayTracingConfig,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            super_enable: true,
            resolution: ResolutionConfig::default(),
            field_of_view: FieldOfViewConfig::default(),
            hud: HudConfig::default(),
            decoupled_rendering: DecoupledRenderingConfig::default(),
            run_in_background: RunInBackgroundConfig::default(),
            quick_start: QuickStartConfig::default(),
            fast_loading: FastLoadingConfig::default(),
            reactive_grass: ReactiveGrassConfig::default(),
            ray_tracing: RayTracingConfig::default(),
        }
    }
}

#[derive(Deserialize, Default, Debug)]
#[serde(default)]
pub struct ResolutionConfig {
    /// The output size the game is forced to render at
    /// ([`crate::fixes::resolution::force_resolution`]); 0 in either
    /// auto-detects the primary display's current mode.
    pub width: u32,
    pub height: u32,
}

#[derive(Deserialize, Debug)]
#[serde(default)]
pub struct FieldOfViewConfig {
    /// Degrees across at 16:9 while the camera follows the player
    /// ([`crate::fixes::scene::set_field_of_view`]); 75 is the game's own
    /// view, and nothing is hooked then.
    pub degrees: f32,
}

impl Default for FieldOfViewConfig {
    fn default() -> Self {
        Self { degrees: 75.0 }
    }
}

#[derive(Deserialize, Debug)]
#[serde(default)]
pub struct HudConfig {
    /// Keeps the HUD, menus and dialogue in a centered 16:9 region
    /// ([`crate::fixes::hud::fix_hud_viewport`]). When false they are
    /// stretched across the screen ([`crate::fixes::hud::fill_fit_rect`]).
    ///
    /// No 21:9/32:9 presets: all 2D is laid out on a fixed 1920x1080 canvas
    /// mapped onto the active viewport, so a region wider than 16:9 stretches
    /// it rather than moving its elements apart.
    pub enable: bool,
}

impl Default for HudConfig {
    fn default() -> Self {
        Self { enable: true }
    }
}

#[derive(Deserialize, Debug)]
#[serde(default)]
pub struct DecoupledRenderingConfig {
    /// Draws frames past 60 a second while the game runs in fixed 60 Hz
    /// steps ([`crate::fixes::fixed_step::install`]); off, the game's own
    /// loop runs as it does without the fix.
    pub enable: bool,
    /// The most frames drawn a second; 0 is uncapped, and 1 to 14 count as
    /// 15, the lowest cap at which the game keeps full speed.
    pub cap: u32,
}

impl Default for DecoupledRenderingConfig {
    fn default() -> Self {
        Self { enable: true, cap: 0 }
    }
}

#[derive(Deserialize, Debug)]
#[serde(default)]
pub struct RunInBackgroundConfig {
    /// Keeps the game running and audible while its window is in the
    /// background ([`crate::fixes::window::keep_running_unfocused`]).
    pub enable: bool,
}

impl Default for RunInBackgroundConfig {
    fn default() -> Self {
        Self { enable: true }
    }
}

#[derive(Deserialize, Default, Debug)]
#[serde(default)]
pub struct QuickStartConfig {
    /// Skips the DLC check's screen, the logos and the title menu at launch
    /// and loads the autosave ([`crate::fixes::quickboot::install`]).
    pub enable: bool,
}

#[derive(Deserialize, Debug)]
#[serde(default)]
pub struct FastLoadingConfig {
    /// Loading screens show no tip ([`crate::fixes::loading::skip_tips`]) and
    /// end with the load ([`crate::fixes::loading::drop_minimum_time`]).
    pub enable: bool,
}

impl Default for FastLoadingConfig {
    fn default() -> Self {
        Self { enable: true }
    }
}

#[derive(Deserialize, Debug)]
#[serde(default)]
pub struct ReactiveGrassConfig {
    /// Grass, plants and leaves bend away from characters, landings and attacks
    /// ([`crate::fixes::grass_sway::react`]).
    pub enable: bool,
}

impl Default for ReactiveGrassConfig {
    fn default() -> Self {
        Self { enable: true }
    }
}

/// Effects traced on DXVK's Vulkan device ([`crate::fixes::rt::enable`]);
/// without DXVK or a GPU with ray queries nothing changes.
#[derive(Deserialize, Debug)]
#[serde(default)]
pub struct RayTracingConfig {
    /// Traced sun shadows in place of the game's shadow map on the static
    /// scenery the traced scene holds and on the characters the shadow pass
    /// draws; instanced, two-sided, see-through and cut-out draws keep the
    /// shadow map.
    pub sun_shadows: bool,
    /// Traced reflections of the scene on water.
    pub water_reflections: bool,
    /// Traced shadows for the game's point lights, which cast none in the
    /// game, on the map's lit surfaces, foliage and, with the game's shadow
    /// casters on, characters.
    pub point_light_shadows: bool,
}

impl Default for RayTracingConfig {
    fn default() -> Self {
        Self { sun_shadows: true, water_reflections: true, point_light_shadows: true }
    }
}

/// Reads `ys_viii_lacrimosa_of_dana_fix.toml` from the same directory as
/// `this_module`, then logs whichever config ends up in effect, regardless of
/// which path below produced it. That includes the disabled-mod case:
/// otherwise, disabling the mod would be the one path that never shows what
/// the file actually contained.
pub fn load(this_module: HMODULE) -> Config {
    let config = load_inner(this_module);
    log(&format!("config: {config:?}"));
    config
}

/// `this_module` must be *this DLL's own* handle (`DllMain`'s first
/// parameter), not the game's. A relative filename would depend on the
/// process's current working directory -- for a launched game, that's its
/// install root, not the `scripts` folder this DLL and its config actually
/// live in.
///
/// Falls back to defaults on any error -- a missing or malformed config should
/// degrade gracefully, not stop every fix in the mod from applying.
fn load_inner(this_module: HMODULE) -> Config {
    let Some(dir) = module_dir(this_module) else {
        log_warn("config: could not resolve this DLL's own directory, using defaults");
        return Config::default();
    };
    let path = dir.join(FILE_NAME);

    let text = match fs::read_to_string(&path) {
        Ok(text) => text,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            log(&format!("config: {} not found, using defaults", path.display()));
            return Config::default();
        }
        Err(e) => {
            log_warn(&format!("config: could not read {} ({e}), using defaults", path.display()));
            return Config::default();
        }
    };

    match toml::from_str(&text) {
        Ok(config) => {
            log(&format!("config: loaded {}", path.display()));
            config
        }
        Err(e) => {
            log_warn(&format!("config: {} failed to parse ({e}), using defaults", path.display()));
            Config::default()
        }
    }
}

/// The directory holding `module`'s file.
pub fn module_dir(module: HMODULE) -> Option<PathBuf> {
    PathBuf::from(module_path(module)?).parent().map(|p| p.to_path_buf())
}

/// The output resolution: the configured one, or the primary display's
/// current mode when either dimension is 0.
pub fn resolve_resolution(config: &Config) -> Option<(u32, u32)> {
    if config.resolution.width != 0 && config.resolution.height != 0 {
        log(&format!(
            "config: using configured resolution {}x{}",
            config.resolution.width, config.resolution.height
        ));
        return Some((config.resolution.width, config.resolution.height));
    }

    let mut mode = DEVMODEW { dmSize: size_of::<DEVMODEW>() as u16, ..Default::default() };
    let ok = unsafe { EnumDisplaySettingsW(PCWSTR::null(), ENUM_CURRENT_SETTINGS, &mut mode) }.as_bool();
    if !ok || mode.dmPelsWidth == 0 || mode.dmPelsHeight == 0 {
        log_error("config: could not read the primary display's current mode, and no resolution is configured");
        return None;
    }
    log(&format!(
        "config: auto-detected resolution {}x{} from the primary display",
        mode.dmPelsWidth, mode.dmPelsHeight
    ));
    Some((mode.dmPelsWidth, mode.dmPelsHeight))
}
