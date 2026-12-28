# Ys VIII: Lacrimosa of DANA Fix
![GitHub Downloads (all assets, all releases)](https://img.shields.io/github/downloads/PolarWizard/ys-viii-lacrimosa-of-dana-fix/total)

***This project is designed exclusively for Windows due to its reliance on Windows-specific APIs.***

## Fixes
### Ultrawide and HUD
- Removes the pillarboxing on screens wider than 16:9: the 3D fills the screen (Hor+)
- Constrains the HUD, menus and dialogue to a centered 16:9 region
- Places speech bubbles, damage numbers, enemy gauges and lock-on sights over their characters, in the side areas too
- Draws fades, dims, loading screens, the subtitle band, the camera-cut crossfade, the fishing speed lines and the scene behind the full-screen map across the whole screen
- Shows the area map across the whole screen and the world map up to 4.3:1, with their panels and buttons in the 16:9 region
- Fixes the journal's page turn showing the page squashed and repeated

### Graphics
- Renders at the resolution set in the config, capped at D3D11's 16384 pixels a side so a high render scale works on very wide screens
- Bends grass, flowers, bushes and low leaves away from characters, enemies included, as they walk through them, land in them or attack over them, and shakes the leaves of trees and palms close to an attack or a heavy landing; can be switched off in the config
- Lets grass cast shadows and draws the sun's shadows sharper
- Removes the round blob shadow under characters while the game draws their real shadows (Shadow Casters on)
- Runs the game's SSAO at the render resolution, up to 2160 pixels high, instead of a fixed 1920x1080
- Keeps characters, most enemies and party members drawn when the camera comes near them (some large monsters and bosses still fade while the camera is in or against their body), and a party member drawn when it stands between the camera and the leader

### Ray tracing
- Ray traces sun shadows, water reflections and point-light shadows through DXVK (included); each can be switched off in the config
- Sun shadows soften the farther their caster is and stay sharp where it touches; grass, bushes and leaves cast them through their cut-outs
- Characters receive the traced sun shadows too, from the scene and from each other, as they move in that frame
- The traced shadows and reflections of plants follow them as they bend
- Campfires, torches and lamps cast shadows of the map, its foliage and the characters; the game gives them none
- Water reflects the scenery and the sky; so does the sea beyond a zone's own water, except on maps that cover it with a sea of their own
- Reflections show the scenery that is off the screen too, in its own colours and light
- Needs a GPU whose Vulkan driver offers ray queries (`VK_KHR_ray_query` and `VK_KHR_ray_tracing_position_fetch`); on any other GPU that DXVK supports (Vulkan 1.4) the game draws its own; if the game does not start, delete `d3d11.dll` and `dxgi.dll`
- DXVK 3 can run slowly on Radeon RX 5000 and 6000 cards on Windows; if the game does, delete `d3d11.dll` and `dxgi.dll`. On integrated graphics, switch the ray tracing off in the config if the game is slow
- The traced sun shadows, and the point-light shadows on characters, need the game's shadow casters on (`ShadowCasters` above 0 in `settings.ini`)
- The traced shadows' images take about 280 MiB of video memory at 3840x2160 and 470 MiB at 7680x2160, and up to about 470 and 850 MiB while a fire, torch or lamp is near; `point_light_shadows = false` keeps them at the lower figures
- The water reflections take about 125 MiB of video memory and, once a far sea has been in view, about 70 MiB more at 3840x2160 and 145 MiB more at 7680x2160

### Frame rate and performance
- Runs the game logic on a fixed 60 Hz step at any frame rate, so combat, physics, menus and play time keep their speed above 60 FPS
- Blends the camera, characters, effects, weather, sword trails, the HUD and the maps between steps for smooth motion up to the display's refresh rate
- Draws the shadow map depth-only and the minimap only when the game updates, for higher frame rates in busy areas
- Reads the sun's occlusion queries a frame late instead of stalling every frame
- Uses a flip-model swap chain; with VSync off and no G-SYNC or FreeSync display this allows tearing
- Skips zero-filling the 3 GB heap at startup: about 2 GB less memory in use

### Input
- Ignores the keyboard, pads and mouse buttons while another window is in front
- Shows Xbox or PlayStation button prompts to match the connected controller
- Sends controller rumble at the strength the game asks for, and ignores a light trigger touch
- Gives the second co-op player's sticks the standard dead zone and nearly full range, and ignores that pad while another window is in front
- Picks a DirectInput gamepad over a wheel, flight stick or virtual joystick that Windows lists first
- Asks about empty controller slots once a second instead of on every read
- Keeps an action bound to a mouse button down while the button is held, as with a key
- Stops a button that was already held when a map change, load or save began from counting as pressed again afterwards
- Turns off the leftover debug keys F7, \ and Right Ctrl

### Gameplay and audio
- Fixes the original game's multi-hit lockout glitch, the Void State loading-zone glitch and an event queue overflow
- Makes fleeing monsters run straight away from the player, and lets the Earth Orb block the Savage Wristband's poison and the Bravery Bracelet's blindness
- Fixes the original game's button prompts vanishing too fast to follow on the first try at the Ancient Abyss, which made that fish impossible to catch until the second
- Resumes a voiced party chatter line where it stopped after a menu or a loading screen, instead of showing the rest of it in silence

### Window, startup and saves
- Keeps the game running and audible when its window loses focus
- Opens the window on the main monitor when its saved position is off-screen, and starts borderless when a window that was never moved does not fit the screen
- Uses the high-performance GPU on laptops
- Falls back to windowed mode instead of crashing, then and at every later start, when a switch to fullscreen or borderless fails
- Optionally skips the downloadable content check's screen, the logos and the title menu at launch and loads the autosave
- Keeps settings.ini beside the game's exe when a launcher or shortcut starts the game from another folder
- Saves options with every system save, so changes survive a crash
- Fixes the original game's crash a few seconds after launch
- Logs the engine's warnings and writes fuller crash dumps

## Download
- Get the zip from [Releases](https://github.com/PolarWizard/ys-viii-lacrimosa-of-dana-fix/releases/latest) and follow its `README.txt`

## Build and Install
Requires:
- [Git](https://git-scm.com/downloads/win)
- [Rust](https://www.rust-lang.org/tools/install) (cargo), with the Visual Studio C++ build tools its installer offers
- [Python 3](https://www.python.org/downloads/)

1. Clone:
```ps1
git clone https://github.com/PolarWizard/ys-viii-lacrimosa-of-dana-fix.git
cd ys-viii-lacrimosa-of-dana-fix
```
2. Install [Ultimate ASI Loader](https://github.com/ThirteenAG/Ultimate-ASI-Loader) into the game folder (only needed once):
```ps1
python scripts/loader.py "<path to 'Ys VIII Lacrimosa of Dana' folder>"
```
3. Install [DXVK](https://github.com/doitsujin/dxvk), which the ray tracing runs on, into the game folder (only needed once):
```ps1
python scripts/dxvk.py "<path to 'Ys VIII Lacrimosa of Dana' folder>"
```
4. Build and install the fix:
```ps1
python scripts/install.py "<path to 'Ys VIII Lacrimosa of Dana' folder>"
```
This builds a release DLL with `cargo` and copies it to `<game folder>/scripts/ys_viii_lacrimosa_of_dana_fix.asi`, along with a default config on first install. Pass `--debug` to build and install a debug build instead.

If you're using VS Code, the same steps are wired up as tasks in `.vscode/tasks.json` (`loader`, `dxvk`, `install`, `build and install`) -- edit the game folder path in there to match your install first.

## Configuration
- Edit `<game folder>/scripts/ys_viii_lacrimosa_of_dana_fix.toml`

## Screenshots
| Ultrawide |
| :---: |
| ![Ultrawide demo](images/ys-viii-lacrimosa-of-dana-fix-1.gif) |
| Fix disabled → Fix enabled |

| Sun shadows |
| :---: |
| ![Sun shadows demo](images/ys-viii-lacrimosa-of-dana-fix-2.gif) |
| The game's → Ray traced |

| Water reflections |
| :---: |
| ![Water reflections demo](images/ys-viii-lacrimosa-of-dana-fix-3.gif) |
| Off → Ray traced |

| Campfire shadows |
| :---: |
| ![Campfire shadows demo](images/ys-viii-lacrimosa-of-dana-fix-4.gif) |
| Off → Ray traced |

| Reactive grass |
| :---: |
| ![Reactive grass demo](images/ys-viii-lacrimosa-of-dana-fix-6.gif) |
| Grass and flowers bend as Adol runs and attacks |

| Castaway Village at night |
| :---: |
| ![Castaway Village at night in 32:9](images/ys-viii-lacrimosa-of-dana-fix-5.jpg) |
| 32:9 with the fix |

## License
Distributed under the MIT License. See [LICENSE](LICENSE) for more information. Third-party license text for every dependency can be generated with `python scripts/licenses.py`, which writes it out to `LICENSES`. The release's `LICENSES` also holds the licenses of DXVK (zlib), the libraries built into DXVK's DLLs (MIT, with a BSD-3-Clause part in winpthreads) and Ultimate ASI Loader (MIT, with MinHook under BSD-2-Clause and miniz under MIT built in), which ship in its zip.

## Special Thanks
- Thank you [DXVK](https://github.com/doitsujin/dxvk), included in the release, for the Vulkan device the ray tracing runs on!
