# Ys VIII: Lacrimosa of DANA Fix
![GitHub Downloads (all assets, all releases)](https://img.shields.io/github/downloads/PolarWizard/ys-viii-lacrimosa-of-dana-fix/total)

***This project is designed exclusively for Windows due to its reliance on Windows-specific APIs.***

## Fixes
- Removes the pillarboxing on screens wider than 16:9: the 3D fills the screen (Hor+)
- Constrains the HUD, menus and dialogue to a centered 16:9 region
- Places speech bubbles, damage numbers and enemy gauges over their characters
- Draws fades, dims, loading screens, the subtitle band and the camera-cut crossfade across the whole screen
- Renders at the resolution set in the config
- Draws foliage, placed objects and characters 16 times farther away
- Renders the shadow map at 16384x16384 for sharper shadows
- Removes the round blob shadow under characters
- Keeps the game running and audible when its window loses focus
- Shows Xbox or PlayStation button prompts to match the connected controller
- Fixes the world map being squeezed horizontally
- Fixes the journal's page turn showing the page squashed and repeated
- Fixes the crash on opening the full-screen map on screens wider than 16:9

## Build and Install
Requires:
- [Rust](https://www.rust-lang.org/tools/install) (cargo)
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
3. Build and install the fix:
```ps1
python scripts/install.py "<path to 'Ys VIII Lacrimosa of Dana' folder>"
```
This builds a release DLL with `cargo` and copies it to `<game folder>/scripts/ys_viii_lacrimosa_of_dana_fix.asi`, along with a default config on first install. Pass `--debug` to build and install a debug build instead.

If you're using VS Code, the same steps are wired up as tasks in `.vscode/tasks.json` (`loader`, `install`, `build and install`) -- edit the game folder path in there to match your install first.

## Configuration
- Edit `<game folder>/scripts/ys_viii_lacrimosa_of_dana_fix.toml`

## License
Distributed under the MIT License. See [LICENSE](LICENSE) for more information. Third-party license text for every dependency can be generated with `python scripts/licenses.py`, which writes it out to `LICENSES`.

## Special Thanks
- Thank you [SUWSF](https://github.com/PhantomGamers/SUWSF) for the Ys VIII patches the stretched HUD option follows!
