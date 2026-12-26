## Install
- Extract contents of the zip into game folder: `Ys VIII Lacrimosa of Dana`
- `d3d11.dll` and `dxgi.dll` are DXVK, which the ray tracing runs on. They replace any files with those names in the game folder; back up yours first if another mod put them there. To run the game without DXVK, for example if it does not start or runs slowly (Radeon RX 5000 and 6000 cards can), delete both: every fix except the ray tracing still works.
- To keep your settings when updating, do not replace `scripts/ys_viii_lacrimosa_of_dana_fix.toml`. Any setting it lacks uses its default.

## Uninstall
- Delete from the game folder: `dinput8.dll`, `d3d11.dll`, `dxgi.dll`, `LICENSES` and `README.txt`, and from `scripts` the files `ys_viii_lacrimosa_of_dana_fix.asi`, `.toml` and `.log`. Keep `dinput8.dll` if another mod uses it.
- Do not delete `savedata` or `settings.ini`: they are the game's.

## Configuration
- Adjust settings in `scripts/ys_viii_lacrimosa_of_dana_fix.toml`
