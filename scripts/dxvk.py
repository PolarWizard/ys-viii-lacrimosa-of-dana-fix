"""Download and install DXVK's x64 d3d11.dll and dxgi.dll beside the game's executable.

The fix's ray tracing runs on DXVK's Vulkan device, so the release ships DXVK.
With --license, the licenses of DXVK and of the libraries built into its DLLs
are appended to the LICENSES file in the folder.

Usage:
    python scripts/dxvk.py <path to 'Ys VIII Lacrimosa of Dana' folder> [--license]
"""
import argparse
import hashlib
import io
import sys
import tarfile
import urllib.request
from pathlib import Path

VERSION = "3.2.1"
ARCHIVE_URL = f"https://github.com/doitsujin/dxvk/releases/download/v{VERSION}/dxvk-{VERSION}.tar.gz"
ARCHIVE_SHA256 = "18798917339c189a6b310f7f72a52fb85bbffc3b2c947b7934b5d271e522405c"
# (heading, URL, SHA-256): DXVK's license, then those of the libraries its
# DLLs link statically. dxbc-spirv and libdisplay-info are pinned to the
# commits DXVK's tag holds as submodules, winpthreads to the mingw-w64 version
# named in the DLLs' build paths.
LICENSES = [
    (
        f"DXVK {VERSION} (https://github.com/doitsujin/dxvk)",
        f"https://raw.githubusercontent.com/doitsujin/dxvk/v{VERSION}/LICENSE",
        "a5cb1a6ded7d2d7e92d550ba28edd21be2d1d4044662b399887351023e30ce64",
    ),
    (
        "dxbc-spirv, built into DXVK's d3d11.dll and dxgi.dll (https://github.com/doitsujin/dxbc-spirv)",
        "https://raw.githubusercontent.com/doitsujin/dxbc-spirv/2ecf5bc90a18faf8ed54d2e54f5bb973fdfc445f/LICENSE",
        "0f8a5e687bea942a30a8e39b9915294fbe44eca866e71307a9b7083ee0e69ad8",
    ),
    (
        "libdisplay-info, built into DXVK's dxgi.dll (https://github.com/doitsujin/libdisplay-info)",
        "https://raw.githubusercontent.com/doitsujin/libdisplay-info/e31831929007a7b46c4150a43597a2ba73d0db76/LICENSE",
        "15b396244e58830c5614b9394f4deccfe684970cd507f299383ab57ad339eedd",
    ),
    (
        "mingw-w64 winpthreads v14.0.0, built into DXVK's d3d11.dll and dxgi.dll (https://github.com/mingw-w64/mingw-w64)",
        "https://raw.githubusercontent.com/mingw-w64/mingw-w64/v14.0.0/mingw-w64-libraries/winpthreads/COPYING",
        "63263614cdd29f2f93cba85e992f041b31f9fc7b4033692f31269489a8a1b177",
    ),
]
DLLS = ["d3d11.dll", "dxgi.dll"]


def download(url: str, sha256: str) -> bytes:
    print(f"Downloading {url}...")
    with urllib.request.urlopen(url) as response:
        data = response.read()
    actual = hashlib.sha256(data).hexdigest()
    if actual != sha256:
        sys.exit(f"Error: checksum mismatch for {url} (expected {sha256}, got {actual}) -- refusing to install")
    print(f"Checksum verified ({actual[:16]}...)")
    return data


def install_dxvk(game_folder: str, license: bool) -> None:
    game_folder = Path(game_folder)
    if not game_folder.is_dir():
        sys.exit(f"Error: '{game_folder}' does not exist or is not a directory.")

    archive = tarfile.open(fileobj=io.BytesIO(download(ARCHIVE_URL, ARCHIVE_SHA256)), mode="r:gz")
    for name in DLLS:
        dest = game_folder / name
        dest.write_bytes(archive.extractfile(f"dxvk-{VERSION}/x64/{name}").read())
        print(f"Installed DXVK {VERSION} {name} -> {dest}")

    if license:
        banner = "=" * 80
        texts = [(heading, download(url, sha256).decode()) for heading, url, sha256 in LICENSES]
        with (game_folder / "LICENSES").open("a", encoding="utf-8") as f:
            for heading, text in texts:
                f.write(f"{banner}\n{heading}\n{banner}\n{text}\n")
        print(f"Appended the licenses of DXVK and its libraries -> {game_folder / 'LICENSES'}")
    print("Done!")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("game_folder", help="path to the 'Ys VIII Lacrimosa of Dana' folder")
    parser.add_argument("--license", action="store_true", help="append the licenses of DXVK and its libraries to LICENSES in the folder")
    args = parser.parse_args()
    install_dxvk(args.game_folder, args.license)


if __name__ == "__main__":
    main()
