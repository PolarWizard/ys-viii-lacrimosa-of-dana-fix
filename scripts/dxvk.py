"""Download and install DXVK's x64 d3d11.dll and dxgi.dll beside the game's executable.

The fix's ray tracing runs on DXVK's Vulkan device, so the release ships DXVK.
With --license, DXVK's license is appended to the LICENSES file in the folder.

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
LICENSE_URL = f"https://raw.githubusercontent.com/doitsujin/dxvk/v{VERSION}/LICENSE"
LICENSE_SHA256 = "a5cb1a6ded7d2d7e92d550ba28edd21be2d1d4044662b399887351023e30ce64"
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
        text = download(LICENSE_URL, LICENSE_SHA256).decode()
        banner = "=" * 80
        with (game_folder / "LICENSES").open("a", encoding="utf-8") as f:
            f.write(f"{banner}\nDXVK {VERSION} (https://github.com/doitsujin/dxvk)\n{banner}\n{text}\n")
        print(f"Appended DXVK's license -> {game_folder / 'LICENSES'}")
    print("Done!")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("game_folder", help="path to the 'Ys VIII Lacrimosa of Dana' folder")
    parser.add_argument("--license", action="store_true", help="append DXVK's license to LICENSES in the folder")
    args = parser.parse_args()
    install_dxvk(args.game_folder, args.license)


if __name__ == "__main__":
    main()
