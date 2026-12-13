"""Download and install Ultimate ASI Loader beside the game's executable.

With --license, the loader's license is appended to the LICENSES file in the folder.

Usage:
    python scripts/loader.py <path to 'Ys VIII Lacrimosa of Dana' folder> [--license]
"""
import argparse
import hashlib
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

LOADER_URL = "https://github.com/ThirteenAG/Ultimate-ASI-Loader/releases/download/x64-latest/dinput8-x64.zip"
LOADER_DLL_NAME = "dinput8.dll"
LOADER_HASH_NAME = "dinput8-x64.SHA512"
LICENSE_URL = "https://raw.githubusercontent.com/ThirteenAG/Ultimate-ASI-Loader/717f4f12a4bd226cdb0dc50b6d1634038f82a329/license"
LICENSE_SHA256 = "ceca73c504e39084b0b80d2a437aea9988313d1915418d3c629c3e4a8313f5a1"


def install_loader(game_folder: str, license: bool) -> None:
    game_folder = Path(game_folder)
    if not game_folder.is_dir():
        sys.exit(f"Error: '{game_folder}' does not exist or is not a directory.")

    print(f"Downloading Ultimate ASI Loader from {LOADER_URL}...")
    with urllib.request.urlopen(LOADER_URL) as response:
        archive = zipfile.ZipFile(io.BytesIO(response.read()))

    dll_bytes = archive.read(LOADER_DLL_NAME)
    actual_hash = hashlib.sha512(dll_bytes).hexdigest()

    expected_hash = None
    if LOADER_HASH_NAME in archive.namelist():
        for line in archive.read(LOADER_HASH_NAME).decode().splitlines():
            if line.strip().lower().startswith("hash"):
                expected_hash = line.split(":", 1)[1].strip().lower()
                break

    if expected_hash is None:
        sys.exit(f"Error: no checksum found in archive for {LOADER_DLL_NAME} -- refusing to install unverified")
    if actual_hash != expected_hash:
        sys.exit(
            f"Error: {LOADER_DLL_NAME} checksum mismatch "
            f"(expected {expected_hash}, got {actual_hash}) -- refusing to install"
        )
    print(f"Checksum verified ({actual_hash[:16]}...)")

    dest = game_folder / LOADER_DLL_NAME
    dest.write_bytes(dll_bytes)
    print(f"Installed loader -> {dest}")

    if license:
        with urllib.request.urlopen(LICENSE_URL) as response:
            text = response.read()
        actual = hashlib.sha256(text).hexdigest()
        if actual != LICENSE_SHA256:
            sys.exit(f"Error: checksum mismatch for {LICENSE_URL} (expected {LICENSE_SHA256}, got {actual})")
        banner = "=" * 80
        with (game_folder / "LICENSES").open("a", encoding="utf-8") as f:
            f.write(f"{banner}\nUltimate ASI Loader (https://github.com/ThirteenAG/Ultimate-ASI-Loader)\n{banner}\n{text.decode()}\n")
        print(f"Appended the loader's license -> {game_folder / 'LICENSES'}")
    print("Done!")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("game_folder", help="path to the 'Ys VIII Lacrimosa of Dana' folder")
    parser.add_argument("--license", action="store_true", help="append the loader's license to LICENSES in the folder")
    args = parser.parse_args()
    install_loader(args.game_folder, args.license)


if __name__ == "__main__":
    main()
