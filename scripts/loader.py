"""Download and install Ultimate ASI Loader beside the game's executable.

With --license, the licenses of the loader and of the libraries built into its DLL
are appended to the LICENSES file in the folder.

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

# Pinned to the version the fix is tested with. This asset, unlike the
# x64-latest tag's, bundles no .SHA512 file, so the hash is pinned too.
LOADER_VERSION = "v9.7.4"
LOADER_URL = f"https://github.com/ThirteenAG/Ultimate-ASI-Loader/releases/download/{LOADER_VERSION}/Ultimate-ASI-Loader_x64.zip"
LOADER_DLL_NAME = "dinput8.dll"
LOADER_SHA512 = (
    "840c97b7b3ed40de3d4e6372d9bd43b022796f4ea57c71969b5ded978b344ed5"
    "a70579318337877b9aad8c6f0e74ce19b32f1ac5d4c5e5679d5f4682819937fa"
)
# (heading, URL, SHA-256): the loader's license, then those of the libraries its
# DLL links statically. MinHook is pinned to the commit the loader's tag holds as a
# submodule.
LICENSES = [
    (
        f"Ultimate ASI Loader {LOADER_VERSION} (https://github.com/ThirteenAG/Ultimate-ASI-Loader)",
        f"https://raw.githubusercontent.com/ThirteenAG/Ultimate-ASI-Loader/{LOADER_VERSION}/license",
        "ceca73c504e39084b0b80d2a437aea9988313d1915418d3c629c3e4a8313f5a1",
    ),
    (
        "MinHook, built into Ultimate ASI Loader's dinput8.dll (https://github.com/TsudaKageyu/minhook)",
        "https://raw.githubusercontent.com/TsudaKageyu/minhook/d94c64d32ea37bc4f5ee47d580709f70c6fb6080/LICENSE.txt",
        "d5c2224982b0b95a16b098a561335fa93f3eaf4d0aa964b7843edb986df78dc8",
    ),
    (
        "miniz, built into Ultimate ASI Loader's dinput8.dll (https://github.com/richgel999/miniz)",
        f"https://raw.githubusercontent.com/ThirteenAG/Ultimate-ASI-Loader/{LOADER_VERSION}/external/miniz/LICENSE",
        "6f20fa7672b00e2e975c291df737cf227addf3ad32e36fef3fe0f416e4664d3d",
    ),
]


def install_loader(game_folder: str, license: bool) -> None:
    game_folder = Path(game_folder)
    if not game_folder.is_dir():
        sys.exit(f"Error: '{game_folder}' does not exist or is not a directory.")

    print(f"Downloading Ultimate ASI Loader {LOADER_VERSION} from {LOADER_URL}...")
    with urllib.request.urlopen(LOADER_URL) as response:
        archive = zipfile.ZipFile(io.BytesIO(response.read()))

    dll_bytes = archive.read(LOADER_DLL_NAME)
    actual_hash = hashlib.sha512(dll_bytes).hexdigest()
    if actual_hash != LOADER_SHA512:
        sys.exit(
            f"Error: {LOADER_DLL_NAME} checksum mismatch "
            f"(expected {LOADER_SHA512}, got {actual_hash}) -- refusing to install"
        )
    print(f"Checksum verified ({actual_hash[:16]}...)")

    dest = game_folder / LOADER_DLL_NAME
    dest.write_bytes(dll_bytes)
    print(f"Installed loader -> {dest}")

    if license:
        banner = "=" * 80
        for heading, url, sha256 in LICENSES:
            with urllib.request.urlopen(url) as response:
                text = response.read()
            actual = hashlib.sha256(text).hexdigest()
            if actual != sha256:
                sys.exit(f"Error: checksum mismatch for {url} (expected {sha256}, got {actual})")
            with (game_folder / "LICENSES").open("a", encoding="utf-8") as f:
                # utf-8-sig: MinHook's file starts with a BOM.
                f.write(f"{banner}\n{heading}\n{banner}\n{text.decode('utf-8-sig')}\n")
        print(f"Appended the licenses of the loader and its libraries -> {game_folder / 'LICENSES'}")
    print("Done!")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("game_folder", help="path to the 'Ys VIII Lacrimosa of Dana' folder")
    parser.add_argument("--license", action="store_true", help="append the licenses of the loader and its libraries to LICENSES in the folder")
    args = parser.parse_args()
    install_loader(args.game_folder, args.license)


if __name__ == "__main__":
    main()
