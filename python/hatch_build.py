"""Says for which system a wheel is. Without this, pip would install the library for one system on all others too."""
import platform
import sys
from pathlib import Path

from hatchling.builders.hooks.plugin.interface import BuildHookInterface

# What the compiler of Blood makes libraries for. The number is the oldest macOS that loads them.
TAGS = {("darwin", "arm64"): "macosx_15_0_arm64", ("linux", "x86_64"): "linux_x86_64", ("linux", "aarch64"): "linux_aarch64"}


class SystemOfTheLibrary(BuildHookInterface):
    def initialize(self, version, build_data):
        if version == "editable":
            return
        system = sys.platform, platform.machine()
        if system not in TAGS:
            raise RuntimeError(f"diffeqblood cannot be built for {' '.join(system)}, only for {', '.join(' '.join(s) for s in TAGS)}")
        name = "libbde.dylib" if sys.platform == "darwin" else "libbde.so"
        if not (Path(self.root) / "diffeqblood" / name).exists():
            raise RuntimeError(f"diffeqblood/{name} is missing: build it with Blood first, see docs/getting-started.md")
        build_data["pure_python"] = False
        build_data["tag"] = f"py3-none-{TAGS[system]}"
