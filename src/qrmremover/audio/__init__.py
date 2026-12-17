"""qrmremover.audio package init.

Runs before the submodules import `sounddevice`. On Linux sounddevice finds
PortAudio with `ctypes.util.find_library`, which ignores LD_LIBRARY_PATH, so
the AppImage's bundled libportaudio.so.2 would stay invisible. packaging/AppRun
exports QRMREMOVER_BUNDLED_PORTAUDIO pointing at it; this falls back to that
path only when the normal lookup fails and only when the variable is set (never
outside the AppImage).
"""

from __future__ import annotations

import ctypes.util
import os


def _patch_find_library_for_bundled_portaudio() -> None:
    bundled_path = os.environ.get("QRMREMOVER_BUNDLED_PORTAUDIO")
    if not bundled_path or not os.path.isfile(bundled_path):
        return

    original_find_library = ctypes.util.find_library

    def find_library_with_bundled_fallback(name: str) -> str | None:
        found = original_find_library(name)
        if found is not None:
            return found
        return bundled_path if name == "portaudio" else None

    ctypes.util.find_library = find_library_with_bundled_fallback


_patch_find_library_for_bundled_portaudio()
