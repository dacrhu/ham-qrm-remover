#!/bin/bash
# Builds a self-contained Linux AppImage for HAM QRM Remover: a portable
# CPython, the project's pip dependencies (PySide6, numpy, scipy,
# sounddevice) and the system's libportaudio.so.2.
#
# Build machine needs: curl, python3, ldconfig, appimagetool on PATH, and
# PortAudio (Debian/Ubuntu `libportaudio2`, Fedora `portaudio`) -- NOT
# optional, sounddevice crashes at import without it.
#
# The bundled libportaudio is linked against the build machine's glibc, so
# the AppImage runs on that glibc or newer (CI builds on ubuntu-24.04).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"
CACHE_DIR="${SCRIPT_DIR}/.cache"
APPDIR="${BUILD_DIR}/AppDir"
DIST_DIR="${REPO_ROOT}/dist"
PYTHON_SERIES="3.11"
APP_NAME="ham-qrm-remover"

log() { echo "[build_appimage] $*"; }
die() { echo "[build_appimage] ERROR: $*" >&2; exit 1; }

require_cmd() {
    command -v "$1" >/dev/null 2>&1 || die "'$1' is required but not found on PATH. $2"
}

require_cmd curl "Install curl."
require_cmd python3 "Install python3."
require_cmd ldconfig "Should ship with glibc; check your distro's PATH setup."
require_cmd ldd "Should ship with glibc."
require_cmd appimagetool "Download it from https://github.com/AppImageKit/AppImageKit/releases (or your distro's package), and make sure it's on PATH as 'appimagetool'."

mkdir -p "${BUILD_DIR}" "${CACHE_DIR}" "${DIST_DIR}"

# ---------------------------------------------------------------------------
# 1. Fetch a portable, prebuilt CPython AppImage (from niess/python-appimage,
#    manylinux-based for broad glibc compatibility) and extract it as our
#    starting AppDir.
# ---------------------------------------------------------------------------

log "Looking up the latest python${PYTHON_SERIES} AppImage release..."
PYTHON_APPIMAGE_URL="$(python3 - "$PYTHON_SERIES" <<'PYEOF'
import json
import os
import sys
import urllib.request

series = sys.argv[1]
tag = f"python{series}"
url = f"https://api.github.com/repos/niess/python-appimage/releases/tags/{tag}"
request = urllib.request.Request(url, headers={"Accept": "application/vnd.github+json"})
# Unauthenticated API calls from shared CI runner IPs hit "403 rate limit
# exceeded" now and then; use the token when one is provided (CI passes it).
token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
if token:
    request.add_header("Authorization", f"Bearer {token}")
with urllib.request.urlopen(request) as response:
    data = json.load(response)

for asset in data.get("assets", []):
    name = asset["name"]
    if name.endswith("x86_64.AppImage"):
        print(asset["browser_download_url"])
        break
else:
    sys.exit(f"no x86_64 AppImage asset found in release '{tag}'")
PYEOF
)"
[ -n "${PYTHON_APPIMAGE_URL}" ] || die "could not resolve a python${PYTHON_SERIES} AppImage download URL"

PYTHON_APPIMAGE_FILE="${CACHE_DIR}/$(basename "${PYTHON_APPIMAGE_URL}")"
if [ ! -f "${PYTHON_APPIMAGE_FILE}" ]; then
    log "Downloading ${PYTHON_APPIMAGE_URL}"
    curl -fL --progress-bar -o "${PYTHON_APPIMAGE_FILE}" "${PYTHON_APPIMAGE_URL}"
else
    log "Using cached $(basename "${PYTHON_APPIMAGE_FILE}")"
fi
chmod +x "${PYTHON_APPIMAGE_FILE}"

log "Extracting the base Python AppDir..."
rm -rf "${BUILD_DIR}/squashfs-root" "${APPDIR}"
( cd "${BUILD_DIR}" && "${PYTHON_APPIMAGE_FILE}" --appimage-extract >/dev/null )
mv "${BUILD_DIR}/squashfs-root" "${APPDIR}"

PYTHON_BIN="$(find "${APPDIR}/usr/bin" -maxdepth 1 -type f -name 'python3*' -print -quit)"
[ -n "${PYTHON_BIN}" ] || die "couldn't find a bundled python3* interpreter under ${APPDIR}/usr/bin"
log "Bundled interpreter: ${PYTHON_BIN} ($("${PYTHON_BIN}" --version))"

# ---------------------------------------------------------------------------
# 2. Install HAM QRM Remover + its pip dependencies into the bundled interpreter.
# ---------------------------------------------------------------------------

log "Installing HAM QRM Remover and its dependencies into the AppDir..."
"${PYTHON_BIN}" -m pip install --no-input --upgrade "${REPO_ROOT}"

mkdir -p "${APPDIR}/usr/lib"

# ---------------------------------------------------------------------------
# 3b. Bundle libportaudio.so.2. NOT a graceful-degradation case:
#     sounddevice's Linux import path calls
#     ctypes.util.find_library("portaudio") at Python import time and
#     raises immediately with no fallback if that comes up empty -- a
#     missing PortAudio is a hard startup crash, not a disabled feature.
#
#     It's also not as simple as copying the .so next to the other libs and
#     letting AppRun's LD_LIBRARY_PATH handle it: find_library() on Linux
#     only consults the *system's* ldconfig cache (or gcc/ld, if present)
#     -- unlike a plain ctypes.CDLL() call, it does NOT
#     search LD_LIBRARY_PATH, so a bundled copy sitting in usr/lib is
#     invisible to it no matter what AppRun sets. Instead, AppRun exports
#     a QRMREMOVER_BUNDLED_PORTAUDIO env var pointing at this exact bundled
#     file, and qrmremover.audio's __init__.py monkeypatches
#     ctypes.util.find_library to fall back to that path when the normal
#     lookup fails -- so the file just needs to exist at a fixed, known
#     name here; nothing
#     needs to match what this build machine happens to call it.
# ---------------------------------------------------------------------------

# `|| true`: awk exits early, ldconfig dies of SIGPIPE, pipefail would fail the build.
PORTAUDIO_SO="$(ldconfig -p | awk '/libportaudio\.so\.2/ {print $NF; exit}')" || true
if [ -z "${PORTAUDIO_SO}" ]; then
    log "WARNING: libportaudio.so.2 not found via ldconfig -- building WITHOUT"
    log "         bundled PortAudio. This is NOT a"
    log "         graceful degradation: the AppImage will hard-crash at"
    log "         startup on any machine that doesn't already have"
    log "         libportaudio2 (or equivalent) installed system-wide."
    log "         (install it -- e.g. 'apt install libportaudio2' or"
    log "         'dnf install portaudio' -- and re-run this script.)"
else
    log "Bundling PortAudio from ${PORTAUDIO_SO}"
    REAL_PORTAUDIO_SO="$(readlink -f "${PORTAUDIO_SO}")"
    cp -L "${REAL_PORTAUDIO_SO}" "${APPDIR}/usr/lib/libportaudio.so.2"

    # Deliberately NOT walking this one's own transitive deps the way the
    # Hamlib block above does: its one real non-baseline dependency is
    # libasound.so.2 (ALSA), and ALSA's own runtime plugin resolution
    # (/usr/lib/*/alsa-lib/, /etc/alsa/, etc.) is extremely host-specific
    # -- bundling a foreign libasound.so.2 risks breaking the *host's* own
    # ALSA setup (including the PipeWire routing this app depends on via
    # pactl,) rather than fixing
    # anything, and ALSA itself is about as universal on any Linux system
    # that actually has audio hardware as glibc is.
fi

# ---------------------------------------------------------------------------
# 4. Install our own AppRun / .desktop / icon, replacing the base Python
#    AppImage's own (which are for "Python", not our app).
# ---------------------------------------------------------------------------

log "Installing HAM QRM Remover's AppRun, .desktop, and icon..."
rm -f "${APPDIR}/AppRun" "${APPDIR}"/*.desktop "${APPDIR}"/*.png "${APPDIR}/.DirIcon"

install -m 0755 "${SCRIPT_DIR}/AppRun" "${APPDIR}/AppRun"

install -m 0644 "${SCRIPT_DIR}/ham-qrm-remover.desktop" "${APPDIR}/${APP_NAME}.desktop"
mkdir -p "${APPDIR}/usr/share/applications"
install -m 0644 "${SCRIPT_DIR}/ham-qrm-remover.desktop" "${APPDIR}/usr/share/applications/${APP_NAME}.desktop"

install -m 0644 "${REPO_ROOT}/assets/icon-256.png" "${APPDIR}/${APP_NAME}.png"
cp "${APPDIR}/${APP_NAME}.png" "${APPDIR}/.DirIcon"
mkdir -p "${APPDIR}/usr/share/icons/hicolor/256x256/apps"
install -m 0644 "${REPO_ROOT}/assets/icon-256.png" "${APPDIR}/usr/share/icons/hicolor/256x256/apps/${APP_NAME}.png"

# ---------------------------------------------------------------------------
# 5. Pack it up.
# ---------------------------------------------------------------------------

# Current appimagetool builds refuse an AppDir whose directories aren't
# world-readable/executable (AppImages are run by other users than the one
# who packaged them) -- and the extracted base Python comes out 0700 under
# some umasks/runners, which fails the whole build. Normalise it.
chmod -R a+rX "${APPDIR}"

OUTPUT_FILE="${DIST_DIR}/HAM_QRM_Remover-x86_64.AppImage"

# appimagetool downloads this "runtime" blob (the small stub that turns the
# squashfs into a self-mounting executable) itself if it's not told
# otherwise -- with no retry, so a single transient GitHub hiccup (seen in
# CI: a bare 503) fails the whole build. Fetching it ourselves with retries
# and handing it over via --runtime-file is more reliable, and doubles as a
# cache across local runs same as the python-appimage download above.
RUNTIME_FILE="${CACHE_DIR}/runtime-x86_64"
if [ ! -f "${RUNTIME_FILE}" ]; then
    log "Downloading the AppImage runtime stub..."
    curl -fL --retry 5 --retry-delay 5 --retry-all-errors --progress-bar \
        -o "${RUNTIME_FILE}" \
        https://github.com/AppImage/type2-runtime/releases/download/continuous/runtime-x86_64
else
    log "Using cached AppImage runtime stub"
fi

log "Running appimagetool..."
ARCH=x86_64 appimagetool --runtime-file "${RUNTIME_FILE}" "${APPDIR}" "${OUTPUT_FILE}"

log "Done: ${OUTPUT_FILE}"
