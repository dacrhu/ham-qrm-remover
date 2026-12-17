"""Audio device enumeration: PortAudio devices plus, on Linux, the named
PipeWire sources/sinks (which PortAudio cannot open directly; the stream is
opened on the default device and then moved, see `pipewire_route`)."""

from __future__ import annotations

from dataclasses import dataclass

import sounddevice as sd

from qrmremover.audio import pipewire_route as pw


@dataclass(frozen=True)
class Device:
    name: str
    portaudio: int | None = None  # PortAudio index
    pipewire: pw.PipeWireSource | pw.PipeWireSink | None = None


def rescan() -> None:
    """Reinitialise PortAudio to see hot-plugged devices. No stream may be open."""
    sd._terminate()
    sd._initialize()


# On Windows PortAudio lists every card once per host API (MME, DirectSound,
# WASAPI, WDM-KS). Only DirectSound is offered there: full names (MME cuts them
# at 31 characters) and it resamples, unlike WASAPI shared mode.
_PREFERRED_HOST_API = "Windows DirectSound"


def _list(channels: str, nodes: list) -> list[Device]:
    apis = sd.query_hostapis()
    found = [(i, d) for i, d in enumerate(sd.query_devices()) if d[channels] > 0]
    preferred = [(i, d) for i, d in found if apis[d["hostapi"]]["name"] == _PREFERRED_HOST_API]
    devices = [Device(d["name"], portaudio=i) for i, d in preferred or found]
    devices += [Device(f"PipeWire: {n.description}", pipewire=n) for n in nodes]
    return devices


def inputs() -> list[Device]:
    return _list("max_input_channels", pw.list_pipewire_sources())


def outputs() -> list[Device]:
    return _list("max_output_channels", pw.list_pipewire_sinks())
