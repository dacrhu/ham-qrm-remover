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


def _list(channels: str, nodes: list) -> list[Device]:
    apis = sd.query_hostapis()
    devices = []
    for index, info in enumerate(sd.query_devices()):
        if info[channels] > 0:
            name = info["name"]
            if len(apis) > 1:  # Windows lists every card once per API
                name = f"{name} [{apis[info['hostapi']]['name']}]"
            devices.append(Device(name, portaudio=index))
    devices += [Device(f"PipeWire: {n.description}", pipewire=n) for n in nodes]
    return devices


def inputs() -> list[Device]:
    return _list("max_input_channels", pw.list_pipewire_sources())


def outputs() -> list[Device]:
    return _list("max_output_channels", pw.list_pipewire_sinks())
