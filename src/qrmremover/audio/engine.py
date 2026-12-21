"""Live audio: input callback -> DSP thread -> output callback.

Input and output are separate streams because they are usually different
sound cards (rig interface in, speakers out) with their own clocks; the
small output FIFO absorbs the drift.
"""

from __future__ import annotations

import queue
import threading

import numpy as np
import sounddevice as sd

from qrmremover.audio import pipewire_route as pw
from qrmremover.audio.devices import Device
from qrmremover.dsp.pipeline import BLOCK, Pipeline
from qrmremover.dsp.resample import DEVICE_RATE

#: Output FIFO: start playing at PREFILL, trim back to it above LIMIT.
PREFILL = 4 * BLOCK  # 32 ms
LIMIT = 12 * BLOCK  # 96 ms


class OutputFifo:
    def __init__(self) -> None:
        self._data = np.zeros(0, dtype=np.float32)
        self._lock = threading.Lock()
        self._filling = True
        self.dropouts = 0

    def write(self, block: np.ndarray) -> None:
        with self._lock:
            self._data = np.concatenate((self._data, block))
            if len(self._data) > LIMIT:
                self._data = self._data[-PREFILL:]
                self.dropouts += 1

    def read(self, frames: int) -> np.ndarray:
        out = np.zeros(frames, dtype=np.float32)
        with self._lock:
            if self._filling and len(self._data) < max(PREFILL, frames):
                return out
            self._filling = False
            n = min(frames, len(self._data))
            out[:n] = self._data[:n]
            self._data = self._data[n:]
            if n < frames:
                self._filling = True
                self.dropouts += 1
        return out


class Engine:
    def __init__(self, pipeline: Pipeline) -> None:
        self.pipeline = pipeline
        self.input_peak = 0.0
        self.output_peak = 0.0
        self.error: str | None = None
        self.fifo = OutputFifo()
        self._queue: queue.Queue[np.ndarray | None] = queue.Queue(maxsize=50)
        self._streams: list = []
        self._thread: threading.Thread | None = None

    @property
    def running(self) -> bool:
        return bool(self._streams)

    def start(self, source: Device | None = None, sink: Device | None = None) -> None:
        """Open the streams; raises `sounddevice.PortAudioError` on failure.
        `None` means the system default device."""
        self.stop()
        self.error = None
        self.fifo = OutputFifo()
        self._queue = queue.Queue(maxsize=50)
        self._thread = threading.Thread(target=self._work, daemon=True)
        self._thread.start()
        try:
            self._open(sd.OutputStream, sink, self._on_output,
                       pw.snapshot_sink_input_ids, pw.route_active_stream_to_sink)
            self._open(sd.InputStream, source, self._on_input,
                       pw.snapshot_source_output_ids, pw.route_active_stream_to_source)
        except Exception:
            self.stop()
            raise

    def _open(self, stream_class, device, callback, snapshot, route) -> None:
        node = device.pipewire if device else None
        before = snapshot() if node else set()
        stream = stream_class(
            device=device.portaudio if device else None,
            samplerate=DEVICE_RATE,
            blocksize=BLOCK,
            channels=1,
            dtype="float32",
            callback=callback,
        )
        self._streams.append(stream)
        stream.start()
        if node and not route(node, before):
            self.error = f"could not route to {node.description}; using the default"

    def stop(self) -> None:
        for stream in self._streams:
            stream.abort()
            stream.close()
        self._streams = []
        if self._thread:
            self._queue.put(None)
            self._thread.join(timeout=2)
            self._thread = None

    # -- callbacks and worker ---------------------------------------------

    def _on_input(self, indata, frames, time_info, status) -> None:
        try:
            self._queue.put_nowait(indata[:, 0].copy())
        except queue.Full:
            self.fifo.dropouts += 1

    def _on_output(self, outdata, frames, time_info, status) -> None:
        outdata[:, 0] = self.fifo.read(frames)

    def _work(self) -> None:
        while (block := self._queue.get()) is not None:
            try:
                self.input_peak = max(float(np.abs(block).max()), self.input_peak * 0.95)
                out = self.pipeline.process(block)
                self.output_peak = max(float(np.abs(out).max()), self.output_peak * 0.95)
                self.fifo.write(out)
            except Exception as exc:  # shown in the UI instead of dying silently
                self.error = f"processing failed: {exc!r}"
