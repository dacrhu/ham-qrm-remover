"""Entry point: GUI by default, or offline processing of a WAV recording."""

from __future__ import annotations

import argparse
import sys

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

from qrmremover.dsp.pipeline import BLOCK, Pipeline, Settings
from qrmremover.dsp.resample import DEVICE_RATE


def process_array(audio: np.ndarray, pipeline: Pipeline) -> np.ndarray:
    """Run 48 kHz mono audio through the chain; output is time aligned."""
    total = len(audio) + pipeline.latency
    padded = np.zeros((total // BLOCK + 1) * BLOCK)
    padded[: len(audio)] = audio
    out = np.concatenate(
        [pipeline.process(padded[i : i + BLOCK]) for i in range(0, len(padded), BLOCK)]
    )
    return out[pipeline.latency : pipeline.latency + len(audio)]


def process_file(source: str, target: str, learn: float, depth: float) -> None:
    rate, data = wavfile.read(source)
    if data.dtype == np.uint8:
        data = (data.astype(np.float64) - 128) / 128
    elif np.issubdtype(data.dtype, np.integer):
        data = data / -float(np.iinfo(data.dtype).min)
    if data.ndim > 1:
        data = data[:, 0]
    if rate != DEVICE_RATE:
        data = resample_poly(data, DEVICE_RATE, rate)
    pipeline = Pipeline(Settings(reduction_db=depth))
    if learn > 0:
        # Learn from the start of the file, which must hold noise only.
        pipeline.start_learning(learn)
        process_array(data[: int((learn + 0.1) * DEVICE_RATE)], pipeline)
        profile = pipeline.profile
        pipeline = Pipeline(pipeline.settings)
        pipeline.profile = profile
    out = process_array(data, pipeline)
    wavfile.write(target, DEVICE_RATE, (out * 32767).astype(np.int16))


def main() -> int:
    parser = argparse.ArgumentParser(prog="ham-qrm-remover", description=__doc__)
    parser.add_argument("--list-devices", action="store_true")
    parser.add_argument("--smoke-test", action="store_true",
                        help="build the main window, print 'PortAudio: loaded' and exit "
                             "(used by CI to check packaged builds)")
    sub = parser.add_subparsers(dest="command")
    offline = sub.add_parser("process", help="clean a WAV recording")
    offline.add_argument("source")
    offline.add_argument("target")
    offline.add_argument("--learn", type=float, default=0.0, metavar="SECONDS",
                         help="learn the noise profile from the first SECONDS")
    offline.add_argument("--depth", type=float, default=15.0, metavar="DB")
    args = parser.parse_args()

    if args.command == "process":
        process_file(args.source, args.target, args.learn, args.depth)
        return 0
    if args.list_devices:
        from qrmremover.audio import devices

        for title, listing in (("Inputs", devices.inputs), ("Outputs", devices.outputs)):
            print(f"{title}:")
            for device in listing():
                print(f"  {device.name}")
        return 0

    from PySide6.QtCore import QLoggingCategory
    from PySide6.QtWidgets import QApplication

    from qrmremover.ui.main_window import MainWindow

    # Harmless Qt/Wayland focus warning that floods the console.
    QLoggingCategory.setFilterRules("qt.qpa.wayland.textinput.warning=false")
    app = QApplication(sys.argv[:1])
    app.setOrganizationName("ham-qrm-remover")
    app.setApplicationName("ham-qrm-remover")
    window = MainWindow()
    if args.smoke_test:
        import sounddevice

        print(f"PortAudio: loaded ({sounddevice.get_portaudio_version()[1]})")
        window.close()
        return 0
    window.show()
    window.start_update_check()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
