from __future__ import annotations

import math
from dataclasses import asdict, fields
from pathlib import Path

from PySide6.QtCore import QSettings, QStandardPaths, Qt, QTimer
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QProgressBar,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from qrmremover.audio import devices
from qrmremover.audio.engine import Engine
from qrmremover.dsp.pipeline import Pipeline, Settings
from qrmremover.ui.glyphs import Glyph
from qrmremover.ui.spectrum import SpectrumWidget


class ResetSlider(QSlider):
    """Slider that jumps back to its default on double click."""

    default = 0

    def mouseDoubleClickEvent(self, event) -> None:
        self.setValue(self.default)


def profile_path() -> Path:
    base = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.AppDataLocation)
    return Path(base) / "noise_profile.npy"


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("HAM QRM Remover")
        self.store = QSettings()
        self.pipeline = Pipeline(self._load_settings())
        self.pipeline.load_profile(profile_path())
        self.engine = Engine(self.pipeline)
        self._checks: dict[str, QCheckBox] = {}
        self._glyphs: list[Glyph] = []
        self._sliders: list[ResetSlider] = []
        self._was_learning = False

        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)
        layout.addLayout(self._build_devices())
        layout.addWidget(SpectrumWidget(self.pipeline), stretch=1)
        self.spectrum = layout.itemAt(1).widget()

        self.level = QProgressBar()
        self.level.setRange(-60, 0)
        self.level.setValue(-60)
        self.level.setFormat("input peak %v dBFS")
        layout.addWidget(self.level)

        # Numbered along the signal path; columns only save space.
        columns = QHBoxLayout()
        for groups in (
            (self._build_interference(),),
            (self._build_passband(), self._build_noise()),
            (self._build_tone(), self._build_output()),
        ):
            column = QVBoxLayout()
            for group in groups:
                column.addWidget(group)
            column.addStretch()
            columns.addLayout(column, stretch=1)
        layout.addLayout(columns)

        self.reset_button = QPushButton("Reset filters to defaults", clicked=self._reset)
        self.reset_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.reset_button.setToolTip(
            "Turn every filter off and set every slider to its default (double-click a slider to reset just that one)"
        )
        footer = QHBoxLayout()
        footer.addStretch()
        footer.addWidget(self.reset_button)
        layout.addLayout(footer)

        QShortcut(QKeySequence(Qt.Key.Key_Space), self, self._checks["bypass"].toggle)
        QShortcut(QKeySequence(Qt.Key.Key_N), self, self._checks["removed_only"].toggle)
        self.timer = QTimer(self, interval=50, timeout=self._tick)
        self.timer.start()

    # -- construction ------------------------------------------------------

    def _build_devices(self) -> QGridLayout:
        grid = QGridLayout()
        self.source = QComboBox()
        self.sink = QComboBox()
        grid.addWidget(QLabel("Radio audio in"), 0, 0)
        grid.addWidget(self.source, 0, 1)
        grid.addWidget(QLabel("Listen on"), 1, 0)
        grid.addWidget(self.sink, 1, 1)
        grid.setColumnStretch(1, 1)
        self.start_button = QPushButton("Start", clicked=self._toggle_audio)
        self.start_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.rescan_button = QPushButton("Rescan", clicked=self._rescan)
        self.rescan_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        grid.addWidget(self.start_button, 0, 2)
        grid.addWidget(self.rescan_button, 1, 2)
        self._fill_devices()
        return grid

    def _fill_devices(self) -> None:
        for combo, listing, key in (
            (self.source, devices.inputs, "input_device"),
            (self.sink, devices.outputs, "output_device"),
        ):
            combo.clear()
            combo.addItem("System default", None)
            for device in listing():
                combo.addItem(device.name, device)
            index = combo.findText(self.store.value(key, "", str))
            combo.setCurrentIndex(max(index, 0))

    def _glyph(self, kind: str, gate: str | None = None) -> Glyph:
        glyph = Glyph(kind, self.pipeline.settings, gate)
        self._glyphs.append(glyph)
        return glyph

    def _refresh_glyphs(self) -> None:
        for glyph in self._glyphs:
            glyph.update()

    def _check(self, layout, label: str, name: str) -> QCheckBox:
        box = QCheckBox(label)
        box.setFocusPolicy(Qt.FocusPolicy.NoFocus)  # Space is the bypass key
        box.setChecked(getattr(self.pipeline.settings, name))

        def toggled(on: bool) -> None:
            setattr(self.pipeline.settings, name, on)
            self._refresh_glyphs()

        box.toggled.connect(toggled)
        self._checks[name] = box
        row = QHBoxLayout()
        row.addWidget(self._glyph(name, gate=name))
        row.addWidget(box, stretch=1)
        layout.addLayout(row)
        return box

    def _slider(self, layout, label: str, name: str, low: float, high: float,
                step: float, unit: str, gate: str | None = None) -> None:
        title = QLabel(label)
        value = QLabel()
        value.setAlignment(Qt.AlignmentFlag.AlignRight)
        slider = ResetSlider(Qt.Orientation.Horizontal)
        slider.setRange(round(low / step), round(high / step))
        slider.default = min(max(round(getattr(Settings(), name) / step), slider.minimum()),
                             slider.maximum())
        self._sliders.append(slider)
        slider.setValue(round(getattr(self.pipeline.settings, name) / step))

        def changed(position: int) -> None:
            setattr(self.pipeline.settings, name, position * step)
            value.setText(f"{position * step:g} {unit}")
            self._refresh_glyphs()

        slider.valueChanged.connect(changed)
        changed(slider.value())
        head = QHBoxLayout()
        head.addWidget(title)
        head.addWidget(value)
        column = QVBoxLayout()
        column.setSpacing(0)
        column.addLayout(head)
        column.addWidget(slider)
        row = QHBoxLayout()
        row.addWidget(self._glyph(name, gate))
        row.addLayout(column, stretch=1)
        layout.addLayout(row)

    def _group(self, title: str) -> tuple[QGroupBox, QVBoxLayout]:
        group = QGroupBox(title)
        layout = QVBoxLayout(group)
        layout.setSpacing(4)
        return group, layout

    def _build_interference(self) -> QGroupBox:
        group, layout = self._group("1 · Interference")
        self._check(layout, "Impulse blanker", "blanker")
        self._slider(layout, "Threshold (lower = stronger)", "blanker_threshold",
                     3, 12, 0.5, "×", gate="blanker")
        self._check(layout, "Static crash limiter", "crash_limiter")
        self._slider(layout, "Above speech peaks", "crash_threshold_db", 0, 18, 1, "dB",
                     gate="crash_limiter")
        self._check(layout, "Buzz gate (50/60 Hz pulsed noise)", "periodic_gate")
        self._check(layout, "Auto notch (carriers, whistles)", "auto_notch")
        return group

    def _build_passband(self) -> QGroupBox:
        group, layout = self._group("2 · Passband")
        self._slider(layout, "Low cut", "low_cut", 0, 800, 50, "Hz")
        self._slider(layout, "High cut", "high_cut", 1800, 5000, 100, "Hz")
        return group

    def _build_noise(self) -> QGroupBox:
        group, layout = self._group("3 · Noise reduction")
        self._check(layout, "Noise reduction", "noise_reduction")
        self._slider(layout, "Depth", "reduction_db", 0, 30, 1, "dB", gate="noise_reduction")
        self.learn_button = QPushButton("Learn noise (2 s)", clicked=self._learn)
        self.learn_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.learn_button.setToolTip("Press while only noise is on the frequency")
        self.learn_button.setEnabled(False)
        layout.addWidget(self.learn_button)
        self._check(layout, "Use learned profile", "use_profile")
        self._check(layout, "Profile follows noise level", "follow_level")
        self._checks["use_profile"].setEnabled(self.pipeline.profile is not None)
        return group

    def _build_tone(self) -> QGroupBox:
        group, layout = self._group("4 · Tone")
        self._slider(layout, "Contour", "contour_db", -24, 24, 1, "dB")
        self._slider(layout, "Contour frequency", "contour_hz", 300, 3000, 100, "Hz")
        self._slider(layout, "Contour width", "contour_width", 0.25, 3, 0.25, "oct")
        self._slider(layout, "Treble", "treble_db", -24, 24, 1, "dB")
        return group

    def _build_output(self) -> QGroupBox:
        group, layout = self._group("5 · Output")
        self._slider(layout, "Output gain", "gain_db", -20, 20, 1, "dB")
        self._check(layout, "Bypass (Space)", "bypass")
        self._check(layout, "Removed noise only (N)", "removed_only")
        # The two listening modes exclude each other.
        for one, other in (("bypass", "removed_only"), ("removed_only", "bypass")):
            self._checks[one].toggled.connect(
                lambda on, box=other: on and self._checks[box].setChecked(False)
            )
        return group

    # -- actions -------------------------------------------------------------

    def _toggle_audio(self) -> None:
        if self.engine.running:
            self.engine.stop()
            self.level.setValue(-60)
            self.statusBar().showMessage("Stopped")
        else:
            try:
                self.engine.start(self.source.currentData(), self.sink.currentData())
            except Exception as exc:
                self.statusBar().showMessage(f"Cannot open audio: {exc}")
                return
            self.store.setValue("input_device", self.source.currentText())
            self.store.setValue("output_device", self.sink.currentText())
            self.statusBar().showMessage(self.engine.error or "Running")
        running = self.engine.running
        self.start_button.setText("Stop" if running else "Start")
        for widget in (self.source, self.sink, self.rescan_button):
            widget.setEnabled(not running)
        self.learn_button.setEnabled(running)

    def _reset(self) -> None:
        for slider in self._sliders:
            slider.setValue(slider.default)
        for box in self._checks.values():
            box.setChecked(False)
        self.statusBar().showMessage("Filters reset to defaults")

    def _rescan(self) -> None:
        devices.rescan()
        self._fill_devices()

    def _learn(self) -> None:
        self.pipeline.start_learning()
        self._was_learning = True
        self.statusBar().showMessage("Learning noise, keep the frequency quiet…")

    def _tick(self) -> None:
        if not self.engine.running:
            return
        peak = self.engine.input_peak
        self.level.setValue(max(-60, round(20 * math.log10(max(peak, 1e-6)))))
        if self._was_learning and not self.pipeline.learning:
            self._was_learning = False
            self.pipeline.save_profile(profile_path())
            self._checks["use_profile"].setEnabled(True)
            self._checks["use_profile"].setChecked(True)
            self.statusBar().showMessage("Noise profile learned")
        elif self.engine.error:
            self.statusBar().showMessage(self.engine.error)
        self.spectrum.update()

    # -- persistence -------------------------------------------------------

    def _load_settings(self) -> Settings:
        settings = Settings()
        for field in fields(Settings):
            default = getattr(settings, field.name)
            if field.name not in ("bypass", "removed_only") and self.store.contains(field.name):
                value = self.store.value(field.name, default, type(default))
                setattr(settings, field.name, value)
        return settings

    def closeEvent(self, event) -> None:
        self.engine.stop()
        for name, value in asdict(self.pipeline.settings).items():
            self.store.setValue(name, value)
        super().closeEvent(event)
