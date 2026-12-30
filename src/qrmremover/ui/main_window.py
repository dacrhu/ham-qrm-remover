from __future__ import annotations

import math
from dataclasses import asdict, fields
from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, QSettings, QSize, QStandardPaths, Qt, QTimer, QUrl
from PySide6.QtGui import QColor, QDesktopServices, QFont, QKeySequence, QLinearGradient, QPainter, QPalette, QPen, QShortcut
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QSlider,
    QStyle,
    QStyleOptionSlider,
    QVBoxLayout,
    QWidget,
)

from qrmremover import __version__
from qrmremover.audio import devices
from qrmremover.audio.engine import Engine
from qrmremover.dsp.passband import MIN_WIDTH
from qrmremover.dsp.pipeline import Pipeline, Settings
from qrmremover.ui.glyphs import Glyph
from qrmremover.ui.icons import devices_icon, power_icon, reset_icon
from qrmremover.ui.meter import GainMeter, LevelMeter
from qrmremover.ui.spectrum import SpectrumWidget
from qrmremover.updates import RELEASES_PAGE_URL, UpdateChecker


TOGGLE_H = 26
VERSION_STYLE = (
    "QPushButton { color: #8a8f98; border: none; padding: 2px 4px; }"
    "QPushButton:hover { color: #3b82d6; text-decoration: underline; }"
)
#: One colour per section: title badge, frame, active switches and slider fill.
ACCENTS = {
    "1": "#d9534f",  # interference
    "2": "#d08a1e",  # passband
    "3": "#1f9e8e",  # noise reduction
    "4": "#8a5fd0",  # tone
    "5": "#3b82d6",  # anti-fading
    "6": "#5aa532",  # output
    "L": "#6b7a8f",  # level meter
}
GAP = 30  # between two stacked functions
BAND_STEP = 10  # Hz
LOW_RANGE = (0, 4000)
HIGH_RANGE = (50, 5000)
SHIFT_RANGE = (50, 4000)


class ResetSlider(QSlider):
    """Slider that jumps back to its default on double click."""

    default = 0
    accent = QColor("#3d9be0")

    # A fader: the stylesheet only gives the cap its size; groove, fill, scale
    # and cap are all painted in paintEvent.
    STYLE = """
    QSlider:vertical { min-width: 38px; }
    QSlider::groove:vertical { width: 6px; background: transparent; }
    QSlider::add-page:vertical, QSlider::sub-page:vertical { background: transparent; }
    QSlider::handle:vertical { height: 22px; margin: 0 -16px; background: transparent; }
    """

    def __init__(self, orientation) -> None:
        super().__init__(orientation)
        self.setStyleSheet(self.STYLE)

    def _origin(self) -> int:
        """Where the fill starts: zero on a +/- slider, else the bottom."""
        return 0 if self.minimum() < 0 < self.maximum() else self.minimum()

    def paintEvent(self, event) -> None:
        option = QStyleOptionSlider()
        self.initStyleOption(option)
        style = self.style()
        groove = style.subControlRect(QStyle.ComplexControl.CC_Slider, option,
                                      QStyle.SubControl.SC_SliderGroove, self)
        cap = style.subControlRect(QStyle.ComplexControl.CC_Slider, option,
                                   QStyle.SubControl.SC_SliderHandle, self)
        top = groove.top() + cap.height() / 2
        bottom = groove.bottom() - cap.height() / 2
        span = max(self.maximum() - self.minimum(), 1)

        def y(value: float) -> float:
            return bottom - (value - self.minimum()) / span * (bottom - top)

        x = groove.center().x()
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        ink = self.palette().color(QPalette.ColorRole.WindowText)
        enabled = self.isEnabled()
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#5a5d63") if enabled else QColor("#8a8d92"))
        p.drawRoundedRect(QRectF(x - 3, top - 3, 6, bottom - top + 6), 3, 3)
        fill = QRectF(x - 3, min(y(self.value()), y(self._origin())), 6,
                      abs(y(self.value()) - y(self._origin())))
        p.setBrush(self.accent if enabled else self.accent.lighter(130))
        p.drawRect(fill)
        # Scale: a tick every tenth, longer at the origin and the ends.
        for i in range(11):
            value = self.minimum() + span * i / 10
            long = i in (0, 10) or abs(value - self._origin()) < span / 20
            tick = QColor(ink)
            tick.setAlpha(150 if long else 80)
            p.setPen(QPen(tick, 1))
            length = 7 if long else 4
            p.drawLine(QPointF(x - 5 - length, y(value)), QPointF(x - 5, y(value)))
            p.drawLine(QPointF(x + 5, y(value)), QPointF(x + 5 + length, y(value)))
        self._paint_cap(p, QRectF(cap).center(), enabled)
        p.end()

    def _paint_cap(self, p: QPainter, center: QPointF, enabled: bool) -> None:
        """Fader cap: shadow, metallic body, top highlight, two engraved
        ribs and a line in the section colour that marks the value."""
        r = QRectF(center.x() - 17, center.y() - 10, 34, 20)
        p.setOpacity(1.0 if enabled else 0.5)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(0, 0, 0, 70))
        p.drawRoundedRect(r.translated(0, 2).adjusted(-1, 0, 1, 0), 6, 6)

        light, mid, dark = ("#ffffff", "#dde0e5", "#aeb2ba") if self.underMouse() else (
            "#f6f7f9", "#d3d6db", "#9da1a9")
        if self.isSliderDown():
            light, mid, dark = "#d9dce1", "#bfc3ca", "#8c9099"
        body = QLinearGradient(r.topLeft(), r.bottomLeft())
        body.setColorAt(0.0, QColor(light))
        body.setColorAt(0.5, QColor(mid))
        body.setColorAt(1.0, QColor(dark))
        p.setBrush(body)
        p.setPen(QPen(QColor(28, 30, 34, 210), 1))
        p.drawRoundedRect(r, 6, 6)

        p.setPen(QPen(QColor(255, 255, 255, 190), 1))  # top highlight
        p.drawLine(QPointF(r.left() + 5, r.top() + 1.5), QPointF(r.right() - 5, r.top() + 1.5))
        for dy in (-5.0, 5.0):  # engraved ribs
            y = center.y() + dy
            p.setPen(QPen(QColor(0, 0, 0, 80), 1))
            p.drawLine(QPointF(r.left() + 6, y), QPointF(r.right() - 6, y))
            p.setPen(QPen(QColor(255, 255, 255, 170), 1))
            p.drawLine(QPointF(r.left() + 6, y + 1), QPointF(r.right() - 6, y + 1))

        for width, color in ((4.5, QColor(0, 0, 0, 150)), (2.5, self.accent)):
            pen = QPen(color, width)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            p.setPen(pen)
            p.drawLine(QPointF(r.left() + 5, center.y()), QPointF(r.right() - 5, center.y()))
        p.setOpacity(1.0)

    def mouseDoubleClickEvent(self, event) -> None:
        self.setValue(self.default)

    #: One step per wheel notch instead of Qt's three, for fine tuning.
    fine = False

    def wheelEvent(self, event) -> None:
        if not self.fine:
            super().wheelEvent(event)
            return
        notches = event.angleDelta().y() / 120
        if notches and self.isEnabled():
            step = max(round(abs(notches)), 1)
            self.setValue(self.value() + (step if notches > 0 else -step))
        event.accept()


def frame_style(accent: str) -> str:
    """Framed box with the title as a filled badge in the accent colour."""
    return f"""
        QGroupBox {{ border: 1px solid {accent}; border-radius: 6px;
                    margin-top: 16px; padding-top: 10px; }}
        QGroupBox::title {{ subcontrol-origin: margin; subcontrol-position: top left;
                           left: 8px; padding: 2px 10px; border-radius: 4px;
                           background: {accent}; color: white; font-weight: bold; }}
    """


def to_db(peak: float) -> float:
    return 20 * math.log10(max(peak, 1e-6))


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
        self._checks: dict[str, QPushButton] = {}
        self._glyphs: list[Glyph] = []
        self._sliders: list[ResetSlider] = []
        self._accent = ACCENTS["1"]
        self._toggles: list[QPushButton] = []  # all get the width of the longest
        self._was_learning = False
        self._error = ""
        self._learn_shown = False
        self._update_url: str | None = None
        self._ticks = 0

        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)
        layout.addLayout(self._build_devices())

        # Spectrum and sections on the left, the level meter beside them.
        body = QHBoxLayout()
        main = QVBoxLayout()
        self.spectrum = SpectrumWidget(self.pipeline)
        main.addWidget(self.spectrum, stretch=1)

        # Numbered along the signal path, left to right.
        sections = QHBoxLayout()
        for build in (
            self._build_interference, self._build_passband, self._build_noise,
            self._build_tone, self._build_leveler, self._build_output,
        ):
            sections.addWidget(build())
        main.addLayout(sections, stretch=3)
        body.addLayout(main, stretch=1)

        body.addWidget(self._build_level())
        layout.addLayout(body, stretch=1)
        width = max(button.sizeHint().width() for button in self._toggles) + 6
        for button in self._toggles:
            button.setFixedWidth(width)

        QShortcut(QKeySequence(Qt.Key.Key_Space), self, self._checks["bypass"].toggle)
        QShortcut(QKeySequence(Qt.Key.Key_N), self, self._checks["removed_only"].toggle)
        self.timer = QTimer(self, interval=50, timeout=self._tick)
        self.timer.start()

    # -- construction ------------------------------------------------------

    def _build_devices(self) -> QHBoxLayout:
        """Top bar: Start, a button for the audio devices (set once, rarely
        touched again) and a one-line summary of the current choice."""
        self.source = QComboBox()
        self.sink = QComboBox()
        self.rescan_button = QPushButton("Rescan", clicked=self._rescan)
        self.rescan_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._fill_devices()

        self.device_dialog = QDialog(self)
        self.device_dialog.setWindowTitle("Audio devices")
        grid = QGridLayout(self.device_dialog)
        grid.addWidget(QLabel("Radio audio in"), 0, 0)
        grid.addWidget(self.source, 0, 1)
        grid.addWidget(QLabel("Listen on"), 1, 0)
        grid.addWidget(self.sink, 1, 1)
        grid.addWidget(self.rescan_button, 0, 2)
        close = QPushButton("Close", clicked=self.device_dialog.accept)
        grid.addWidget(close, 2, 2)
        grid.setColumnStretch(1, 1)
        self.device_dialog.setMinimumWidth(520)

        self.start_button = QPushButton("Start", clicked=self._toggle_audio)
        self.start_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.start_button.setIconSize(QSize(18, 18))
        self.start_button.setMinimumSize(110, 32)
        self._style_start(False)
        ink = self.palette().color(QPalette.ColorRole.WindowText)
        self.reset_button = QPushButton(" Reset filters", clicked=self._reset)
        self.reset_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.reset_button.setIcon(reset_icon(ink))
        self.reset_button.setIconSize(QSize(18, 18))
        self.reset_button.setMinimumHeight(32)
        self.reset_button.setToolTip(
            "Turn every filter off and set every slider to its default "
            "(double-click a slider to reset just that one)"
        )
        self.devices_button = QPushButton(" Audio devices", clicked=self.device_dialog.exec)
        self.devices_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.devices_button.setIcon(devices_icon(ink))
        self.devices_button.setIconSize(QSize(18, 18))
        self.devices_button.setMinimumHeight(32)
        self.device_summary = QLabel()
        self.device_summary.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        for combo in (self.source, self.sink):
            combo.currentIndexChanged.connect(self._update_summary)
        self._update_summary()

        bar = QHBoxLayout()
        bar.addWidget(self.start_button)
        bar.addWidget(self.reset_button)
        bar.addWidget(self.devices_button)
        bar.addWidget(self.device_summary, stretch=1)
        self.version_button = QPushButton(f"v{__version__}", clicked=self._show_about)
        self.version_button.setFlat(True)
        self.version_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.version_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.version_button.setToolTip("About")
        small = QFont(self.version_button.font())
        small.setPointSizeF(small.pointSizeF() * 0.8)
        self.version_button.setFont(small)  # a quiet label, not a control
        self.version_button.setStyleSheet(VERSION_STYLE)
        bar.addWidget(self.version_button)
        return bar

    def _style_start(self, running: bool) -> None:
        """Green "Start" while stopped, red "Stop" while running, with a power icon."""
        color = "#d9534f" if running else "#2fa84f"
        self.start_button.setText("Stop" if running else "Start")
        self.start_button.setIcon(power_icon(QColor("white")))
        self.start_button.setStyleSheet(
            f"QPushButton {{ background: {color}; color: white; font-weight: bold;"
            f" border: 1px solid {QColor(color).darker(140).name()}; border-radius: 5px;"
            f" padding: 4px 14px; }}"
            f"QPushButton:hover {{ background: {QColor(color).lighter(115).name()}; }}"
            f"QPushButton:pressed {{ background: {QColor(color).darker(115).name()}; }}"
        )

    def _update_summary(self) -> None:
        """The chosen devices; a problem replaces them, in red."""
        text = f"{self.source.currentText()}  →  {self.sink.currentText()}"
        if self._error:
            self.device_summary.setText(self._error)
            self.device_summary.setToolTip(self._error)
            self.device_summary.setStyleSheet("color: #d9534f; font-weight: bold;")
        else:
            self.device_summary.setText(text)
            self.device_summary.setToolTip(f"Radio audio in → listen on\n{text}")
            self.device_summary.setStyleSheet("")

    # -- version and updates ---------------------------------------------------

    def start_update_check(self) -> None:
        """Ask GitHub, off the GUI thread, whether a newer release exists.
        Called once after the window is shown, never from tests or --smoke-test."""
        if not self.store.value("check_for_updates", True, bool):
            return
        self._update_checker = UpdateChecker(__version__, self)
        self._update_checker.update_available.connect(self._on_update_available)
        self._update_checker.start()

    def _on_update_available(self, tag: str, url: str) -> None:
        self._update_url = url
        self.version_button.setText(f"v{__version__}  ·  {tag} available")
        self.version_button.setToolTip("A newer version is available. Click for details.")
        self.version_button.setStyleSheet(VERSION_STYLE + "QPushButton { color: #d08a1e; }")
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Information)
        box.setWindowTitle("Update available")
        box.setText(f"A newer version of HAM QRM Remover is available: {tag} "
                    f"(you have v{__version__}).")
        download = box.addButton("Download", QMessageBox.ButtonRole.AcceptRole)
        box.addButton("Later", QMessageBox.ButtonRole.RejectRole)
        box.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        box.finished.connect(
            lambda _result: QDesktopServices.openUrl(QUrl(url)) if box.clickedButton() is download
            else None
        )
        box.open()  # not exec(): never block the audio UI while waiting for an answer

    def _show_about(self) -> None:
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Information)
        box.setWindowTitle("About")
        box.setText(f"<b>HAM QRM Remover</b> v{__version__}")
        box.setInformativeText(
            f'Live noise and interference removal for HF voice.<br>'
            f'<a href="{RELEASES_PAGE_URL}">{RELEASES_PAGE_URL}</a>'
        )
        check = QCheckBox("Check for a newer version at startup")
        check.setChecked(self.store.value("check_for_updates", True, bool))
        box.setCheckBox(check)
        if getattr(self, "_update_url", None):
            download = box.addButton("Download update", QMessageBox.ButtonRole.AcceptRole)
        else:
            download = None
        box.addButton("Close", QMessageBox.ButtonRole.RejectRole)
        box.exec()
        self.store.setValue("check_for_updates", check.isChecked())
        if download is not None and box.clickedButton() is download:
            QDesktopServices.openUrl(QUrl(self._update_url))

    def _show_leveler_state(self, blink: bool = True) -> None:
        """A lamp: grey = off, amber (blinking) = still learning the station's
        level, green = ready."""
        if not self.pipeline.settings.leveler:
            color, text, tip = "#8a8f98", "off", "The leveler is switched off"
        elif self.pipeline.leveler_learning:
            color, text = ("#e0a020" if blink else "#7a5a10"), "learning"
            tip = ("Learning the station's usual level. Give it a few seconds of speech; "
                   "it works meanwhile, but a fade that started before may be under-corrected.")
        else:
            color, text, tip = "#3ddc84", "ready", "The station's usual level is known"
        self.leveler_state.setText(f'<span style="color:{color}">●</span> {text}')
        self.leveler_state.setToolTip(tip)

    def _show_learning(self) -> None:
        """While the noise is learned, the button fills up like a progress bar."""
        if self.pipeline.learning:
            done = min(max(self.pipeline.learn_progress, 0.0), 0.995)
            accent = ACCENTS["3"]
            self.learn_button.setText("Learning…")
            self.learn_button.setStyleSheet(
                "QPushButton { color: white; border: 1px solid "
                f"{QColor(accent).darker(140).name()}; border-radius: 4px;"
                " background: qlineargradient(x1:0, y1:0, x2:1, y2:0,"
                f" stop:0 {accent}, stop:{done:.3f} {accent},"
                f" stop:{done + 0.004:.3f} #6e757c, stop:1 #6e757c); }}"
            )
            self._learn_shown = True
        elif self._learn_shown:
            self._learn_shown = False
            self.learn_button.setText("Learn noise")
            self.learn_button.setStyleSheet("")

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

    def _toggle(self, label: str, tip: str = "") -> QPushButton:
        """A switch as a checkable button: every one has the same size, so the
        columns line up, and an active one is easy to spot."""
        button = QPushButton(label)
        button.setCheckable(True)
        button.setFocusPolicy(Qt.FocusPolicy.NoFocus)  # Space is the bypass key
        button.setFixedHeight(TOGGLE_H)
        self._toggles.append(button)
        accent = QColor(self._accent)
        button.setStyleSheet(
            f"QPushButton:checked {{ background: {accent.name()}; color: white;"
            f" border: 1px solid {accent.darker(140).name()}; }}"
        )
        if tip:
            button.setToolTip(tip)
        return button

    def _check(self, layout, label: str, name: str, glyph: bool = True, tip: str = "") -> QPushButton:
        """A switch for the setting `name`; with `glyph` its pictogram sits
        right below it (a slider column brings its own pictogram)."""
        box = self._toggle(label, tip)
        box.setChecked(getattr(self.pipeline.settings, name))

        def toggled(on: bool) -> None:
            setattr(self.pipeline.settings, name, on)
            self._refresh_glyphs()

        box.toggled.connect(toggled)
        self._checks[name] = box
        layout.addWidget(box, alignment=Qt.AlignmentFlag.AlignHCenter)
        if glyph:
            layout.addWidget(self._glyph(name, gate=name), alignment=Qt.AlignmentFlag.AlignHCenter)
        return box

    def _spacer(self, layout) -> None:
        """Takes the place of a switch, so pictograms line up across sections."""
        spacer = QWidget()
        spacer.setFixedSize(1, TOGGLE_H)
        layout.addWidget(spacer, alignment=Qt.AlignmentFlag.AlignHCenter)

    def _slider(self, layout, label: str, name: str, low: float, high: float,
                step: float, unit: str, gate: str | None = None,
                tip: str = "") -> tuple[ResetSlider, QLabel]:
        """A vertical slider: pictogram, value, slider, name (top to bottom)."""
        title = QLabel(label)
        title.setAlignment(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop)
        title.setWordWrap(True)
        title.setToolTip(tip or label)
        value = QLabel()
        value.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        slider = ResetSlider(Qt.Orientation.Vertical)
        slider.accent = QColor(self._accent)
        slider.setMinimumHeight(260)
        slider.setToolTip(tip or label)
        slider.setRange(round(low / step), round(high / step))
        slider.default = min(max(round(getattr(Settings(), name) / step), slider.minimum()),
                             slider.maximum())
        self._sliders.append(slider)
        slider.setValue(round(getattr(self.pipeline.settings, name) / step))

        def changed(position: int) -> None:
            if name in ("low_cut", "high_cut"):
                return  # see _move_band: the two depend on each other
            setattr(self.pipeline.settings, name, position * step)
            value.setText(f"{position * step:g} {unit}")
            self._refresh_glyphs()

        slider.valueChanged.connect(changed)
        changed(slider.value())
        column = layout  # a slider is one column: pictogram, value, slider, name
        column.addWidget(self._glyph(name, gate), alignment=Qt.AlignmentFlag.AlignHCenter)
        column.addWidget(value)
        column.addWidget(slider, stretch=1, alignment=Qt.AlignmentFlag.AlignHCenter)
        column.addWidget(title)
        return slider, value

    def _group(self, title: str) -> tuple[QGroupBox, QHBoxLayout]:
        group = QGroupBox(title)
        self._accent = ACCENTS[title[0]]
        group.setStyleSheet(frame_style(self._accent))
        columns = QHBoxLayout(group)
        columns.setSpacing(6)
        return group, columns

    def _column(self, columns: QHBoxLayout) -> QVBoxLayout:
        column = QVBoxLayout()
        column.setSpacing(9)
        columns.addLayout(column)
        return column

    def _plain(self, columns: QHBoxLayout, *args, **kwargs) -> None:
        """A slider column without a switch."""
        column = self._column(columns)
        self._spacer(column)
        self._slider(column, *args, **kwargs)

    def _build_level(self) -> QGroupBox:
        group = QGroupBox("Level")
        group.setStyleSheet(frame_style(ACCENTS["L"]))
        column = QVBoxLayout(group)
        self.level = LevelMeter()
        column.addWidget(self.level)
        return group

    def _build_interference(self) -> QGroupBox:
        group, columns = self._group("1 · Interference")
        column = self._column(columns)
        self._check(column, "Blanker", "blanker", glyph=False, tip="Impulse blanker")
        self._slider(column, "Threshold", "blanker_threshold", 3, 12, 0.5, "×", gate="blanker",
                     tip="Blanker threshold (lower = stronger; 5 or lower also limits pulse bursts)")
        column = self._column(columns)
        self._check(column, "Crash limiter", "crash_limiter", glyph=False,
                    tip="Static crash limiter (lightning)")
        self._slider(column, "Over peaks", "crash_threshold_db", 0, 18, 1, "dB",
                     gate="crash_limiter", tip="Duck bursts this far above recent speech peaks")
        column = self._column(columns)
        self._check(column, "Buzz gate", "periodic_gate", tip="50/60 Hz pulsed noise")
        column.addSpacing(GAP)
        self._check(column, "Auto notch", "auto_notch", tip="Carriers and whistles")
        column.addStretch()
        return group

    def _build_passband(self) -> QGroupBox:
        group, columns = self._group("2 · Passband")
        settings = self.pipeline.settings
        self._band: dict[str, tuple[ResetSlider, QLabel]] = {}
        for label, name, limits, tip in (
            ("Low cut", "low_cut", LOW_RANGE, "Lower edge of the passband"),
            ("High cut", "high_cut", HIGH_RANGE, "Upper edge of the passband"),
        ):
            column = self._column(columns)
            self._spacer(column)
            self._band[name] = self._slider(column, label, name, *limits, BAND_STEP, "Hz", tip=tip)

        column = self._column(columns)
        link = self._check(column, "Link", "passband_link", glyph=False,
                           tip="Lock the width and cut sharply outside it (adds about 40 ms delay)")
        # The shift is not a setting of its own, it is read from the two cuts.
        value = QLabel()
        value.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        shift = ResetSlider(Qt.Orientation.Vertical)
        shift.accent = QColor(self._accent)
        shift.setMinimumHeight(260)
        shift.setRange(SHIFT_RANGE[0] // BAND_STEP, SHIFT_RANGE[1] // BAND_STEP)
        defaults = Settings()
        shift.default = round((defaults.low_cut + defaults.high_cut) / 2 / BAND_STEP)
        title = QLabel("Shift")
        title.setAlignment(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop)
        for widget in (shift, title):
            widget.setToolTip("Move the whole passband up or down (needs Link)")
        column.addWidget(self._glyph("shift", "passband_link"),
                         alignment=Qt.AlignmentFlag.AlignHCenter)
        column.addWidget(value)
        column.addWidget(shift, stretch=1, alignment=Qt.AlignmentFlag.AlignHCenter)
        column.addWidget(title)
        self._band["shift"] = (shift, value)

        for name, (slider, _label) in self._band.items():
            slider.fine = True
            slider.valueChanged.connect(lambda position, key=name: self._move_band(key, position))
        link.toggled.connect(shift.setEnabled)
        shift.setEnabled(settings.passband_link)
        self._set_band(settings.low_cut, settings.high_cut)
        return group

    def _move_band(self, key: str, position: int) -> None:
        """A passband slider moved: work out both cuts from it."""
        s = self.pipeline.settings
        value = position * BAND_STEP
        width = s.high_cut - s.low_cut
        if s.passband_link:
            if key == "high_cut":
                value -= width
            elif key == "shift":
                value -= width // (2 * BAND_STEP) * BAND_STEP
            lowest = max(LOW_RANGE[0], HIGH_RANGE[0] - width)
            low = min(max(value, lowest), LOW_RANGE[1], HIGH_RANGE[1] - width)
            self._set_band(low, low + width)
        elif key == "low_cut":
            self._set_band(value, max(s.high_cut, value + MIN_WIDTH))
        elif key == "high_cut":
            low = max(min(s.low_cut, value - MIN_WIDTH), LOW_RANGE[0])
            self._set_band(low, max(value, low + MIN_WIDTH))

    def _set_band(self, low: float, high: float) -> None:
        s = self.pipeline.settings
        s.low_cut, s.high_cut = float(low), float(high)
        offset = (high - low) // (2 * BAND_STEP) * BAND_STEP
        for key, position, shown in (
            ("low_cut", low, low),
            ("high_cut", high, high),
            ("shift", low + offset, (low + high) / 2),
        ):
            slider, label = self._band[key]
            slider.blockSignals(True)
            slider.setValue(round(position / BAND_STEP))
            slider.blockSignals(False)
            slider.update()
            label.setText(f"{shown:g} Hz")
        self._refresh_glyphs()

    def _build_noise(self) -> QGroupBox:
        group, columns = self._group("3 · Noise reduction")
        column = self._column(columns)
        self._check(column, "Noise red.", "noise_reduction", glyph=False, tip="Noise reduction")
        self._slider(column, "Depth", "reduction_db", 0, 30, 1, "dB", gate="noise_reduction")
        column = self._column(columns)
        self.learn_button = QPushButton("Learn noise", clicked=self._learn)
        self.learn_button.setFixedHeight(TOGGLE_H)
        self._toggles.append(self.learn_button)
        self.learn_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.learn_button.setToolTip("Press while only noise is on the frequency (2 s)")
        self.learn_button.setEnabled(False)
        column.addWidget(self.learn_button, alignment=Qt.AlignmentFlag.AlignHCenter)
        self._check(column, "Use profile", "use_profile", tip="Use the learned noise profile")
        column.addSpacing(GAP)
        self._check(column, "Follows level", "follow_level",
                    tip="Profile follows the noise level")
        self._checks["use_profile"].setEnabled(self.pipeline.profile is not None)
        column.addStretch()
        return group

    def _build_tone(self) -> QGroupBox:
        group, columns = self._group("4 · Tone")
        for args in (
            ("Contour", "contour_db", -24, 24, 1, "dB"),
            ("Freq", "contour_hz", 300, 3000, 100, "Hz"),
            ("Width", "contour_width", 0.25, 3, 0.25, "oct"),
        ):
            self._plain(columns, *args)
        columns.addSpacing(2 * GAP)  # the three contour sliders belong together
        self._plain(columns, "Treble", "treble_db", -24, 24, 1, "dB")
        return group

    def _build_leveler(self) -> QGroupBox:
        group, columns = self._group("5 · Anti-fading")
        column = self._column(columns)
        self._check(column, "Leveler", "leveler", glyph=False,
                    tip="Holds the speech level steady while the signal fades (QSB)")
        self._checks["leveler"].toggled.connect(lambda _on: self._show_leveler_state())
        self._slider(column, "Strength", "leveler_strength", 0, 100, 5, "%", gate="leveler",
                     tip="How much of the fading is corrected (100 % = fully)")
        # What the leveler adds right now, so its work can be watched.
        column = self._column(columns)
        self.leveler_state = QLabel()  # where the switch is in the other column
        self.leveler_state.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.leveler_state.setFixedHeight(TOGGLE_H)
        self.leveler_state.setMinimumWidth(72)  # room for "learning"
        column.addWidget(self.leveler_state)
        self._show_leveler_state()
        self.leveler_readout = QLabel("+0 dB")
        self.leveler_readout.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        self.leveler_readout.setToolTip("Gain the leveler adds now")
        column.addSpacing(44)  # beside the slider's value, below its pictogram
        column.addWidget(self.leveler_readout)
        self.leveler_meter = GainMeter(QColor(self._accent))
        column.addWidget(self.leveler_meter, stretch=1, alignment=Qt.AlignmentFlag.AlignHCenter)
        title = QLabel("Gain")
        title.setAlignment(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop)
        column.addWidget(title)
        return group

    def _build_output(self) -> QGroupBox:
        group, columns = self._group("6 · Output")
        self._plain(columns, "Gain", "gain_db", -20, 20, 1, "dB", tip="Output gain")
        column = self._column(columns)
        self._check(column, "Bypass", "bypass", tip="Hear the original (Space)")
        column.addSpacing(GAP)
        self._check(column, "Removed", "removed_only", tip="Hear only what is removed (N)")
        column.addStretch()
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
            self.level.reset()
            self._error = ""
        else:
            try:
                self.engine.start(self.source.currentData(), self.sink.currentData())
            except Exception as exc:
                self._error = f"Cannot open audio: {exc}"
                self._update_summary()
                return
            self._error = ""
            self.store.setValue("input_device", self.source.currentText())
            self.store.setValue("output_device", self.sink.currentText())
        running = self.engine.running
        self._style_start(running)
        for widget in (self.source, self.sink, self.rescan_button):
            widget.setEnabled(not running)
        self.learn_button.setEnabled(running)
        self._update_summary()

    def _reset(self) -> None:
        for box in self._checks.values():
            box.setChecked(False)
        for slider in self._sliders:
            slider.setValue(slider.default)

    def _rescan(self) -> None:
        devices.rescan()
        self._fill_devices()

    def _learn(self) -> None:
        if self.pipeline.learning:
            return
        self.pipeline.start_learning()
        self._was_learning = True

    def _tick(self) -> None:
        if not self.engine.running:
            return
        self.level.update_levels(to_db(self.engine.input_peak), to_db(self.engine.output_peak))
        if self._was_learning and not self.pipeline.learning:
            self._was_learning = False
            self.pipeline.save_profile(profile_path())
            self._checks["use_profile"].setEnabled(True)
            self._checks["use_profile"].setChecked(True)
        elif self.engine.error and self.engine.error != self._error:
            self._error = self.engine.error
            self._update_summary()
        self._show_learning()
        self._ticks += 1
        self._show_leveler_state(blink=self._ticks // 5 % 2 == 0)  # about 2.5 times a second
        gain = self.pipeline.leveler_gain_db
        self.leveler_meter.set_gain(gain)
        self.leveler_readout.setText(f"+{gain:.0f} dB")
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
