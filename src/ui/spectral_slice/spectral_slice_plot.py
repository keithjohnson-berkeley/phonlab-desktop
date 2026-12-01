import pyqtgraph as pg
from PyQt6 import sip
from PyQt6.QtCore import QSize, Qt
from PyQt6.QtGui import QResizeEvent
from PyQt6.QtWidgets import QWidget

from res.constants import (
    GOLDEN_RATIO,
    MAX_SGRAM_LENGTH,
    SPECTRAL_SLICE_SIZE,
    SPECTRUM_COLORS,
)
from ui.spectral_slice.state.spectral_slice_state import SpectralSliceState

AXIS_MARGIN = 12  # px of space around the axes
LEFT_AXIS_WIDTH = 60
BOTTOM_AXIS_HEIGHT = 40


class SpectralSlicePlot(pg.GraphicsLayoutWidget):
    """Amplitude (dB) against frequency, with the axes box GOLDEN_RATIO times
    as wide as it is tall, centered in the widget."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setBackground("w")

        self.plot_item = self.addPlot(row=0, col=0)
        self.plot_item.setMenuEnabled(False)
        self.plot_item.hideButtons()
        self.plot_item.setMouseEnabled(x=False, y=False)
        self.plot_item.showGrid(x=True, y=True, alpha=0.3)

        self.plot_item.setLabel("bottom", self.tr("Frequency"), units="Hz")
        self.plot_item.setLabel("left", self.tr("Amplitude"), units="dB")
        for name in ("bottom", "left"):
            self.plot_item.getAxis(name).enableAutoSIPrefix(False)
        self.plot_item.getAxis("left").setWidth(LEFT_AXIS_WIDTH)
        self.plot_item.getAxis("bottom").setHeight(BOTTOM_AXIS_HEIGHT)

        self.curves = [
            self.plot_item.plot(pen=pg.mkPen(color, width=1.5))
            for color in SPECTRUM_COLORS
        ]
        # Where the mouse is, in frequency, over the spectrogram
        self.cursor_line = pg.InfiniteLine(
            angle=90,
            movable=False,
            pen=pg.mkPen("k", width=1, style=Qt.PenStyle.DashLine),
        )
        self.cursor_line.setZValue(10)
        self.plot_item.addItem(self.cursor_line, ignoreBounds=True)
        self.cursor_line.setVisible(False)

        self.setMinimumSize(*(int(side * 0.75) for side in SPECTRAL_SLICE_SIZE))

        self.message = pg.TextItem(
            self.tr(
                "Show the spectrogram, and zoom to\na chunk of {} seconds or shorter"
            ).format(MAX_SGRAM_LENGTH),
            color="#A0A0A0",
            anchor=(0.5, 0.5),
        )
        self.plot_item.getViewBox().addItem(self.message, ignoreBounds=True)
        self.show_slice(SpectralSliceState())

    def sizeHint(self) -> QSize:
        return QSize(*SPECTRAL_SLICE_SIZE)

    def show_slice(self, state: SpectralSliceState):
        self.message.setVisible(not state.is_showing)
        self.show_cursor(state)

        for curve, spectrum in zip(self.curves, state.spectra):
            if spectrum.is_showing:
                curve.setData(spectrum.f, spectrum.level)
            else:
                curve.setData([], [])

        if not state.is_showing:
            self.plot_item.setRange(xRange=(0, 1), yRange=(0, 1), padding=0)
            self.message.setPos(0.5, 0.5)
            return

        top_frequency = max(float(s.f[-1]) for s in state.spectra if s.is_showing)
        self.plot_item.setRange(
            xRange=(0.0, top_frequency),
            yRange=(state.level_min, state.level_max),
            padding=0,
        )

    def show_cursor(self, state: SpectralSliceState):
        """Draw the cursor frequency, if it is within the spectra's range"""
        frequency = state.cursor_frequency
        top = max((float(s.f[-1]) for s in state.spectra if s.is_showing), default=0.0)
        is_visible = (
            state.is_showing and frequency is not None and 0 <= frequency <= top
        )
        self.cursor_line.setVisible(is_visible)
        if is_visible and frequency is not None:
            self.cursor_line.setPos(frequency)

    def axes_box_size(self) -> tuple[float, float]:
        """The (width, height) in px the axes box gets in the current widget size"""
        self.ci.layout.activate()
        rect = self.plot_item.getViewBox().sceneBoundingRect()
        return rect.width(), rect.height()

    def resizeEvent(self, ev: QResizeEvent | None):
        super().resizeEvent(ev)
        self._fit_axes_box()

    def _fit_axes_box(self):
        """Margin the plot so the axes box has the golden ratio"""
        if not hasattr(self, "plot_item") or sip.isdeleted(self.ci.layout):
            return  # pyqtgraph resizes while constructing and tearing down
        width, height = self.viewport().width(), self.viewport().height()

        box_w = min(
            width - LEFT_AXIS_WIDTH - 2 * AXIS_MARGIN,
            (height - BOTTOM_AXIS_HEIGHT - 2 * AXIS_MARGIN) * GOLDEN_RATIO,
        )
        if box_w <= 0:
            return
        box_h = box_w / GOLDEN_RATIO

        # Whatever the box leaves over is split evenly around the plot
        side = (width - LEFT_AXIS_WIDTH - box_w) / 2
        top = (height - BOTTOM_AXIS_HEIGHT - box_h) / 2
        self.ci.layout.setContentsMargins(side, top, side, top)
