import pyqtgraph as pg
from PyQt6 import sip
from PyQt6.QtGui import QResizeEvent
from PyQt6.QtWidgets import QWidget

from res.constants import GOLDEN_RATIO, MAX_SGRAM_LENGTH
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

        self.curve = self.plot_item.plot(pen=pg.mkPen("b", width=1.5))

        self.message = pg.TextItem(
            self.tr(
                "Show the spectrogram, and zoom to\na chunk of {} seconds or shorter"
            ).format(MAX_SGRAM_LENGTH),
            color="#A0A0A0",
            anchor=(0.5, 0.5),
        )
        self.plot_item.getViewBox().addItem(self.message, ignoreBounds=True)
        self.show_slice(SpectralSliceState())

    def show_slice(self, state: SpectralSliceState):
        self.message.setVisible(not state.is_showing)

        if not state.is_showing:
            self.curve.setData([], [])
            self.plot_item.setRange(xRange=(0, 1), yRange=(0, 1), padding=0)
            self.message.setPos(0.5, 0.5)
            return

        self.curve.setData(state.f, state.level)
        self.plot_item.setRange(
            xRange=(float(state.f[0]), float(state.f[-1])),
            yRange=(state.level_min, state.level_max),
            padding=0,
        )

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
