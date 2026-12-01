from PyQt6.QtCore import Qt, pyqtSlot
from PyQt6.QtGui import QCloseEvent
from PyQt6.QtWidgets import (
    QDockWidget,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ui.base.state import State
from ui.spectral_slice.spectral_slice_plot import SpectralSlicePlot
from ui.spectral_slice.spectral_slice_view_model import SpectralSliceViewModel
from ui.spectral_slice.state.spectral_slice_state import SpectralSliceState
from ui.spectrogram.component.spectrogram_settings_form import SpectrogramSettingsForm
from ui.spectrogram.state.spectrogram_settings import SpectrogramSettingsState


class SpectralSliceWindow(QDockWidget):
    """A frame docked beside the document showing the spectrum at the mouse's
    time, with the analysis settings below the figure. It can be pulled out
    into a floating window."""

    def __init__(
        self, view_model: SpectralSliceViewModel, parent: QWidget | None = None
    ):
        super().__init__(parent)
        self.setWindowTitle(self.tr("Spectral Slice"))
        self.setAllowedAreas(
            Qt.DockWidgetArea.RightDockWidgetArea | Qt.DockWidgetArea.LeftDockWidgetArea
        )

        self.view_model = view_model
        self.view_model.subscribe(self.on_state_change)

        content = QWidget()
        layout = QVBoxLayout(content)

        self.plot = SpectralSlicePlot()
        layout.addWidget(self.plot, stretch=1)

        self.time_label = QLabel()
        self.time_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.time_label)

        self.settings_form = SpectrogramSettingsForm(view_model.spectrogram_settings)
        layout.addWidget(self.settings_form)

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        self.apply_button = QPushButton(self.tr("Apply"))
        self.apply_button.clicked.connect(self.apply_settings)
        buttons.addWidget(self.apply_button)
        layout.addLayout(buttons)

        self.setWidget(content)
        self.show_time(None)

    @pyqtSlot(object)
    def on_state_change(self, model: State):
        if isinstance(model, SpectralSliceState):
            self.plot.show_slice(model)
            self.show_time(model.t if model.is_showing else None)
        elif isinstance(model, SpectrogramSettingsState):
            self.settings_form.set_settings(model)

    def show_time(self, t: float | None):
        if t is None:
            self.time_label.setText("")
        else:
            self.time_label.setText(self.tr("Time: {:.3f} s").format(t))

    @pyqtSlot()
    def apply_settings(self):
        self.view_model.update_settings(self.settings_form.settings())

    def closeEvent(self, event: QCloseEvent | None):
        # A closed window stops following the document
        self.view_model.detach()
        super().closeEvent(event)
