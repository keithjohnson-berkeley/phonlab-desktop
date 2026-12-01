from PyQt6.QtCore import Qt, pyqtSlot
from PyQt6.QtGui import QCloseEvent
from PyQt6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from res.constants import SPECTRUM_COLORS
from ui.base.state import State
from ui.spectral_slice.spectral_slice_plot import SpectralSlicePlot
from ui.spectral_slice.spectral_slice_view_model import SpectralSliceViewModel
from ui.spectral_slice.state.spectral_slice_state import (
    SpectralSliceState,
    SpectrumSettingsState,
)
from ui.spectrogram.component.spectrogram_settings_form import SpectrogramSettingsForm


def tab_style(color: str) -> str:
    return f"""
        QPushButton {{
            color: {color}; background: transparent; padding: 4px 14px;
            border: 2px solid {color}; border-top: none;
            border-bottom-left-radius: 6px; border-bottom-right-radius: 6px;
        }}
        QPushButton:checked {{ color: white; background: {color}; }}
    """


class SpectralSliceWindow(QWidget):
    """A floating window showing the spectrum at the mouse's time (or the
    mark's) in the document, for up to two sets of analysis settings, drawn in
    different colors.

    The tabs along the bottom, in the colors of their spectra, open the
    settings of each below the figure; only one is open at a time, and the
    window grows to hold it.
    """

    def __init__(
        self, view_model: SpectralSliceViewModel, parent: QWidget | None = None
    ):
        super().__init__(parent, Qt.WindowType.Tool)
        self.setWindowTitle(self.tr("Spectral Slice"))

        self.view_model = view_model
        self.view_model.subscribe(self.on_state_change)

        layout = QVBoxLayout(self)

        self.plot = SpectralSlicePlot()
        layout.addWidget(self.plot, stretch=1)

        self.time_label = QLabel()
        self.time_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.time_label)

        # -- settings, one set for each tab --
        self.settings_panel = QFrame()
        self.settings_panel.setObjectName("settings_panel")
        panel_layout = QVBoxLayout(self.settings_panel)

        self.forms = [
            SpectrogramSettingsForm(view_model.spectrogram_settings(index))
            for index in (0, 1)
        ]
        self.second_checkbox = QCheckBox(self.tr("Plot spectrum 2"))
        self.second_checkbox.toggled.connect(self.view_model.set_second_enabled)
        self.form_groups = [QWidget(), QWidget()]
        for group, form in zip(self.form_groups, self.forms):
            group_layout = QVBoxLayout(group)
            group_layout.setContentsMargins(0, 0, 0, 0)
            if form is self.forms[1]:
                group_layout.addWidget(self.second_checkbox)
            group_layout.addWidget(form)
            panel_layout.addWidget(group)
            form.type_dropdown.currentIndexChanged.connect(self.fit_to_panel)

        self.apply_button = QPushButton(self.tr("Apply"))
        self.apply_button.clicked.connect(self.apply_settings)
        apply_row = QHBoxLayout()
        apply_row.addStretch(1)
        apply_row.addWidget(self.apply_button)
        panel_layout.addLayout(apply_row)

        layout.addWidget(self.settings_panel)
        self.settings_panel.hide()

        # -- tabs --
        self.tabs = [
            QPushButton(self.tr("Spectrum {}").format(number)) for number in (1, 2)
        ]
        tab_row = QHBoxLayout()
        tab_row.addStretch(1)
        # Not exclusive: clicking the open tab closes it
        self.tab_group = QButtonGroup(self)
        self.tab_group.setExclusive(False)
        for index, (tab, color) in enumerate(zip(self.tabs, SPECTRUM_COLORS)):
            tab.setCheckable(True)
            tab.setStyleSheet(tab_style(color))
            tab.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            self.tab_group.addButton(tab, index)
            tab_row.addWidget(tab)
        tab_row.addStretch(1)
        layout.addLayout(tab_row)
        self.tab_group.idClicked.connect(self.toggle_tab)

        self.open_tab: int | None = None
        self._panel_extra = 0  # window height added by the open settings

        self.show_time(None)

    @pyqtSlot(object)
    def on_state_change(self, model: State):
        if isinstance(model, SpectralSliceState):
            self.plot.show_slice(model)
            self.show_time(
                model.t if model.is_showing else None,
                model.is_at_mark,
                model.cursor_frequency if model.is_showing else None,
            )
        elif isinstance(model, SpectrumSettingsState):
            self.forms[model.index].set_settings(model.settings)

    def show_time(
        self,
        t: float | None,
        is_at_mark: bool = False,
        frequency: float | None = None,
    ):
        if t is None:
            self.time_label.setText("")
            return
        if is_at_mark:
            text = self.tr("Mark: {:.3f} s").format(t)
        else:
            text = self.tr("Time: {:.3f} s").format(t)
        if frequency is not None:
            text += self.tr(", frequency: {:.0f} Hz").format(frequency)
        self.time_label.setText(text)

    # -- the settings --

    @pyqtSlot(int)
    def toggle_tab(self, index: int):
        """Open the settings of tab `index`, or close them if they are open"""
        height = self.height()  # showing widgets can enlarge the window by itself
        self.open_tab = None if self.open_tab == index else index

        for number, tab in enumerate(self.tabs):
            tab.setChecked(number == self.open_tab)
        for number, group in enumerate(self.form_groups):
            group.setVisible(number == self.open_tab)
        self.settings_panel.setVisible(self.open_tab is not None)

        if self.open_tab is not None:
            color = SPECTRUM_COLORS[self.open_tab]
            self.settings_panel.setStyleSheet(
                f"#settings_panel {{ border: 2px solid {color}; border-radius: 6px; }}"
            )
        self.resize_for_panel(height)

    @pyqtSlot()
    def fit_to_panel(self):
        """The settings changed their height (a type of spectrogram shows other
        fields)"""
        self.resize_for_panel(self.height())

    def resize_for_panel(self, height: int):
        """Grow or shrink the window, which was `height` tall before the
        settings changed, by the change in their height, so the figure keeps
        the size the user gave it"""
        layout = self.layout()
        if layout is None:
            return
        layout.activate()  # so the settings' size and the window's minimum are current
        extra = 0
        if self.open_tab is not None:
            extra = self.settings_panel.sizeHint().height() + layout.spacing()
        self.resize(self.width(), height + extra - self._panel_extra)
        self._panel_extra = extra

    @pyqtSlot()
    def apply_settings(self):
        if self.open_tab == 1:
            self.view_model.update_second_settings(self.forms[1].settings())
            # Choosing settings for the second spectrum means to see it
            self.second_checkbox.setChecked(True)
        elif self.open_tab == 0:
            self.view_model.update_settings(self.forms[0].settings())

    def place_beside(self, widget: QWidget):
        """Put the window to the right of `widget`, or as near as the screen allows"""
        self.adjustSize()
        frame = widget.frameGeometry()
        screen = widget.screen()
        if screen is None:
            self.move(frame.right() + 1, frame.top())
            return
        available = screen.availableGeometry()
        x = min(frame.right() + 1, available.right() - self.frameGeometry().width())
        self.move(max(x, available.left()), max(frame.top(), available.top()))

    def closeEvent(self, a0: QCloseEvent | None):
        # A closed window stops following the document
        self.view_model.detach()
        super().closeEvent(a0)
