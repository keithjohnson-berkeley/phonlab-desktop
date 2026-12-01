from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QLabel,
    QSpinBox,
    QWidget,
)

from res.constants import (
    FORMANT_AUTO_ORDER,
    FORMANT_MAX_ORDER,
    FORMANT_MIN_ORDER,
    MEL_MIN_TOP_FREQUENCY,
    PHONLAB_DOCS_URL,
    SPECTROGRAM_DOCS,
)
from ui.common.sample_rate_dropdown import (
    SampleRateDropdown,
    find_nearest_value_index,
)
from ui.spectrogram.state.spectrogram_settings import (
    SpectrogramSettingsState,
    SpectrogramTypeState,
)

# The top frequency is the Nyquist frequency, so the spectrogram's sampling
# rate is twice the chosen value.
TOP_FREQUENCY_OPTIONS = [4000, 5000, 8000, 12000, 16000]


class SpectrogramSettingsForm(QWidget):
    """The spectrogram analysis fields, shared by the settings dialog and the
    spectral slice window"""

    def __init__(
        self, settings: SpectrogramSettingsState, parent: QWidget | None = None
    ):
        super().__init__(parent)

        self.form_layout = layout = QFormLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)

        self.type_dropdown = QComboBox()
        for type, label in self.type_labels().items():
            self.type_dropdown.addItem(label, type)
        layout.addRow(self.tr("Type:"), self.type_dropdown)

        self.docs_link = QLabel()
        self.docs_link.setTextFormat(Qt.TextFormat.RichText)
        self.docs_link.setOpenExternalLinks(True)
        layout.addRow(self.docs_link)

        self.top_frequency_dropdown = SampleRateDropdown(sorted(TOP_FREQUENCY_OPTIONS))
        layout.addRow(self.tr("Top frequency:"), self.top_frequency_dropdown)

        self.window_spin = QSpinBox()
        self.window_spin.setRange(5, 70)  # the mel type's fixed window is 64
        self.window_spin.setSingleStep(1)
        self.window_spin.setSuffix(self.tr(" ms"))
        layout.addRow(self.tr("Window size:"), self.window_spin)

        self.step_spin = QSpinBox()
        self.step_spin.setRange(1, 4)
        self.step_spin.setSingleStep(1)
        self.step_spin.setSuffix(self.tr(" ms"))
        layout.addRow(self.tr("Step size:"), self.step_spin)

        self.nw_spin = QDoubleSpinBox()
        self.nw_spin.setRange(1.0, 10.0)
        self.nw_spin.setSingleStep(0.5)
        self.nw_spin.setDecimals(1)
        layout.addRow(self.tr("Time-bandwidth product (NW):"), self.nw_spin)

        self.bandwidth_label = QLabel()
        layout.addRow(self.bandwidth_label)

        self.lift_spin = QDoubleSpinBox()
        self.lift_spin.setRange(0.5, 20.0)
        self.lift_spin.setSingleStep(0.5)
        self.lift_spin.setDecimals(1)
        self.lift_spin.setSuffix(self.tr(" ms"))
        layout.addRow(self.tr("Lift:"), self.lift_spin)

        # The lowest value stands for "let phonlab choose"
        self.lpc_order_spin = QSpinBox()
        self.lpc_order_spin.setRange(FORMANT_MIN_ORDER - 1, FORMANT_MAX_ORDER)
        self.lpc_order_spin.setSpecialValueText(self.tr("Automatic"))
        # room for "Automatic" and a little to spare
        self.lpc_order_spin.setMinimumWidth(
            self.lpc_order_spin.sizeHint().width()
            + self.lpc_order_spin.fontMetrics().horizontalAdvance("  ")
        )
        layout.addRow(self.tr("LPC order:"), self.lpc_order_spin)

        self.slow_warning = QLabel(
            self.tr("Linear predictive coding is slower than the other types.")
        )
        self.slow_warning.setWordWrap(True)
        layout.addRow(self.slow_warning)

        self.set_settings(settings)

        self.type_dropdown.currentIndexChanged.connect(self.on_type_changed)
        self.nw_spin.valueChanged.connect(self.update_bandwidth)
        self.window_spin.valueChanged.connect(self.update_bandwidth)

    def type_labels(self) -> dict[SpectrogramTypeState, str]:
        return {
            SpectrogramTypeState.FFT: self.tr("Fourier Transform"),
            SpectrogramTypeState.MULTITAPER: self.tr("Multitaper"),
            SpectrogramTypeState.CEPSTRAL: self.tr("Cepstral (smoothed)"),
            SpectrogramTypeState.LPC: self.tr("Linear Predictive Coding (LPC)"),
            SpectrogramTypeState.MEL: self.tr("Mel"),
        }

    def set_settings(self, settings: SpectrogramSettingsState):
        """Show `settings` in the fields. Unlike choosing a type, this keeps
        the window and step they hold"""
        self.type_dropdown.blockSignals(True)
        self.type_dropdown.setCurrentIndex(self.type_dropdown.findData(settings.type))
        self.type_dropdown.blockSignals(False)

        self.top_frequency_dropdown.setCurrentIndex(
            find_nearest_value_index(sorted(TOP_FREQUENCY_OPTIONS), settings.fs // 2)
        )
        self.window_spin.setValue(round(settings.window_size * 1000))
        self.step_spin.setValue(round(settings.step_size * 1000))
        self.nw_spin.setValue(settings.multitaper_nw)
        self.lift_spin.setValue(settings.cepstral_lift * 1000)
        self.lpc_order_spin.setValue(
            settings.lpc_order
            if settings.lpc_order >= FORMANT_MIN_ORDER
            else FORMANT_MIN_ORDER - 1
        )

        self.limit_to_type()

    def settings(self) -> SpectrogramSettingsState:
        """The settings the fields show. A new state, not a copy of the old one:
        the FFT order is worked out from the window"""
        type = self.type_dropdown.currentData()
        top_frequency = (
            MEL_MIN_TOP_FREQUENCY
            if type == SpectrogramTypeState.MEL
            else int(self.top_frequency_dropdown.currentData())
        )
        return SpectrogramSettingsState(
            fs=2 * top_frequency,
            window_size=self.window_spin.value() / 1000,
            step_size=self.step_spin.value() / 1000,
            type=type,
            multitaper_nw=self.nw_spin.value(),
            cepstral_lift=round(self.lift_spin.value() / 1000, 6),
            lpc_order=self.chosen_lpc_order(),
        )

    def chosen_lpc_order(self) -> int:
        """The LPC order, or -1 for automatic"""
        value = self.lpc_order_spin.value()
        return value if value >= FORMANT_MIN_ORDER else FORMANT_AUTO_ORDER

    def on_type_changed(self):
        """Each type has its own usual window and step (the slower types take a
        longer step). They are only a starting point, so the user can still
        change them"""
        defaults = SpectrogramSettingsState().with_type(
            self.type_dropdown.currentData()
        )
        self.window_spin.setValue(round(defaults.window_size * 1000))
        self.step_spin.setValue(round(defaults.step_size * 1000))
        self.limit_to_type()

    def limit_to_type(self):
        """Show only the settings the chosen type uses. The mel type has a
        window of its own (fixed), and filters that reach a fixed 7600 Hz, so it
        has no top frequency to choose."""
        type = self.type_dropdown.currentData()
        self.window_spin.setEnabled(type != SpectrogramTypeState.MEL)

        shown: dict[QWidget, bool] = {
            self.top_frequency_dropdown: type != SpectrogramTypeState.MEL,
            self.nw_spin: type == SpectrogramTypeState.MULTITAPER,
            self.bandwidth_label: type == SpectrogramTypeState.MULTITAPER,
            self.lift_spin: type == SpectrogramTypeState.CEPSTRAL,
            self.lpc_order_spin: type == SpectrogramTypeState.LPC,
            self.slow_warning: type == SpectrogramTypeState.LPC,
        }
        for widget, visible in shown.items():
            self.form_layout.setRowVisible(widget, visible)

        page = SPECTROGRAM_DOCS[type.value]
        name = page.split("phonlab.")[-1]
        self.docs_link.setText(
            self.tr("Documentation: {}").format(
                f'<a href="{PHONLAB_DOCS_URL}{page}">{name}()</a>'
            )
        )
        self.update_bandwidth()

    def update_bandwidth(self):
        """The multitaper's effective filter bandwidth is 2 * NW / window length"""
        bandwidth = 2 * self.nw_spin.value() / (self.window_spin.value() / 1000)
        self.bandwidth_label.setText(
            self.tr("Effective filter bandwidth: {} Hz").format(round(bandwidth))
        )
