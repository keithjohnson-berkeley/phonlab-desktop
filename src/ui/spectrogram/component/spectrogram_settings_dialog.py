from PyQt6.QtWidgets import QDialog, QDialogButtonBox, QVBoxLayout

from ui.spectrogram.component.spectrogram_settings_form import (
    SpectrogramSettingsForm,
)
from ui.spectrogram.state.spectrogram_settings import SpectrogramSettingsState


class SpectrogramSettingsDialog(QDialog):
    def __init__(self, settings: SpectrogramSettingsState):
        super().__init__()

        self.setWindowTitle(self.tr("Spectrogram Settings"))

        layout = QVBoxLayout(self)

        self.form = SpectrogramSettingsForm(settings)
        layout.addWidget(self.form)
        # Choosing a type shows and hides fields
        self.form.type_dropdown.currentIndexChanged.connect(self.adjustSize)

        button_box = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        layout.addWidget(button_box)

        button_box.accepted.connect(self.accept)
        button_box.rejected.connect(self.reject)

        self.adjustSize()

    @staticmethod
    def open_spectrogram_settings(
        settings: SpectrogramSettingsState,
    ) -> SpectrogramSettingsState | None:
        dialog = SpectrogramSettingsDialog(settings)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            return dialog.form.settings()
        else:
            return None
