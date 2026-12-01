import numpy as np
import phonlab as phon
from PyQt6.QtCore import pyqtSlot

from res.constants import SPECTRAL_SLICE_MAX_RANGE_DB
from ui.base.state import State
from ui.base.view_model import ViewModel
from ui.document.document_view_model import DocumentViewModel
from ui.document.state.cursor_state import CursorState
from ui.spectral_slice.state.spectral_slice_state import SpectralSliceState
from ui.spectrogram.spectrogram_view_model import SpectrogramViewModel
from ui.spectrogram.state.spectrogram_settings import SpectrogramSettingsState
from ui.spectrogram.state.spectrogram_state import (
    FrequencyScale,
    SpectrogramState,
)


class SpectralSliceViewModel(ViewModel):
    """The spectrum at the mouse's time in a document's spectrogram.

    Follows one document at a time (`attach`). For now the spectra are the
    spectrogram's own frames, so the analysis settings are the spectrogram's.
    """

    def __init__(self):
        super().__init__()
        self.slice_state = SpectralSliceState()
        self.cursor_time: float | None = None

        self._document: DocumentViewModel | None = None
        self._spectrogram: SpectrogramViewModel | None = None
        self._range_source: np.ndarray | None = None
        self._level_range = (0.0, 1.0)

    @property
    def spectrogram_settings(self) -> SpectrogramSettingsState:
        if self._spectrogram is None:
            return SpectrogramSettingsState()
        return self._spectrogram.spectrogram_settings

    def attach(self, document: DocumentViewModel):
        """Follow `document`'s cursor and spectrogram"""
        if document is self._document:
            return
        self.detach()

        self._document = document
        self._spectrogram = document.spectrogram_view_model
        document.state_changed.connect(self.on_document_state_changed)
        self._spectrogram.state_changed.connect(self.on_spectrogram_state_changed)

        self.cursor_time = None
        self._range_source = None
        self.state_changed.emit(self.spectrogram_settings)
        self._refresh()

    def detach(self):
        if self._document is None or self._spectrogram is None:
            return
        self._document.state_changed.disconnect(self.on_document_state_changed)
        self._spectrogram.state_changed.disconnect(self.on_spectrogram_state_changed)
        self._document = None
        self._spectrogram = None

        self.cursor_time = None
        self.slice_state = SpectralSliceState()
        self.state_changed.emit(self.slice_state)

    @pyqtSlot(object)
    def on_document_state_changed(self, model: State):
        if isinstance(model, CursorState):
            self.set_cursor_time(model.position)

    @pyqtSlot(object)
    def on_spectrogram_state_changed(self, model: State):
        if isinstance(model, SpectrogramState):
            self._refresh()

    def set_cursor_time(self, t: float):
        self.cursor_time = t
        self._refresh()

    def update_settings(self, settings: SpectrogramSettingsState):
        """Re-analyze with `settings`"""
        if self._spectrogram is None:
            return
        self._spectrogram.update_settings(settings)
        self.state_changed.emit(self.spectrogram_settings)

    def _refresh(self):
        self.slice_state = self._slice_at(self.cursor_time)
        self.state_changed.emit(self.slice_state)

    def _slice_at(self, t: float | None) -> SpectralSliceState:
        """The spectrogram frame nearest `t`, or an empty state if there is
        no spectrogram there"""
        if t is None or self._spectrogram is None:
            return SpectralSliceState()

        sgram = self._spectrogram.sgram_state
        times = sgram.t_window
        if not sgram.is_showing or times.size == 0 or sgram.sxx_window.size == 0:
            return SpectralSliceState()

        step = (times[-1] - times[0]) / max(len(times) - 1, 1)
        if t < times[0] - step or t > times[-1] + step:
            return SpectralSliceState()

        idx = int(np.searchsorted(times, t))
        if idx > 0 and (idx == len(times) or t - times[idx - 1] < times[idx] - t):
            idx -= 1

        level_min, level_max = self._level_range_of(sgram.sxx_window)
        # The mel type's rows are in mels, but the slice is shown against Hz
        f = (
            phon.mel_to_Hz(sgram.f)
            if sgram.frequency_scale == FrequencyScale.MEL
            else sgram.f
        )
        return SpectralSliceState(
            f=f,
            level=np.array(sgram.sxx_window[:, idx]),
            t=float(times[idx]),
            level_min=level_min,
            level_max=level_max,
            is_showing=True,
        )

    def _level_range_of(self, sxx: np.ndarray) -> tuple[float, float]:
        """The dB range spanned by the spectrogram window `sxx`, limited to
        SPECTRAL_SLICE_MAX_RANGE_DB below the top (digital silence is
        hundreds of dB down)."""
        if sxx is not self._range_source:
            top = float(np.max(sxx))
            bottom = max(float(np.min(sxx)), top - SPECTRAL_SLICE_MAX_RANGE_DB)
            self._level_range = (bottom, top)
            self._range_source = sxx
        return self._level_range
