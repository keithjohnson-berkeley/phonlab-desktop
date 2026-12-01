from dataclasses import replace

import numpy as np
import phonlab as phon
from PyQt6.QtCore import pyqtSlot

from res.constants import SPECTRAL_SLICE_MAX_RANGE_DB
from ui.base.state import State
from ui.base.view_model import ViewModel
from ui.document.document_view_model import DocumentViewModel
from ui.document.state.cursor_state import CursorState
from ui.document.state.document_window_state import DocumentWindowState
from ui.document.state.mark_state import MarkState
from ui.spectral_slice.state.spectral_slice_state import (
    SpectralSliceState,
    SpectrumSettingsState,
    SpectrumState,
)
from ui.spectrogram.spectrogram_view_model import SpectrogramViewModel
from ui.spectrogram.state.audio_prepped import AudioPrepped
from ui.spectrogram.state.spectrogram_settings import SpectrogramSettingsState
from ui.spectrogram.state.spectrogram_state import FrequencyScale, SpectrogramState


class LevelRange:
    """The dB range spanned by a spectrogram window, limited to
    SPECTRAL_SLICE_MAX_RANGE_DB below the top (digital silence is hundreds of
    dB down). Worked out once for each window, not each time the cursor moves."""

    def __init__(self):
        self._source: np.ndarray | None = None
        self._range = (0.0, 1.0)

    def of(self, sxx: np.ndarray) -> tuple[float, float]:
        if sxx is not self._source:
            top = float(np.max(sxx))
            bottom = max(float(np.min(sxx)), top - SPECTRAL_SLICE_MAX_RANGE_DB)
            self._range = (bottom, top)
            self._source = sxx
        return self._range


class SpectralSliceViewModel(ViewModel):
    """The spectra at one time in a document: where the mouse is, or at the
    mark once one is set.

    Follows one document at a time (`attach`). The first spectrum is from the
    document's spectrogram, whose settings the window changes. The second is
    from a spectrogram of its own, of the same audio and window, that is never
    shown as a spectrogram and has settings of its own.
    """

    def __init__(self, second_spectrogram: SpectrogramViewModel):
        super().__init__()
        self.slice_state = SpectralSliceState()
        self.cursor_time: float | None = None
        self.cursor_frequency: float | None = None
        self.mark_time: float | None = None
        self.is_second_enabled = False

        self._document: DocumentViewModel | None = None
        self._first_spectrogram: SpectrogramViewModel | None = None
        self._second_spectrogram = second_spectrogram
        self._level_ranges = (LevelRange(), LevelRange())

        second_spectrogram.state_changed.connect(self.on_second_spectrogram_state)

    def spectrogram_settings(self, index: int) -> SpectrogramSettingsState:
        """The settings of spectrum `index` (0 is the document's spectrogram)"""
        if index == 1:
            return self._second_spectrogram.spectrogram_settings
        if self._first_spectrogram is None:
            return SpectrogramSettingsState()
        return self._first_spectrogram.spectrogram_settings

    # -- the document being followed --

    def attach(self, document: DocumentViewModel):
        """Follow `document`'s cursor, mark and spectrogram"""
        if document is self._document:
            return
        self.detach()

        self._document = document
        self._first_spectrogram = document.spectrogram_view_model
        document.state_changed.connect(self.on_document_state_changed)
        self._first_spectrogram.state_changed.connect(self.on_spectrogram_state_changed)

        self.cursor_time = None
        self.cursor_frequency = None
        self.mark_time = self._mark_time_of(document.mark_state)
        self.state_changed.emit(SpectrumSettingsState(0, self.spectrogram_settings(0)))
        self._feed_second_spectrogram()
        self._refresh()

    def detach(self):
        if self._document is None or self._first_spectrogram is None:
            return
        self._document.state_changed.disconnect(self.on_document_state_changed)
        self._first_spectrogram.state_changed.disconnect(
            self.on_spectrogram_state_changed
        )
        self._document = None
        self._first_spectrogram = None
        self._second_spectrogram.clear()

        self.cursor_time = None
        self.cursor_frequency = None
        self.mark_time = None
        self.slice_state = SpectralSliceState()
        self.state_changed.emit(self.slice_state)

    @pyqtSlot(object)
    def on_document_state_changed(self, model: State):
        if isinstance(model, CursorState):
            self.set_cursor(model.position, model.frequency)
        elif isinstance(model, MarkState):
            self.mark_time = self._mark_time_of(model)
            self._refresh()
        elif isinstance(model, DocumentWindowState):
            self._set_second_window()
        elif isinstance(model, AudioPrepped):
            self._feed_second_spectrogram()

    @pyqtSlot(object)
    def on_spectrogram_state_changed(self, model: State):
        if isinstance(model, SpectrogramState):
            self._refresh()

    @pyqtSlot(object)
    def on_second_spectrogram_state(self, model: State):
        if isinstance(model, SpectrogramState):
            self._refresh()
        elif isinstance(model, AudioPrepped):
            self._set_second_window()

    @staticmethod
    def _mark_time_of(mark: MarkState) -> float | None:
        return mark.position if mark.is_set else None

    def set_cursor(self, t: float, frequency: float | None = None):
        """The mouse is at time `t`, and over `frequency` Hz of the spectrogram.
        A mark holds the spectra at its time, but the frequency still follows
        the mouse, to read the held spectra."""
        self.cursor_time = t
        self.cursor_frequency = frequency
        self._refresh()

    # -- settings --

    def update_settings(self, settings: SpectrogramSettingsState):
        """Re-analyze the document's spectrogram with `settings`"""
        if self._first_spectrogram is None:
            return
        self._first_spectrogram.update_settings(settings)
        self.state_changed.emit(SpectrumSettingsState(0, self.spectrogram_settings(0)))

    def update_second_settings(self, settings: SpectrogramSettingsState):
        """Analyze the second spectrum with `settings`"""
        self._second_spectrogram.update_settings(settings)
        self.state_changed.emit(SpectrumSettingsState(1, self.spectrogram_settings(1)))

    def set_second_enabled(self, is_enabled: bool):
        """Plot the second spectrum, or stop analyzing for it"""
        self.is_second_enabled = is_enabled
        if is_enabled:
            self._feed_second_spectrogram()
        else:
            self._second_spectrogram.clear()
        self._refresh()

    # -- the second spectrogram follows the document --

    def _feed_second_spectrogram(self):
        """Give the second spectrogram the audio the document's spectrogram
        has, unless it already has it"""
        if not self.is_second_enabled or self._first_spectrogram is None:
            return
        raw = self._first_spectrogram.raw_audio_state
        if raw is None:
            return
        held = self._second_spectrogram.raw_audio_state
        if held is None or held.x is not raw.x:
            self._second_spectrogram.prep_audio(raw.x, raw.fs)

    def _set_second_window(self):
        """Make the second spectrogram's window the document's"""
        if not self.is_second_enabled or self._document is None:
            return
        channel = self._document.primary_channel()
        if channel is None:
            return
        window = self._document.document_window_state
        self._second_spectrogram.set_window_state(window.start, window.end, channel.fs)

    # -- the spectra --

    def _refresh(self):
        state = self._slice_at(self._query_time())
        if state.is_showing:
            state = replace(state, cursor_frequency=self.cursor_frequency)
        self.slice_state = state
        self.state_changed.emit(self.slice_state)

    def _query_time(self) -> float | None:
        return self.mark_time if self.mark_time is not None else self.cursor_time

    def _slice_at(self, t: float | None) -> SpectralSliceState:
        if t is None:
            return SpectralSliceState()

        spectrograms = (
            self._first_spectrogram,
            self._second_spectrogram if self.is_second_enabled else None,
        )
        spectra: list[SpectrumState] = []
        ranges: list[tuple[float, float]] = []
        for spectrogram, level_range in zip(spectrograms, self._level_ranges):
            sgram = spectrogram.sgram_state if spectrogram is not None else None
            spectrum = _spectrum_at(sgram, t)
            spectra.append(spectrum)
            if sgram is not None and spectrum.is_showing:
                ranges.append(level_range.of(sgram.sxx_window))

        if not ranges:
            return SpectralSliceState()
        return SpectralSliceState(
            spectra=(spectra[0], spectra[1]),
            level_min=min(low for low, _ in ranges),
            level_max=max(high for _, high in ranges),
            is_at_mark=self.mark_time is not None,
        )


def _spectrum_at(sgram: SpectrogramState | None, t: float) -> SpectrumState:
    """The frame of `sgram` nearest `t`, or an empty spectrum if it has none
    there"""
    if sgram is None:
        return SpectrumState()

    times = sgram.t_window
    if not sgram.is_showing or times.size == 0 or sgram.sxx_window.size == 0:
        return SpectrumState()

    step = (times[-1] - times[0]) / max(len(times) - 1, 1)
    if t < times[0] - step or t > times[-1] + step:
        return SpectrumState()

    idx = int(np.searchsorted(times, t))
    if idx > 0 and (idx == len(times) or t - times[idx - 1] < times[idx] - t):
        idx -= 1

    # The mel type's rows are in mels, but the slice is shown against Hz
    f = (
        phon.mel_to_Hz(sgram.f)
        if sgram.frequency_scale == FrequencyScale.MEL
        else sgram.f
    )
    return SpectrumState(
        f=f,
        level=np.array(sgram.sxx_window[:, idx]),
        t=float(times[idx]),
        is_showing=True,
    )
