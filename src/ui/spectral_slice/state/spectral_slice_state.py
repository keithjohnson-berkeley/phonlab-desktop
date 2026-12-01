from dataclasses import dataclass, field

import numpy as np

from ui.base.state import State
from ui.spectrogram.state.spectrogram_settings import SpectrogramSettingsState


@dataclass(frozen=True)
class SpectrumState(State):
    """One spectrum (a single spectrogram frame), in dB"""

    f: np.ndarray = field(default_factory=lambda: np.zeros(0))  # Hz
    level: np.ndarray = field(default_factory=lambda: np.zeros(0))
    t: float = 0.0  # seconds, of the frame shown
    is_showing: bool = False


@dataclass(frozen=True)
class SpectralSliceState(State):
    """The spectra to plot: one from each of the two spectrograms the window
    analyzes with"""

    spectra: tuple[SpectrumState, SpectrumState] = (SpectrumState(), SpectrumState())

    # The level range to show: fixed for the whole spectrogram window, so the
    # axis does not jump as the cursor moves
    level_min: float = 0.0
    level_max: float = 1.0

    is_at_mark: bool = False  # the spectra are at the mark, not the cursor

    # Hz, where the mouse is over the spectrogram, to mark on the spectra
    cursor_frequency: float | None = None

    @property
    def is_showing(self) -> bool:
        return any(spectrum.is_showing for spectrum in self.spectra)

    @property
    def t(self) -> float:
        """The time of the first spectrum shown"""
        return next((s.t for s in self.spectra if s.is_showing), 0.0)


@dataclass(frozen=True)
class SpectrumSettingsState(State):
    """The analysis settings of one of the window's two spectrograms"""

    index: int  # 0 or 1
    settings: SpectrogramSettingsState
