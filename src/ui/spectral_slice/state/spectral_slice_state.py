from dataclasses import dataclass, field

import numpy as np

from ui.base.state import State


@dataclass(frozen=True)
class SpectralSliceState(State):
    """One spectrum (a single spectrogram frame), in dB"""

    f: np.ndarray = field(default_factory=lambda: np.zeros(0))
    level: np.ndarray = field(default_factory=lambda: np.zeros(0))
    t: float = 0.0  # seconds, of the frame shown

    # The level range to show: fixed for the whole spectrogram window, so the
    # axis does not jump as the cursor moves
    level_min: float = 0.0
    level_max: float = 1.0

    is_showing: bool = False
