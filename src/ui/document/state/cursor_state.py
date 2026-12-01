from dataclasses import dataclass

from ui.base.state import State


@dataclass(frozen=True)
class CursorState(State):
    """Where the mouse is over the plots"""

    position: float = 0.0  # seconds
    # Hz, where the mouse is over the spectrogram (None over the other plots)
    frequency: float | None = None
