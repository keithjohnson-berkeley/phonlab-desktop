from dataclasses import replace

import numpy as np
import phonlab as phon
import pytest
from pytestqt.qtbot import QtBot
from support.audio_player import FakeAudioPlayer
from support.job_manager import FakeJobManager
from support.view_models import make_document_view_model

from res.constants import SPECTRAL_SLICE_MAX_RANGE_DB
from ui.base.state import State
from ui.document.document_view_model import DocumentViewModel
from ui.document.state.cursor_state import CursorState
from ui.spectral_slice.spectral_slice_view_model import SpectralSliceViewModel
from ui.spectrogram.state.spectrogram_settings import SpectrogramSettingsState
from ui.spectrogram.state.spectrogram_state import FrequencyScale, SpectrogramState

FREQS = np.array([0.0, 100.0, 200.0])
TIMES = np.array([1.0, 1.1, 1.2, 1.3])
SXX = np.array(
    [
        [-10.0, -20.0, -30.0, -40.0],
        [-11.0, -21.0, -31.0, -41.0],
        [-12.0, -22.0, -32.0, -42.0],
    ]
)


@pytest.fixture
def document(
    fake_audio_player: type[FakeAudioPlayer], fake_job_manager: type[FakeJobManager]
) -> DocumentViewModel:
    document = make_document_view_model()
    document.spectrogram_view_model.sgram_state = SpectrogramState(
        f=FREQS, t_window=TIMES, sxx_window=SXX, is_showing=True, is_loading=False
    )
    return document


@pytest.fixture
def view_model(qtbot: QtBot, document: DocumentViewModel) -> SpectralSliceViewModel:
    view_model = SpectralSliceViewModel()
    view_model.attach(document)
    return view_model


def test_starts_without_a_slice(qtbot: QtBot):
    view_model = SpectralSliceViewModel()

    assert view_model.slice_state.is_showing is False
    assert view_model.spectrogram_settings == SpectrogramSettingsState()


def test_attach_emits_the_documents_settings(qtbot: QtBot, document: DocumentViewModel):
    settings = replace(SpectrogramSettingsState(), window_size=0.02)
    document.spectrogram_view_model.spectrogram_settings = settings
    view_model = SpectralSliceViewModel()
    received: list[State] = []
    view_model.subscribe(received.append)

    view_model.attach(document)

    assert settings in received
    assert view_model.spectrogram_settings == settings


def test_cursor_picks_the_nearest_frame(view_model: SpectralSliceViewModel):
    view_model.set_cursor_time(1.17)

    state = view_model.slice_state
    assert state.is_showing is True
    assert state.t == pytest.approx(1.2)
    np.testing.assert_array_equal(state.level, SXX[:, 2])
    np.testing.assert_array_equal(state.f, FREQS)


@pytest.mark.parametrize(
    ("cursor", "expected"), [(1.0, 1.0), (1.04, 1.0), (1.06, 1.1), (1.3, 1.3)]
)
def test_cursor_rounds_to_closest_frame_time(
    view_model: SpectralSliceViewModel, cursor: float, expected: float
):
    view_model.set_cursor_time(cursor)

    assert view_model.slice_state.t == pytest.approx(expected)


def test_cursor_just_past_the_ends_uses_the_edge_frame(
    view_model: SpectralSliceViewModel,
):
    view_model.set_cursor_time(0.95)
    assert view_model.slice_state.t == pytest.approx(1.0)

    view_model.set_cursor_time(1.35)
    assert view_model.slice_state.t == pytest.approx(1.3)


@pytest.mark.parametrize("cursor", [0.5, 2.0])
def test_cursor_outside_the_window_shows_nothing(
    view_model: SpectralSliceViewModel, cursor: float
):
    view_model.set_cursor_time(cursor)

    assert view_model.slice_state.is_showing is False


def test_mel_frequencies_are_shown_in_hz(
    view_model: SpectralSliceViewModel, document: DocumentViewModel
):
    hz = np.array([100.0, 1000.0, 7600.0])
    document.spectrogram_view_model.sgram_state = SpectrogramState(
        f=phon.Hz_to_mel(hz),
        frequency_scale=FrequencyScale.MEL,
        t_window=TIMES,
        sxx_window=SXX,
        is_showing=True,
    )

    view_model.set_cursor_time(1.1)

    np.testing.assert_allclose(view_model.slice_state.f, hz)


def test_no_slice_before_the_cursor_moves(view_model: SpectralSliceViewModel):
    assert view_model.slice_state.is_showing is False


def test_no_slice_when_spectrogram_is_not_showing(
    view_model: SpectralSliceViewModel, document: DocumentViewModel
):
    sgram_vm = document.spectrogram_view_model
    sgram_vm.sgram_state = replace(sgram_vm.sgram_state, is_showing=False)

    view_model.set_cursor_time(1.1)

    assert view_model.slice_state.is_showing is False


def test_no_slice_when_spectrogram_is_empty(
    view_model: SpectralSliceViewModel, document: DocumentViewModel
):
    document.spectrogram_view_model.sgram_state = SpectrogramState(is_showing=True)

    view_model.set_cursor_time(1.1)

    assert view_model.slice_state.is_showing is False


def test_level_range_spans_the_whole_window(view_model: SpectralSliceViewModel):
    view_model.set_cursor_time(1.0)
    first = view_model.slice_state
    view_model.set_cursor_time(1.3)
    last = view_model.slice_state

    assert (first.level_min, first.level_max) == (-42.0, -10.0)
    assert (last.level_min, last.level_max) == (-42.0, -10.0)


def test_level_range_is_limited_below_the_top(
    view_model: SpectralSliceViewModel, document: DocumentViewModel
):
    quiet = SXX.copy()
    quiet[2, 3] = -400.0
    document.spectrogram_view_model.sgram_state = SpectrogramState(
        f=FREQS, t_window=TIMES, sxx_window=quiet, is_showing=True
    )

    view_model.set_cursor_time(1.1)

    assert view_model.slice_state.level_min == -10.0 - SPECTRAL_SLICE_MAX_RANGE_DB


def test_cursor_state_from_the_document_moves_the_slice(
    view_model: SpectralSliceViewModel, document: DocumentViewModel
):
    document.state_changed.emit(CursorState(1.3))

    assert view_model.cursor_time == 1.3
    assert view_model.slice_state.t == pytest.approx(1.3)


def test_other_document_states_are_ignored(
    view_model: SpectralSliceViewModel, document: DocumentViewModel
):
    document.state_changed.emit(State())

    assert view_model.cursor_time is None


def test_new_spectrogram_refreshes_the_slice(
    view_model: SpectralSliceViewModel, document: DocumentViewModel
):
    view_model.set_cursor_time(1.1)
    sgram_vm = document.spectrogram_view_model
    shifted = replace(sgram_vm.sgram_state, sxx_window=SXX - 5)
    sgram_vm.sgram_state = shifted

    sgram_vm.state_changed.emit(shifted)

    np.testing.assert_array_equal(view_model.slice_state.level, SXX[:, 1] - 5)


def test_other_spectrogram_states_are_ignored(
    view_model: SpectralSliceViewModel, document: DocumentViewModel
):
    received: list[State] = []
    view_model.subscribe(received.append)

    document.spectrogram_view_model.state_changed.emit(State())

    assert received == []


def test_update_settings_reanalyzes_the_spectrogram(
    view_model: SpectralSliceViewModel,
    document: DocumentViewModel,
    monkeypatch: pytest.MonkeyPatch,
):
    calls = []
    monkeypatch.setattr(
        document.spectrogram_view_model,
        "update_settings",
        lambda settings: calls.append(settings),
    )
    settings = replace(SpectrogramSettingsState(), window_size=0.03)

    view_model.update_settings(settings)

    assert calls == [settings]


def test_update_settings_without_a_document_does_nothing(qtbot: QtBot):
    view_model = SpectralSliceViewModel()
    received: list[State] = []
    view_model.subscribe(received.append)

    view_model.update_settings(SpectrogramSettingsState())

    assert received == []


def test_detach_clears_the_slice_and_stops_following(
    view_model: SpectralSliceViewModel, document: DocumentViewModel
):
    view_model.set_cursor_time(1.1)

    view_model.detach()
    document.state_changed.emit(CursorState(1.2))

    assert view_model.slice_state.is_showing is False
    assert view_model.cursor_time is None


def test_detach_without_a_document_does_nothing(qtbot: QtBot):
    SpectralSliceViewModel().detach()


def test_attach_switches_to_the_new_document(
    view_model: SpectralSliceViewModel, document: DocumentViewModel
):
    other = make_document_view_model()
    view_model.set_cursor_time(1.1)

    view_model.attach(other)
    document.state_changed.emit(CursorState(1.2))
    other.state_changed.emit(CursorState(3.0))

    assert view_model.cursor_time == 3.0
    assert view_model.slice_state.is_showing is False


def test_attach_to_the_same_document_keeps_the_cursor(
    view_model: SpectralSliceViewModel, document: DocumentViewModel
):
    view_model.set_cursor_time(1.1)

    view_model.attach(document)

    assert view_model.cursor_time == 1.1
