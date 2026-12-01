from dataclasses import replace

import numpy as np
import phonlab as phon
import pytest
from pytestqt.qtbot import QtBot
from support.audio_player import FakeAudioPlayer
from support.job_manager import FakeJobManager
from support.view_models import make_document_view_model, make_spectrogram_view_model

from res.constants import SPECTRAL_SLICE_MAX_RANGE_DB
from ui.base.state import State
from ui.document.document_view_model import DocumentViewModel
from ui.document.state.audio_channel_state import AudioChannelState, AudioState
from ui.document.state.cursor_state import CursorState
from ui.document.state.document_window_state import DocumentWindowState
from ui.document.state.mark_state import MarkState
from ui.spectral_slice.spectral_slice_view_model import SpectralSliceViewModel
from ui.spectral_slice.state.spectral_slice_state import (
    SpectrumSettingsState,
    SpectrumState,
)
from ui.spectrogram.spectrogram_view_model import SpectrogramViewModel
from ui.spectrogram.state.audio_prepped import AudioPrepped
from ui.spectrogram.state.spectrogram_settings import (
    SpectrogramSettingsState,
    SpectrogramTypeState,
)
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


def showing(sxx: np.ndarray = SXX, **overrides: object) -> SpectrogramState:
    fields = {"f": FREQS, "t_window": TIMES, "sxx_window": sxx, "is_showing": True}
    return SpectrogramState(**{**fields, **overrides})


@pytest.fixture
def document(
    fake_audio_player: type[FakeAudioPlayer], fake_job_manager: type[FakeJobManager]
) -> DocumentViewModel:
    document = make_document_view_model()
    document.spectrogram_view_model.sgram_state = showing()
    return document


@pytest.fixture
def second_spectrogram(fake_job_manager: type[FakeJobManager]) -> SpectrogramViewModel:
    return make_spectrogram_view_model()


@pytest.fixture
def view_model(
    qtbot: QtBot, document: DocumentViewModel, second_spectrogram: SpectrogramViewModel
) -> SpectralSliceViewModel:
    view_model = SpectralSliceViewModel(second_spectrogram)
    view_model.attach(document)
    return view_model


def first(view_model: SpectralSliceViewModel) -> SpectrumState:
    return view_model.slice_state.spectra[0]


def second(view_model: SpectralSliceViewModel) -> SpectrumState:
    return view_model.slice_state.spectra[1]


# --------------------------- following the cursor ---------------------------


def test_starts_without_a_slice(qtbot: QtBot, second_spectrogram: SpectrogramViewModel):
    view_model = SpectralSliceViewModel(second_spectrogram)

    assert view_model.slice_state.is_showing is False
    assert view_model.spectrogram_settings(0) == SpectrogramSettingsState()


def test_attach_emits_the_documents_settings(
    qtbot: QtBot, document: DocumentViewModel, second_spectrogram: SpectrogramViewModel
):
    settings = replace(SpectrogramSettingsState(), window_size=0.02)
    document.spectrogram_view_model.spectrogram_settings = settings
    view_model = SpectralSliceViewModel(second_spectrogram)
    received: list[State] = []
    view_model.subscribe(received.append)

    view_model.attach(document)

    assert SpectrumSettingsState(0, settings) in received
    assert view_model.spectrogram_settings(0) == settings


def test_cursor_picks_the_nearest_frame(view_model: SpectralSliceViewModel):
    view_model.set_cursor(1.17)

    spectrum = first(view_model)
    assert spectrum.is_showing is True
    assert spectrum.t == pytest.approx(1.2)
    np.testing.assert_array_equal(spectrum.level, SXX[:, 2])
    np.testing.assert_array_equal(spectrum.f, FREQS)
    assert view_model.slice_state.is_at_mark is False


@pytest.mark.parametrize(
    ("cursor", "expected"), [(1.0, 1.0), (1.04, 1.0), (1.06, 1.1), (1.3, 1.3)]
)
def test_cursor_rounds_to_closest_frame_time(
    view_model: SpectralSliceViewModel, cursor: float, expected: float
):
    view_model.set_cursor(cursor)

    assert first(view_model).t == pytest.approx(expected)


def test_cursor_just_past_the_ends_uses_the_edge_frame(
    view_model: SpectralSliceViewModel,
):
    view_model.set_cursor(0.95)
    assert first(view_model).t == pytest.approx(1.0)

    view_model.set_cursor(1.35)
    assert first(view_model).t == pytest.approx(1.3)


@pytest.mark.parametrize("cursor", [0.5, 2.0])
def test_cursor_outside_the_window_shows_nothing(
    view_model: SpectralSliceViewModel, cursor: float
):
    view_model.set_cursor(cursor)

    assert view_model.slice_state.is_showing is False


def test_no_slice_before_the_cursor_moves(view_model: SpectralSliceViewModel):
    assert view_model.slice_state.is_showing is False


def test_no_slice_when_spectrogram_is_not_showing(
    view_model: SpectralSliceViewModel, document: DocumentViewModel
):
    sgram_vm = document.spectrogram_view_model
    sgram_vm.sgram_state = replace(sgram_vm.sgram_state, is_showing=False)

    view_model.set_cursor(1.1)

    assert view_model.slice_state.is_showing is False


def test_no_slice_when_spectrogram_is_empty(
    view_model: SpectralSliceViewModel, document: DocumentViewModel
):
    document.spectrogram_view_model.sgram_state = SpectrogramState(is_showing=True)

    view_model.set_cursor(1.1)

    assert view_model.slice_state.is_showing is False


def test_mel_frequencies_are_shown_in_hz(
    view_model: SpectralSliceViewModel, document: DocumentViewModel
):
    hz = np.array([100.0, 1000.0, 7600.0])
    document.spectrogram_view_model.sgram_state = showing(
        f=phon.Hz_to_mel(hz), frequency_scale=FrequencyScale.MEL
    )

    view_model.set_cursor(1.1)

    np.testing.assert_allclose(first(view_model).f, hz)


def test_level_range_spans_the_whole_window(view_model: SpectralSliceViewModel):
    view_model.set_cursor(1.0)
    early = view_model.slice_state
    view_model.set_cursor(1.3)
    late = view_model.slice_state

    assert (early.level_min, early.level_max) == (-42.0, -10.0)
    assert (late.level_min, late.level_max) == (-42.0, -10.0)


def test_level_range_is_limited_below_the_top(
    view_model: SpectralSliceViewModel, document: DocumentViewModel
):
    quiet = SXX.copy()
    quiet[2, 3] = -400.0
    document.spectrogram_view_model.sgram_state = showing(quiet)

    view_model.set_cursor(1.1)

    assert view_model.slice_state.level_min == -10.0 - SPECTRAL_SLICE_MAX_RANGE_DB


def test_cursor_state_from_the_document_moves_the_slice(
    view_model: SpectralSliceViewModel, document: DocumentViewModel
):
    document.state_changed.emit(CursorState(1.3))

    assert view_model.cursor_time == 1.3
    assert first(view_model).t == pytest.approx(1.3)


def test_other_document_states_are_ignored(
    view_model: SpectralSliceViewModel, document: DocumentViewModel
):
    document.state_changed.emit(State())

    assert view_model.cursor_time is None


def test_new_spectrogram_refreshes_the_slice(
    view_model: SpectralSliceViewModel, document: DocumentViewModel
):
    view_model.set_cursor(1.1)
    sgram_vm = document.spectrogram_view_model
    shifted = showing(SXX - 5)
    sgram_vm.sgram_state = shifted

    sgram_vm.state_changed.emit(shifted)

    np.testing.assert_array_equal(first(view_model).level, SXX[:, 1] - 5)


def test_other_spectrogram_states_are_ignored(
    view_model: SpectralSliceViewModel, document: DocumentViewModel
):
    received: list[State] = []
    view_model.subscribe(received.append)

    document.spectrogram_view_model.state_changed.emit(State())

    assert received == []


# --------------------------- the frequency cursor ---------------------------


def test_the_cursor_frequency_goes_with_the_spectra(view_model: SpectralSliceViewModel):
    view_model.set_cursor(1.1, 2500.0)

    assert view_model.slice_state.cursor_frequency == 2500.0
    assert view_model.cursor_frequency == 2500.0


def test_no_frequency_over_the_other_plots(view_model: SpectralSliceViewModel):
    view_model.set_cursor(1.1, 2500.0)

    view_model.set_cursor(1.1)

    assert view_model.slice_state.cursor_frequency is None


def test_the_cursor_frequency_comes_from_the_document_state(
    view_model: SpectralSliceViewModel, document: DocumentViewModel
):
    document.state_changed.emit(CursorState(1.2, 1800.0))

    assert view_model.slice_state.cursor_frequency == 1800.0


def test_the_frequency_follows_the_mouse_while_a_mark_holds_the_spectra(
    view_model: SpectralSliceViewModel, document: DocumentViewModel
):
    document.state_changed.emit(MarkState(position=1.2, is_set=True))

    view_model.set_cursor(1.0, 3100.0)

    assert first(view_model).t == pytest.approx(1.2)
    assert view_model.slice_state.cursor_frequency == 3100.0


def test_there_is_no_cursor_frequency_without_spectra(
    view_model: SpectralSliceViewModel,
):
    view_model.set_cursor(0.5, 2500.0)  # before the spectrogram starts

    assert view_model.slice_state.is_showing is False
    assert view_model.slice_state.cursor_frequency is None


def test_detaching_forgets_the_cursor_frequency(
    view_model: SpectralSliceViewModel,
):
    view_model.set_cursor(1.1, 2500.0)

    view_model.detach()

    assert view_model.cursor_frequency is None


# --------------------------- the mark holds the spectrum ---------------------------


def test_a_mark_holds_the_spectrum_where_it_is(
    view_model: SpectralSliceViewModel, document: DocumentViewModel
):
    view_model.set_cursor(1.0)

    document.state_changed.emit(MarkState(position=1.2, is_set=True))

    assert first(view_model).t == pytest.approx(1.2)
    assert view_model.slice_state.is_at_mark is True


def test_the_cursor_is_ignored_while_a_mark_is_set(
    view_model: SpectralSliceViewModel, document: DocumentViewModel
):
    document.state_changed.emit(MarkState(position=1.2, is_set=True))

    view_model.set_cursor(1.3)
    document.state_changed.emit(CursorState(1.0))

    assert first(view_model).t == pytest.approx(1.2)
    assert view_model.cursor_time == 1.0  # still known, for when the mark goes


def test_removing_the_mark_follows_the_cursor_again(
    view_model: SpectralSliceViewModel, document: DocumentViewModel
):
    document.state_changed.emit(MarkState(position=1.2, is_set=True))
    view_model.set_cursor(1.3)

    document.state_changed.emit(MarkState())

    assert first(view_model).t == pytest.approx(1.3)
    assert view_model.slice_state.is_at_mark is False


def test_a_new_mark_moves_the_spectrum(
    view_model: SpectralSliceViewModel, document: DocumentViewModel
):
    document.state_changed.emit(MarkState(position=1.0, is_set=True))
    document.state_changed.emit(MarkState(position=1.3, is_set=True))

    assert first(view_model).t == pytest.approx(1.3)


def test_a_mark_set_before_attaching_is_used(
    qtbot: QtBot, document: DocumentViewModel, second_spectrogram: SpectrogramViewModel
):
    document.set_mark(1.1)
    view_model = SpectralSliceViewModel(second_spectrogram)

    view_model.attach(document)

    assert first(view_model).t == pytest.approx(1.1)
    assert view_model.slice_state.is_at_mark is True


# --------------------------- settings ---------------------------


def test_update_settings_reanalyzes_the_documents_spectrogram(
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


def test_update_settings_without_a_document_does_nothing(
    qtbot: QtBot, second_spectrogram: SpectrogramViewModel
):
    view_model = SpectralSliceViewModel(second_spectrogram)
    received: list[State] = []
    view_model.subscribe(received.append)

    view_model.update_settings(SpectrogramSettingsState())

    assert received == []


def test_second_settings_go_to_the_second_spectrogram_only(
    view_model: SpectralSliceViewModel,
    document: DocumentViewModel,
    second_spectrogram: SpectrogramViewModel,
):
    settings = SpectrogramSettingsState().with_type(SpectrogramTypeState.MULTITAPER)
    received: list[State] = []
    view_model.subscribe(received.append)

    view_model.update_second_settings(settings)

    assert second_spectrogram.spectrogram_settings == settings
    assert view_model.spectrogram_settings(1) == settings
    assert document.spectrogram_view_model.spectrogram_settings != settings
    assert SpectrumSettingsState(1, settings) in received


# --------------------------- the second spectrum ---------------------------


def give_audio(document: DocumentViewModel, x: np.ndarray, fs: int = 1000):
    document.spectrogram_view_model.raw_audio_state = AudioChannelState(x, fs)


def test_second_spectrum_is_off_until_enabled(view_model: SpectralSliceViewModel):
    view_model.set_cursor(1.1)

    assert second(view_model).is_showing is False


def test_enabling_the_second_spectrum_prepares_the_documents_audio(
    view_model: SpectralSliceViewModel,
    document: DocumentViewModel,
    second_spectrogram: SpectrogramViewModel,
    monkeypatch: pytest.MonkeyPatch,
):
    x = np.arange(100.0)
    give_audio(document, x)
    calls = []
    monkeypatch.setattr(
        second_spectrogram, "prep_audio", lambda x, fs: calls.append((x, fs))
    )

    view_model.set_second_enabled(True)

    assert len(calls) == 1
    assert calls[0][0] is x
    assert calls[0][1] == 1000


def test_audio_is_not_prepared_again_for_the_same_samples(
    view_model: SpectralSliceViewModel,
    document: DocumentViewModel,
    second_spectrogram: SpectrogramViewModel,
    monkeypatch: pytest.MonkeyPatch,
):
    x = np.arange(100.0)
    give_audio(document, x)
    second_spectrogram.raw_audio_state = AudioChannelState(x, 1000)
    calls = []
    monkeypatch.setattr(second_spectrogram, "prep_audio", lambda x, fs: calls.append(x))

    view_model.set_second_enabled(True)
    document.state_changed.emit(AudioPrepped())

    assert calls == []


def test_edited_audio_is_prepared_again_when_the_document_is_prepped(
    view_model: SpectralSliceViewModel,
    document: DocumentViewModel,
    second_spectrogram: SpectrogramViewModel,
    monkeypatch: pytest.MonkeyPatch,
):
    give_audio(document, np.arange(100.0))
    view_model.is_second_enabled = True
    second_spectrogram.raw_audio_state = AudioChannelState(np.arange(100.0), 1000)
    calls = []
    monkeypatch.setattr(second_spectrogram, "prep_audio", lambda x, fs: calls.append(x))

    document.state_changed.emit(AudioPrepped())

    assert len(calls) == 1


def test_disabled_second_spectrum_is_not_prepared(
    view_model: SpectralSliceViewModel,
    document: DocumentViewModel,
    second_spectrogram: SpectrogramViewModel,
    monkeypatch: pytest.MonkeyPatch,
):
    give_audio(document, np.arange(100.0))
    calls = []
    monkeypatch.setattr(second_spectrogram, "prep_audio", lambda x, fs: calls.append(x))

    document.state_changed.emit(AudioPrepped())

    assert calls == []


def test_second_spectrogram_takes_the_documents_window(
    view_model: SpectralSliceViewModel,
    document: DocumentViewModel,
    second_spectrogram: SpectrogramViewModel,
    monkeypatch: pytest.MonkeyPatch,
):
    document.set_audio(make_audio(), primary_channel_idx=0, reset_window=True)
    calls = []
    monkeypatch.setattr(
        second_spectrogram,
        "set_window_state",
        lambda start, end, raw_fs: calls.append((start, end, raw_fs)),
    )
    view_model.is_second_enabled = True

    document.state_changed.emit(DocumentWindowState(start=10, end=500))

    assert calls == [(0, document.document_window_state.end, 1000)]


def test_second_spectrogram_window_waits_for_its_audio(
    view_model: SpectralSliceViewModel,
    document: DocumentViewModel,
    second_spectrogram: SpectrogramViewModel,
    monkeypatch: pytest.MonkeyPatch,
):
    document.set_audio(make_audio(), primary_channel_idx=0, reset_window=True)
    calls = []
    monkeypatch.setattr(
        second_spectrogram, "set_window_state", lambda *args: calls.append(args)
    )

    document.state_changed.emit(DocumentWindowState(start=10, end=500))
    assert calls == []  # not enabled

    view_model.is_second_enabled = True
    second_spectrogram.state_changed.emit(AudioPrepped())
    assert len(calls) == 1


def test_second_window_needs_audio(
    view_model: SpectralSliceViewModel,
    second_spectrogram: SpectrogramViewModel,
    monkeypatch: pytest.MonkeyPatch,
):
    calls = []
    monkeypatch.setattr(
        second_spectrogram, "set_window_state", lambda *args: calls.append(args)
    )
    view_model.is_second_enabled = True

    second_spectrogram.state_changed.emit(AudioPrepped())

    assert calls == []


def test_second_spectrum_is_plotted_when_enabled(
    view_model: SpectralSliceViewModel, second_spectrogram: SpectrogramViewModel
):
    second_spectrogram.sgram_state = showing(SXX - 20)
    view_model.set_second_enabled(True)

    view_model.set_cursor(1.1)

    np.testing.assert_array_equal(first(view_model).level, SXX[:, 1])
    np.testing.assert_array_equal(second(view_model).level, SXX[:, 1] - 20)


def test_second_spectrum_alone_is_plotted(
    view_model: SpectralSliceViewModel,
    document: DocumentViewModel,
    second_spectrogram: SpectrogramViewModel,
):
    document.spectrogram_view_model.sgram_state = SpectrogramState()
    second_spectrogram.sgram_state = showing()
    view_model.set_second_enabled(True)

    view_model.set_cursor(1.1)

    assert first(view_model).is_showing is False
    assert second(view_model).is_showing is True
    assert view_model.slice_state.t == pytest.approx(1.1)


def test_level_range_covers_both_spectra(
    view_model: SpectralSliceViewModel, second_spectrogram: SpectrogramViewModel
):
    second_spectrogram.sgram_state = showing(SXX - 20)
    view_model.set_second_enabled(True)

    view_model.set_cursor(1.1)

    assert view_model.slice_state.level_min == -62.0
    assert view_model.slice_state.level_max == -10.0


def test_new_second_spectrogram_refreshes_the_slice(
    view_model: SpectralSliceViewModel, second_spectrogram: SpectrogramViewModel
):
    view_model.set_second_enabled(True)
    view_model.set_cursor(1.1)
    assert second(view_model).is_showing is False

    second_spectrogram.sgram_state = showing(SXX - 20)
    second_spectrogram.state_changed.emit(second_spectrogram.sgram_state)

    assert second(view_model).is_showing is True


def test_disabling_the_second_spectrum_hides_it_and_stops_its_analysis(
    view_model: SpectralSliceViewModel, second_spectrogram: SpectrogramViewModel
):
    second_spectrogram.sgram_state = showing(SXX - 20)
    view_model.set_second_enabled(True)
    view_model.set_cursor(1.1)

    view_model.set_second_enabled(False)

    assert second(view_model).is_showing is False
    assert second_spectrogram.sgram_state.is_showing is False
    assert first(view_model).is_showing is True


# --------------------------- changing document ---------------------------


def test_detach_clears_the_slice_and_stops_following(
    view_model: SpectralSliceViewModel, document: DocumentViewModel
):
    view_model.set_cursor(1.1)

    view_model.detach()
    document.state_changed.emit(CursorState(1.2))

    assert view_model.slice_state.is_showing is False
    assert view_model.cursor_time is None
    assert view_model.mark_time is None


def test_detach_clears_the_second_spectrogram(
    view_model: SpectralSliceViewModel, second_spectrogram: SpectrogramViewModel
):
    second_spectrogram.sgram_state = showing()

    view_model.detach()

    assert second_spectrogram.sgram_state.is_showing is False


def test_detach_without_a_document_does_nothing(
    qtbot: QtBot, second_spectrogram: SpectrogramViewModel
):
    SpectralSliceViewModel(second_spectrogram).detach()


def test_attach_switches_to_the_new_document(
    view_model: SpectralSliceViewModel, document: DocumentViewModel
):
    other = make_document_view_model()
    view_model.set_cursor(1.1)

    view_model.attach(other)
    document.state_changed.emit(CursorState(1.2))
    other.state_changed.emit(CursorState(3.0))

    assert view_model.cursor_time == 3.0
    assert view_model.slice_state.is_showing is False


def test_attach_to_the_same_document_keeps_the_cursor(
    view_model: SpectralSliceViewModel, document: DocumentViewModel
):
    view_model.set_cursor(1.1)

    view_model.attach(document)

    assert view_model.cursor_time == 1.1


def test_attach_prepares_the_second_spectrum_when_it_is_enabled(
    view_model: SpectralSliceViewModel,
    second_spectrogram: SpectrogramViewModel,
    monkeypatch: pytest.MonkeyPatch,
):
    view_model.is_second_enabled = True
    other = make_document_view_model()
    other.spectrogram_view_model.raw_audio_state = AudioChannelState(
        np.arange(10.0), 1000
    )
    calls = []
    monkeypatch.setattr(second_spectrogram, "prep_audio", lambda x, fs: calls.append(x))

    view_model.attach(other)

    assert len(calls) == 1


def make_audio() -> AudioState:
    return AudioState({0: AudioChannelState(np.zeros(5000), 1000)})
