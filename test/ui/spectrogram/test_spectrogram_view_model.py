from dataclasses import replace

import numpy as np
import pytest
from pytestqt.qtbot import QtBot
from support.job_manager import FakeJobManager
from support.mocks import mock_use_case, yields
from support.view_models import make_spectrogram_view_model

from core.load_audio.entity.audio_signal import AudioSignal
from core.spectrogram.compute_sgram import ComputeSpectrogram
from core.spectrogram.compute_sgram_mmap import ComputeSpectrogramMmap
from core.spectrogram.entity.spectrogram import Spectrogram
from core.spectrogram.entity.spectrogram_mmap import SpectrogramMmap
from core.spectrogram.entity.spectrogram_type import SpectrogramType
from core.track_formants.entity.formant_method import FormantMethod
from core.track_formants.entity.formant_options import FormantOptions
from core.track_formants.entity.formant_track import FormantTrack
from core.track_formants.track_formants import TrackFormants
from res.constants import SPECTROGRAM_PERCENTILE_SAMPLE_SIZE
from ui.base.state import State
from ui.document.state.audio_channel_state import AudioChannelState
from ui.document.state.load_progress_state import LoadProgressState
from ui.document.state.status_message_state import StatusMessageState
from ui.spectral_slice.state.spectral_slice_action import SpectralSliceAction
from ui.spectrogram.spectrogram_view_model import SpectrogramViewModel
from ui.spectrogram.state.audio_prepped import AudioPrepped
from ui.spectrogram.state.formant_settings import (
    FormantMethodState,
    FormantSettingsState,
)
from ui.spectrogram.state.formant_track_state import FormantTrackState
from ui.spectrogram.state.spectrogram_settings import SpectrogramTypeState
from ui.spectrogram.state.spectrogram_state import (
    FrequencyScale,
    SpectrogramState,
    SpectrogramUnavailable,
)
from ui.spectrogram.state.spectrogram_window_state import SpectrogramWindowState

SPECTROGRAM = Spectrogram(
    t=np.array([0.0, 1.0]), f=np.array([0.0, 100.0]), sxx=np.array([[1.0, 2.0]])
)


# --------------------------- on_state_changed ---------------------------


def test_on_state_changed_loads_spectrogram_when_prepped_and_showing(
    qtbot: QtBot, fake_job_manager: type[FakeJobManager]
):
    view_model = make_spectrogram_view_model()
    view_model.sgram_state = replace(view_model.sgram_state, is_showing=True)
    calls = []
    view_model.load_spectrogram = lambda: calls.append(True)

    view_model.on_state_changed(AudioPrepped())

    assert calls == [True]


def test_on_state_changed_does_not_load_when_not_showing(qtbot: QtBot):
    view_model = make_spectrogram_view_model()
    calls = []
    view_model.load_spectrogram = lambda: calls.append(True)

    view_model.on_state_changed(AudioPrepped())

    assert calls == []


def test_on_state_changed_ignores_other_states(qtbot: QtBot):
    view_model = make_spectrogram_view_model()
    view_model.sgram_state = replace(view_model.sgram_state, is_showing=True)
    calls = []
    view_model.load_spectrogram = lambda: calls.append(True)

    view_model.on_state_changed(State())

    assert calls == []


# --------------------------- prep_audio ---------------------------


def test_prep_audio_uses_settings_fs(
    qtbot: QtBot, fake_job_manager: type[FakeJobManager]
):
    view_model = make_spectrogram_view_model()
    view_model.spectrogram_settings = replace(view_model.spectrogram_settings, fs=8000)

    view_model.prep_audio(np.arange(1000, dtype=np.float64), 1000)

    assert view_model.spectrogram_settings.fs == 8000
    np.testing.assert_array_equal(
        view_model.raw_audio_state.x, np.arange(1000, dtype=np.float64)
    )
    assert view_model.raw_audio_state.fs == 1000


def test_set_target_fs_updates_settings_fs(qtbot: QtBot):
    view_model = make_spectrogram_view_model()

    view_model.set_target_fs(22050)

    assert view_model.spectrogram_settings.fs == 22050


def test_prep_audio_emits_load_progress_true(
    qtbot: QtBot, fake_job_manager: type[FakeJobManager]
):
    view_model = make_spectrogram_view_model()
    received = []
    view_model.subscribe(received.append)

    view_model.prep_audio(np.arange(1000, dtype=np.float64), 1000)

    assert any(isinstance(s, LoadProgressState) and s.is_loading for s in received)


def test_prep_audio_on_success_updates_prepped_state_and_emits_audio_prepped(
    qtbot: QtBot, fake_job_manager: type[FakeJobManager]
):
    view_model = make_spectrogram_view_model()
    received = []
    view_model.subscribe(received.append)
    view_model.load_spectrogram = lambda: None

    view_model.prep_audio(np.arange(1000, dtype=np.float64), 1000)

    manager = view_model.job_managers["prep_audio"]
    job = manager.jobs[0]
    prepped = {0: AudioSignal(np.arange(2000, dtype=np.float64), 16000)}

    job.on_success(prepped)

    np.testing.assert_array_equal(
        view_model.prepped_audio_state.x, np.arange(2000, dtype=np.float64)
    )
    assert view_model.prepped_audio_state.fs == 16000
    assert any(isinstance(s, LoadProgressState) and not s.is_loading for s in received)
    assert any(isinstance(s, AudioPrepped) for s in received)


def test_prep_audio_on_success_invalidates_spectrogram(
    qtbot: QtBot, fake_job_manager: type[FakeJobManager]
):
    view_model = make_spectrogram_view_model()
    view_model.sgram_state = replace(
        view_model.sgram_state, sxx_mmap=np.zeros((1, 1)), t_mmap=np.zeros(1)
    )
    generation_before = view_model._buffer_generation

    view_model.prep_audio(np.arange(1000, dtype=np.float64), 1000)
    manager = view_model.job_managers["prep_audio"]
    job = manager.jobs[0]
    job.on_success({0: AudioSignal(np.arange(2000, dtype=np.float64), 16000)})

    assert view_model._buffer_generation == generation_before + 1
    assert view_model.sgram_state.sxx_mmap is None
    assert view_model.sgram_state.t_mmap is None


# --------------------------- load_spectrogram ---------------------------


def test_load_spectrogram_returns_early_when_no_prepped_audio(qtbot: QtBot):
    view_model = make_spectrogram_view_model()

    view_model.load_spectrogram()

    assert view_model.sgram_state.is_loading is True
    assert view_model.sgram_state.is_showing is False


def test_load_spectrogram_hides_when_window_too_long(qtbot: QtBot):
    view_model = make_spectrogram_view_model()
    fs = 1000
    view_model.prepped_audio_state = AudioChannelState(
        np.arange(fs * 20, dtype=np.float64), fs
    )
    view_model.window_state = SpectrogramWindowState(0, fs * 11)
    received = []
    view_model.subscribe(received.append)

    view_model.load_spectrogram()

    assert view_model.sgram_state.is_showing is False
    assert view_model.sgram_state.is_loading is False
    assert view_model.sgram_state.unavailable == SpectrogramUnavailable.TOO_LONG
    assert received[-1] is view_model.sgram_state


def test_load_spectrogram_hides_when_window_too_short(qtbot: QtBot):
    view_model = make_spectrogram_view_model()
    fs = 1000
    view_model.prepped_audio_state = AudioChannelState(
        np.arange(fs * 5, dtype=np.float64), fs
    )
    window_samples = int(view_model.spectrogram_settings.window_size * fs)
    view_model.window_state = SpectrogramWindowState(0, window_samples - 1)

    view_model.load_spectrogram()

    assert view_model.sgram_state.is_showing is False
    assert view_model.sgram_state.is_loading is False
    assert view_model.sgram_state.unavailable == SpectrogramUnavailable.TOO_SHORT


def test_a_window_that_fits_clears_the_reason_the_spectrogram_was_unavailable(
    qtbot: QtBot,
):
    view_model = make_spectrogram_view_model()
    view_model.sgram_state = replace(
        view_model.sgram_state, unavailable=SpectrogramUnavailable.TOO_LONG
    )

    view_model.update_sgram_window_state(
        np.arange(3.0), np.arange(3.0), np.ones((3, 3)), 1000, 0
    )

    assert view_model.sgram_state.is_showing is True
    assert view_model.sgram_state.unavailable is None


def test_load_spectrogram_loads_window_and_computes_mmap_when_missing(
    qtbot: QtBot,
):
    view_model = make_spectrogram_view_model()
    fs = 1000
    view_model.prepped_audio_state = AudioChannelState(
        np.arange(fs * 5, dtype=np.float64), fs
    )
    view_model.window_state = SpectrogramWindowState(0, fs * 2)

    window_calls = []
    view_model.load_spectrogram_window = lambda x, t, fs, start, end: (
        window_calls.append((start, end))
    )
    mmap_calls = []
    view_model.compute_spectrogram_mmap = lambda x, fs: mmap_calls.append((len(x), fs))

    view_model.load_spectrogram()

    assert window_calls == [(0, fs * 2)]
    assert mmap_calls == [(fs * 5, fs)]


def test_load_spectrogram_skips_mmap_computation_when_already_present(
    qtbot: QtBot,
):
    view_model = make_spectrogram_view_model()
    fs = 1000
    view_model.prepped_audio_state = AudioChannelState(
        np.arange(fs * 5, dtype=np.float64), fs
    )
    view_model.window_state = SpectrogramWindowState(0, fs * 2)
    view_model.sgram_state = replace(
        view_model.sgram_state, sxx_mmap=np.zeros((1, 1)), t_mmap=np.zeros(1)
    )

    view_model.load_spectrogram_window = lambda *args: None
    mmap_calls = []
    view_model.compute_spectrogram_mmap = lambda x, fs: mmap_calls.append(True)

    view_model.load_spectrogram()

    assert mmap_calls == []


# --------------------------- load_spectrogram_window ---------------------------


def test_load_spectrogram_window_uses_cached_mmap_when_available(qtbot: QtBot):
    view_model = make_spectrogram_view_model()
    fs = 1000
    t = np.arange(10, dtype=np.float64) / fs
    t_mmap = np.array([0.0, 0.001, 0.003, 0.005, 0.007, 0.009])
    sxx_mmap = np.arange(6.0).reshape(1, 6)
    view_model.sgram_state = replace(
        view_model.sgram_state,
        sxx_mmap=sxx_mmap,
        t_mmap=t_mmap,
        frames_computed=6,
        samples_computed=10,
    )
    received = []
    view_model.subscribe(received.append)

    view_model.load_spectrogram_window(np.zeros(10), t, fs, 2, 8)

    assert view_model.sgram_state.is_showing is True
    np.testing.assert_array_equal(view_model.sgram_state.t_window, t_mmap[2:5])
    np.testing.assert_array_equal(view_model.sgram_state.sxx_window, sxx_mmap[:, 2:5])
    assert received[-1] is view_model.sgram_state


def test_load_spectrogram_window_computes_fresh_when_no_cache(qtbot: QtBot):
    view_model = make_spectrogram_view_model()
    fs = 1000
    t = np.arange(10, dtype=np.float64) / fs

    low_res_calls = []
    view_model.compute_low_res_sgram = lambda x, fs, start, end: low_res_calls.append(
        (start, end)
    )
    window_calls = []
    view_model.compute_sgram_window = lambda x, fs, start, end: window_calls.append(
        (start, end)
    )

    view_model.load_spectrogram_window(np.zeros(10), t, fs, 2, 8)

    assert low_res_calls == [(2, 8)]
    assert window_calls == [(2, 8)]


def test_load_spectrogram_window_computes_fresh_when_window_extends_past_computed(
    qtbot: QtBot,
):
    view_model = make_spectrogram_view_model()
    fs = 1000
    t = np.arange(10, dtype=np.float64) / fs
    view_model.sgram_state = replace(
        view_model.sgram_state,
        sxx_mmap=np.zeros((1, 6)),
        t_mmap=np.zeros(6),
        frames_computed=6,
        samples_computed=5,
    )

    low_res_calls = []
    view_model.compute_low_res_sgram = lambda x, fs, start, end: low_res_calls.append(
        True
    )
    view_model.compute_sgram_window = lambda x, fs, start, end: None

    view_model.load_spectrogram_window(np.zeros(10), t, fs, 2, 8)

    assert low_res_calls == [True]


def test_load_spectrogram_window_skips_the_quick_look_for_the_slower_types(
    qtbot: QtBot,
):
    # The quick look is computed on the GUI thread, which only the FFT is fast enough for
    view_model = make_spectrogram_view_model()
    view_model.spectrogram_settings = replace(
        view_model.spectrogram_settings, type=SpectrogramTypeState.LPC
    )
    low_res_calls = []
    view_model.compute_low_res_sgram = lambda x, fs, start, end: low_res_calls.append(
        True
    )
    window_calls = []
    view_model.compute_sgram_window = lambda x, fs, start, end: window_calls.append(
        (start, end)
    )

    view_model.load_spectrogram_window(
        np.zeros(10), np.arange(10, dtype=np.float64) / 1000, 1000, 2, 8
    )

    assert low_res_calls == []
    assert window_calls == [(2, 8)]


# --------------------------- compute_low_res_sgram ---------------------------


def test_compute_low_res_sgram_updates_window_state(qtbot: QtBot):
    compute_spectrogram = mock_use_case(ComputeSpectrogram)
    yields(compute_spectrogram, SPECTROGRAM)
    view_model = make_spectrogram_view_model(compute_spectrogram=compute_spectrogram)
    x = np.arange(1000, dtype=np.float64)

    view_model.compute_low_res_sgram(x, 1000, 100, 500)

    # SpectrogramSettingsState.__post_init__ raises order 7 to the minimum (8)
    # required for the default window_size/fs.
    compute_spectrogram.assert_called_once()
    window, fs, _window_size, step_size, order = compute_spectrogram.call_args.args
    np.testing.assert_array_equal(window, x[100:500])
    assert fs == 1000
    assert step_size == 0.003
    assert order == 8

    np.testing.assert_array_equal(
        view_model.sgram_state.t_window, SPECTROGRAM.t + (100 / 1000)
    )
    np.testing.assert_array_equal(view_model.sgram_state.sxx_window, SPECTROGRAM.sxx)
    assert view_model.sgram_state.is_showing is True


# --------------------------- compute_sgram_window ---------------------------


def test_compute_sgram_window_updates_state_on_success(
    qtbot: QtBot, fake_job_manager: type[FakeJobManager]
):
    view_model = make_spectrogram_view_model()
    x = np.arange(1000, dtype=np.float64)

    view_model.compute_sgram_window(x, 1000, 100, 500)

    manager = view_model.job_managers["sgram_window"]
    job = manager.jobs[0]
    sgram = Spectrogram(
        t=np.array([0.0, 0.1]), f=np.array([0.0, 50.0]), sxx=np.array([[1.0, 2.0]])
    )

    job.on_success(sgram)

    np.testing.assert_array_equal(
        view_model.sgram_state.t_window, sgram.t + (100 / 1000)
    )
    np.testing.assert_array_equal(view_model.sgram_state.sxx_window, sgram.sxx)
    assert view_model.sgram_state.is_showing is True


def test_compute_sgram_window_ignores_stale_generation(
    qtbot: QtBot, fake_job_manager: type[FakeJobManager]
):
    view_model = make_spectrogram_view_model()
    x = np.arange(1000, dtype=np.float64)

    view_model.compute_sgram_window(x, 1000, 100, 500)
    manager = view_model.job_managers["sgram_window"]
    job = manager.jobs[0]

    view_model._buffer_generation += 1
    sgram = Spectrogram(t=np.array([0.0]), f=np.array([0.0]), sxx=np.array([[1.0]]))
    job.on_success(sgram)

    assert view_model.sgram_state.is_showing is False


@pytest.mark.parametrize(
    ("state_type", "core_type"),
    [
        (SpectrogramTypeState.FFT, SpectrogramType.FFT),
        (SpectrogramTypeState.MULTITAPER, SpectrogramType.MULTITAPER),
        (SpectrogramTypeState.CEPSTRAL, SpectrogramType.CEPSTRAL),
        (SpectrogramTypeState.LPC, SpectrogramType.LPC),
        (SpectrogramTypeState.MEL, SpectrogramType.MEL),
    ],
)
def test_the_chosen_type_is_computed(
    qtbot: QtBot,
    fake_job_manager: type[FakeJobManager],
    state_type: SpectrogramTypeState,
    core_type: SpectrogramType,
):
    compute_spectrogram = mock_use_case(ComputeSpectrogram)
    compute_spectrogram_mmap = mock_use_case(ComputeSpectrogramMmap)
    view_model = make_spectrogram_view_model(
        compute_spectrogram=compute_spectrogram,
        compute_spectrogram_mmap=compute_spectrogram_mmap,
    )
    view_model.spectrogram_settings = replace(
        view_model.spectrogram_settings, type=state_type, step_size=0.004
    )
    x = np.arange(1000, dtype=np.float64)

    view_model.compute_sgram_window(x, 1000, 100, 500)
    view_model.compute_spectrogram_mmap(x, 1000)

    for use_case in (compute_spectrogram, compute_spectrogram_mmap):
        use_case.assert_called_once()
        args = use_case.call_args.args
        assert args[3] == 0.004  # step size
        assert args[5] == core_type


def test_nw_lift_and_lpc_order_are_passed_on_to_both_computations(
    qtbot: QtBot,
    fake_job_manager: type[FakeJobManager],
):
    compute_spectrogram = mock_use_case(ComputeSpectrogram)
    compute_spectrogram_mmap = mock_use_case(ComputeSpectrogramMmap)
    view_model = make_spectrogram_view_model(
        compute_spectrogram=compute_spectrogram,
        compute_spectrogram_mmap=compute_spectrogram_mmap,
    )
    view_model.spectrogram_settings = replace(
        view_model.spectrogram_settings,
        multitaper_nw=4.5,
        cepstral_lift=0.005,
        lpc_order=14,
    )
    x = np.arange(1000, dtype=np.float64)

    view_model.compute_sgram_window(x, 1000, 100, 500)
    view_model.compute_spectrogram_mmap(x, 1000)

    assert compute_spectrogram.call_args.args[6:9] == (4.5, 0.005, 14)
    assert compute_spectrogram_mmap.call_args.kwargs == {
        "nw": 4.5,
        "lift": 0.005,
        "lpc_order": 14,
    }


@pytest.mark.parametrize(
    ("state_type", "scale"),
    [
        (SpectrogramTypeState.FFT, FrequencyScale.HZ),
        (SpectrogramTypeState.LPC, FrequencyScale.HZ),
        (SpectrogramTypeState.MEL, FrequencyScale.MEL),
    ],
)
def test_the_window_comes_with_the_frequency_scale_of_its_type(
    qtbot: QtBot,
    fake_job_manager: type[FakeJobManager],
    state_type: SpectrogramTypeState,
    scale: FrequencyScale,
):
    view_model = make_spectrogram_view_model()
    view_model.spectrogram_settings = replace(
        view_model.spectrogram_settings, type=state_type
    )
    view_model.compute_sgram_window(np.arange(1000, dtype=np.float64), 1000, 100, 500)

    view_model.job_managers["sgram_window"].jobs[0].on_success(
        Spectrogram(t=np.array([0.0]), f=np.array([0.0]), sxx=np.array([[1.0]]))
    )

    assert view_model.sgram_state.frequency_scale == scale


# --------------------------- compute_spectrogram_mmap ---------------------------


def test_compute_spectrogram_mmap_updates_state_on_success(
    qtbot: QtBot, fake_job_manager: type[FakeJobManager]
):
    view_model = make_spectrogram_view_model()
    x = np.arange(1000, dtype=np.float64)

    view_model.compute_spectrogram_mmap(x, 1000)

    manager = view_model.job_managers["sgram_mmap"]
    job = manager.jobs[0]
    # 11 evenly spaced values (0..10) give exact, interpolation-free 20th/
    # 80th percentiles (2.0 and 8.0) for a simple, easily-verified fixture.
    sgram = SpectrogramMmap(
        t_mmap=np.arange(11, dtype=np.float64) * 0.01,
        sxx_mmap=np.array([np.arange(11, dtype=np.float64)]),
        frames_per_sec=100.0,
        frames_computed=11,
        samples_computed=200,
    )

    job.on_success(sgram)

    assert view_model.sgram_state.frames_computed == 11
    assert view_model.sgram_state.samples_computed == 200
    assert view_model.sgram_state.frames_per_sec == 100.0
    assert view_model.sgram_state.low_sxx == 2.0
    assert view_model.sgram_state.high_sxx == 8.0


def test_compute_spectrogram_mmap_ignores_unwritten_buffer_tail(
    qtbot: QtBot, fake_job_manager: type[FakeJobManager]
):
    view_model = make_spectrogram_view_model()
    x = np.arange(1000, dtype=np.float64)

    view_model.compute_spectrogram_mmap(x, 1000)

    manager = view_model.job_managers["sgram_mmap"]
    job = manager.jobs[0]

    valid = np.arange(11, dtype=np.float64)
    padded = np.concatenate([valid, [-1000.0, -1000.0]])
    sgram = SpectrogramMmap(
        t_mmap=np.concatenate([valid * 0.01, [0.0, 0.0]]),
        sxx_mmap=np.array([padded]),
        frames_per_sec=100.0,
        frames_computed=11,
        samples_computed=200,
    )

    job.on_success(sgram)

    assert view_model.sgram_state.low_sxx == 2.0
    assert view_model.sgram_state.high_sxx == 8.0


def test_compute_spectrogram_mmap_launches_only_once(
    qtbot: QtBot, fake_job_manager: type[FakeJobManager]
):
    view_model = make_spectrogram_view_model()
    x = np.arange(1000, dtype=np.float64)

    view_model.compute_spectrogram_mmap(x, 1000)
    view_model.compute_spectrogram_mmap(x, 1000)

    manager = view_model.job_managers["sgram_mmap"]
    assert len(manager.jobs) == 1


def test_compute_spectrogram_mmap_ignores_stale_generation(
    qtbot: QtBot, fake_job_manager: type[FakeJobManager]
):
    view_model = make_spectrogram_view_model()
    x = np.arange(1000, dtype=np.float64)

    view_model.compute_spectrogram_mmap(x, 1000)
    manager = view_model.job_managers["sgram_mmap"]
    job = manager.jobs[0]

    view_model._buffer_generation += 1
    sgram = SpectrogramMmap(
        t_mmap=np.array([0.0]),
        sxx_mmap=np.array([[1.0]]),
        frames_per_sec=100.0,
        frames_computed=1,
        samples_computed=100,
    )
    job.on_success(sgram)

    assert view_model.sgram_state.frames_computed == 0


# --------------------------- adjust_gray_scale ---------------------------


def test_adjust_gray_scale_applies_adjustment(qtbot: QtBot):
    view_model = make_spectrogram_view_model()
    view_model.sgram_state = replace(view_model.sgram_state, gray_cutoff=0.3)
    received = []
    view_model.subscribe(received.append)

    view_model.adjust_gray_scale(0.1)

    assert view_model.sgram_state.gray_cutoff == pytest.approx(0.4)
    assert received[-1] is view_model.sgram_state


def test_adjust_gray_scale_clamps_to_upper_bound(qtbot: QtBot):
    view_model = make_spectrogram_view_model()
    view_model.sgram_state = replace(view_model.sgram_state, gray_cutoff=0.65)

    view_model.adjust_gray_scale(0.5)

    assert view_model.sgram_state.gray_cutoff == 0.7


def test_adjust_gray_scale_clamps_to_lower_bound(qtbot: QtBot):
    view_model = make_spectrogram_view_model()
    view_model.sgram_state = replace(view_model.sgram_state, gray_cutoff=0.05)

    view_model.adjust_gray_scale(-0.5)

    assert view_model.sgram_state.gray_cutoff == 0.0


# --------------------------- update_sxx_percentiles ---------------------------


def test_update_sxx_percentiles_computes_20th_and_80th(qtbot: QtBot):
    view_model = make_spectrogram_view_model()

    view_model.update_sxx_percentiles(np.arange(11, dtype=np.float64))

    assert view_model.sgram_state.low_sxx == 2.0
    assert view_model.sgram_state.high_sxx == 8.0


def test_update_sxx_percentiles_replaces_low_and_high(qtbot: QtBot):
    view_model = make_spectrogram_view_model()
    view_model.update_sxx_percentiles(np.arange(11, dtype=np.float64) - 100)

    view_model.update_sxx_percentiles(np.arange(11, dtype=np.float64))

    assert view_model.sgram_state.low_sxx == 2.0
    assert view_model.sgram_state.high_sxx == 8.0


def test_update_sxx_percentiles_is_not_skewed_by_a_single_outlier(qtbot: QtBot):
    view_model = make_spectrogram_view_model()
    data = np.concatenate([np.arange(11, dtype=np.float64), [-3076.0]])

    view_model.update_sxx_percentiles(data)

    assert view_model.sgram_state.low_sxx > -100
    assert view_model.sgram_state.high_sxx > 0


def test_update_sxx_percentiles_does_nothing_for_empty_input(qtbot: QtBot):
    view_model = make_spectrogram_view_model()
    before = view_model.sgram_state

    view_model.update_sxx_percentiles(np.array([]))

    assert view_model.sgram_state is before


def test_update_sxx_percentiles_estimates_correctly_from_a_large_sample(
    qtbot: QtBot,
):
    view_model = make_spectrogram_view_model()
    rng = np.random.default_rng(42)
    data = rng.uniform(-70, -5, size=(257, 500_000)).astype(np.float32)

    view_model.update_sxx_percentiles(data)

    true_low, true_high = np.percentile(data, [20, 80])
    assert view_model.sgram_state.low_sxx == pytest.approx(true_low, abs=0.5)
    assert view_model.sgram_state.high_sxx == pytest.approx(true_high, abs=0.5)


# --------------------------- _sample_sxx ---------------------------


def test_sample_sxx_returns_full_array_at_or_under_threshold(qtbot: QtBot):
    view_model = make_spectrogram_view_model()
    data = np.arange(SPECTROGRAM_PERCENTILE_SAMPLE_SIZE, dtype=np.float64)

    sample = view_model._sample_sxx(data)

    np.testing.assert_array_equal(np.sort(sample), data)


def test_sample_sxx_caps_size_when_over_threshold(qtbot: QtBot):
    view_model = make_spectrogram_view_model()
    data = np.arange(SPECTROGRAM_PERCENTILE_SAMPLE_SIZE + 1, dtype=np.float64)

    sample = view_model._sample_sxx(data)

    assert sample.size == SPECTROGRAM_PERCENTILE_SAMPLE_SIZE
    assert np.all(np.isin(sample, data))


def test_sample_sxx_samples_from_a_2d_array(qtbot: QtBot):
    view_model = make_spectrogram_view_model()
    data = np.arange(300 * 400, dtype=np.float64).reshape(300, 400)

    sample = view_model._sample_sxx(data)

    assert sample.size == SPECTROGRAM_PERCENTILE_SAMPLE_SIZE
    assert np.all(np.isin(sample, data))


def test_sample_sxx_is_deterministic_across_fresh_instances(qtbot: QtBot):
    data = np.arange(SPECTROGRAM_PERCENTILE_SAMPLE_SIZE * 3, dtype=np.float64)

    sample_a = make_spectrogram_view_model()._sample_sxx(data)
    sample_b = make_spectrogram_view_model()._sample_sxx(data)

    np.testing.assert_array_equal(sample_a, sample_b)


# --------------------------- invalidate_spectrogram ---------------------------


def test_invalidate_spectrogram_increments_generation_and_clears_mmap(
    qtbot: QtBot, fake_job_manager: type[FakeJobManager]
):
    view_model = make_spectrogram_view_model()
    generation_before = view_model._buffer_generation
    view_model.sgram_state = replace(
        view_model.sgram_state,
        sxx_mmap=np.zeros((1, 1)),
        t_mmap=np.zeros(1),
        frames_computed=5,
    )
    view_model.compute_spectrogram_mmap(np.arange(10, dtype=np.float64), 1000)

    view_model.invalidate_spectrogram()

    assert view_model._buffer_generation == generation_before + 1
    assert view_model.sgram_state.sxx_mmap is None
    assert view_model.sgram_state.t_mmap is None
    assert view_model.sgram_state.frames_computed == 0
    assert "sgram_mmap" not in view_model.job_managers


# --------------------------- set_window_state ---------------------------


def test_set_window_state_converts_sample_indices_and_loads(qtbot: QtBot):
    view_model = make_spectrogram_view_model()
    view_model.spectrogram_settings = replace(view_model.spectrogram_settings, fs=2000)
    load_calls = []
    view_model.load_spectrogram = lambda: load_calls.append(True)

    view_model.set_window_state(start=0, end=1000, raw_fs=1000)

    assert view_model.window_state == SpectrogramWindowState(0, 2000)
    assert load_calls == [True]


def test_set_window_state_updates_settings_fs_when_target_given(qtbot: QtBot):
    view_model = make_spectrogram_view_model()
    view_model.load_spectrogram = lambda: None

    view_model.set_window_state(start=0, end=1000, raw_fs=1000, target_fs=4000)

    assert view_model.spectrogram_settings.fs == 4000
    assert view_model.window_state == SpectrogramWindowState(0, 4000)


# --------------------------- update_settings ---------------------------


def test_update_settings_returns_early_without_raw_audio(qtbot: QtBot):
    view_model = make_spectrogram_view_model()
    new_settings = replace(view_model.spectrogram_settings, window_size=0.02)

    view_model.update_settings(new_settings)

    assert view_model.spectrogram_settings == new_settings


def test_update_settings_resamples_when_fs_changes(
    qtbot: QtBot, fake_job_manager: type[FakeJobManager]
):
    view_model = make_spectrogram_view_model()
    view_model.raw_audio_state = AudioChannelState(
        np.arange(1000, dtype=np.float64), 1000
    )
    prep_calls = []
    view_model.prep_audio = lambda x, fs, keep_formants: prep_calls.append(
        (len(x), fs, keep_formants)
    )

    new_settings = replace(view_model.spectrogram_settings, fs=8000)
    view_model.update_settings(new_settings)

    # The formants were measured on the raw audio, which has not changed
    assert prep_calls == [(1000, 1000, True)]


def test_update_settings_reloads_without_resample_when_fs_unchanged(
    qtbot: QtBot,
):
    view_model = make_spectrogram_view_model()
    view_model.raw_audio_state = AudioChannelState(
        np.arange(1000, dtype=np.float64), 1000
    )
    invalidate_calls = []
    view_model.invalidate_spectrogram = lambda: invalidate_calls.append(True)
    load_calls = []
    view_model.load_spectrogram = lambda: load_calls.append(True)

    new_settings = replace(view_model.spectrogram_settings, window_size=0.02)
    view_model.update_settings(new_settings)

    assert invalidate_calls == [True]
    assert load_calls == [True]
    assert view_model.spectrogram_settings == new_settings


# --------------------------- on_error ---------------------------


def test_on_error_does_not_raise(qtbot: QtBot, capsys: pytest.CaptureFixture):
    view_model = make_spectrogram_view_model()

    view_model.on_error(ValueError("boom"))

    assert "boom" in capsys.readouterr().out


def test_prep_audio_on_success_rescales_window_when_prepped_fs_changes(
    qtbot: QtBot, fake_job_manager: type[FakeJobManager]
):
    view_model = make_spectrogram_view_model()
    view_model.load_spectrogram = lambda: None
    view_model.prepped_audio_state = AudioChannelState(np.zeros(32000), 16000)
    view_model.window_state = SpectrogramWindowState(8000, 31999)

    view_model.prep_audio(np.zeros(16000), 8000)
    job = view_model.job_managers["prep_audio"].jobs[0]
    job.on_success({0: AudioSignal(np.zeros(16000), 8000)})

    assert view_model.window_state == SpectrogramWindowState(4000, 15999)


# --------------------------- formants ---------------------------


def test_prep_audio_drops_the_formants_of_the_audio_it_replaces(
    qtbot: QtBot, fake_job_manager: type[FakeJobManager]
):
    view_model = make_spectrogram_view_model()
    view_model.formant_track = FormantTrack(np.array([1.0]), np.ones((1, 4)))
    received = []
    view_model.subscribe(received.append)

    view_model.prep_audio(np.zeros(1000), 1000)
    view_model.job_managers["prep_audio"].jobs[0].on_success(
        {0: AudioSignal(np.zeros(2000), 2000)}
    )

    assert len(view_model.formant_track.sec) == 0
    assert any(isinstance(s, FormantTrackState) and len(s.sec) == 0 for s in received)


def test_a_new_sample_rate_for_the_spectrogram_keeps_the_formants(
    qtbot: QtBot, fake_job_manager: type[FakeJobManager]
):
    # Changing the top frequency prepares the same audio again at another rate
    view_model = make_formant_view_model()
    view_model.formant_track = piece(0.5, 1.5, 2.5)
    received = []
    view_model.subscribe(received.append)

    view_model.prep_audio(np.zeros(4000), 1000, keep_formants=True)
    view_model.job_managers["prep_audio"].jobs[0].on_success(
        {0: AudioSignal(np.zeros(16000), 4000)}
    )

    np.testing.assert_allclose(view_model.formant_track.sec, [0.5, 1.5, 2.5])
    dots = [s for s in received if isinstance(s, FormantTrackState)]
    # The window kept its place in time (1 s to 3 s) while its samples were
    # renumbered for the new rate, so the dots in it are shown again
    np.testing.assert_allclose(dots[-1].sec, [1.5, 2.5])


def make_formant_view_model(
    track_formants: TrackFormants | None = None,
) -> SpectrogramViewModel:
    view_model = make_spectrogram_view_model(track_formants=track_formants)
    view_model.raw_audio_state = AudioChannelState(np.zeros(4000), 1000)
    view_model.prepped_audio_state = AudioChannelState(np.zeros(8000), 2000)
    view_model.window_state = SpectrogramWindowState(2000, 6000)  # 1 s to 3 s
    return view_model


def piece(*secs: float) -> FormantTrack:
    sec = np.array(secs)
    return FormantTrack(sec, np.repeat(sec[:, None], 4, axis=1) * 1000)


def test_track_formants_tracks_raw_audio_nearest_the_window_first(
    qtbot: QtBot,
    fake_job_manager: type[FakeJobManager],
):
    track_formants = mock_use_case(TrackFormants)
    view_model = make_formant_view_model(track_formants)
    settings = FormantSettingsState(
        FormantMethodState.TVLP, 0.9, order=12, top_frequency=7000, median_f0=120
    )

    view_model.track_formants(settings)

    assert view_model.formant_settings == settings
    x, fs, options, priority_sec = track_formants.call_args.args
    assert len(x) == 4000  # the whole file
    assert fs == 1000
    assert options == FormantOptions(
        FormantMethod.TVLP, 0.9, order=12, top_frequency=7000, median_f0=120
    )
    assert priority_sec == 1.0  # the window starts at 1 s


def test_track_formants_emits_dots_in_the_window_as_chunks_arrive(
    qtbot: QtBot,
    fake_job_manager: type[FakeJobManager],
):
    view_model = make_formant_view_model()  # window 1 s to 3 s
    received = []
    view_model.subscribe(received.append)
    view_model.track_formants(FormantSettingsState())
    assert any(isinstance(s, LoadProgressState) and s.is_loading for s in received)
    job = view_model.job_managers["formants"].jobs[0]
    received.clear()

    job.on_success(piece(0.5, 1.5, 2.5))

    dots = received[0]
    assert isinstance(dots, FormantTrackState)
    np.testing.assert_allclose(dots.sec, [1.5, 2.5])  # 0.5 s is out of view

    received.clear()
    job.on_success(piece(3.5, 2.0))

    np.testing.assert_allclose(received[-1].sec, [1.5, 2.0, 2.5])


def formant_progress(received: list) -> list[LoadProgressState]:
    return [s for s in received if isinstance(s, LoadProgressState)]


def test_the_busy_bar_stays_on_until_all_the_formants_are_tracked(
    qtbot: QtBot,
    fake_job_manager: type[FakeJobManager],
):
    view_model = make_formant_view_model()
    received = []
    view_model.subscribe(received.append)

    view_model.track_formants(FormantSettingsState())

    assert formant_progress(received)[-1] == LoadProgressState(
        True, "Tracking formants…"
    )
    job = view_model.job_managers["formants"].jobs[0]
    received.clear()

    job.on_success(piece(0.5, 1.5))
    job.on_success(piece(2.5, 3.5))

    assert formant_progress(received) == []  # still busy


def test_the_busy_bar_goes_off_when_the_formant_job_finishes(
    qtbot: QtBot,
    fake_job_manager: type[FakeJobManager],
):
    view_model = make_formant_view_model()
    received = []
    view_model.subscribe(received.append)
    view_model.track_formants(FormantSettingsState())
    job = view_model.job_managers["formants"].jobs[0]
    received.clear()

    job.on_success(piece(1.5))
    view_model.job_managers["formants"].signals.finished.emit()

    assert formant_progress(received) == [LoadProgressState(False)]


def test_a_stopped_formant_job_does_not_turn_off_a_newer_ones_busy_bar(
    qtbot: QtBot,
    fake_job_manager: type[FakeJobManager],
):
    view_model = make_formant_view_model()
    view_model.track_formants(FormantSettingsState())
    old_manager = view_model.job_managers["formants"]
    view_model.track_formants(FormantSettingsState())  # replaces it
    received = []
    view_model.subscribe(received.append)

    old_manager.signals.finished.emit()

    assert formant_progress(received) == []


def test_the_busy_bar_goes_off_when_formant_tracking_fails(
    qtbot: QtBot,
    fake_job_manager: type[FakeJobManager],
):
    view_model = make_formant_view_model()
    received = []
    view_model.subscribe(received.append)
    view_model.track_formants(FormantSettingsState())
    job = view_model.job_managers["formants"].jobs[0]
    received.clear()

    job.on_error(ValueError("boom"))

    assert LoadProgressState(False) in received


def test_resampling_leaves_the_busy_bar_on_while_formants_are_tracking(
    qtbot: QtBot,
    fake_job_manager: type[FakeJobManager],
):
    view_model = make_formant_view_model()
    view_model.track_formants(FormantSettingsState())
    received = []
    view_model.subscribe(received.append)
    view_model.prep_audio(np.zeros(4000), 1000, keep_formants=True)

    view_model.job_managers["prep_audio"].jobs[0].on_success(
        {0: AudioSignal(np.zeros(8000), 2000)}
    )

    assert formant_progress(received)[-1].is_loading


def test_automatic_lpc_order_is_reported_when_the_first_chunk_arrives(
    qtbot: QtBot,
    fake_job_manager: type[FakeJobManager],
):
    view_model = make_formant_view_model()
    received = []
    view_model.subscribe(received.append)
    view_model.track_formants(FormantSettingsState(FormantMethodState.LPC))
    job = view_model.job_managers["formants"].jobs[0]
    received.clear()

    job.on_success(replace(piece(1.5), order=14))
    job.on_success(replace(piece(2.5), order=14))

    messages = [s for s in received if isinstance(s, StatusMessageState)]
    assert [m.message for m in messages] == ["Automatic LPC order chosen: 14"]


def test_a_chosen_lpc_order_is_not_reported(
    qtbot: QtBot,
    fake_job_manager: type[FakeJobManager],
):
    view_model = make_formant_view_model()
    received = []
    view_model.subscribe(received.append)
    view_model.track_formants(FormantSettingsState(FormantMethodState.LPC, order=12))
    job = view_model.job_managers["formants"].jobs[0]

    job.on_success(replace(piece(1.5), order=12))

    assert not any(isinstance(s, StatusMessageState) for s in received)


def test_a_method_without_an_order_reports_nothing(
    qtbot: QtBot,
    fake_job_manager: type[FakeJobManager],
):
    view_model = make_formant_view_model()
    received = []
    view_model.subscribe(received.append)
    view_model.track_formants(FormantSettingsState())
    job = view_model.job_managers["formants"].jobs[0]

    job.on_success(piece(1.5))

    assert not any(isinstance(s, StatusMessageState) for s in received)


def test_set_window_state_emits_the_dots_for_the_new_window(qtbot: QtBot):
    view_model = make_formant_view_model()
    view_model.load_spectrogram = lambda: None
    view_model.formant_track = piece(0.5, 1.5, 2.5, 3.5)
    received = []
    view_model.subscribe(received.append)

    view_model.set_window_state(start=1000, end=2000, raw_fs=1000, target_fs=2000)

    dots = received[-1]
    assert isinstance(dots, FormantTrackState)
    np.testing.assert_allclose(dots.sec, [1.5])  # window is now 1 s to 2 s


def test_set_window_state_without_formants_emits_no_formant_state(qtbot: QtBot):
    view_model = make_formant_view_model()
    view_model.load_spectrogram = lambda: None
    received = []
    view_model.subscribe(received.append)

    view_model.set_window_state(start=2000, end=4000, raw_fs=1000, target_fs=2000)

    assert not any(isinstance(s, FormantTrackState) for s in received)


def test_dots_are_hidden_when_the_window_is_too_long_to_show_a_spectrogram(
    qtbot: QtBot,
):
    view_model = make_formant_view_model()
    view_model.formant_track = piece(1.0, 2.0)
    view_model.window_state = SpectrogramWindowState(0, 2000 * 11)  # 11 s
    received = []
    view_model.subscribe(received.append)

    view_model.emit_formants()

    assert len(received[-1].sec) == 0


def test_track_formants_does_nothing_without_audio(qtbot: QtBot):
    track_formants = mock_use_case(TrackFormants)
    view_model = make_spectrogram_view_model(track_formants=track_formants)

    view_model.track_formants(FormantSettingsState())

    track_formants.assert_not_called()


def test_track_formants_again_stops_the_previous_run_and_discards_its_dots(
    qtbot: QtBot,
    fake_job_manager: type[FakeJobManager],
):
    view_model = make_formant_view_model()
    view_model.track_formants(FormantSettingsState())
    first_manager = view_model.job_managers["formants"]
    first_job = first_manager.jobs[0]

    view_model.track_formants(FormantSettingsState())
    first_job.on_success(piece(1.5))

    assert first_manager.quit_called
    assert view_model.job_managers["formants"] is not first_manager
    assert len(view_model.formant_track.sec) == 0


def test_clear_formants_discards_pending_chunks_and_stops_the_task(
    qtbot: QtBot,
    fake_job_manager: type[FakeJobManager],
):
    view_model = make_formant_view_model()
    view_model.track_formants(FormantSettingsState())
    manager = view_model.job_managers["formants"]
    job = manager.jobs[0]
    received = []
    view_model.subscribe(received.append)

    view_model.clear_formants()
    job.on_success(piece(1.5))

    assert manager.quit_called
    assert received[0] == LoadProgressState(False)
    assert isinstance(received[1], FormantTrackState)
    assert len(received[1].sec) == 0
    assert len(received) == 2


def test_clear_formants_forgets_the_measured_formants(qtbot: QtBot):
    view_model = make_formant_view_model()
    view_model.formant_track = piece(1.5)

    view_model.clear_formants()

    assert len(view_model.formant_track.sec) == 0


def test_track_formants_error_stops_progress(
    qtbot: QtBot,
    fake_job_manager: type[FakeJobManager],
):
    view_model = make_formant_view_model()
    view_model.track_formants(FormantSettingsState())
    job = view_model.job_managers["formants"].jobs[0]
    received = []
    view_model.subscribe(received.append)

    job.on_error(RuntimeError("boom"))

    assert received == [LoadProgressState(False)]


def test_open_spectral_slice_emits_action(qtbot: QtBot):
    view_model = make_spectrogram_view_model()

    with qtbot.waitSignal(view_model.state_changed, timeout=1000) as blocker:
        view_model.open_spectral_slice()

    assert isinstance(blocker.args[0], SpectralSliceAction)


def test_clear_forgets_the_audio_and_the_spectrogram(
    qtbot: QtBot, fake_job_manager: type[FakeJobManager]
):
    view_model = make_spectrogram_view_model()
    view_model.raw_audio_state = AudioChannelState(np.zeros(10), 1000)
    view_model.prepped_audio_state = AudioChannelState(np.zeros(10), 1000)
    view_model.window_state = SpectrogramWindowState(1, 5)
    view_model.sgram_state = SpectrogramState(is_showing=True, is_loading=False)
    generation = view_model._buffer_generation

    view_model.clear()

    assert view_model.raw_audio_state is None
    assert view_model.prepped_audio_state is None
    assert view_model.window_state == SpectrogramWindowState()
    assert view_model.sgram_state.is_showing is False
    assert view_model._buffer_generation > generation


def test_clear_stops_the_background_work(qtbot: QtBot, fake_job_manager: type):
    view_model = make_spectrogram_view_model()
    view_model.prep_audio(np.zeros(1000), 1000)
    assert "prep_audio" in view_model.job_managers

    view_model.clear()

    assert "prep_audio" not in view_model.job_managers
