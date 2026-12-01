import bisect
from dataclasses import replace

import numpy as np
from PyQt6.QtCore import pyqtSlot

from core.load_audio.entity.audio_signal import AudioSignal
from core.spectrogram.compute_sgram import ComputeSpectrogram
from core.spectrogram.compute_sgram_mmap import ComputeSpectrogramMmap
from core.spectrogram.entity.spectrogram import Spectrogram
from core.spectrogram.entity.spectrogram_mmap import SpectrogramMmap
from core.spectrogram.entity.spectrogram_type import SpectrogramType
from core.track_formants.entity.formant_track import FormantTrack
from core.track_formants.track_formants import TrackFormants
from core.transform_audio.prep_audio import PrepAudio
from res.constants import (
    FORMANT_MIN_ORDER,
    MAX_SGRAM_LENGTH,
    SPECTROGRAM_HIGH_PERCENTILE,
    SPECTROGRAM_LOW_PERCENTILE,
    SPECTROGRAM_PERCENTILE_SAMPLE_SIZE,
    SPECTROGRAM_PRE_EMPHASIS,
)
from ui.base.state import State
from ui.base.view_model import ViewModel
from ui.document.state.audio_channel_state import (
    AudioChannelState,
    to_audio_channel_state,
)
from ui.document.state.load_progress_state import LoadProgressState
from ui.document.state.status_message_state import StatusMessageState
from ui.spectral_slice.state.spectral_slice_action import SpectralSliceAction
from ui.spectrogram.state.audio_prepped import AudioPrepped
from ui.spectrogram.state.formant_settings import (
    FormantSettingsState,
    to_formant_options,
)
from ui.spectrogram.state.formant_track_state import (
    FormantTrackState,
    to_formant_track_state,
)
from ui.spectrogram.state.spectrogram_settings import (
    SpectrogramSettingsState,
    SpectrogramTypeState,
)
from ui.spectrogram.state.spectrogram_state import (
    FrequencyScale,
    SpectrogramState,
    SpectrogramUnavailable,
)
from ui.spectrogram.state.spectrogram_window_state import SpectrogramWindowState


class SpectrogramViewModel(ViewModel):
    def __init__(
        self,
        track_formants: TrackFormants,
        prep_audio: PrepAudio,
        compute_spectrogram: ComputeSpectrogram,
        compute_spectrogram_mmap: ComputeSpectrogramMmap,
    ):
        super().__init__()
        self.spectrogram_settings = SpectrogramSettingsState()
        self.raw_audio_state: AudioChannelState | None = None
        self.prepped_audio_state: AudioChannelState | None = None
        self.sgram_state = SpectrogramState()
        self.window_state = SpectrogramWindowState()
        self.formant_settings = FormantSettingsState()
        self.formant_track = FormantTrack()

        self._buffer_generation = 0
        self._formant_generation = 0
        # Fixed seed: the displayed range is reproducible across app runs and tests
        self._percentile_rng = np.random.default_rng(0)

        self.state_changed.connect(self.on_state_changed)

        self.track_formants_use_case = track_formants
        self.prep_audio_use_case = prep_audio
        self.compute_sgram_use_case = compute_spectrogram
        self.compute_sgram_mmap_use_case = compute_spectrogram_mmap

    @pyqtSlot(object)
    def on_state_changed(self, model: State):
        if isinstance(model, AudioPrepped) and self.sgram_state.is_showing:
            self.load_spectrogram()

    def set_target_fs(self, target_fs: int):
        """Set the prepped sample rate used for the next prep_audio."""
        self.spectrogram_settings = replace(self.spectrogram_settings, fs=target_fs)

    @pyqtSlot(object, object)
    def prep_audio(self, x: np.ndarray, fs: int, keep_formants: bool = False):
        """Prepare the raw audio at the spectrogram settings' sample rate,
        which is independent of (and may exceed) the raw rate.

        Formants are measured on the raw audio, so they are dropped with a change
        of that audio, but kept (`keep_formants`) when only the sample rate of the
        spectrogram changes."""
        target_fs = self.spectrogram_settings.fs

        self.raw_audio_state = AudioChannelState(x, fs)
        task = self.prep_audio_use_case(
            {0: AudioSignal(x, fs)}, target_fs, [0], pre=SPECTROGRAM_PRE_EMPHASIS
        )
        self.state_changed.emit(LoadProgressState(True))

        @pyqtSlot(object)
        def on_success(prepped: dict[int, AudioSignal]):
            new_state = to_audio_channel_state(prepped[0])
            self._rescale_window(self.prepped_audio_state, new_state)
            self.prepped_audio_state = new_state
            if keep_formants:
                # The window is the same stretch of time at the new rate
                self.emit_formants()
            else:
                self.clear_formants()
            self.invalidate_spectrogram()
            # Formants may still be tracking in the background
            self.state_changed.emit(
                self._formant_progress()
                if "formants" in self.job_managers
                else LoadProgressState(False)
            )
            self.state_changed.emit(AudioPrepped())

        self.launch_task(
            "prep_audio", task, on_success, self.on_error, replace_pending=True
        )

    def _rescale_window(self, old: AudioChannelState | None, new: AudioChannelState):
        """Window indices are prepped-audio samples, so a change of the
        prepped sample rate must carry them to the new units."""
        if old is None or old.fs == new.fs:
            return
        ratio = new.fs / old.fs
        last = max(len(new.x) - 1, 0)
        self.window_state = SpectrogramWindowState(
            min(int(self.window_state.start * ratio), last),
            min(int(self.window_state.end * ratio), last),
        )

    @pyqtSlot()
    def load_spectrogram(self):
        start, end = self.window_state.start, self.window_state.end

        if self.prepped_audio_state is None:
            return

        x, t, fs = (
            self.prepped_audio_state.x,
            self.prepped_audio_state.t,
            self.prepped_audio_state.fs,
        )
        start, end = self.window_state.start, self.window_state.end

        window_samples = int(self.spectrogram_settings.window_size * fs)
        too_long = (end - start) / fs > MAX_SGRAM_LENGTH
        too_short = (end - start) < window_samples * 10
        if too_long or too_short:
            self.sgram_state = replace(
                self.sgram_state,
                is_showing=False,
                is_loading=False,
                unavailable=(
                    SpectrogramUnavailable.TOO_LONG
                    if too_long
                    else SpectrogramUnavailable.TOO_SHORT
                ),
            )
            self.state_changed.emit(self.sgram_state)
            return

        self.load_spectrogram_window(x, t, fs, start, end)

        if self.sgram_state.sxx_mmap is None or self.sgram_state.t_mmap is None:
            self.compute_spectrogram_mmap(x, fs)

    def load_spectrogram_window(
        self, x: np.ndarray, t: np.ndarray, fs: int, start: int, end: int
    ):
        if (
            self.sgram_state.sxx_mmap is not None
            and self.sgram_state.t_mmap is not None
            and self.sgram_state.samples_computed > end
        ):
            frames_computed = self.sgram_state.frames_computed
            sfr = bisect.bisect_left(
                self.sgram_state.t_mmap[:frames_computed], t[start]
            )
            efr = bisect.bisect_left(self.sgram_state.t_mmap[:frames_computed], t[end])

            t_window = np.array(self.sgram_state.t_mmap[sfr:efr])
            sxx_window = np.array(self.sgram_state.sxx_mmap[:, sfr:efr])

            self.sgram_state = replace(
                self.sgram_state,
                t_window=t_window,
                sxx_window=sxx_window,
                is_showing=True,
                unavailable=None,
            )
            self.state_changed.emit(self.sgram_state)
        else:
            # The quick first look is an FFT one. The other types are too slow to
            # compute here on the GUI thread, so they show up with the window.
            if self.spectrogram_settings.type == SpectrogramTypeState.FFT:
                self.compute_low_res_sgram(x, fs, start, end)
            self.compute_sgram_window(x, fs, start, end)

    def compute_low_res_sgram(self, x: np.ndarray, fs: int, start: int, end: int):
        # SpectrogramSettingsState ensures that 'order' is large enough
        settings = replace(self.spectrogram_settings, step_size=0.003, order=7)
        task = self.compute_sgram_use_case(
            x[start:end], fs, settings.window_size, settings.step_size, settings.order
        )
        sgram = next(task)
        self.update_sgram_window_state(sgram.t, sgram.f, sgram.sxx, fs, start)

    def compute_sgram_window(self, x: np.ndarray, fs: int, start: int, end: int):
        settings = self.spectrogram_settings
        task = self.compute_sgram_use_case(
            x[start:end],
            fs,
            settings.window_size,
            settings.step_size,
            settings.order,
            SpectrogramType(settings.type.value),
            settings.multitaper_nw,
            settings.cepstral_lift,
            settings.lpc_order,
        )

        generation = self._buffer_generation

        @pyqtSlot(object)
        def on_success(sgram: Spectrogram):
            if generation != self._buffer_generation:
                return
            self.update_sgram_window_state(
                sgram.t,
                sgram.f,
                sgram.sxx,
                fs,
                start,
                frequency_scale_of(settings.type),
            )

        self.launch_task(
            "sgram_window", task, on_success, self.on_error, replace_pending=True
        )

    def update_sgram_window_state(
        self,
        t: np.ndarray,
        f: np.ndarray,
        sxx: np.ndarray,
        fs: int,
        start: int,
        frequency_scale: FrequencyScale = FrequencyScale.HZ,
    ):
        self.sgram_state = replace(
            self.sgram_state,
            t_window=t + (start / fs),
            sxx_window=sxx,
            f=f,
            frequency_scale=frequency_scale,
            is_showing=True,
            unavailable=None,
        )
        self.update_sxx_percentiles(sxx)
        self.state_changed.emit(self.sgram_state)

    def compute_spectrogram_mmap(self, x: np.ndarray, fs: int):
        generation = self._buffer_generation

        @pyqtSlot(object)
        def on_success(sgram: SpectrogramMmap):
            if generation != self._buffer_generation:
                return
            self.sgram_state = replace(
                self.sgram_state,
                sxx_mmap=sgram.sxx_mmap,
                t_mmap=sgram.t_mmap,
                frames_per_sec=sgram.frames_per_sec,
                frames_computed=sgram.frames_computed,
                samples_computed=sgram.samples_computed,
            )
            # Only use computed frames, not zero-pad values
            self.update_sxx_percentiles(sgram.sxx_mmap[:, : sgram.frames_computed])

        settings = self.spectrogram_settings
        task = self.compute_sgram_mmap_use_case(
            x,
            fs,
            settings.window_size,
            settings.step_size,
            settings.order,
            SpectrogramType(settings.type.value),
            nw=settings.multitaper_nw,
            lift=settings.cepstral_lift,
            lpc_order=settings.lpc_order,
        )
        self.launch_task("sgram_mmap", task, on_success, self.on_error, only_once=True)

    def track_formants(self, settings: FormantSettingsState):
        """Track formants in the whole file, nearest the current window first.
        Dots for the window are emitted as FormantTrackState as each chunk is
        measured and as the window moves. They are dropped when the audio is
        re-prepped."""
        self.formant_settings = settings

        if self.raw_audio_state is None or self.prepped_audio_state is None:
            return

        self.clear_formants()

        # Every formant method does its own resampling and preemphasis, so
        # they take the raw audio rather than the spectrogram's prepped audio.
        raw = self.raw_audio_state
        window_start, _ = self._window_seconds()
        task = self.track_formants_use_case(
            raw.x, raw.fs, to_formant_options(settings), window_start
        )

        generation = self._formant_generation
        # The busy bar stays on until every chunk is done: tracking a long file
        # with a slow method takes a while, and it can slow down other work
        self.state_changed.emit(self._formant_progress())
        is_first_chunk = True

        @pyqtSlot(object)
        def on_success(chunk: FormantTrack):
            nonlocal is_first_chunk
            if generation != self._formant_generation:
                return
            self.formant_track = self.formant_track.merged_with(chunk)
            if is_first_chunk:
                is_first_chunk = False
                if chunk.order > 0 and settings.order < FORMANT_MIN_ORDER:
                    self.state_changed.emit(
                        StatusMessageState(
                            self.tr("Automatic LPC order chosen: {}").format(
                                chunk.order
                            )
                        )
                    )
            self.emit_formants()

        @pyqtSlot(object)
        def on_error(err: Exception):
            if generation == self._formant_generation:
                self.state_changed.emit(LoadProgressState(False))
            self.on_error(err)

        @pyqtSlot()
        def on_finished():
            if generation == self._formant_generation:
                self.state_changed.emit(LoadProgressState(False))

        self.launch_task(
            "formants", task, on_success, on_error, on_finished=on_finished
        )

    def _formant_progress(self) -> LoadProgressState:
        return LoadProgressState(True, self.tr("Tracking formants…"))

    def clear_formants(self):
        """Drop all formant dots and stop tracking in the background"""
        self._formant_generation += 1
        if "formants" in self.job_managers:
            self.state_changed.emit(LoadProgressState(False))
        self.close_thread("formants")
        self.formant_track = FormantTrack()
        self.state_changed.emit(FormantTrackState())

    def emit_formants(self):
        """Emit the formants in the current window. Like the spectrogram, they
        show only for a window short enough to read."""
        start, end = self._window_seconds()
        visible = FormantTrack()
        if end - start <= MAX_SGRAM_LENGTH:
            visible = self.formant_track.between(start, end)
        self.state_changed.emit(to_formant_track_state(visible))

    def _window_seconds(self) -> tuple[float, float]:
        if self.prepped_audio_state is None:
            return 0.0, 0.0
        fs = self.prepped_audio_state.fs
        return self.window_state.start / fs, self.window_state.end / fs

    def clear(self):
        """Forget the audio and the spectrogram, and stop computing it"""
        self.invalidate_spectrogram()
        self.close_thread("prep_audio")
        self.raw_audio_state = None
        self.prepped_audio_state = None
        self.window_state = SpectrogramWindowState()
        self.sgram_state = SpectrogramState()

    @pyqtSlot()
    def open_spectral_slice(self):
        self.state_changed.emit(SpectralSliceAction())

    def adjust_gray_scale(self, adjustment: float):
        gray_cutoff = self.sgram_state.gray_cutoff + adjustment
        gray_cutoff = max(0.0, min(0.7, gray_cutoff))
        self.sgram_state = replace(self.sgram_state, gray_cutoff=gray_cutoff)
        self.state_changed.emit(self.sgram_state)

    def _sample_sxx(self, sxx: np.ndarray | np.memmap) -> np.ndarray:
        """A random sample of sxx's elements, capped at
        SPECTROGRAM_PERCENTILE_SAMPLE_SIZE"""
        if sxx.size <= SPECTROGRAM_PERCENTILE_SAMPLE_SIZE:
            return np.asarray(sxx)
        flat_indices = self._percentile_rng.integers(
            0, sxx.size, size=SPECTROGRAM_PERCENTILE_SAMPLE_SIZE
        )
        return sxx[np.unravel_index(flat_indices, sxx.shape)]

    def update_sxx_percentiles(self, sxx: np.ndarray | np.memmap):
        """Update near-extrema estimates for gray-scaling purposes."""
        if sxx.size == 0:
            return
        sample = self._sample_sxx(sxx)

        low, high = np.percentile(
            sample, [SPECTROGRAM_LOW_PERCENTILE, SPECTROGRAM_HIGH_PERCENTILE]
        )
        self.sgram_state = replace(
            self.sgram_state, low_sxx=float(low), high_sxx=float(high)
        )

    def invalidate_spectrogram(self):
        self._buffer_generation += 1
        self.close_thread("sgram_mmap")
        self.close_thread("sgram_window")
        self.sgram_state = replace(
            self.sgram_state, sxx_mmap=None, t_mmap=None, frames_computed=0
        )

    def set_window_state(
        self, start: int, end: int, raw_fs: int, target_fs: int | None = None
    ):
        if target_fs is None:
            target_fs = self.spectrogram_settings.fs
        else:
            self.spectrogram_settings = replace(self.spectrogram_settings, fs=target_fs)

        # convert to prepped audio sample indices
        fs_ratio = target_fs / raw_fs
        start_idx = int(start * fs_ratio)
        end_idx = int(end * fs_ratio)

        self.window_state = SpectrogramWindowState(start_idx, end_idx)
        self.load_spectrogram()
        if len(self.formant_track.sec) > 0:
            self.emit_formants()

    def update_settings(self, settings: SpectrogramSettingsState):
        is_resample = settings.fs != self.spectrogram_settings.fs
        self.spectrogram_settings = settings

        if self.raw_audio_state is None:
            return

        if is_resample:
            self.prep_audio(
                self.raw_audio_state.x, self.raw_audio_state.fs, keep_formants=True
            )
        else:
            self.invalidate_spectrogram()
            self.load_spectrogram()

    @pyqtSlot(object)
    def on_error(self, err: Exception):
        print(err)


def frequency_scale_of(type: SpectrogramTypeState) -> FrequencyScale:
    if type == SpectrogramTypeState.MEL:
        return FrequencyScale.MEL
    return FrequencyScale.HZ
