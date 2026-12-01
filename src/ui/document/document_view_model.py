from collections.abc import Callable, Collection, Iterable, Mapping
from dataclasses import replace

import numpy as np
from PyQt6.QtCore import pyqtSlot

from core.edit_audio.edit_audio import EditAudio
from core.edit_audio.entity.edit_command import EditCommand, EditCommandType
from core.edit_audio.entity.edit_result import EditResult
from core.load_audio.entity.audio_signal import AudioSignal
from core.load_audio.load_audio import LoadAudio
from core.play_audio.audio_player import AudioPlayer
from core.play_audio.entity.playback_poll import PlaybackPoll
from core.save_audio.save_audio import SaveAudio
from core.transform_audio.filter_audio import FilterAudio, FilterSpec
from core.transform_audio.prep_audio import PrepAudio
from res.constants import (
    DEFAULT_WINDOW_LENGTH,
    LATENCY_WARNING_THRESHOLD_S,
    MAX_UNDO_HISTORY,
)
from ui.annotation.annotation_view_model import AnnotationViewModel
from ui.annotation.state.add_tiers_state import AddTiersAction
from ui.annotation.state.annotation_selected_state import AnnotationSelectedState
from ui.annotation.state.arrange_tiers_state import ArrangeTiersAction
from ui.annotation.state.tier_display_state import TierDisplayState
from ui.annotation.state.tier_search_state import TierSearchAction
from ui.base.dependency_factory import ViewModelFactory
from ui.base.state import State
from ui.base.view_model import ViewModel
from ui.document.state.audio_channel_state import (
    AudioChannelState,
    AudioState,
    peak_dbfs,
    to_audio_channel_state,
    to_audio_signal,
    to_audio_signals,
    to_audio_state,
)
from ui.document.state.audio_loaded import AudioLoaded
from ui.document.state.channel_state import ChannelState
from ui.document.state.cursor_state import CursorState
from ui.document.state.document_window_state import DocumentWindowState
from ui.document.state.edit_command_state import EditCommandState
from ui.document.state.load_progress_state import LoadProgressState
from ui.document.state.mark_state import MarkState
from ui.document.state.playback_state import PlaybackState
from ui.document.state.plot_layout_state import PlotLayoutState, PlotType
from ui.document.state.select_state import SelectState
from ui.document.state.status_message_state import StatusMessageState
from ui.main.state.audio_open_options import AudioOpenOptionsState, ChannelMode
from ui.spectral_slice.state.spectral_slice_action import SpectralSliceAction
from ui.spectrogram.spectrogram_view_model import SpectrogramViewModel
from ui.spectrogram.state.audio_prepped import AudioPrepped
from ui.waveform.audio_wave_view_model import AudioWaveViewModel
from ui.waveform.state.audio_wave_action import (
    AudioFilterAction,
    AudioInfoAction,
    AudioResampleAction,
    AudioReverseAction,
    AudioRevertToOriginalAction,
    AudioScaleAction,
)
from ui.waveform.state.audio_wave_state import to_audio_wave_state
from ui.waveform.state.channel_active_state import ChannelActiveState
from ui.waveform.state.delete_channel_state import DeleteChannelState


class DocumentViewModel(ViewModel):
    def __init__(
        self,
        view_model_factory: ViewModelFactory,
        edit_audio: EditAudio,
        load_audio: LoadAudio,
        prep_audio: PrepAudio,
        filter_audio: FilterAudio,
        save_audio: SaveAudio,
        file_stem: str | None = None,
        dir_path: str | None = None,
    ):
        super().__init__()

        self.file_stem = file_stem
        self.dir_path = dir_path

        self.raw_audio_state: AudioState = AudioState()
        self.audio_state: AudioState = AudioState()
        self.channel_state: ChannelState = ChannelState()
        self.select_state: SelectState = SelectState()
        self.document_window_state: DocumentWindowState = DocumentWindowState()
        self.plot_layout_state: PlotLayoutState = PlotLayoutState()

        # Whether this document's tab is on screen (see set_shown)
        self.is_shown = True
        self.playback_state = PlaybackState()
        self.mark_state: MarkState = MarkState()
        self.audio_loaded_state: AudioLoaded = AudioLoaded()

        # A span (s) to bring into view once audio finishes loading
        self.pending_reveal: tuple[float, float] | None = None

        self.audio_options: AudioOpenOptionsState = AudioOpenOptionsState()

        self.undo_stack: list[EditCommandState] = []
        self.redo_stack: list[EditCommandState] = []

        self.view_model_factory = view_model_factory

        self.audio_wave_view_models: list[AudioWaveViewModel] = []
        self.spectrogram_view_model = view_model_factory.create(SpectrogramViewModel)
        self.annotation_view_model = view_model_factory.create(
            AnnotationViewModel, file_stem, dir_path
        )

        self.state_changed.connect(self.on_state_changed)
        self.spectrogram_view_model.state_changed.connect(self.on_sgram_state_change)
        self.annotation_view_model.state_changed.connect(self.on_annot_state_changed)

        self.audio_player = AudioPlayer()
        self.edit_audio_use_case = edit_audio
        self.load_audio_use_case = load_audio
        self.prep_audio_use_case = prep_audio
        self.filter_audio_use_case = filter_audio
        self.save_audio_use_case = save_audio

    @pyqtSlot(object)
    def on_state_changed(self, model: State):
        if isinstance(model, AudioLoaded):
            # A newly loaded file seeds the spectrogram's rate from the open
            # options; afterwards it is only changed by the spectrogram settings.
            self.spectrogram_view_model.set_target_fs(self.audio_options.target_fs)
            self.prep_audio_spectrogram()

    @pyqtSlot(object)
    def on_sgram_state_change(self, model: State):
        if isinstance(
            model,
            (LoadProgressState, AudioPrepped, StatusMessageState, SpectralSliceAction),
        ):
            self.state_changed.emit(model)
        if (
            isinstance(model, AudioPrepped)
            and self.plot_layout_state.has_spectrogram()
            and not self.spectrogram_view_model.sgram_state.is_showing
        ):
            # The spectrogram was asked for before its audio was ready
            self.update_spectrogram()

    @pyqtSlot(object)
    def on_annot_state_changed(self, model: State):
        if isinstance(
            model,
            (StatusMessageState, AddTiersAction, TierSearchAction, ArrangeTiersAction),
        ):
            self.state_changed.emit(model)
        elif isinstance(model, AnnotationSelectedState):
            self.select_and_play(model.sel_start, model.sel_end)

    @pyqtSlot(object)
    def on_wave_state_changed(self, model: State):
        if isinstance(
            model,
            (
                AudioScaleAction,
                AudioResampleAction,
                AudioFilterAction,
                AudioInfoAction,
                SpectralSliceAction,
            ),
        ):
            self.state_changed.emit(model)
        elif isinstance(model, AudioReverseAction):
            self.reverse_audio()
        elif isinstance(model, AudioRevertToOriginalAction):
            self.revert_to_original()
        if isinstance(model, DeleteChannelState):
            self.delete_channel(model.idx)
        if isinstance(model, ChannelActiveState):
            self.toggle_channel_active(model.idx, model.is_active)

    def toggle_wave(self):
        plots = self.plot_layout_state.plots.copy()
        if PlotType.WAVEFORM not in plots:
            plots.add(PlotType.WAVEFORM)
            self.update_audio_waveform()
        elif len(plots) > 1:
            plots.remove(PlotType.WAVEFORM)

        self.plot_layout_state = replace(self.plot_layout_state, plots=plots)
        self.state_changed.emit(self.plot_layout_state)

    def toggle_spectrogram(self):
        plots = self.plot_layout_state.plots.copy()
        if PlotType.SPECTROGRAM not in plots:
            plots.add(PlotType.SPECTROGRAM)
            self.update_spectrogram()
        elif len(plots) > 1:
            plots.remove(PlotType.SPECTROGRAM)

        self.plot_layout_state = replace(self.plot_layout_state, plots=plots)
        self.state_changed.emit(self.plot_layout_state)

    def toggle_annotations(self):
        plots = self.plot_layout_state.plots.copy()
        if PlotType.ANNOTATION not in plots:
            plots.add(PlotType.ANNOTATION)
            self.update_annotation_state()
        elif len(plots) > 1:
            plots.remove(PlotType.ANNOTATION)

        self.plot_layout_state = replace(self.plot_layout_state, plots=plots)
        self.state_changed.emit(self.plot_layout_state)

    def set_plots(self, plots: Iterable[PlotType]):
        """Show exactly `plots` (at least one), e.g. to carry the display plan
        of another document over to this one."""
        new_plots = set(plots) or {PlotType.WAVEFORM}
        if new_plots == self.plot_layout_state.plots:
            return

        self.plot_layout_state = replace(self.plot_layout_state, plots=new_plots)
        if self.primary_channel() is None:
            # Nothing to plot yet; the view lays out the plots once audio loads
            return

        if self.plot_layout_state.has_waveform():
            self.update_audio_waveform()
        if self.plot_layout_state.has_spectrogram():
            self.update_spectrogram()
        if self.plot_layout_state.has_annotation():
            self.update_annotation_state()
        self.state_changed.emit(self.plot_layout_state)

    def load_audio(self, filepath: str | list[str], options: AudioOpenOptionsState):
        self.audio_options = options
        self.channel_state = ChannelState(
            primary_channel=options.primary_channel,
            channel_mode=options.channel_mode,
            active_channels=frozenset(options.retained_channels),
        )

        @pyqtSlot(object)
        def on_success(audio_signals: dict[int, AudioSignal]):
            audio = to_audio_state(audio_signals)
            primary_channel = self.set_audio(
                audio, options.primary_channel, reset_window=True
            )
            self.raw_audio_state = replace(self.audio_state)

            self.audio_loaded_state = AudioLoaded(True, primary_channel.fs)
            self.state_changed.emit(self.audio_loaded_state)

        task = self.load_audio_use_case(filepath)
        self.launch_task("load_audio", task, on_success, self.on_error)

    def adjust_window_if_needed(self, signal_end: int):
        window_size = self.document_window_state.end - self.document_window_state.start
        new_start = min(
            self.document_window_state.start, max(0, signal_end - window_size)
        )
        new_end = min(new_start + window_size, signal_end)
        document_window_state = replace(
            self.document_window_state,
            start=new_start,
            end=new_end,
            max_start=max(0, signal_end - window_size),
        )
        self.update_document_window(document_window_state)

    def _reveal_pasted_region(self, insertion_end_idx: int):
        """If a paste placed material past the end of the currently visible
        window, extend the window so the pasted audio is actually visible
        instead of only reachable by manually scrolling."""
        if insertion_end_idx <= self.document_window_state.end:
            return

        primary_channel = self.primary_channel()
        if primary_channel is None:
            return

        signal_end = len(primary_channel.x) - 1
        new_end = min(insertion_end_idx, signal_end)
        window_size = new_end - self.document_window_state.start
        document_window_state = replace(
            self.document_window_state,
            end=new_end,
            max_start=max(0, signal_end - window_size),
        )
        self.update_document_window(document_window_state)

    def set_audio(
        self,
        audio: AudioState,
        primary_channel_idx: int,
        reset_window: bool,
    ) -> AudioChannelState:
        self.audio_state = audio
        self.channel_state = replace(
            self.channel_state, primary_channel=primary_channel_idx
        )
        self.update_audio_waveform()

        self.remove_selection()
        self.remove_mark()

        primary_channel = self.primary_channel()
        if primary_channel is None:
            raise RuntimeError("Missing primary audio channel")

        if reset_window:
            x, fs = primary_channel.x, primary_channel.fs

            signal_end = len(x) - 1
            window_end = min(signal_end, DEFAULT_WINDOW_LENGTH * fs)

            self.document_window_state = replace(
                self.document_window_state,
                start=0,
                end=window_end,
                max_start=(signal_end - window_end),
            )
            self.update_document_window(self.document_window_state)

            shown = self.document_window_state.end - self.document_window_state.start
            msg = self.tr(
                "Duration shown {:.3f} seconds, out of {:.3f} seconds"
            ).format(shown / fs, len(x) / fs)
            self.state_changed.emit(StatusMessageState(msg))
        else:
            self.adjust_window_if_needed(len(primary_channel.x) - 1)

        return primary_channel

    def load_from_samples(self, clip: AudioState):
        indices = sorted(clip.channels.keys())
        channel_mode = ChannelMode.STEREO if clip.is_stereo else ChannelMode.MONO
        self.channel_state = ChannelState(
            primary_channel=indices[0],
            channel_mode=channel_mode,
            active_channels=frozenset(indices),
        )

        primary_channel = self.set_audio(
            clip, primary_channel_idx=indices[0], reset_window=True
        )
        self.raw_audio_state = replace(self.audio_state)
        self.state_changed.emit(AudioLoaded(True, primary_channel.fs))

    def _commit_audio_rescaling_window(self, audio: AudioState):
        """Make `audio` current, scaling the view window by the change in
        sample rate (a no-op ratio when the rate is unchanged)."""
        current = self.primary_channel()
        new_primary = audio.channels.get(self.channel_state.primary_channel)
        if current is None or new_primary is None:
            raise RuntimeError("Missing primary audio channel")

        ratio = new_primary.fs / current.fs
        self.document_window_state = replace(
            self.document_window_state,
            start=int(self.document_window_state.start * ratio),
            end=int(self.document_window_state.end * ratio),
            max_start=int(self.document_window_state.max_start * ratio),
        )
        self.set_audio(audio, self.channel_state.primary_channel, False)
        self.prep_audio_spectrogram()

    def resample(self, target_fs: int):
        # Resamples the current audio (not the file's original), so earlier
        # edits are kept, and keeps the peak amplitude as it is. Like
        # filtering it is not undoable (history is cleared, since its sample
        # indices are for the old rate); `revert_to_original` goes back.
        task = self.prep_audio_use_case(
            to_audio_signals(self.audio_state),
            target_fs,
            list(self.audio_state.channels.keys()),
            scale=False,
        )
        self.state_changed.emit(LoadProgressState(True))

        @pyqtSlot(object)
        def on_success(prepped: dict[int, AudioSignal]):
            self._commit_audio_rescaling_window(to_audio_state(prepped))
            self.undo_stack.clear()
            self.redo_stack.clear()
            self.state_changed.emit(LoadProgressState(False))

        self.launch_task("prep_audio", task, on_success, self.on_error)

    def prep_audio_spectrogram(self):
        """(Re)build the spectrogram's prepped audio from the raw channels.

        The prepped rate comes from the spectrogram settings, independent of
        the raw audio's rate (it may even be higher; the extra range is blank).
        """
        active = self.active_channels()
        if not active:
            return

        if len(active) == 2:
            ch0, ch1 = active.values()
            min_len = min(len(ch0.x), len(ch1.x))
            x = ch0.x[:min_len] + ch1.x[:min_len]
            fs = ch0.fs
        else:
            channel = next(iter(active.values()))
            x, fs = channel.x, channel.fs

        self.spectrogram_view_model.prep_audio(x, fs)

    def set_shown(self, shown: bool):
        """Tell the document whether its tab is the one on screen. The spectrogram
        is only computed for a shown document, so opening many files at once
        computes one spectrogram, and each of the others when its tab is first
        looked at"""
        if shown == self.is_shown:
            return
        self.is_shown = shown

        if (
            shown
            and self.plot_layout_state.has_spectrogram()
            and self.primary_channel() is not None
            and not self.spectrogram_view_model.sgram_state.is_showing
        ):
            self.update_spectrogram()

    def update_spectrogram(self):
        if not self.is_shown:
            return  # set_shown() catches up when the document is shown

        primary_channel = self.primary_channel()
        if primary_channel is None:
            raise RuntimeError("Missing primary audio channel")

        start, end = self.document_window_state.start, self.document_window_state.end

        self.spectrogram_view_model.set_window_state(start, end, primary_channel.fs)

    def update_audio_waveform(self):
        start, end = self.document_window_state.start, self.document_window_state.end

        stereo = self.stereo_channels()
        if stereo is not None:
            # Rows are assigned by channel index, not by "primary"
            for idx in stereo.channels:
                if len(self.audio_wave_view_models) <= idx:
                    self.audio_wave_view_models.append(
                        self.view_model_factory.create(AudioWaveViewModel, idx)
                    )

                self.audio_wave_view_models[idx].set_wave_state(
                    to_audio_wave_state(stereo.channels[idx], start, end)
                )
        else:
            if len(self.audio_wave_view_models) == 0:
                self.audio_wave_view_models = [
                    self.view_model_factory.create(
                        AudioWaveViewModel, self.channel_state.primary_channel
                    )
                ]

            primary_channel = self.primary_channel()
            if primary_channel is not None:
                self.audio_wave_view_models[0].set_wave_state(
                    to_audio_wave_state(primary_channel, start, end)
                )

        for audio_wave_view_model in self.audio_wave_view_models:
            try:
                audio_wave_view_model.state_changed.disconnect(
                    self.on_wave_state_changed
                )
            except TypeError:
                pass
            audio_wave_view_model.state_changed.connect(self.on_wave_state_changed)

    def update_annotation_state(self):
        primary_channel = self.primary_channel()
        if primary_channel is not None:
            start, end = (
                self.document_window_state.start,
                self.document_window_state.end,
            )
            fs = primary_channel.fs
            self.annotation_view_model.set_window_state(start / fs, end / fs)

    def play_audio(self, x: np.ndarray, fs: int, start: int):
        self.stop_audio()

        @pyqtSlot(object)
        def on_poll(playback_poll: PlaybackPoll):
            high_latency = playback_poll.latency > LATENCY_WARNING_THRESHOLD_S

            if high_latency and not self.playback_state.high_latency:
                msg = self.tr(
                    "System audio latency is a little long ({:.0f} ms). Consider using a different audio device."
                ).format(playback_poll.latency * 1000)
                self.state_changed.emit(StatusMessageState(msg))

            self.playback_state = PlaybackState(
                playback_poll.is_playing, playback_poll.current_time, high_latency
            )
            self.state_changed.emit(self.playback_state)

        self.audio_player.playback_poll.connect(on_poll)
        self.audio_player.play(x, fs, start / fs)

    def stop_audio(self):
        self.audio_player.stop()

    def update_document_window(self, document_window_state: DocumentWindowState):
        self.document_window_state = document_window_state
        self.state_changed.emit(self.document_window_state)

        if self.plot_layout_state.has_spectrogram():
            self.update_spectrogram()
        if self.plot_layout_state.has_waveform():
            self.update_audio_waveform()
        if self.plot_layout_state.has_annotation():
            self.update_annotation_state()

    def go_back(self):
        window_size = self.document_window_state.end - self.document_window_state.start
        self.move_start(self.document_window_state.start - window_size)

    def advance(self):
        window_size = self.document_window_state.end - self.document_window_state.start
        self.move_start(self.document_window_state.start + window_size)

    def move_start_by_fraction(self, fraction: float):
        start = self.document_window_state.start
        end = self.document_window_state.end
        scroll_amount = int((end - start) * fraction)

        self.move_start(start + scroll_amount)

    def move_start(self, new_start: int):
        primary_channel = self.primary_channel()
        if primary_channel is None:
            return

        start = self.document_window_state.start
        end = self.document_window_state.end
        window_size = end - start

        max_end = len(primary_channel.x) - 1

        if new_start < start:
            new_start = max(0, new_start)
            new_end = new_start + window_size
        else:
            new_end = min(max_end, new_start + window_size)
            new_start = new_end - window_size

        self.document_window_state = replace(
            self.document_window_state, start=new_start, end=new_end
        )
        self.update_document_window(self.document_window_state)

    def start_selection(self, x_pos: float):
        self.select_state = replace(
            self.select_state,
            is_selected=True,
            sel_start=x_pos,
            sel_end=x_pos,
            sel_anchor=x_pos,
        )
        self.state_changed.emit(self.select_state)

    def continue_selection(self, x_pos: float):
        primary_channel = self.primary_channel()
        if primary_channel is None:
            return

        sel_start = self.select_state.sel_start
        sel_end = self.select_state.sel_end

        if x_pos >= self.select_state.sel_anchor:
            sel_start = self.select_state.sel_anchor
            sel_end = min(x_pos, primary_channel.t[-1])

        elif x_pos < self.select_state.sel_anchor:
            sel_start = max(x_pos, 0.0)
            sel_end = self.select_state.sel_anchor

        self.select_state = replace(
            self.select_state, sel_start=sel_start, sel_end=sel_end
        )
        self.state_changed.emit(self.select_state)

        msg = self.tr("Select: {:.3f} to {:.3f} ({:.3f}s)").format(
            sel_start, sel_end, sel_end - sel_start
        )
        self.state_changed.emit(StatusMessageState(msg))

    def remove_selection(self):
        self.select_state = SelectState()
        self.state_changed.emit(self.select_state)

    def zoom_if_in_selection(self, x_pos: float):
        sel_start, sel_end = self.select_state.sel_start, self.select_state.sel_end
        if sel_end > x_pos > sel_start:
            self.zoom_to_selection()

    def zoom_to_selection(self):
        primary_channel = self.primary_channel()
        if primary_channel is None or not self.select_state.is_selected:
            return
        x, fs = primary_channel.x, primary_channel.fs

        max_end = len(x) - 1
        start = int(self.select_state.sel_start * fs)
        end = int(self.select_state.sel_end * fs)
        window_length = end - start
        document_window_state = replace(
            self.document_window_state,
            start=start,
            end=end,
            max_start=max_end - window_length,
        )
        self.update_document_window(document_window_state)

        self.remove_selection()

    def reveal_span(self, start: float, end: float):
        """Select the span (start and end in seconds) and center the window on it, with
        the annotation plot showing. If the audio is still loading, waits for it"""
        if self.primary_channel() is None:
            self.pending_reveal = (start, end)
            return

        self.pending_reveal = None
        if not self.plot_layout_state.has_annotation():
            self.toggle_annotations()
        self.start_selection(start)
        self.continue_selection(end)
        self.center_on_selection()

    def reveal_pending_span(self):
        if self.pending_reveal is not None:
            self.reveal_span(*self.pending_reveal)

    def center_on_selection(self):
        """Center the window on the selection's midpoint, or on the mark when
        nothing is selected."""
        primary_channel = self.primary_channel()
        if primary_channel is None:
            return

        fs = primary_channel.fs
        if self.select_state.is_selected:
            sel_start_samples = int(self.select_state.sel_start * fs)
            sel_end_samples = int(self.select_state.sel_end * fs)
            center_samples = (sel_start_samples + sel_end_samples) // 2
        elif self.mark_state.is_set:
            center_samples = int(self.mark_state.position * fs)
        else:
            msg = self.tr("No selection or mark to center on")
            self.state_changed.emit(StatusMessageState(msg))
            return

        window_size = self.document_window_state.end - self.document_window_state.start
        self.move_start(center_samples - (window_size // 2))

    def zoom_out(self, factor: float = 2):
        primary_channel = self.primary_channel()
        if primary_channel is None:
            return

        start, end = self.document_window_state.start, self.document_window_state.end

        center = start + int((end - start) / 2)
        new_size = int((end - start) * factor)

        max_end = len(primary_channel.x) - 1

        new_end = center + int(new_size / 2)
        new_end = min(new_end, max_end)
        new_start = max(0, new_end - new_size)
        window_length = new_end - new_start

        self.document_window_state = replace(
            self.document_window_state,
            start=new_start,
            end=new_end,
            max_start=(max_end - window_length),
        )
        self.update_document_window(self.document_window_state)

    def zoom_in(self, factor: float = 2):
        primary_channel = self.primary_channel()
        if primary_channel is None:
            return

        start, end = self.document_window_state.start, self.document_window_state.end

        center = start + int((end - start) / 2)
        new_size = int((end - start) / factor)
        new_size = max(new_size, 50)

        new_end = center + int(new_size / 2)
        new_start = new_end - new_size

        max_end = len(primary_channel.x) - 1

        window_length = new_end - new_start

        self.document_window_state = replace(
            self.document_window_state,
            start=new_start,
            end=new_end,
            max_start=(max_end - window_length),
        )
        self.update_document_window(self.document_window_state)

    def show_all(self):
        primary_channel = self.primary_channel()
        if primary_channel is None:
            return

        end = len(primary_channel.x) - 1

        self.document_window_state = DocumentWindowState(start=0, end=end)
        self.update_document_window(self.document_window_state)

    def _playback_section(self, start: int, end: int) -> tuple[np.ndarray, int] | None:
        """The samples to play for [start:end), as stereo (N, 2) if both
        channels are active, else mono (N,)"""
        active = self.active_channels()
        if not active:
            return None

        if len(active) == 2:
            ch0, ch1 = active.values()
            min_len = min(len(ch0.x), len(ch1.x))
            end = min(end, min_len)
            if start >= end:
                return None
            section = np.stack([ch0.x[start:end], ch1.x[start:end]], axis=1)
            return section, ch0.fs

        channel = next(iter(active.values()))
        if start >= end:
            return None
        return channel.x[start:end], channel.fs

    def select_and_play(self, sel_start: float, sel_end: float):
        self.start_selection(sel_start)
        self.continue_selection(sel_end)
        self.play_selected_audio()

    def play_selected_audio(self):
        channel = self.primary_channel()
        if channel is None:
            self.state_changed.emit(
                StatusMessageState(self.tr("Audio is still loading, please wait."))
            )
            return

        start = int(self.select_state.sel_start * channel.fs)
        end = int(self.select_state.sel_end * channel.fs)

        section = self._playback_section(start, end)
        if section is not None:
            self.play_audio(section[0], section[1], start=start)

    def play_visible_audio(self):
        start, end = self.document_window_state.start, self.document_window_state.end

        if self.primary_channel() is None:
            self.state_changed.emit(
                StatusMessageState(self.tr("Audio is still loading, please wait."))
            )
            return

        section = self._playback_section(start, end)
        if section is not None:
            self.play_audio(section[0], section[1], start=start)

    def primary_channel(self) -> AudioChannelState | None:
        if self.channel_state.primary_channel in self.audio_state.channels:
            return self.audio_state.channels[self.channel_state.primary_channel]
        else:
            return None

    def stereo_channels(self) -> AudioState | None:
        """Both channels of a stereo document, in channel-index order (not
        primary-first) None outsidevstereo mode, or if either channel hasn't
        loaded yet."""
        if self.channel_state.channel_mode != ChannelMode.STEREO:
            return None
        indices = sorted(self.audio_state.channels.keys())
        if len(indices) != 2 or not all(
            idx in self.audio_state.channels for idx in indices
        ):
            return None
        return AudioState(
            {
                idx: channel
                for idx, channel in self.audio_state.channels.items()
                if idx in indices[:2]
            }
        )

    def active_channels(self) -> dict[int, AudioChannelState]:
        """The channel(s) currently active for playback/spectrogram"""
        if self.stereo_channels() is None:
            primary = self.primary_channel()
            return (
                {self.channel_state.primary_channel: primary}
                if primary is not None
                else {}
            )
        indices = sorted(self.channel_state.active_channels)
        all_channels = self.audio_state.channels
        return {idx: all_channels[idx] for idx in indices if idx in all_channels}

    def active_channel_indices(self) -> frozenset[int]:
        return self.channel_state.active_channels

    def primary_channel_index(self) -> int:
        return self.channel_state.primary_channel

    def save_audio(
        self, channels_idx: list[int], path: str, target_fs: int, scale: bool
    ):
        channels = [
            to_audio_signal(self.audio_state.channels[idx])
            for idx in channels_idx
            if idx in self.audio_state.channels
        ]

        if not channels:
            raise RuntimeError("Cannot save audio that is not loaded")
        self.save_audio_use_case(path, channels, target_fs, scale)

    def trigger_add_tiers(self):
        self.annotation_view_model.trigger_add_tiers_dialog()

    def add_tiers(self, names: list[str]):
        self.annotation_view_model.add_tiers(names)

    def tier_names(self) -> list[str]:
        return self.annotation_view_model.tier_names()

    def tier_display(self) -> list[TierDisplayState]:
        return self.annotation_view_model.tier_display()

    def set_tier_display(
        self, hidden_tiers: Collection[str], tier_order: Collection[str]
    ):
        self.annotation_view_model.set_tier_display(hidden_tiers, tier_order)

    def set_tier_fonts(self, tier_fonts: Mapping[str, str]):
        self.annotation_view_model.set_tier_fonts(tier_fonts)

    def save_textgrid(self, file_path: str, tg_type: str):
        self.annotation_view_model.write_textgrid(file_path, tg_type)

    def toggle_channel_active(self, idx: int, is_active: bool):
        """Activate/deactivate channel `idx` for playback/spectrogram
        purposes - refused if it would leave no channel active."""
        active = self.channel_state.active_channels
        new_active = (active - {idx}) if not is_active else (active | {idx})
        if not new_active:
            self.state_changed.emit(
                StatusMessageState(self.tr("At least one channel must stay active"))
            )
            return
        if new_active == active:
            return

        primary = (
            next(iter(new_active))
            if len(new_active) == 1
            else self.channel_state.primary_channel
        )
        self.channel_state = replace(
            self.channel_state,
            active_channels=frozenset(new_active),
            primary_channel=primary,
        )
        self.prep_audio_spectrogram()

    def delete_channel(self, idx: int):
        """Delete channel `idx` from a stereo document, converting it to
        mono. The surviving channel is renumbered to index 0 (the
        convention every mono document normally uses) Not undoable."""
        if self.stereo_channels() is None:
            return

        surviving_idx = 1 - idx
        surviving_channel = self.audio_state.channels.get(surviving_idx)
        if surviving_channel is None:
            raise RuntimeError(f"Missing channel {surviving_idx}")

        audio_state = AudioState({0: surviving_channel})
        raw_surviving = self.raw_audio_state.channels.get(surviving_idx)
        self.raw_audio_state = (
            AudioState({0: raw_surviving})
            if raw_surviving is not None
            else AudioState()
        )

        self.channel_state = replace(
            self.channel_state,
            channel_mode=ChannelMode.MONO,
            primary_channel=0,
            active_channels=frozenset({0}),
        )
        self._replace_channels(audio_state)

        self.undo_stack.clear()
        self.redo_stack.clear()

        self.state_changed.emit(self.plot_layout_state)

    def set_cursor(self, x_pos: float, frequency: float | None = None):
        """The mouse is at time `x_pos` over the plots, and at `frequency` Hz
        when it is over the spectrogram"""
        self.state_changed.emit(CursorState(x_pos, frequency))

    def set_mark(self, x_pos: float):
        self.mark_state = MarkState(position=x_pos, is_set=True)
        self.state_changed.emit(self.mark_state)

    def remove_mark(self):
        self.mark_state = MarkState()
        self.state_changed.emit(self.mark_state)

    def mark_position_or_warn(self) -> float | None:
        """The current mark position, or None (with a status message) if no
        mark is set. ."""
        if not self.mark_state.is_set:
            self.state_changed.emit(
                StatusMessageState(self.tr("Set a mark (Shift+Click) before pasting"))
            )
            return None
        return self.mark_state.position

    def _audio_ready(self) -> bool:
        if not self.audio_state:
            self.state_changed.emit(
                StatusMessageState(self.tr("Audio is still loading, please wait."))
            )
            return False
        return True

    def _replace_channels(self, new_signals: AudioState) -> bool:
        """Commit new sample data for one or more channels as a single,
        atomic edit"""
        if any(len(sig.x) == 0 for sig in new_signals.channels.values()):
            self.state_changed.emit(
                StatusMessageState(self.tr("Cannot remove entire selection"))
            )
            return False

        self.set_audio(
            new_signals, self.channel_state.primary_channel, reset_window=False
        )
        self.prep_audio_spectrogram()
        return True

    def _push_undo(self, cmd: EditCommandState):
        self.undo_stack.append(cmd)
        if len(self.undo_stack) > MAX_UNDO_HISTORY:
            self.undo_stack.pop(0)
        self.redo_stack.clear()

    def _stereo_edit_channels(self) -> AudioState:
        """Both stereo channels, guaranteed equal length - used
        for edits; for invariant indices/ranges"""
        stereo = self.stereo_channels()
        if stereo is None:
            raise RuntimeError("Missing stereo audio channels")
        ch0, ch1 = stereo.channels.values()
        if len(ch0.x) != len(ch1.x):
            raise RuntimeError("Stereo channels have desynced lengths")
        return stereo

    def copy_selection(self) -> AudioState | None:
        if not self._audio_ready():
            return None

        if not self.select_state.is_selected:
            self.state_changed.emit(StatusMessageState(self.tr("No selection to copy")))
            return None

        cmd = EditCommand(
            EditCommandType.COPY, self.select_state.sel_start, self.select_state.sel_end
        )

        stereo = self.stereo_channels()
        if stereo is None:
            primary_channel = self.primary_channel()
            if primary_channel is None:
                raise RuntimeError("Missing primary audio channel")

            result = self.edit_audio_use_case(
                to_audio_signals(
                    AudioState({self.channel_state.primary_channel: primary_channel})
                ),
                cmd,
            )
        else:
            channels = self._stereo_edit_channels()
            result = self.edit_audio_use_case(to_audio_signals(channels), cmd)

        if result is None:
            self.state_changed.emit(StatusMessageState(self.tr("No selection to copy")))
            return None

        return to_audio_state(result.new_clip)

    def cut_selection(self) -> AudioState | None:
        if not self._audio_ready():
            return None

        if not self.select_state.is_selected:
            self.state_changed.emit(StatusMessageState(self.tr("No selection to cut")))
            return None

        cmd = EditCommand(
            EditCommandType.CUT, self.select_state.sel_start, self.select_state.sel_end
        )

        stereo = self.stereo_channels()
        if stereo is None:
            primary_channel = self.primary_channel()
            if primary_channel is None:
                raise RuntimeError("Missing primary audio channel")

            result = self.edit_audio_use_case(
                to_audio_signals(
                    AudioState({self.channel_state.primary_channel: primary_channel})
                ),
                cmd,
            )
        else:
            channels = self._stereo_edit_channels()
            result = self.edit_audio_use_case(to_audio_signals(channels), cmd)

        if result is None:
            self.state_changed.emit(StatusMessageState(self.tr("No selection to cut")))
            return None

        new_clip = to_audio_state(result.new_clip)
        self._replace_channels(to_audio_state(result.new_audio))
        self._push_undo(
            EditCommandState(EditCommandType.CUT, result.start_idx, new_clip)
        )
        return new_clip

    def paste_at(self, start_time: float, clip: AudioState) -> AudioState | None:
        """Paste `clip`, which must already match this document's channel
        count"""
        if not self._audio_ready():
            return None

        stereo = self.stereo_channels()
        if stereo is None:
            if clip.is_stereo:
                raise RuntimeError("Stereo clip pasted without reconciliation")

            idx = self.channel_state.primary_channel
            channel = self.primary_channel()
            if channel is None:
                raise RuntimeError("Missing primary audio channel")
            mono_clip = (
                clip.channels[idx]
                if idx in clip.channels
                else next(iter(clip.channels.values()))
            )

            result = self.edit_audio_use_case(
                {idx: to_audio_signal(channel)},
                EditCommand(
                    EditCommandType.PASTE,
                    start_time,
                    clip={idx: to_audio_signal(mono_clip)},
                ),
            )
        else:
            if not clip.is_stereo:
                raise RuntimeError("Mono clip pasted without reconciliation")

            channels = self._stereo_edit_channels()

            result = self.edit_audio_use_case(
                to_audio_signals(channels),
                EditCommand(
                    EditCommandType.PASTE, start_time, clip=to_audio_signals(clip)
                ),
            )

        if result is None:
            raise RuntimeError("Paste failed unexpectedly")

        self._replace_channels(to_audio_state(result.new_audio))
        self._push_undo(
            EditCommandState(
                EditCommandType.PASTE, result.start_idx, to_audio_state(result.new_clip)
            )
        )
        clip_length = len(next(iter(result.new_clip.values())).x)
        self._reveal_pasted_region(result.start_idx + clip_length)
        return to_audio_state(result.new_clip)

    def paste_at_mark(self, clip: AudioState):
        position = self.mark_position_or_warn()
        if position is None:
            return
        self.paste_at(position, clip)

    def _transform_range(self, length: int, fs: int) -> tuple[int, int]:
        """Sample range a transform covers: the selection if there is one,
        otherwise the whole signal."""
        if not self.select_state.is_selected:
            return 0, length
        start = int(np.clip(int(self.select_state.sel_start * fs), 0, length))
        end = int(np.clip(int(self.select_state.sel_end * fs), 0, length))
        return start, end

    def _transform_samples(
        self, transform: Callable[[np.ndarray, int], np.ndarray], status: str
    ) -> bool:
        """Apply `transform(x, fs) -> x'` to the target channels (over the
        selection, if any) as one undoable edit."""
        targets = self.active_channels()
        if not targets:
            return False

        ref = next(iter(targets.values()))
        start, end = self._transform_range(len(ref.x), ref.fs)
        if end <= start:
            return False

        replacements = AudioState(
            {
                idx: AudioChannelState(transform(ch.x[start:end], ch.fs), ch.fs)
                for idx, ch in targets.items()
            }
        )

        result = self._replace_samples(start, replacements)
        if result is None:
            return False
        self._push_undo(
            EditCommandState(
                "replace",
                start,
                to_audio_state(result.new_clip),
                to_audio_state(result.replaced_clip),
            )
        )
        self.state_changed.emit(StatusMessageState(status))
        return True

    def _replace_samples(self, start: int, clip: AudioState) -> EditResult | None:
        """Overwrite each channel's samples from `start` with `clip`, keeping
        the selection. Returns None if the edit was rejected."""
        result = self.edit_audio_use_case(
            to_audio_signals(self.audio_state),
            EditCommand(
                EditCommandType.REPLACE,
                0,
                clip=to_audio_signals(clip),
                start_idx=start,
            ),
            ref_channel=next(iter(self.audio_state.channels)),
        )
        if result is None:
            return None

        selection = self.select_state
        if not self._replace_channels(to_audio_state(result.new_audio)):
            return None
        self._restore_selection(selection)
        return result

    def _restore_selection(self, selection: SelectState):
        if selection.is_selected:
            self.select_state = selection
            self.state_changed.emit(self.select_state)

    def peak_dbfs(self) -> list[float]:
        """Peak level, in dBFS, of what a scale would act on (the selection
        if any, else the whole signal): one value per target channel.
        -inf for silence."""
        targets = self.active_channels()
        if not targets:
            return []
        ref = next(iter(targets.values()))
        start, end = self._transform_range(len(ref.x), ref.fs)
        return [peak_dbfs(channel.x[start:end]) for channel in targets.values()]

    def scale_audio(self, scale: float) -> bool:
        """Scale the peak to `scale` dBFS (see phon.prep_audio)."""

        def scale_samples(x: np.ndarray, fs: int) -> np.ndarray:
            task = self.prep_audio_use_case(
                {0: AudioSignal(x, fs)},
                target_fs=fs,
                retained_channels=[0],
                scale=scale,
                add_tiny_noise=False,
            )
            scaled = next(task)
            return scaled[0].x.astype(x.dtype, copy=False)

        return self._transform_samples(
            scale_samples, self.tr("Scaled to {:g} dBFS").format(scale)
        )

    @staticmethod
    def reversed_clip(clip: AudioState) -> AudioState:
        """A copy of `clip` with each channel's samples in reverse order."""
        return AudioState(
            {
                idx: AudioChannelState(channel.x[::-1].copy(), channel.fs)
                for idx, channel in clip.channels.items()
            }
        )

    def reverse_audio(self) -> bool:
        return self._transform_samples(
            lambda x, fs: x[::-1].copy(), self.tr("Reversed")
        )

    def filter_audio(self, spec: FilterSpec) -> bool:
        """Filter the active channels' whole signal. Not undoable: history is
        cleared (earlier entries would splice unfiltered samples back in);
        `revert_to_original` restores the file's audio."""
        if not self._audio_ready():
            return False

        targets = self.active_channels()
        if not targets:
            return False

        try:
            filtered = to_audio_state(
                self.filter_audio_use_case(to_audio_signals(AudioState(targets)), spec)
            )
        except ValueError as err:
            self.state_changed.emit(
                StatusMessageState(self.tr("Could not filter: {}").format(err))
            )
            return False

        if self._replace_samples(0, filtered) is None:
            return False
        self.undo_stack.clear()
        self.redo_stack.clear()
        self.state_changed.emit(StatusMessageState(self.tr("Filtered")))
        return True

    def revert_to_original(self) -> bool:
        """Restore the audio as loaded from the file, discarding every edit,
        resample, filter and any channel added by Paste Special. Not
        undoable."""
        original = self.raw_audio_state
        if not original.channels:
            return False

        was_stereo = self.stereo_channels() is not None
        if original.channels.keys() != self.audio_state.channels.keys():
            # Paste Special promoted a mono file to stereo; drop back to mono
            only_idx = next(iter(original.channels))
            self.channel_state = replace(
                self.channel_state,
                channel_mode=ChannelMode.MONO,
                primary_channel=only_idx,
                active_channels=frozenset({only_idx}),
            )

        self._commit_audio_rescaling_window(original)
        self.undo_stack.clear()
        self.redo_stack.clear()

        if was_stereo != (self.stereo_channels() is not None):
            self.state_changed.emit(self.plot_layout_state)
        self.state_changed.emit(
            StatusMessageState(self.tr("Reverted to the original audio"))
        )
        return True

    def _tiny_noise(self, length: int, fs: int, dtype: np.dtype) -> AudioSignal:
        if length <= 0:
            return AudioSignal()
        zeros = np.zeros(length, dtype=np.float32)
        task = self.prep_audio_use_case(
            {0: AudioSignal(zeros, fs)},
            target_fs=fs,
            retained_channels=[0],
            scale=False,
        )
        noise_audio = next(task)
        return AudioSignal(noise_audio[0].x.astype(dtype), fs)

    def reconcile_clip_for_paste(
        self, clip: AudioState, channel_choice: int
    ) -> AudioState:
        """Resolve a mono/stereo mismatch between `clip` and this document
        ahead of a paste, given the user's channel_choice (0=left, 1=right)
        for where the real audio should go. Promotes the document
        to stereo if needed."""
        stereo = self.stereo_channels()

        if stereo is not None:
            mono_signal = next(iter(clip.channels.values()))
            noise = self._tiny_noise(
                len(mono_signal.x), mono_signal.fs, mono_signal.x.dtype
            )
            return AudioState(
                {
                    channel_choice: mono_signal,
                    1 - channel_choice: to_audio_channel_state(noise),
                }
            )

        self._promote_to_stereo(channel_choice)
        return clip

    def _promote_to_stereo(self, channel_choice: int):
        """Promote this mono document to stereo, keeping its current audio
        in existing_channel_idx and filling the other slot with a
        tiny-noise placeholder of matching length."""
        audio_state = self._add_noise_channel_to_mono_state(
            self.audio_state, channel_choice
        )

        self.channel_state = replace(
            self.channel_state,
            channel_mode=ChannelMode.STEREO,
            primary_channel=channel_choice,
            active_channels=self.channel_state.active_channels | {1 - channel_choice},
        )

        self.set_audio(audio_state, channel_choice, reset_window=False)
        self.state_changed.emit(self.plot_layout_state)

    def _add_noise_channel_to_mono_state(
        self, state: AudioState, channel_choice: int
    ) -> AudioState:
        primary_channel = state.channels[self.channel_state.primary_channel]
        if primary_channel is None:
            raise RuntimeError("Missing primary audio channel")

        noise = self._tiny_noise(
            len(primary_channel.x), primary_channel.fs, primary_channel.x.dtype
        )

        new_state = AudioState()
        new_state.channels[channel_choice] = primary_channel
        new_state.channels[1 - channel_choice] = to_audio_channel_state(noise)

        return new_state

    def paste_special_new_channel_with_silence(
        self, new_channel_idx: int, position: float, clip: AudioState
    ) -> AudioState | None:
        """Promote this mono document to stereo, putting clip's audio in
        a brand-new channel (new_channel_idx, 0 or 1) while the existing
        channel moves to the other slot. Adds silence to exisitng channel
        over clip range. Document and clip must both be mono."""
        if self.stereo_channels() is not None:
            raise RuntimeError("Document is already stereo")
        if clip.is_stereo:
            raise RuntimeError("Paste Special: New Channel needs a mono clip")

        existing_idx = 1 - new_channel_idx
        self._promote_to_stereo(existing_idx)

        mono_signal = next(iter(clip.channels.values()))
        noise = self._tiny_noise(
            len(mono_signal.x), mono_signal.fs, mono_signal.x.dtype
        )
        synthesized = AudioState(
            {new_channel_idx: mono_signal, existing_idx: to_audio_channel_state(noise)}
        )

        return self.paste_at(position, synthesized)

    def paste_special_new_channel_without_silence(
        self, new_channel_idx: int, position: float, clip: AudioState
    ) -> AudioState | None:
        """Promotes mono document to stereo, andputs clip in new channel with
        silence. Existing channel moves to other slot unchaged, except for
        silent padding at the end if needed."""
        if self.stereo_channels() is not None:
            raise RuntimeError("Document is already stereo")
        if len(clip.channels) > 1:
            raise RuntimeError("Paste Special: New Channel needs a mono clip")

        existing_idx = 1 - new_channel_idx
        existing = self.primary_channel()
        if existing is None:
            raise RuntimeError("Missing primary audio channel")

        new_channel = self._tiny_noise(len(existing.x), existing.fs, existing.x.dtype)
        new_result = self.edit_audio_use_case(
            {0: new_channel},
            EditCommand(EditCommandType.PASTE, position, clip=to_audio_signals(clip)),
        )
        if new_result is None:
            raise RuntimeError("Paste failed unexpectedly")
        new_channel = new_result.new_audio[0]

        clip_end_idx = new_result.start_idx + len(new_result.new_clip[0].x)
        total_len = max(len(existing.x), clip_end_idx)
        new_x = new_channel.x[:total_len]

        if total_len > len(existing.x):
            pad = self._tiny_noise(
                total_len - len(existing.x), existing.fs, existing.x.dtype
            ).x
            existing_x = np.concatenate([existing.x, pad])
        else:
            existing_x = existing.x

        self._promote_to_stereo(existing_idx)
        self._replace_channels(
            to_audio_state(
                {
                    existing_idx: AudioSignal(existing_x, existing.fs),
                    new_channel_idx: AudioSignal(new_x, existing.fs),
                }
            )
        )

        return clip

    def _apply_command(self, cmd: EditCommandState, forward: bool) -> bool:
        """Apply cmd in its original direction (forward=True, i.e. redo) or
        its inverse (forward=False, i.e. undo). A cut removes going
        forward and re-inserts in reverse; a paste is the opposite."""
        if cmd.type == "replace":
            return self._apply_replace(cmd, forward)

        removing = (cmd.type == "cut") == forward
        new_signals = AudioState()
        for idx, clip in cmd.new_clip.channels.items():
            channel = self.audio_state.channels.get(idx)
            if channel is None:
                raise RuntimeError(f"Missing channel {idx} for undo/redo")

            if removing:
                new_x = np.concatenate(
                    [
                        channel.x[: cmd.start_idx],
                        channel.x[cmd.start_idx + len(clip.x) :],
                    ]
                )
            else:
                new_x = np.concatenate(
                    [channel.x[: cmd.start_idx], clip.x, channel.x[cmd.start_idx :]]
                )
            new_signals.channels[idx] = AudioChannelState(new_x, channel.fs)

        return self._replace_channels(new_signals)

    def _apply_replace(self, cmd: EditCommandState, forward: bool) -> bool:
        """Overwrite the samples a "replace" command touched with their new
        (forward) or previous (inverse) values."""
        source = cmd.new_clip if forward else cmd.replaced_clip
        if source is None:
            raise RuntimeError("Replace command has no previous samples")

        return self._replace_samples(cmd.start_idx, source) is not None

    def undo(self):
        if not self.undo_stack:
            return
        cmd = self.undo_stack.pop()
        if not self._apply_command(cmd, forward=False):
            self.undo_stack.append(cmd)  # put it back, nothing actually happened
            return
        self.redo_stack.append(cmd)

    def redo(self):
        if not self.redo_stack:
            return
        cmd = self.redo_stack.pop()
        if not self._apply_command(cmd, forward=True):
            self.redo_stack.append(cmd)  # put it back, nothing actually happened
            return
        self.undo_stack.append(cmd)

    def reload_annotation(self):
        self.annotation_view_model.reload_annotation()

    def has_annotation(self) -> bool:
        return self.annotation_view_model.has_annotation()

    def parse_textgrid(self, file_path: str, overwrite: bool = False):
        if self.file_stem is not None:
            self.annotation_view_model.parse_textgrid(
                file_path, self.file_stem, overwrite
            )

    @pyqtSlot(object)
    def on_error(self, err: Exception):
        print(err)

    def close_threads(self) -> None:
        self.audio_player.stop()
        return super().close_threads()
