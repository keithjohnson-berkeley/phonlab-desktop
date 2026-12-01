from dataclasses import replace

import numpy as np
import pytest
from PyQt6.QtGui import QCloseEvent
from pytestqt.qtbot import QtBot

from ui.base.state import State
from ui.spectral_slice.spectral_slice_view_model import SpectralSliceViewModel
from ui.spectral_slice.spectral_slice_window import SpectralSliceWindow
from ui.spectral_slice.state.spectral_slice_state import SpectralSliceState
from ui.spectrogram.state.spectrogram_settings import SpectrogramSettingsState


@pytest.fixture
def window(qtbot: QtBot) -> SpectralSliceWindow:
    window = SpectralSliceWindow(SpectralSliceViewModel())
    qtbot.addWidget(window)
    return window


def make_slice() -> SpectralSliceState:
    return SpectralSliceState(
        f=np.array([0.0, 4000.0]),
        level=np.array([-20.0, -40.0]),
        t=1.2345,
        level_min=-80.0,
        level_max=-10.0,
        is_showing=True,
    )


def test_title(window: SpectralSliceWindow):
    assert window.windowTitle() == "Spectral Slice"


def test_form_starts_with_the_view_models_settings(qtbot: QtBot):
    view_model = SpectralSliceViewModel()
    window = SpectralSliceWindow(view_model)
    qtbot.addWidget(window)

    assert window.settings_form.settings() == view_model.spectrogram_settings


def test_slice_state_plots_the_spectrum_and_shows_the_time(
    window: SpectralSliceWindow,
):
    state = make_slice()

    window.on_state_change(state)

    x, y = window.plot.curve.getData()
    np.testing.assert_array_equal(x, state.f)
    np.testing.assert_array_equal(y, state.level)
    assert window.time_label.text() == "Time: 1.234 s"


def test_empty_slice_state_clears_the_time(window: SpectralSliceWindow):
    window.on_state_change(make_slice())

    window.on_state_change(SpectralSliceState())

    assert window.time_label.text() == ""


def test_settings_state_updates_the_form(window: SpectralSliceWindow):
    settings = replace(SpectrogramSettingsState(), window_size=0.03)

    window.on_state_change(settings)

    assert window.settings_form.window_spin.value() == 30


def test_other_states_are_ignored(window: SpectralSliceWindow):
    window.on_state_change(State())

    assert window.time_label.text() == ""


def test_apply_sends_the_forms_settings_to_the_view_model(
    window: SpectralSliceWindow, monkeypatch: pytest.MonkeyPatch
):
    calls = []
    monkeypatch.setattr(
        window.view_model, "update_settings", lambda settings: calls.append(settings)
    )
    window.settings_form.window_spin.setValue(25)

    window.apply_button.click()

    assert len(calls) == 1
    assert calls[0].window_size == pytest.approx(0.025)


def test_closing_detaches_from_the_document(
    window: SpectralSliceWindow, monkeypatch: pytest.MonkeyPatch
):
    calls = []
    monkeypatch.setattr(window.view_model, "detach", lambda: calls.append(True))

    window.closeEvent(QCloseEvent())

    assert calls == [True]
