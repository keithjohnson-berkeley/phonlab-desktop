import pytest
from pytestqt.qtbot import QtBot

from ui.spectrogram.component.spectrogram_settings_form import SpectrogramSettingsForm
from ui.spectrogram.state.spectrogram_settings import (
    SpectrogramSettingsState,
    SpectrogramTypeState,
)


def make_form(
    qtbot: QtBot, settings: SpectrogramSettingsState
) -> SpectrogramSettingsForm:
    form = SpectrogramSettingsForm(settings)
    qtbot.addWidget(form)
    return form


def test_fields_show_the_given_settings(qtbot: QtBot):
    form = make_form(
        qtbot, SpectrogramSettingsState(fs=32000, window_size=0.029, step_size=0.002)
    )

    assert form.top_frequency_dropdown.currentData() == 16000
    assert form.window_spin.value() == 29
    assert form.step_spin.value() == 2


def test_set_settings_updates_the_fields(qtbot: QtBot):
    form = make_form(qtbot, SpectrogramSettingsState())

    form.set_settings(SpectrogramSettingsState(fs=10000, window_size=0.02))

    assert form.top_frequency_dropdown.currentData() == 5000
    assert form.window_spin.value() == 20


def test_set_settings_picks_nearest_top_frequency(qtbot: QtBot):
    form = make_form(qtbot, SpectrogramSettingsState())

    form.set_settings(SpectrogramSettingsState(fs=22050))

    assert form.top_frequency_dropdown.currentData() == 12000


def test_set_settings_keeps_the_window_and_step_of_a_type(qtbot: QtBot):
    form = make_form(qtbot, SpectrogramSettingsState())
    settings = SpectrogramSettingsState(
        window_size=0.012, step_size=0.002, type=SpectrogramTypeState.MULTITAPER
    )

    form.set_settings(settings)

    assert form.type_dropdown.currentData() == SpectrogramTypeState.MULTITAPER
    assert form.window_spin.value() == 12  # not the type's usual 20
    assert form.step_spin.value() == 2


def test_set_settings_shows_the_fields_of_the_type(qtbot: QtBot):
    form = make_form(qtbot, SpectrogramSettingsState())
    form.show()

    form.set_settings(SpectrogramSettingsState().with_type(SpectrogramTypeState.LPC))

    assert form.slow_warning.isVisible()
    assert not form.nw_spin.isVisible()


def test_settings_round_trips_through_the_fields(qtbot: QtBot):
    original = SpectrogramSettingsState(
        fs=24000,
        window_size=0.015,
        step_size=0.003,
        type=SpectrogramTypeState.CEPSTRAL,
        multitaper_nw=4.5,
        cepstral_lift=0.005,
    )
    form = make_form(qtbot, SpectrogramSettingsState())

    form.set_settings(original)

    assert form.settings() == original


def test_settings_follows_edits_to_the_fields(qtbot: QtBot):
    form = make_form(qtbot, SpectrogramSettingsState())

    form.top_frequency_dropdown.setCurrentIndex(
        form.top_frequency_dropdown.findData(12000)
    )
    form.window_spin.setValue(15)
    form.step_spin.setValue(3)
    result = form.settings()

    assert result.fs == 24000
    assert result.window_size == pytest.approx(0.015)
    assert result.step_size == pytest.approx(0.003)


def test_settings_for_mel_uses_the_rate_its_filters_need(qtbot: QtBot):
    form = make_form(qtbot, SpectrogramSettingsState())

    form.type_dropdown.setCurrentIndex(
        form.type_dropdown.findData(SpectrogramTypeState.MEL)
    )

    assert form.settings().fs == 16000
