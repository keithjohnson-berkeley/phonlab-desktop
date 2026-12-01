import pytest
from pytestqt.qtbot import QtBot

from res.constants import FORMANT_MAX_ORDER, FORMANT_MIN_ORDER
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


def test_lpc_order_is_automatic_by_default(qtbot: QtBot):
    form = make_form(qtbot, SpectrogramSettingsState())

    assert form.lpc_order_spin.value() == FORMANT_MIN_ORDER - 1
    assert form.lpc_order_spin.text() == "Automatic"
    assert form.chosen_lpc_order() == -1
    assert form.settings().lpc_order == -1


def test_lpc_order_shows_the_settings_and_is_read_back(qtbot: QtBot):
    form = make_form(qtbot, SpectrogramSettingsState(lpc_order=14))

    assert form.lpc_order_spin.value() == 14

    form.lpc_order_spin.setValue(18)

    assert form.settings().lpc_order == 18


def test_lpc_order_goes_back_to_automatic(qtbot: QtBot):
    form = make_form(qtbot, SpectrogramSettingsState(lpc_order=14))

    form.set_settings(SpectrogramSettingsState())

    assert form.lpc_order_spin.text() == "Automatic"


def test_lpc_order_range_is_the_one_the_formant_tracker_offers(qtbot: QtBot):
    form = make_form(qtbot, SpectrogramSettingsState())

    assert form.lpc_order_spin.minimum() == FORMANT_MIN_ORDER - 1
    assert form.lpc_order_spin.maximum() == FORMANT_MAX_ORDER


@pytest.mark.parametrize("type", list(SpectrogramTypeState))
def test_lpc_order_is_offered_only_for_the_lpc_type(
    qtbot: QtBot, type: SpectrogramTypeState
):
    form = make_form(qtbot, SpectrogramSettingsState().with_type(type))
    form.show()

    assert form.lpc_order_spin.isVisible() is (type == SpectrogramTypeState.LPC)


def test_choosing_a_type_keeps_the_lpc_order(qtbot: QtBot):
    form = make_form(qtbot, SpectrogramSettingsState(lpc_order=14))

    form.type_dropdown.setCurrentIndex(
        form.type_dropdown.findData(SpectrogramTypeState.LPC)
    )

    assert form.settings().lpc_order == 14
    assert form.settings().type == SpectrogramTypeState.LPC


def test_the_lpc_order_survives_a_round_trip_with_the_other_settings(qtbot: QtBot):
    original = SpectrogramSettingsState(
        type=SpectrogramTypeState.LPC, window_size=0.03, step_size=0.004, lpc_order=12
    )
    form = make_form(qtbot, SpectrogramSettingsState())

    form.set_settings(original)

    assert form.settings() == original
