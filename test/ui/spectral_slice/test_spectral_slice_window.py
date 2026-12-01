from dataclasses import replace

import numpy as np
import pytest
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QCloseEvent
from PyQt6.QtWidgets import QWidget
from pytestqt.qtbot import QtBot
from support.view_models import make_spectrogram_view_model

from res.constants import SPECTRUM_COLORS
from ui.base.state import State
from ui.spectral_slice.spectral_slice_view_model import SpectralSliceViewModel
from ui.spectral_slice.spectral_slice_window import SpectralSliceWindow
from ui.spectral_slice.state.spectral_slice_state import (
    SpectralSliceState,
    SpectrumSettingsState,
    SpectrumState,
)
from ui.spectrogram.state.spectrogram_settings import (
    SpectrogramSettingsState,
    SpectrogramTypeState,
)


@pytest.fixture
def window(qtbot: QtBot) -> SpectralSliceWindow:
    window = SpectralSliceWindow(SpectralSliceViewModel(make_spectrogram_view_model()))
    qtbot.addWidget(window)
    window.adjustSize()
    window.show()
    qtbot.waitExposed(window)
    return window


def spectrum(t: float = 1.2345, shift: float = 0.0) -> SpectrumState:
    return SpectrumState(
        f=np.array([0.0, 4000.0]),
        level=np.array([-20.0, -40.0]) + shift,
        t=t,
        is_showing=True,
    )


def make_slice(**overrides: object) -> SpectralSliceState:
    fields = {
        "spectra": (spectrum(), SpectrumState()),
        "level_min": -80.0,
        "level_max": -10.0,
    }
    return SpectralSliceState(**{**fields, **overrides})


def test_title_and_it_is_a_separate_window(window: SpectralSliceWindow):
    assert window.windowTitle() == "Spectral Slice"
    assert window.isWindow()
    assert window.windowFlags() & Qt.WindowType.Tool


def test_forms_start_with_the_view_models_settings(qtbot: QtBot):
    view_model = SpectralSliceViewModel(make_spectrogram_view_model())
    window = SpectralSliceWindow(view_model)
    qtbot.addWidget(window)

    assert window.forms[0].settings() == view_model.spectrogram_settings(0)
    assert window.forms[1].settings() == view_model.spectrogram_settings(1)


# --------------------------- the figure ---------------------------


def test_slice_state_plots_the_spectra_and_shows_the_time(window: SpectralSliceWindow):
    state = make_slice(spectra=(spectrum(), spectrum(shift=-10)))

    window.on_state_change(state)

    for curve, shown in zip(window.plot.curves, state.spectra):
        x, y = curve.getData()
        np.testing.assert_array_equal(x, shown.f)
        np.testing.assert_array_equal(y, shown.level)
    assert window.time_label.text() == "Time: 1.234 s"


def test_time_label_says_when_the_spectrum_is_at_the_mark(window: SpectralSliceWindow):
    window.on_state_change(make_slice(is_at_mark=True))

    assert window.time_label.text() == "Mark: 1.234 s"


def test_the_label_adds_the_cursor_frequency(window: SpectralSliceWindow):
    window.on_state_change(make_slice(cursor_frequency=2500.4))

    assert window.time_label.text() == "Time: 1.234 s, frequency: 2500 Hz"


def test_the_label_adds_the_frequency_to_the_mark(window: SpectralSliceWindow):
    window.on_state_change(make_slice(is_at_mark=True, cursor_frequency=900.0))

    assert window.time_label.text() == "Mark: 1.234 s, frequency: 900 Hz"


def test_the_cursor_line_is_drawn_for_the_slice_state(window: SpectralSliceWindow):
    window.on_state_change(make_slice(cursor_frequency=2000.0))

    assert window.plot.cursor_line.value() == pytest.approx(2000.0)


def test_empty_slice_state_clears_the_time(window: SpectralSliceWindow):
    window.on_state_change(make_slice())

    window.on_state_change(SpectralSliceState())

    assert window.time_label.text() == ""


def test_other_states_are_ignored(window: SpectralSliceWindow):
    window.on_state_change(State())

    assert window.time_label.text() == ""


def test_window_starts_without_a_gap_under_the_figure(window: SpectralSliceWindow):
    assert window.settings_panel.isHidden()
    assert window.plot.height() > window.plot.minimumHeight()


# --------------------------- tabs ---------------------------


def test_tabs_are_named_and_colored_for_their_spectra(window: SpectralSliceWindow):
    assert [tab.text() for tab in window.tabs] == ["Spectrum 1", "Spectrum 2"]
    for tab, color in zip(window.tabs, SPECTRUM_COLORS):
        assert color in tab.styleSheet()
    assert SPECTRUM_COLORS[0] != SPECTRUM_COLORS[1]


def test_tabs_are_below_the_settings(window: SpectralSliceWindow):
    layout = window.layout()
    tab_row = layout.itemAt(layout.count() - 1).layout()

    assert tab_row.indexOf(window.tabs[0]) >= 0
    assert layout.indexOf(window.settings_panel) < layout.count() - 1


def test_no_tab_is_open_at_first(window: SpectralSliceWindow):
    assert window.open_tab is None
    assert not any(tab.isChecked() for tab in window.tabs)
    assert window.settings_panel.isHidden()


def test_a_tab_opens_its_settings_and_grows_the_window(window: SpectralSliceWindow):
    height, plot_height = window.height(), window.plot.height()

    window.tabs[0].click()

    assert window.open_tab == 0
    assert window.tabs[0].isChecked() and not window.tabs[1].isChecked()
    assert window.settings_panel.isVisible()
    assert window.form_groups[0].isVisible()
    assert window.form_groups[1].isHidden()
    assert window.height() > height
    assert window.plot.height() == pytest.approx(plot_height, abs=2)


def test_the_open_tab_closes_when_clicked_again(window: SpectralSliceWindow):
    height = window.height()
    window.tabs[0].click()

    window.tabs[0].click()

    assert window.open_tab is None
    assert not window.tabs[0].isChecked()
    assert window.settings_panel.isHidden()
    assert window.height() == height


def test_only_one_tab_is_open_at_a_time(window: SpectralSliceWindow):
    window.tabs[0].click()

    window.tabs[1].click()

    assert window.open_tab == 1
    assert window.tabs[1].isChecked() and not window.tabs[0].isChecked()
    assert window.form_groups[1].isVisible()
    assert window.form_groups[0].isHidden()


def test_open_settings_are_outlined_in_the_color_of_their_tab(
    window: SpectralSliceWindow,
):
    window.tabs[1].click()

    assert SPECTRUM_COLORS[1] in window.settings_panel.styleSheet()


def test_the_figure_keeps_its_size_through_opening_and_closing(
    window: SpectralSliceWindow,
):
    window.resize(window.width(), window.height() + 80)
    height, plot_height = window.height(), window.plot.height()

    for index in (0, 1, 1, 0, 0):
        window.tabs[index].click()
        assert window.plot.height() == pytest.approx(plot_height, abs=2)

    assert window.height() == height


def test_choosing_a_type_that_shows_more_fields_grows_the_window(
    window: SpectralSliceWindow,
):
    window.tabs[0].click()
    height = window.height()
    form = window.forms[0]

    form.type_dropdown.setCurrentIndex(
        form.type_dropdown.findData(SpectrogramTypeState.MULTITAPER)
    )

    assert window.height() > height


# --------------------------- applying settings ---------------------------


def test_apply_on_the_first_tab_changes_the_documents_spectrogram(
    window: SpectralSliceWindow, monkeypatch: pytest.MonkeyPatch
):
    first, second = [], []
    monkeypatch.setattr(window.view_model, "update_settings", first.append)
    monkeypatch.setattr(window.view_model, "update_second_settings", second.append)
    window.tabs[0].click()
    window.forms[0].window_spin.setValue(25)

    window.apply_button.click()

    assert len(first) == 1
    assert first[0].window_size == pytest.approx(0.025)
    assert second == []


def test_apply_on_the_second_tab_sets_the_second_spectrum_and_shows_it(
    window: SpectralSliceWindow, monkeypatch: pytest.MonkeyPatch
):
    first, second = [], []
    monkeypatch.setattr(window.view_model, "update_settings", first.append)
    monkeypatch.setattr(window.view_model, "update_second_settings", second.append)
    window.tabs[1].click()
    window.forms[1].window_spin.setValue(30)

    window.apply_button.click()

    assert first == []
    assert len(second) == 1
    assert second[0].window_size == pytest.approx(0.03)
    assert window.second_checkbox.isChecked()
    assert window.view_model.is_second_enabled is True


def test_the_second_spectrum_is_off_until_chosen(window: SpectralSliceWindow):
    assert not window.second_checkbox.isChecked()
    assert window.view_model.is_second_enabled is False


def test_the_checkbox_turns_the_second_spectrum_on_and_off(
    window: SpectralSliceWindow,
):
    window.second_checkbox.setChecked(True)
    assert window.view_model.is_second_enabled is True

    window.second_checkbox.setChecked(False)
    assert window.view_model.is_second_enabled is False


def test_apply_with_no_tab_open_does_nothing(
    window: SpectralSliceWindow, monkeypatch: pytest.MonkeyPatch
):
    calls = []
    monkeypatch.setattr(window.view_model, "update_settings", calls.append)
    monkeypatch.setattr(window.view_model, "update_second_settings", calls.append)

    window.apply_settings()

    assert calls == []


def test_settings_states_update_the_form_they_name(window: SpectralSliceWindow):
    settings = replace(SpectrogramSettingsState(), window_size=0.03)

    window.on_state_change(SpectrumSettingsState(1, settings))

    assert window.forms[1].window_spin.value() == 30
    assert window.forms[0].window_spin.value() == 8


# --------------------------- placement and closing ---------------------------


def test_place_beside_puts_the_window_to_the_right(qtbot: QtBot):
    anchor = QWidget()
    qtbot.addWidget(anchor)
    anchor.resize(100, 100)
    anchor.move(20, 40)
    anchor.show()
    window = SpectralSliceWindow(SpectralSliceViewModel(make_spectrogram_view_model()))
    qtbot.addWidget(window)

    window.place_beside(anchor)

    assert window.frameGeometry().left() >= anchor.frameGeometry().right()
    assert window.frameGeometry().top() == anchor.frameGeometry().top()


def test_closing_detaches_from_the_document(
    window: SpectralSliceWindow, monkeypatch: pytest.MonkeyPatch
):
    calls = []
    monkeypatch.setattr(window.view_model, "detach", lambda: calls.append(True))

    window.closeEvent(QCloseEvent())

    assert calls == [True]
