import numpy as np
import pytest
from pytestqt.qtbot import QtBot

from res.constants import GOLDEN_RATIO, SPECTRUM_COLORS
from ui.spectral_slice.spectral_slice_plot import SpectralSlicePlot
from ui.spectral_slice.state.spectral_slice_state import (
    SpectralSliceState,
    SpectrumState,
)


def spectrum(top: float = 8000.0, shift: float = 0.0) -> SpectrumState:
    return SpectrumState(
        f=np.array([0.0, top / 2, top]),
        level=np.array([-20.0, -40.0, -60.0]) + shift,
        t=1.0,
        is_showing=True,
    )


def make_slice(**overrides: object) -> SpectralSliceState:
    fields = {
        "spectra": (spectrum(), SpectrumState()),
        "level_min": -80.0,
        "level_max": -10.0,
    }
    return SpectralSliceState(**{**fields, **overrides})


def test_starts_with_the_message_and_no_curve(qtbot: QtBot):
    plot = SpectralSlicePlot()
    qtbot.addWidget(plot)

    assert plot.message.isVisible() is True
    for curve in plot.curves:
        x, _ = curve.getData()
        assert x is None or len(x) == 0


def test_axes_are_labeled_with_frequency_and_amplitude(qtbot: QtBot):
    plot = SpectralSlicePlot()
    qtbot.addWidget(plot)

    assert plot.plot_item.getAxis("bottom").labelText == "Frequency"
    assert plot.plot_item.getAxis("bottom").labelUnits == "Hz"
    assert plot.plot_item.getAxis("left").labelText == "Amplitude"
    assert plot.plot_item.getAxis("left").labelUnits == "dB"


def test_show_slice_draws_the_spectrum_and_hides_the_message(qtbot: QtBot):
    plot = SpectralSlicePlot()
    qtbot.addWidget(plot)
    state = make_slice()

    plot.show_slice(state)

    x, y = plot.curves[0].getData()
    np.testing.assert_array_equal(x, state.spectra[0].f)
    np.testing.assert_array_equal(y, state.spectra[0].level)
    x, _ = plot.curves[1].getData()
    assert x is None or len(x) == 0
    assert plot.message.isVisible() is False


def test_the_two_spectra_are_drawn_in_their_colors(qtbot: QtBot):
    plot = SpectralSlicePlot()
    qtbot.addWidget(plot)

    plot.show_slice(make_slice(spectra=(spectrum(), spectrum(shift=-10))))

    for curve, color in zip(plot.curves, SPECTRUM_COLORS):
        assert curve.opts["pen"].color().name().lower() == color.lower()
        assert len(curve.getData()[0]) == 3


def test_the_axis_reaches_the_higher_top_frequency_of_the_two(qtbot: QtBot):
    plot = SpectralSlicePlot()
    qtbot.addWidget(plot)

    plot.show_slice(make_slice(spectra=(spectrum(8000), spectrum(5000))))

    x_range, _ = plot.plot_item.getViewBox().viewRange()
    assert x_range == pytest.approx([0.0, 8000.0])


def test_the_second_spectrum_alone_is_drawn(qtbot: QtBot):
    plot = SpectralSlicePlot()
    qtbot.addWidget(plot)

    plot.show_slice(make_slice(spectra=(SpectrumState(), spectrum())))

    x, _ = plot.curves[1].getData()
    assert len(x) == 3
    assert plot.message.isVisible() is False


def test_show_slice_fits_the_axes_to_the_frequencies_and_levels(qtbot: QtBot):
    plot = SpectralSlicePlot()
    qtbot.addWidget(plot)

    plot.show_slice(make_slice())

    x_range, y_range = plot.plot_item.getViewBox().viewRange()
    assert x_range == pytest.approx([0.0, 8000.0])
    assert y_range == pytest.approx([-80.0, -10.0])


def test_empty_slice_clears_the_curve_and_shows_the_message(qtbot: QtBot):
    plot = SpectralSlicePlot()
    qtbot.addWidget(plot)
    plot.show()
    plot.show_slice(make_slice())

    plot.show_slice(SpectralSliceState())

    for curve in plot.curves:
        x, _ = curve.getData()
        assert x is None or len(x) == 0
    assert plot.message.isVisible() is True


@pytest.mark.parametrize("size", [(480, 400), (800, 300), (300, 800), (500, 500)])
def test_axes_box_is_golden_ratio_wide(qtbot: QtBot, size: tuple[int, int]):
    plot = SpectralSlicePlot()
    qtbot.addWidget(plot)
    plot.resize(*size)
    plot.show()
    qtbot.waitExposed(plot)

    width, height = plot.axes_box_size()

    assert width / height == pytest.approx(GOLDEN_RATIO, rel=0.01)


def test_axes_box_fits_inside_the_widget(qtbot: QtBot):
    plot = SpectralSlicePlot()
    qtbot.addWidget(plot)
    plot.resize(300, 800)
    plot.show()
    qtbot.waitExposed(plot)

    width, height = plot.axes_box_size()

    assert width < plot.width()
    assert height < plot.height()


def test_tiny_widget_leaves_the_margins_alone(qtbot: QtBot):
    plot = SpectralSlicePlot()
    qtbot.addWidget(plot)

    plot.resize(40, 40)
    plot.show()

    assert plot.axes_box_size()[0] >= 0


def test_the_cursor_line_starts_hidden(qtbot: QtBot):
    plot = SpectralSlicePlot()
    qtbot.addWidget(plot)

    assert plot.cursor_line.isVisible() is False


def test_the_cursor_line_is_at_the_cursor_frequency(qtbot: QtBot):
    plot = SpectralSlicePlot()
    qtbot.addWidget(plot)

    plot.show_slice(make_slice(cursor_frequency=3000.0))

    assert plot.cursor_line.isVisible() is True
    assert plot.cursor_line.value() == pytest.approx(3000.0)


def test_the_cursor_line_follows_the_cursor(qtbot: QtBot):
    plot = SpectralSlicePlot()
    qtbot.addWidget(plot)
    plot.show_slice(make_slice(cursor_frequency=3000.0))

    plot.show_slice(make_slice(cursor_frequency=1200.0))

    assert plot.cursor_line.value() == pytest.approx(1200.0)


def test_the_cursor_line_is_hidden_without_a_frequency(qtbot: QtBot):
    plot = SpectralSlicePlot()
    qtbot.addWidget(plot)
    plot.show_slice(make_slice(cursor_frequency=3000.0))

    plot.show_slice(make_slice(cursor_frequency=None))

    assert plot.cursor_line.isVisible() is False


def test_the_cursor_line_is_hidden_beyond_the_spectra(qtbot: QtBot):
    plot = SpectralSlicePlot()
    qtbot.addWidget(plot)

    plot.show_slice(make_slice(cursor_frequency=9000.0))

    assert plot.cursor_line.isVisible() is False


def test_the_cursor_line_is_hidden_when_no_spectrum_shows(qtbot: QtBot):
    plot = SpectralSlicePlot()
    qtbot.addWidget(plot)
    plot.show_slice(make_slice(cursor_frequency=3000.0))

    plot.show_slice(SpectralSliceState(cursor_frequency=3000.0))

    assert plot.cursor_line.isVisible() is False


def test_the_cursor_line_reaches_the_higher_top_frequency(qtbot: QtBot):
    plot = SpectralSlicePlot()
    qtbot.addWidget(plot)

    plot.show_slice(
        make_slice(spectra=(spectrum(4000), spectrum(8000)), cursor_frequency=6000.0)
    )

    assert plot.cursor_line.isVisible() is True
