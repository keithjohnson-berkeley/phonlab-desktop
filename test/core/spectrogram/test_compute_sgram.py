import numpy as np
import pytest

import core.spectrogram.compute_sgram as compute_sgram_module
import core.spectrogram.typed_sgram as typed_sgram_module
from core.spectrogram.compute_sgram import ComputeSpectrogram
from core.spectrogram.entity.spectrogram_type import SpectrogramType


def test_invoke_yields_spectrogram_built_from_phon_compute_sgram(
    monkeypatch: pytest.MonkeyPatch,
):
    calls = []

    def fake_compute_sgram(
        x: np.ndarray, fs: int, window_size: float, step_size: float, order: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        calls.append(
            {
                "x": x,
                "fs": fs,
                "window_size": window_size,
                "step_size": step_size,
                "order": order,
            }
        )
        return np.array([0.0, 1.0]), np.array([0.0, 100.0]), np.array([[1.0, 2.0]])

    monkeypatch.setattr(typed_sgram_module.phon, "compute_sgram", fake_compute_sgram)
    x = np.arange(10, dtype=np.float64)
    use_case = ComputeSpectrogram()

    result = use_case.run_sync(x, fs=1000, window_size=0.02, step_size=0.005, order=8)

    assert len(calls) == 1
    call = calls[0]
    assert call["x"] is x
    assert call["fs"] == 1000
    assert call["window_size"] == 0.02
    assert call["step_size"] == 0.005
    assert call["order"] == 8
    np.testing.assert_array_equal(result.t, [0.0, 1.0])
    np.testing.assert_array_equal(result.f, [0.0, 100.0])
    np.testing.assert_array_equal(result.sxx, [[1.0, 2.0]])


def test_invoke_uses_default_settings(monkeypatch: pytest.MonkeyPatch):
    calls = []

    def fake_compute_sgram(
        x: np.ndarray, fs: int, window_size: float, step_size: float, order: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        calls.append((window_size, step_size, order))
        return np.zeros(1), np.zeros(1), np.zeros((1, 1))

    monkeypatch.setattr(typed_sgram_module.phon, "compute_sgram", fake_compute_sgram)
    use_case = ComputeSpectrogram()

    use_case.run_sync(np.zeros(4), fs=1000)

    assert calls == [(0.008, 0.001, 9)]


def test_invoke_passes_the_spectrogram_type_on(monkeypatch: pytest.MonkeyPatch):
    types = []

    def fake_compute_typed_sgram(
        x: np.ndarray,
        fs: int,
        sgram_type: SpectrogramType,
        window_size: float,
        step_size: float,
        order: int,
        nw: float,
        lift: float,
        lpc_order: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        types.append(sgram_type)
        return np.zeros(1), np.zeros(1), np.zeros((1, 1))

    monkeypatch.setattr(
        compute_sgram_module, "compute_typed_sgram", fake_compute_typed_sgram
    )

    ComputeSpectrogram().run_sync(np.zeros(4), 1000, sgram_type=SpectrogramType.LPC)
    ComputeSpectrogram().run_sync(np.zeros(4), 1000)

    assert types == [SpectrogramType.LPC, SpectrogramType.FFT]


def test_invoke_passes_nw_and_lift_on(monkeypatch: pytest.MonkeyPatch):
    params = []

    def fake_compute_typed_sgram(
        x: np.ndarray,
        fs: int,
        sgram_type: SpectrogramType,
        window_size: float,
        step_size: float,
        order: int,
        nw: float,
        lift: float,
        lpc_order: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        params.append((nw, lift))
        return np.zeros(1), np.zeros(1), np.zeros((1, 1))

    monkeypatch.setattr(
        compute_sgram_module, "compute_typed_sgram", fake_compute_typed_sgram
    )

    ComputeSpectrogram().run_sync(np.zeros(4), 1000, nw=4.5, lift=0.005)
    ComputeSpectrogram().run_sync(np.zeros(4), 1000)

    assert params == [(4.5, 0.005), (3.0, 0.003)]


def test_invoke_passes_the_lpc_order_on(monkeypatch: pytest.MonkeyPatch):
    orders = []

    def fake_compute_typed_sgram(
        x: np.ndarray,
        fs: int,
        sgram_type: SpectrogramType,
        window_size: float,
        step_size: float,
        order: int,
        nw: float,
        lift: float,
        lpc_order: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        orders.append(lpc_order)
        return np.zeros(1), np.zeros(1), np.zeros((1, 1))

    monkeypatch.setattr(
        compute_sgram_module, "compute_typed_sgram", fake_compute_typed_sgram
    )

    ComputeSpectrogram().run_sync(np.zeros(4), 1000, lpc_order=14)
    ComputeSpectrogram().run_sync(np.zeros(4), 1000)

    assert orders == [14, -1]  # automatic unless asked
