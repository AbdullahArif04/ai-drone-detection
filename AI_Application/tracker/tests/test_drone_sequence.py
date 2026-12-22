"""Tests for the moving drone: python3 -m pytest "AI_Application/tracker/tests" -q"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from drone_sequence import DT, drone_path, drone_sequence  # noqa: E402
from range_doppler_kalman import RANGE_CELL_M, SPEED_CELL_MPS  # noqa: E402


def test_speed_is_really_the_change_of_range():
    # Range and Doppler must agree, or the Kalman filter would be fed two different stories
    range_m, speed = drone_path()
    measured_speed = np.gradient(range_m, DT)
    assert np.allclose(measured_speed[1:-1], speed[1:-1], atol=0.01)


def test_brightest_cell_is_where_the_drone_is():
    # Strong drone (20 dB): the brightest cell of every map must be at most 1 cell from the truth
    maps, range_m, speed = drone_sequence(seed=0, snr_db=20.0)
    assert maps.shape == (150, 11, 61)
    for m, r, v in zip(maps, range_m, speed):
        cell_r, cell_d = np.unravel_index(m.argmax(), m.shape)
        true_d = -v / SPEED_CELL_MPS
        # Doppler goes around like a clock: cell 60 is next to cell 0
        error_d = (cell_d - true_d + 30.5) % 61 - 30.5
        assert abs(cell_r - r / RANGE_CELL_M) <= 1.0
        assert abs(error_d) <= 1.0
