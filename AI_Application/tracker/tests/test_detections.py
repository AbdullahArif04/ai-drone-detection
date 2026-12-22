"""Tests for CFAR points: python3 -m pytest "AI_Application/tracker/tests" -q      (needs scipy)"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from detections import detect, find_points  # noqa: E402
from drone_sequence import drone_sequence  # noqa: E402
from range_doppler_kalman import DOPPLER_CELL_HZ, RANGE_CELL_M, WAVELENGTH  # noqa: E402


def test_neighbouring_cells_become_one_point():
    # One target that lights up 3 cells, across the edge where Doppler goes around (cells 60 and 0)
    scores = np.ones((11, 61))
    scores[4, 59], scores[4, 60], scores[4, 0] = 20.0, 50.0, 30.0
    points = find_points(scores)
    assert len(points) == 1
    # the strongest cell is 60, which means -1 in Doppler
    assert np.allclose(points[0], (4 * RANGE_CELL_M, -1 * DOPPLER_CELL_HZ))


def test_map_without_targets_gives_an_empty_list():
    assert find_points(np.ones((11, 61))) == []


def test_finds_a_strong_moving_drone():
    maps, range_m, speed = drone_sequence(seed=0, snr_db=20.0)
    found = 0
    for points, r, v in zip(detect(maps), range_m, speed):
        true_doppler = -2.0 * v / WAVELENGTH
        # found = some point is at most 1.5 cells from the true range and the true Doppler
        found += any(abs(pr - r) < 1.5 * RANGE_CELL_M and abs(pd - true_doppler) < 1.5 * DOPPLER_CELL_HZ
                     for pr, pd in points)
    assert found >= 0.95 * len(maps)
