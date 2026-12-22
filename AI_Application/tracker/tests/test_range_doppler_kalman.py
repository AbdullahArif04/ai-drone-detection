"""Tests: python3 -m pytest "AI_Application/tracker/tests" -q      (needs only numpy and pytest)"""
import sys
from pathlib import Path

import numpy as np

# Let Python find our filter, one folder up
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from range_doppler_kalman import (DOPPLER_SIGMA_HZ, RANGE_CELL_M, RANGE_SIGMA_M, SPEED_CELL_MPS,  # noqa: E402
                                  WAVELENGTH, RangeDopplerKalman)

DT = 0.2                                 # 5 radar maps per second


def true_drone():
    """A slow drone: 3 m closer and 3 m farther, again and again, every 20 s. Range (m) and Doppler (Hz)."""
    t = np.arange(150) * DT              # 30 seconds
    w = 2 * np.pi / 20.0
    range_m = 4.4 + 3.0 * np.sin(w * t)
    speed = 3.0 * w * np.cos(w * t)      # how fast the range changes (m/s), at most 0.94
    return range_m, -2.0 * speed / WAVELENGTH


def noisy_drone():
    """The same drone with random radar errors added."""
    range_m, doppler_hz = true_drone()
    rng = np.random.default_rng(0)       # fixed seed: same "random" numbers every time
    noisy_range = range_m + rng.normal(0.0, RANGE_SIGMA_M, len(range_m))
    noisy_doppler = doppler_hz + rng.normal(0.0, DOPPLER_SIGMA_HZ, len(doppler_hz))
    return noisy_range, noisy_doppler


def test_approaching_drone_gets_closer():
    # A drone approaching at 1 m/s has Doppler +2/wavelength, so after 1 s it must be 1 m closer
    kf = RangeDopplerKalman()
    kf.start(5.0, 2.0 / WAVELENGTH)
    kf.predict(1.0)
    assert np.isclose(kf.state[0], 4.0)


def test_speed_doubt_matches_the_doppler_cell():
    # After one detection, our doubt about the speed must be one Doppler cell / sqrt(12)
    kf = RangeDopplerKalman()
    kf.start(5.0, 0.0)
    assert np.isclose(np.sqrt(kf.P[1, 1]), SPEED_CELL_MPS / np.sqrt(12))


def test_doubt_grows_without_detections_and_shrinks_with_one():
    kf = RangeDopplerKalman()
    kf.start(5.0, 0.0)
    before = kf.P[0, 0]
    kf.predict(1.0)                      # 1 s and the radar saw nothing
    after_predict = kf.P[0, 0]
    kf.correct(5.0, 0.0)                 # the radar sees the drone again
    assert after_predict > before
    assert kf.P[0, 0] < after_predict


def test_beats_the_raw_detections():
    true_range, _ = true_drone()
    noisy_range, noisy_doppler = noisy_drone()
    kf = RangeDopplerKalman()
    kf.start(noisy_range[0], noisy_doppler[0])
    filtered = [kf.state[0]]
    for r, d in zip(noisy_range[1:], noisy_doppler[1:]):
        kf.predict(DT)
        kf.correct(r, d)
        filtered.append(kf.state[0])
    # skip the first 5 s (25 maps), while the filter settles, then compare the average errors
    kalman_error = np.abs(np.array(filtered) - true_range)[25:].mean()
    raw_error = np.abs(noisy_range - true_range)[25:].mean()
    assert kalman_error < 0.5 * raw_error


def test_keeps_following_when_detections_are_missing():
    true_range, _ = true_drone()
    noisy_range, noisy_doppler = noisy_drone()
    kf = RangeDopplerKalman()
    kf.start(noisy_range[0], noisy_doppler[0])
    for i in range(1, 60):
        kf.predict(DT)
        if i < 50:                       # the radar sees nothing in the last 10 maps (2 s)
            kf.correct(noisy_range[i], noisy_doppler[i])
    # predict() alone must keep us inside one range cell
    assert abs(kf.state[0] - true_range[59]) < RANGE_CELL_M
