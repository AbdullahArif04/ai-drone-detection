"""Tests for the tracker: python3 -m pytest "AI_Application/tracker/tests" -q      (needs scipy)"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from detections import detect  # noqa: E402
from drone_sequence import DT, drone_sequence  # noqa: E402
from range_doppler_kalman import RANGE_CELL_M  # noqa: E402
from tracker import MAX_MISSES, Tracker  # noqa: E402

STILL = (4.0, 0.0)                           # a drone that stays at 4 m, Doppler 0


def test_one_false_point_never_becomes_a_track():
    tracker = Tracker()
    assert tracker.update([(7.0, 50.0)], DT) == []
    for _ in range(5):
        assert tracker.update([], DT) == []
    assert tracker.tracks == []              # and it is forgotten


def test_far_point_does_not_pull_the_track():
    tracker = Tracker()
    for _ in range(10):
        tracker.update([STILL], DT)
    track, = tracker.update([(8.5, -90.0)], DT)      # only a false point, far away
    assert abs(track.kf.state[0] - 4.0) < 0.1
    assert track.misses == 1


def test_track_survives_a_short_gap_and_closes_after_a_long_one():
    tracker = Tracker()
    for _ in range(10):
        tracker.update([STILL], DT)
    for _ in range(MAX_MISSES):
        assert len(tracker.update([], DT)) == 1      # still alive, on prediction only
    assert tracker.update([], DT) == []              # one miss too many


def test_follows_the_drone_through_real_cfar_points():
    maps, range_m, _ = drone_sequence(seed=0, snr_db=15.0)
    tracker = Tracker()
    good = 0
    for points, r in zip(detect(maps), range_m):
        confirmed = tracker.update(points, DT)
        # good = some confirmed track is less than one range cell from the true drone
        good += any(abs(t.kf.state[0] - r) < RANGE_CELL_M for t in confirmed)
    assert good >= 0.9 * len(maps)
