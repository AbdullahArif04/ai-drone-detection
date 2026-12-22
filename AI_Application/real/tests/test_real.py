import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from evaluate_real import cfar_scores, hits_and_background, pd_at_pfa  # noqa: E402
from real_data import prepare, split_sessions  # noqa: E402
from sim_drone import make  # noqa: E402


def test_sim_peak_is_at_the_label():
    maps, targets = make(200, seed=3)
    strong = [(m, r, d) for m, rows in zip(maps, targets) for r, d, s in rows if s > 18]
    assert strong
    near = [m[max(int(r) - 1, 0):int(r) + 2][:, np.arange(int(d) - 1, int(d) + 2) % 61].max()
            for m, r, d in strong]
    assert np.median(near) > 14


def test_session_split_is_disjoint_and_complete():
    s = split_sessions([f"s{i}" for i in range(20)])
    assert sorted(s["train"] + s["val"] + s["test"]) == sorted(f"s{i}" for i in range(20))


def test_prepare_moves_label_with_the_target():
    rng = np.random.default_rng(0)
    patch = -120 + rng.standard_normal((11, 61))
    patch[5, 30] = -80
    for _ in range(50):
        m, rows = prepare(patch.copy(), rng)
        r, d, snr = rows[0]
        assert m[int(r), int(d)] == snr and 3 < snr < 26


def test_pfa_is_respected_and_good_scores_win():
    maps, targets = make(300, seed=4)
    good = cfar_scores(maps)
    bad = np.random.default_rng(1).random(maps.shape)
    assert pd_at_pfa(good, targets, 1e-2)[0] > pd_at_pfa(bad, targets, 1e-2)[0] + 0.3
    _, _, bg = hits_and_background(bad, targets)
    assert abs((bg > np.quantile(bg, 0.99)).mean() - 0.01) < 0.002
