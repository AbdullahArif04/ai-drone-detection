"""Tracking part of the demo: Marwa's tracker (../tracker/) fed by CFAR points or by the AI's points.

Builds the simulated flights the page replays, and scores the tracker over 30 new sequences per signal strength,
once with CFAR points (as in results/tracker/RESULTS.md) and once with the U-Net's points.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tracker"), str(ROOT / "real")]
from detections import find_points  # noqa: E402
from drone_sequence import DT, drone_sequence  # noqa: E402
from evaluate_real import cfar_scores  # noqa: E402
from evaluate_tracker import MAX_RANGE_ERROR, MAX_SPEED_ERROR, SEEDS, WARMUP, is_drone  # noqa: E402
from range_doppler_kalman import to_measurement  # noqa: E402
from tracker import Tracker  # noqa: E402
from unet_numpy import predict  # noqa: E402

CFAR_THRESHOLD = 8.0          # the tracker's own CFAR setting (detections.THRESHOLD)
SNRS = (15, 12, 10)


def run(maps, scores, threshold):
    tracker, points_per_map, tracks_per_map = Tracker(), [], []
    for s in scores:
        pts = find_points(s, threshold)
        confirmed = tracker.update(pts, DT)
        points_per_map.append([to_measurement(*p) for p in pts])
        tracks_per_map.append({t.number: t.kf.state.copy() for t in confirmed})
    return points_per_map, tracks_per_map


def score_all(layers, ai_thr):
    """Rows of the table: for each SNR and detector: found by detector, followed by tracker, false tracks per 30 s."""
    table = []
    for snr in SNRS:
        seqs = [drone_sequence(seed, snr) for seed in SEEDS]
        all_maps = np.concatenate([m for m, _, _ in seqs])
        sc = {"cfar": (cfar_scores(all_maps), CFAR_THRESHOLD), "ai": (predict(layers, all_maps), ai_thr)}
        for name, (scores, thr) in sc.items():
            n_maps = 0; got = {"points": 0, "tracker": 0}; false_tracks = 0
            for k, (m, rng_m, spd) in enumerate(seqs):
                pts, trk = run(m, scores[k * len(m):(k + 1) * len(m)], thr)
                for i in range(WARMUP, len(rng_m)):
                    n_maps += 1
                    got["points"] += any(is_drone(g, rng_m[i], spd[i]) for g in pts[i])
                    got["tracker"] += any(is_drone(g, rng_m[i], spd[i]) for g in trk[i].values())
                every = {n for t in trk for n in t}
                drone = {n for i, t in enumerate(trk) for n, s in t.items() if is_drone(s, rng_m[i], spd[i])}
                false_tracks += len(every - drone)
            table.append({"snr": snr, "detector": name, "points": got["points"] / n_maps, "tracker": got["tracker"] / n_maps,
                          "false_tracks": false_tracks / len(seqs)})
            print(table[-1], flush=True)
    return table


def flights(seed=1000):
    """The flights shown in the page (new seed, never used to tune anything)."""
    out = {}
    for snr in SNRS:
        m, r, v = drone_sequence(seed, snr)
        out[snr] = {"maps": np.round(m, 1).tolist(), "range": np.round(r, 3).tolist(), "speed": np.round(v, 3).tolist()}
    return out


def cached_table(layers, ai_thr, cache):
    """The scoring takes about 4 minutes, so it is saved and only redone when the AI threshold changes."""
    import json
    if cache.exists():
        saved = json.loads(cache.read_text())
        if abs(saved["ai_thr"] - ai_thr) < 1e-6:
            return saved["table"]
    table = score_all(layers, ai_thr)
    cache.write_text(json.dumps({"ai_thr": ai_thr, "table": table}))
    return table
