"""Builds demo/index.html: one self-contained page (no server, no Python or PyTorch needed to show it).

    python3 build_demo.py        (needs ../data/real_test.npz and sim_drone.npz, and ../results/real/unet_C.pt)

It calibrates one threshold per detector (1 false alarm per 1,000 empty pixels), picks sample maps with known drone
positions, precomputes the benchmark over the 1,272 real test maps, and embeds all of it, plus the trained U-Net
weights and engine.js, into template.html.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(HERE), str(ROOT / "real")]
from evaluate_real import cfar_scores, hits_and_background  # noqa: E402
from unet_numpy import fold, load_state_dict, predict  # noqa: E402

CLUTTER = "13-48"            # the test recording with strong static ground echoes
PFA = 1e-3
rng = np.random.default_rng(0)

d = np.load(ROOT / "data/real_test.npz")
maps, targets, session = d["maps"], d["targets"], d["session"].astype(str)
sim = np.load(ROOT / "data/sim_drone.npz")
n = len(sim["maps"])
s_maps, s_targets = sim["maps"][int(.9 * n):], sim["targets"][int(.9 * n):]    # the simulated test split

layers = fold(load_state_dict(ROOT / "results/real/unet_C.pt"))
score = {"cfar": cfar_scores(maps), "ai": predict(layers, maps)}
s_score = {"cfar": cfar_scores(s_maps), "ai": predict(layers, s_maps)}
clutter = session == CLUTTER
subsets = {"normal": ~clutter, "clutter": clutter, "all": np.ones(len(maps), bool)}


def threshold(name, mask):
    _, _, bg = hits_and_background(score[name][mask], targets[mask])
    return float(np.quantile(bg, 1 - PFA))


# two operating points: threshold set on normal recordings, or on all recordings including the clutter one
thr = {cal: {k: threshold(k, subsets[cal]) for k in score} for cal in ("normal", "all")}


def stats(name, mask, t):
    hit, _, bg = hits_and_background(score[name][mask], targets[mask])
    return {"found": float((hit > t).mean()), "false_pixels_per_map": float((bg > t).sum() / mask.sum())}


bench = {cal: {sub: {k: stats(k, subsets[sub], thr[cal][k]) for k in score} for sub in subsets} for cal in thr}
for cal in bench:
    for sub in bench[cal]:
        print(f"calibrated on {cal:6s} | tested on {sub:7s} |", "  ".join(
            f"{k}: found {v['found']:.1%}, false px/map {v['false_pixels_per_map']:.2f}" for k, v in bench[cal][sub].items()))


# ---- per-map decisions with the "normal" thresholds (same rule as the page: a group of flagged pixels touching the
# 3x3 around the drone = found; a group away from every drone (5 x 13 area) = false alarm)
from scipy.ndimage import label  # noqa: E402


def judge_py(sc, t, i):
    r, c = int(targets[i][0][0]), int(targets[i][0][1])
    lab, n_groups = label(sc > t, structure=np.ones((3, 3)))
    found, fa = False, 0
    for k in range(1, n_groups + 1):
        cells = np.argwhere(lab == k)
        if any(abs(a - r) <= 1 and min(abs(b_ - c), 61 - abs(b_ - c)) <= 1 for a, b_ in cells):
            found = True
        elif not any(abs(a - r) <= 2 and min(abs(b_ - c), 61 - abs(b_ - c)) <= 6 for a, b_ in cells):
            fa += 1
    return found, fa


dec = np.array([(*judge_py(score["cfar"][i], thr["normal"]["cfar"], i), *judge_py(score["ai"][i], thr["normal"]["ai"], i))
                for i in range(len(maps))])             # columns: cfar found, cfar false alarms, ai found, ai false alarms


def cases(mask):
    c, a = dec[mask, 0].astype(bool), dec[mask, 2].astype(bool)
    return {"n": int(mask.sum()), "both": int((c & a).sum()), "only_ai": int((~c & a).sum()),
            "only_cfar": int((c & ~a).sum()), "neither": int((~c & ~a).sum())}


def stripe_columns(m):
    return [int(c) for c in np.flatnonzero(np.median(m, axis=0) > 12)]


def erase_stripe(m):                       # same rule as eraseStripe() in the page
    m = m.copy()
    cols = stripe_columns(m)
    for c in cols:
        src = (c + 8) % 61
        while src in cols:
            src = (src + 1) % 61
        m[:, c] = m[:, src]
    return m


def surroundings_db(i):
    p = 10 ** (maps[i] / 10)
    r, c = int(targets[i][0][0]), int(targets[i][0][1])
    s = n_ = 0
    for rr in range(max(0, r - 5), min(10, r + 5) + 1):
        for k in range(-30, 31):
            if abs(rr - r) <= 1 and abs(k) <= 3:
                continue
            s += p[rr, (c + k) % 61]
            n_ += 1
    return float(10 * np.log10(s / n_))


echo_cases = [i for i in np.flatnonzero(clutter) if not dec[i, 0] and dec[i, 2]]
recovered = 0
for i in echo_cases:
    m2 = erase_stripe(maps[i])
    cs2 = cfar_scores(m2[None])[0]
    r, c = int(targets[i][0][0]), int(targets[i][0][1])
    recovered += bool(cs2[max(r - 1, 0):r + 2][:, np.arange(c - 1, c + 2) % 61].max() > thr["normal"]["cfar"])
stats = {"normal": cases(~clutter), "echo": cases(clutter),
         "echo_rescue": {"n": len(echo_cases), "recovered": int(recovered)},
         "typical_surroundings_db": float(np.median([surroundings_db(i) for i in np.flatnonzero(~clutter)]))}
print("cases:", stats)

# ---- the three scenarios for the presentation (chosen by their properties, checked here)
SCEN = {"both": 0, "echo": 691, "cfar_only": 986}
assert dec[SCEN["both"]].tolist() == [1, 0, 1, 0] and targets[SCEN["both"], 0, 2] > 16
assert dec[SCEN["echo"], 0] == 0 and dec[SCEN["echo"], 2] == 1 and dec[SCEN["echo"], 3] == 0 and clutter[SCEN["echo"]]
assert dec[SCEN["cfar_only"], 0] == 1 and dec[SCEN["cfar_only"], 2] == 0 and not clutter[SCEN["cfar_only"]]
samples = []


def entry(i, label_, note="", real=True, kind=None):
    m, t = (maps[i], targets[i]) if real else (s_maps[i], s_targets[i])
    return {"label": label_, "note": note, "kind": kind, "real": real, "session": str(session[i]) if real else "simulated",
            "map": np.round(m, 2).ravel().tolist(),
            "truth": [{"r": int(r), "d": int(c), "snr": round(float(s), 1)} for r, c, s in t if not np.isnan(r)]}


scenarios = [
    entry(SCEN["both"], "1. Both find it", "A clear drone on a quiet map.", kind="both"),
    entry(SCEN["echo"], "2. Only the AI finds it: ground echoes", "A strong drone, and a ground echo in the same recording.", kind="echo"),
    entry(SCEN["cfar_only"], "3. Only CFAR finds it", "A close call: the AI misses by a hair.", kind="cfar_only"),
]
normal_idx = np.flatnonzero(~clutter)
ci = np.flatnonzero(clutter)
weak = [i for i in normal_idx if not dec[i, 0] and dec[i, 2] and dec[i, 1] == 1 and dec[i, 3] == 0]
both_miss = [i for i in normal_idx if not dec[i, 0] and not dec[i, 2]]
extras = [entry(int(weak[0]), "Extra: weak drone, only the AI finds it (no echoes)", "CFAR's threshold is not reached; the U-Net picks it out.")] if weak else []
extras.append(entry(int(both_miss[0]), "Extra: drone missed by both", "Very weak: neither finds it at this false-alarm rate."))
two = [i for i in range(len(s_maps)) if (~np.isnan(s_targets[i][:, 0])).sum() == 2]
empty = [i for i in range(len(s_maps)) if (~np.isnan(s_targets[i][:, 0])).sum() == 0]
extras.append(entry(two[0], "Extra: simulated map with two drones", "Made by our simulator, so the truth is exact.", real=False))
extras.append(entry(empty[0], "Extra: simulated map with no drone", "Anything detected here is a false alarm.", real=False))
samples = extras

# a pool for "random real map" and the live mini-benchmark (60 real + 20 simulated)
pool = []
for i in np.concatenate([rng.choice(normal_idx, 40, replace=False), rng.choice(ci, 20, replace=False)]):
    pool.append({"real": True, "session": str(session[i]), "map": np.round(maps[i], 2).ravel().tolist(),
                 "truth": [{"r": int(r), "d": int(c), "snr": round(float(s), 1)} for r, c, s in targets[i] if not np.isnan(r)]})
for i in rng.choice(len(s_maps), 20, replace=False):
    pool.append({"real": False, "session": "simulated", "map": np.round(s_maps[i], 2).ravel().tolist(),
                 "truth": [{"r": int(r), "d": int(c), "snr": round(float(s), 1)} for r, c, s in s_targets[i] if not np.isnan(r)]})

weights = {k: [[v[0].ravel().round(6).tolist(), v[1].round(6).tolist()] for v in layers[k]] for k in ("d1", "d2", "d3", "u2", "u1")}
weights["head"] = [layers["head"][0].ravel().round(6).tolist(), layers["head"][1].round(6).tolist()]

import tracking_data  # noqa: E402

flights = tracking_data.flights()
track_table = tracking_data.cached_table(layers, thr["normal"]["ai"], Path(__file__).with_name("tracking_scores.json"))
data = {"weights": weights, "flights": flights, "track_table": track_table, "track_cfar_thr": tracking_data.CFAR_THRESHOLD, "thresholds": thr, "benchmark": bench, "scenarios": scenarios, "samples": samples, "pool": pool, "stats": stats,
        "counts": {"real_test_maps": int(len(maps)), "normal": int((~clutter).sum()), "clutter": int(clutter.sum())}}
html = (HERE / "template.html").read_text(encoding="utf-8")
html = html.replace("/*__ENGINE__*/", (HERE / "engine.js").read_text(encoding="utf-8"))
html = html.replace("/*__DATA__*/null", json.dumps(data, separators=(",", ":")))
(HERE / "index.html").write_text(html, encoding="utf-8")
print("scenarios:", [s["label"] for s in scenarios], "| extras:", [s["label"] for s in samples])
print("wrote", HERE / "index.html", f"{(HERE / 'index.html').stat().st_size / 1e6:.2f} MB")
