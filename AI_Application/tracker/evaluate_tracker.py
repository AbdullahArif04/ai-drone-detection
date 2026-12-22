"""Results of the tracker for the presentation: one table and one picture (Marwa).

  python3 "AI_Application/tracker/evaluate_tracker.py"       -> AI_Application/results/tracker/
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                       # draw to a file, no window needed
import matplotlib.pyplot as plt
import numpy as np

from detections import detect
from drone_sequence import DT, drone_sequence
from range_doppler_kalman import RANGE_CELL_M, SPEED_CELL_MPS, to_measurement
from tracker import Tracker

OUT = Path(__file__).resolve().parents[1] / "results" / "tracker"
SEEDS = range(1000, 1030)                   # 30 new sequences, never used to choose the settings
WARMUP = 25                                 # skip the first 5 s, while the tracker starts
MAX_RANGE_ERROR = 1.5 * RANGE_CELL_M        # a point or track this close to the truth is "the drone"
MAX_SPEED_ERROR = 3 * SPEED_CELL_MPS


def is_drone(guess, true_range, true_speed):
    """guess = [range, range rate]. Is it the real drone, or something false?"""
    return abs(guess[0] - true_range) < MAX_RANGE_ERROR and abs(guess[1] - true_speed) < MAX_SPEED_ERROR


def run(seed, snr_db):
    """One sequence. Returns the truth, and for every map its CFAR points and confirmed tracks."""
    maps, range_m, speed = drone_sequence(seed, snr_db)
    tracker = Tracker()
    points_per_map, tracks_per_map = [], []
    for points in detect(maps):
        confirmed = tracker.update(points, DT)
        points_per_map.append([to_measurement(*p) for p in points])
        # {track number: its state}; copy(), because the track keeps moving
        tracks_per_map.append({t.number: t.kf.state.copy() for t in confirmed})
    return range_m, speed, points_per_map, tracks_per_map


def score(snr_db):
    """Average numbers over all test sequences at one signal strength."""
    errors = {"cfar": [], "tracker": []}    # range errors (m) of the points / tracks that are the drone
    maps = 0
    false_tracks = 0
    for seed in SEEDS:
        range_m, speed, points, tracks = run(seed, snr_db)
        for i in range(WARMUP, len(range_m)):
            maps += 1
            for name, guesses in (("cfar", points[i]), ("tracker", list(tracks[i].values()))):
                # the closest guess that really is the drone (if there is one)
                good = [abs(g[0] - range_m[i]) for g in guesses if is_drone(g, range_m[i], speed[i])]
                if good:
                    errors[name].append(min(good))
        # a false track = a confirmed track that was never the drone
        everyone = {n for t in tracks for n in t}
        drone = {n for i, t in enumerate(tracks) for n, s in t.items() if is_drone(s, range_m[i], speed[i])}
        false_tracks += len(everyone - drone)
    found = {name: len(e) / maps for name, e in errors.items()}
    rms_cm = {name: 100 * np.sqrt(np.mean(np.square(e))) for name, e in errors.items()}
    return found, rms_cm, false_tracks / len(SEEDS)


def picture(path, seed=1000, snr_db=12.0):
    """Range and speed over time: truth, CFAR points, and every confirmed track (false ones too)."""
    range_m, speed, points, tracks = run(seed, snr_db)
    t = np.arange(len(range_m)) * DT
    fig, axes = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True, constrained_layout=True)
    numbers = sorted({n for m in tracks for n in m})
    for column, (ax, truth, label) in enumerate(zip(axes, (range_m, speed), ("range (m)", "range rate (m/s)"))):
        dots = np.array([(t[i], p[column]) for i, ps in enumerate(points) for p in ps])
        ax.plot(dots[:, 0], dots[:, 1], "o", ms=5, color="#9c9c9c", mec="white", mew=0.5, label="CFAR points")
        for k, n in enumerate(numbers):
            # nan = this track does not exist in that map, so nothing is drawn
            line = [m[n][column] if n in m else np.nan for m in tracks]
            ax.plot(t, line, lw=2.5, color="#257de0", label="tracker (confirmed tracks)" if k == 0 else None)
        ax.plot(t, truth, "--", lw=1.5, color="#191919", label="true drone")
        ax.set_ylabel(label)
        ax.grid(color="#e6e6e6", lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[1].set_xlabel("time (s)")
    axes[0].set_title(f"Following one simulated drone, signal {snr_db:.0f} dB", loc="left")
    handles = axes[0].get_legend_handles_labels()
    try:                                    # matplotlib 3.7 or newer can put the legend outside the axes
        fig.legend(*handles, loc="outside lower center", ncols=3, frameon=False)
    except ValueError:                      # older matplotlib: put it at the bottom, a little over the axes
        fig.legend(*handles, loc="lower center", ncols=3, frameon=False)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    lines = ["# Tracker results (simulated drone)", "",
             f"{len(SEEDS)} sequences of 30 s per row, 5 maps per second, first 5 s not counted.",
             "Error = RMS range error, counted only in the maps where the drone was found.", "",
             "| Signal | CFAR finds the drone | Tracker follows it | CFAR error | Tracker error | False tracks in 30 s |",
             "|---|---|---|---|---|---|"]
    for snr_db in (15, 12, 10):
        found, rms, false_tracks = score(snr_db)
        lines.append(f"| {snr_db} dB | {found['cfar']:.1%} | {found['tracker']:.1%} | {rms['cfar']:.0f} cm | "
                     f"{rms['tracker']:.0f} cm | {false_tracks:.2f} |")
    (OUT / "RESULTS.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    picture(OUT / "tracking.png")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
