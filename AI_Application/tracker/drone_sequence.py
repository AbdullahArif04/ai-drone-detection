"""A simulated drone that MOVES: one range-Doppler map every 0.2 s (Marwa).

Uses the signal functions of real/sim_drone.py (Abdullah). There, every map has a drone in a random place.
Here, the same drone moves smoothly from map to map, so a tracker can follow it.
"""
import sys
from pathlib import Path

import numpy as np

# Let Python find Abdullah's simulator in AI_Application/real/
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "real"))
from common import N_DOPPLER, N_RANGE, to_db_above_median  # noqa: E402
from sim_drone import N_SAMPLES, W_FAST, W_SLOW, amplitude, tone  # noqa: E402

from range_doppler_kalman import RANGE_CELL_M, SPEED_CELL_MPS  # noqa: E402

DT = 0.2                # seconds between two maps (one map takes about 0.18 s to record)


def drone_path(seconds=30.0):
    """True range (m) and range rate (m/s) of a slow drone, one value per map."""
    # The map covers only 9.7 m, so the drone goes 3 m closer and 3 m farther, every 20 s
    t = np.arange(round(seconds / DT)) * DT
    w = 2 * np.pi / 20.0
    range_m = 5 * RANGE_CELL_M + 3.0 * np.sin(w * t)     # around the middle of the map (cell 5)
    speed = 3.0 * w * np.cos(w * t)                      # the derivative of range, at most 0.94 m/s
    return range_m, speed


def simulate_map(rng, range_cell, doppler_cell, snr_db, rotor, clutter):
    """One map (11 range x 61 Doppler cells, dB) with the drone in the given cell."""
    def phase():                                         # every echo arrives with a random phase
        return np.exp(2j * np.pi * rng.random())

    # 1. receiver noise
    shape = (N_SAMPLES, N_DOPPLER)
    x = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) * np.sqrt(0.5)
    # 2. drone body: one strong echo
    a = amplitude(snr_db)
    x += a * phase() * tone(range_cell, doppler_cell)
    # 3. rotor blades: weaker lines on both sides of the body line
    spacing, level = rotor
    for side in (-1, 1):
        x += a * level * phase() * tone(range_cell, doppler_cell + side * spacing)
    # 4. clutter: weak objects that do not move (Doppler near 0)
    for cell_r, cell_d, clutter_db in clutter:
        x += amplitude(clutter_db) * phase() * tone(cell_r, cell_d)
    # 5. two FFTs (range, then Doppler) turn the signal into a map
    spectrum = np.fft.fft(np.fft.fft(x * W_FAST[:, None], axis=0) * W_SLOW[None, :], axis=1)
    return to_db_above_median(np.abs(spectrum[:N_RANGE]) ** 2)


def drone_sequence(seed=0, snr_db=15.0, seconds=30.0):
    """Returns maps (N, 11, 61), true range (m) and true range rate (m/s)."""
    rng = np.random.default_rng(seed)
    range_m, speed = drone_path(seconds)
    # The same drone and the same clutter in the whole sequence, so choose them once, before the loop
    rotor = (rng.uniform(3, 15), 10 ** (rng.uniform(-30, -14) / 20.0))     # line spacing (cells), strength
    clutter = [(rng.uniform(0, N_RANGE), rng.uniform(-0.7, 0.7), rng.uniform(0, 10)) for _ in range(2)]
    maps = []
    for r, v in zip(range_m, speed):
        # metres -> cells. Minus sign: approaching (range gets smaller) = positive Doppler
        maps.append(simulate_map(rng, r / RANGE_CELL_M, -v / SPEED_CELL_MPS, snr_db, rotor, clutter))
    return np.array(maps), range_m, speed
