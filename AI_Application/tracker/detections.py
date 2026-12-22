"""From radar maps to a short list of points, with CFAR (Marwa).

Uses cfar_scores() of real/evaluate_real.py (Abdullah): it gives every cell a score.
Here we keep only the cells that stand out, and turn them into range (m) and Doppler (Hz).
"""
import sys
from pathlib import Path

import numpy as np

# Let Python find Abdullah's CFAR in AI_Application/real/
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "real"))
from common import N_DOPPLER, N_RANGE  # noqa: E402
from evaluate_real import cfar_scores  # noqa: E402

from range_doppler_kalman import DOPPLER_CELL_HZ, RANGE_CELL_M  # noqa: E402

# A cell must be this many times stronger than the noise around it.
# Smaller = we miss the drone less often, but we get more false points.
THRESHOLD = 8.0


def cell_to_point(cell_r, cell_d):
    """Map cell -> (range in m, Doppler in Hz)."""
    # Doppler goes around like a clock: cells 31..60 are really -30..-1 (moving away)
    if cell_d > N_DOPPLER // 2:
        cell_d -= N_DOPPLER
    return cell_r * RANGE_CELL_M, cell_d * DOPPLER_CELL_HZ


def find_points(scores, threshold=THRESHOLD):
    """All points of one CFAR score map (11, 61), as a list of (range_m, doppler_hz)."""
    points = []
    for cell_r, cell_d in np.argwhere(scores > threshold):
        # One drone lights up several cells next to each other. Keep only the strongest of them:
        # look 1 range cell and 2 Doppler cells to every side (% = go around in Doppler)
        rows = np.arange(max(cell_r - 1, 0), min(cell_r + 2, N_RANGE))
        columns = np.arange(cell_d - 2, cell_d + 3) % N_DOPPLER
        if scores[cell_r, cell_d] == scores[np.ix_(rows, columns)].max():
            points.append(cell_to_point(cell_r, cell_d))
    return points


def detect(maps, threshold=THRESHOLD):
    """Maps (N, 11, 61) -> one list of points per map. A list can be empty."""
    return [find_points(scores, threshold) for scores in cfar_scores(maps)]
