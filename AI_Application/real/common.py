"""Shared settings for the real-data experiment. A map is (11 range cells, 61 Doppler cells).

Maps are stored in dB above the map's median, so noise sits near 0 dB.
"""
import numpy as np

N_RANGE, N_DOPPLER = 11, 61
SNR_MIN, SNR_MAX = 6.0, 22.0       # target peak above the map median, dB (both datasets)


def to_db_above_median(power):
    db = 10.0 * np.log10(np.maximum(power, 1e-30))
    return (db - np.median(db)).astype(np.float32)


def save(path, maps, targets, **extra):
    """targets: (N, 2, 3) rows [range_cell, doppler_cell, snr_db], NaN = no target."""
    np.savez_compressed(path, maps=np.asarray(maps, np.float32), targets=np.asarray(targets, np.float32), **extra)


def load(path):
    d = np.load(path)
    return d["maps"], d["targets"]


def masks_from_targets(targets):
    m = np.zeros((len(targets), N_RANGE, N_DOPPLER), np.float32)
    for i, rows in enumerate(targets):
        for r, d, _ in rows:
            if not np.isnan(r):
                m[i, int(r), int(d)] = 1.0
    return m
