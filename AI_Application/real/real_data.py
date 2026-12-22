"""Turn the real RDRD drone patches into detection data.

Source: "Real Doppler RAD-DAR database" (Universidad Politecnica de Madrid), CC BY 4.0,
kaggle.com/datasets/iroldan/real-doppler-raddar-database. Measured by a real radar, 11x61 cells, dB.

It was made for classification, so three things are done here, and they must be stated in the report:
  1. Label: the strongest cell near the centre of the patch is taken as the target position.
  2. Position: each patch is shifted by a random amount, otherwise "always in the middle" would be learned.
  3. Difficulty: the real targets are strong, so complex noise is ADDED until the target sits 6-22 dB
     above the median. The target and background are measured; part of the noise is not.
The split is by recording session: no session is in two of train / val / test.

    python real_data.py --zip ../data/rdrd.zip --outdir ../data
"""
import argparse
import zipfile

import numpy as np

from common import N_DOPPLER, N_RANGE, SNR_MAX, SNR_MIN, save, to_db_above_median

CENTRE_R, CENTRE_D = slice(4, 7), slice(27, 34)
MIN_CENTRE_SNR = 10.0               # patches whose centre is weaker than this have no trustworthy label


def read_sessions(path, cls="Drones"):
    """{session: [map in dB, ...]}. The archive holds every file twice; only one copy is read."""
    z = zipfile.ZipFile(path)
    sessions = {}
    for name in sorted(z.namelist()):
        parts = name.split("/")
        if len(parts) == 3 and parts[0] == cls and name.endswith(".csv"):
            a = np.loadtxt(z.open(name), delimiter=",", ndmin=2)
            if a.shape == (N_RANGE, N_DOPPLER):
                sessions.setdefault(parts[1], []).append(a)
    return sessions


def split_sessions(names, seed=0):
    names = sorted(names)
    np.random.default_rng(seed).shuffle(names)
    n_test = max(1, round(0.25 * len(names)))
    n_val = max(1, round(0.15 * len(names)))
    return {"test": names[:n_test], "val": names[n_test:n_test + n_val], "train": names[n_test + n_val:]}


def prepare(db_map, rng):
    """(map dB above median, target row) or None if the patch has no clear central target."""
    window = db_map[CENTRE_R, CENTRE_D]
    wr, wd = np.unravel_index(np.argmax(window), window.shape)
    r, d = CENTRE_R.start + wr, CENTRE_D.start + wd
    if db_map[r, d] - np.median(db_map) < MIN_CENTRE_SNR:
        return None
    power = 10 ** (db_map / 10.0)
    wanted = rng.uniform(SNR_MIN, SNR_MAX)
    median_needed = power[r, d] / 10 ** (wanted / 10.0)
    extra = max(median_needed - np.median(power), 0.0) / np.log(2.0)
    if extra > 0:
        noise = (rng.standard_normal(power.shape) + 1j * rng.standard_normal(power.shape)) * np.sqrt(extra / 2)
        phase = np.exp(2j * np.pi * rng.random(power.shape))
        power = np.abs(np.sqrt(power) * phase + noise) ** 2
    dr, dd = int(rng.integers(-r, N_RANGE - r)), int(rng.integers(0, N_DOPPLER))
    out = to_db_above_median(np.roll(power, (dr, dd), axis=(0, 1)))
    r, d = r + dr, (d + dd) % N_DOPPLER
    target = np.full((2, 3), np.nan)
    target[0] = (r, d, out[r, d])
    return out, target


def build(sessions, split, seed):
    rng = np.random.default_rng(seed)
    maps, targets, session = [], [], []
    for s in split:
        for m in sessions[s]:
            got = prepare(m, rng)
            if got:
                maps.append(got[0])
                targets.append(got[1])
                session.append(s)
    return np.array(maps), np.array(targets), np.array(session)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", default="../data/rdrd.zip")
    ap.add_argument("--outdir", default="../data")
    a = ap.parse_args()
    sessions = read_sessions(a.zip)
    split = split_sessions(sessions)
    for i, (part, names) in enumerate(split.items()):
        maps, targets, session = build(sessions, names, seed=100 + i)
        save(f"{a.outdir}/real_{part}.npz", maps, targets, session=session)
        print(f"{part}: {len(names)} sessions {sorted(names)} -> {len(maps)} maps "
              f"(of {sum(len(sessions[s]) for s in names)})")
