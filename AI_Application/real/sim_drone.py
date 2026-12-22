"""Signal-level FMCW simulator of small-drone range-Doppler maps, shaped like the real RDRD patches.

Each map: beat signal (samples x chirps) = drone body tones + rotor micro-Doppler sidebands
+ a few slow clutter scatterers + receiver noise, then range FFT and Doppler FFT with windows.
It is modelled on the FORMAT of the real data (cells, not metres); it is not a replica of that radar.

    python sim_drone.py --n 20000 --seed 1 --out ../data/sim_drone.npz
"""
# command-line options
import argparse

# arrays and FFTs
import numpy as np

# map size, target strength range, saving, dB scaling
from common import N_DOPPLER, N_RANGE, SNR_MAX, SNR_MIN, save, to_db_above_median

N_SAMPLES = 64                      # range FFT length; the first N_RANGE cells are kept
# window along the samples (range) to reduce FFT leakage
W_FAST = np.hanning(N_SAMPLES)
# window along the chirps (Doppler) for the same reason
W_SLOW = np.hanning(N_DOPPLER)


# signal of one point scatterer
def tone(r, d):
    """Beat signal of a point scatterer at (fractional) range cell r and Doppler cell d."""
    # sample index and chirp index
    n, m = np.arange(N_SAMPLES), np.arange(N_DOPPLER)
    # range tone times Doppler tone gives a peak at cell (r, d) after the FFTs
    return np.outer(np.exp(2j * np.pi * r * n / N_SAMPLES), np.exp(2j * np.pi * d * m / N_DOPPLER))


# tone strength that gives a chosen SNR
def amplitude(snr_db, sigma2=1.0):
    """Tone amplitude whose map peak is snr_db above the median of a noise-only map."""
    # median power of a noise-only map after windowing and FFTs
    noise_median = sigma2 * (W_FAST ** 2).sum() * (W_SLOW ** 2).sum() * np.log(2.0)
    # scale so the peak sits snr_db above that median
    return np.sqrt(10 ** (snr_db / 10.0) * noise_median) / (W_FAST.sum() * W_SLOW.sum())


# make one range-Doppler map with n_targets drones
def simulate_map(rng, n_targets):
    # raw signal size: samples x chirps
    shape = (N_SAMPLES, N_DOPPLER)
    # start with complex receiver noise of unit power
    x = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) * np.sqrt(0.5)
    # label slots (range, Doppler, SNR) for up to 2 drones, NaN when empty
    targets = np.full((2, 3), np.nan)
    # cells already taken by a drone
    used = []
    # add the drones one by one
    for k in range(n_targets):
        # pick a random cell until it is far enough from the other drone
        while True:
            # random range and Doppler cell
            r, d = int(rng.integers(0, N_RANGE)), int(rng.integers(0, N_DOPPLER))
            # keep drones apart so they do not overlap
            if all(abs(r - a) > 3 or abs(d - b) > 8 for a, b in used):
                # cell accepted
                break
        # remember this cell
        used.append((r, d))
        # random target strength (6 to 22 dB)
        snr = rng.uniform(SNR_MIN, SNR_MAX)
        # true position is slightly off the cell centre, as in real data
        fr, fd = r + rng.uniform(-0.4, 0.4), d + rng.uniform(-0.4, 0.4)
        # amplitude for that SNR
        a = amplitude(snr)
        # add the drone body with a random phase
        x += a * np.exp(2j * np.pi * rng.random()) * tone(fr, fd)
        # rotor blades: weaker lines on both sides of the body line
        # blade line spacing in Doppler cells and strength (-30 to -14 dB)
        spacing, level = rng.uniform(3, 15), 10 ** (rng.uniform(-30, -14) / 20.0)
        # one to three pairs of blade lines (harmonics)
        for h in range(1, int(rng.integers(1, 4))):
            # one line on each side of the body
            for sign in (-1, 1):
                # weaker line at h times the spacing, random phase
                x += a * level / h * np.exp(2j * np.pi * rng.random()) * tone(fr, fd + sign * h * spacing)
        # save the label: where the drone is and how strong
        targets[k] = (r, d, snr)
    # weak slow clutter: a narrow ridge at one Doppler. Strength set so that the background tail is
    # close to that of the real TRAINING maps (99.9th percentile about 10 dB above the median)
    # Doppler cell of the clutter ridge
    d0 = rng.uniform(0, N_DOPPLER)
    # zero to two clutter scatterers
    for _ in range(int(rng.integers(0, 3))):
        # add a weak clutter scatterer (0 to 10 dB) with random phase
        x += amplitude(rng.uniform(0, 10)) * np.exp(2j * np.pi * rng.random()) * \
            tone(rng.uniform(0, N_RANGE), d0 + rng.uniform(-0.7, 0.7))
    # window, then range FFT, then Doppler FFT
    spec = np.fft.fft(np.fft.fft(x * W_FAST[:, None], axis=0) * W_SLOW[None, :], axis=1)
    # keep the first 11 range cells, power in dB above the median, plus the labels
    return to_db_above_median(np.abs(spec[:N_RANGE]) ** 2), targets


# make a whole dataset of n maps
def make(n, seed):
    # fixed seed so the dataset can be rebuilt exactly
    rng = np.random.default_rng(seed)
    # space for the maps
    maps = np.empty((n, N_RANGE, N_DOPPLER), np.float32)
    # space for the labels
    targets = np.empty((n, 2, 3), np.float32)
    # one map per loop
    for i in range(n):
        # 0, 1 or 2 drones with probability 20%, 60%, 20%
        maps[i], targets[i] = simulate_map(rng, rng.choice(3, p=[0.2, 0.6, 0.2]))
    # give back maps and labels
    return maps, targets


# runs only when started from the command line
if __name__ == "__main__":
    # define the options
    ap = argparse.ArgumentParser()
    # number of maps
    ap.add_argument("--n", type=int, default=20000)
    # random seed
    ap.add_argument("--seed", type=int, default=1)
    # output file
    ap.add_argument("--out", default="../data/sim_drone.npz")
    # read the options
    a = ap.parse_args()
    # generate and save the dataset
    save(a.out, *make(a.n, a.seed))
    # confirm the file name
    print("wrote", a.out)
