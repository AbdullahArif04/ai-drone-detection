"""CFAR baseline and scoring. A score map is (N, 11, 61), higher = more target-like.

Pd  = share of true targets with a score over the threshold within 1 cell of the true position.
Pfa = share of background cells (far from every target) over the threshold.
Every detector gets its own threshold for the same Pfa, so they are compared fairly.
"""
import numpy as np
from scipy.ndimage import convolve

from common import N_DOPPLER, N_RANGE

EXCLUDE_R, EXCLUDE_D = 2, 6         # cells this close to a target are neither hit nor background


def cfar_scores(maps, guard=(1, 3), train=(5, 30)):
    """Cell-averaging CFAR. Sizes are (range, Doppler) half-widths; Doppler wraps, range does not.
    Window chosen on the validation maps (real and simulated), never on test maps."""
    k = np.ones((2 * train[0] + 1, 2 * train[1] + 1))
    k[train[0] - guard[0]: train[0] + guard[0] + 1, train[1] - guard[1]: train[1] + guard[1] + 1] = 0
    out = np.empty(maps.shape, np.float32)
    pad = train[1]
    for i, m in enumerate(maps):
        p = 10 ** (np.asarray(m, np.float64) / 10)
        wrapped = np.pad(p, ((0, 0), (pad, pad)), mode="wrap")
        ones = np.pad(np.ones_like(p), ((0, 0), (pad, pad)), mode="constant", constant_values=1)
        total = convolve(wrapped, k, mode="constant")[:, pad:-pad]
        count = convolve(ones, k, mode="constant")[:, pad:-pad]
        out[i] = p / np.maximum(total / count, 1e-30)
    return out


def hits_and_background(scores, targets):
    """(best score near each target, that target's SNR, all background scores)."""
    hit, snr, background = [], [], []
    for s, rows in zip(scores, targets):
        free = np.ones((N_RANGE, N_DOPPLER), bool)
        for r, d, v in rows:
            if np.isnan(r):
                continue
            r, d = int(r), int(d)
            hit.append(s[max(r - 1, 0): r + 2][:, np.arange(d - 1, d + 2) % N_DOPPLER].max())
            snr.append(v)
            free[max(r - EXCLUDE_R, 0): r + EXCLUDE_R + 1,
                 np.arange(d - EXCLUDE_D, d + EXCLUDE_D + 1) % N_DOPPLER] = False
        background.append(s[free])
    return np.array(hit), np.array(snr), np.concatenate(background)


def pd_at_pfa(scores, targets, pfa=1e-3):
    hit, snr, bg = hits_and_background(scores, targets)
    thr = np.quantile(bg, 1 - pfa)
    return float((hit > thr).mean()), snr, hit > thr


def report(detectors, targets, title, outdir):
    """detectors = {name: scores}. Writes a table and two plots; returns the numbers."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pfas = [1e-3, 1e-2]
    curve = np.logspace(-4, -1, 16)
    edges = np.arange(6, 25, 3)
    out = {}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    for name, sc in detectors.items():
        out[name] = {f"pd@pfa={p:g}": pd_at_pfa(sc, targets, p)[0] for p in pfas}
        a1.semilogx(curve, [pd_at_pfa(sc, targets, p)[0] for p in curve], label=name)
        _, snr, ok = pd_at_pfa(sc, targets, 1e-3)
        per = [float(ok[(snr >= lo) & (snr < lo + 3)].mean()) if ((snr >= lo) & (snr < lo + 3)).any()
               else float("nan") for lo in edges[:-1]]
        out[name]["pd_by_snr_6_to_24_dB"] = per
        a2.plot(edges[:-1] + 1.5, per, marker="o", label=name)
    a1.set(xlabel="false alarm probability per cell", ylabel="detection probability", title=title)
    a2.set(xlabel="target SNR (dB)", ylabel="detection probability", title="at Pfa = 0.001")
    for ax in (a1, a2):
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    tag = title.lower().replace(" ", "_")
    fig.savefig(f"{outdir}/{tag}.png", dpi=150)
    plt.close(fig)
    print(f"\n{title}\n{'detector':<28}{'Pd@1e-3':>10}{'Pd@1e-2':>10}")
    for name, v in out.items():
        print(f"{name:<28}{v['pd@pfa=0.001']:>10.3f}{v['pd@pfa=0.01']:>10.3f}")
    return out
