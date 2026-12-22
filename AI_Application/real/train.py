"""Train the same small U-Net three ways and compare with CFAR on real and simulated test maps.

  A  simulation only          (model selection on simulated validation maps: never sees real data)
  B  real data only
  C  A, then fine-tuned on the real training maps

    python train.py --data ../data --out ../results/real        (needs torch; a Colab T4 is plenty)
    python train.py ... --quick        2 epochs each, only to check that everything runs
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from common import load, masks_from_targets

# This test session has a strong static ground-clutter ridge that no training session has.
CLUTTER_SESSION = "13-48"
from evaluate_real import cfar_scores, pd_at_pfa, report

torch.manual_seed(0)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                         nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class UNet(nn.Module):
    def __init__(self, base=16):
        super().__init__()
        self.d1, self.d2, self.d3 = block(1, base), block(base, 2 * base), block(2 * base, 4 * base)
        self.u2 = block(6 * base, 2 * base)
        self.u1 = block(3 * base, base)
        self.head = nn.Conv2d(base, 1, 1)

    def forward(self, x):                        # x: (B, 1, 11, 61); padded to 12 x 64 inside
        x = F.pad(x, (0, 3, 0, 1))
        a = self.d1(x)
        b = self.d2(F.max_pool2d(a, 2))
        c = self.d3(F.max_pool2d(b, 2))
        b = self.u2(torch.cat([F.interpolate(c, scale_factor=2), b], 1))
        a = self.u1(torch.cat([F.interpolate(b, scale_factor=2), a], 1))
        return self.head(a)[:, :, :11, :61]


def tensor(maps):
    return torch.from_numpy(np.asarray(maps, np.float32) / 20.0).unsqueeze(1)


@torch.no_grad()
def predict(model, maps):
    model.eval()
    x = tensor(maps)
    return np.concatenate([model(x[i:i + 512].to(DEVICE))[:, 0].cpu().numpy() for i in range(0, len(x), 512)])


def fit(model, train, val, epochs, lr, name):
    x, y = tensor(train[0]), torch.from_numpy(masks_from_targets(train[1])).unsqueeze(1)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    weight = torch.tensor(50.0, device=DEVICE)
    best, state = -1.0, None
    for epoch in range(epochs):
        model.train()
        total = 0.0
        for idx in torch.randperm(len(x)).split(64):
            loss = F.binary_cross_entropy_with_logits(model(x[idx].to(DEVICE)), y[idx].to(DEVICE),
                                                      pos_weight=weight)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        score = pd_at_pfa(predict(model, val[0]), val[1])[0]
        print(f"[{name}] epoch {epoch + 1}/{epochs} loss {total / len(x):.4f} val Pd@1e-3 {score:.3f}")
        if score > best:
            best, state = score, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(state)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../data")
    ap.add_argument("--out", default="../results/real")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sim = load(f"{a.data}/sim_drone.npz")
    n = len(sim[0])
    s_train, s_val, s_test = [(sim[0][i], sim[1][i]) for i in
                              (slice(0, int(.8 * n)), slice(int(.8 * n), int(.9 * n)), slice(int(.9 * n), n))]
    r_train, r_val, r_test = [load(f"{a.data}/real_{p}.npz") for p in ("train", "val", "test")]
    ep = (lambda e: 2) if a.quick else (lambda e: e)
    print("device:", DEVICE, "| sim train", len(s_train[0]), "| real train", len(r_train[0]))

    A = fit(UNet().to(DEVICE), s_train, s_val, ep(20), 1e-3, "A sim only")
    B = fit(UNet().to(DEVICE), r_train, r_val, ep(40), 1e-3, "B real only")
    C = UNet().to(DEVICE)
    C.load_state_dict(A.state_dict())
    C = fit(C, r_train, r_val, ep(20), 2e-4, "C fine-tuned")
    models = {"AI: simulation only": A, "AI: real only": B, "AI: simulation + fine-tune": C}
    for tag, m in zip("ABC", models.values()):
        torch.save(m.state_dict(), out / f"unet_{tag}.pt")

    clear = np.load(f"{a.data}/real_test.npz")["session"] != CLUTTER_SESSION
    numbers = {}
    for title, (maps, targets) in (("Real test maps", r_test),
                                   ("Real test maps without clutter session", (r_test[0][clear], r_test[1][clear])),
                                   ("Simulated test maps", s_test)):
        det = {"CFAR": cfar_scores(maps)}
        det.update({k: predict(m, maps) for k, m in models.items()})
        numbers[title] = report(det, targets, title, out)
    (out / "results.json").write_text(json.dumps(numbers, indent=1))


if __name__ == "__main__":
    main()
