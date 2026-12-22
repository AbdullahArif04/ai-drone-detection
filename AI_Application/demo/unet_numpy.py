"""The trained U-Net in plain numpy: reads a PyTorch .pt file WITHOUT torch and runs the forward pass.

Used by build_demo.py (to calibrate thresholds and pick sample maps) and to check the JavaScript copy in engine.js.
Same network as ../real/train.py: three down blocks, two up blocks, a 1x1 head; the input is padded to 12 x 64.
"""
import collections
import pickle
import zipfile

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

BN_EPS = 1e-5


def load_state_dict(path):
    """Tensors of a torch checkpoint (zip + pickle) as numpy arrays."""
    z = zipfile.ZipFile(path)
    prefix = next(n for n in z.namelist() if n.endswith("data.pkl"))[:-len("data.pkl")]

    def rebuild(storage, offset, size, stride, *_):
        flat = storage[offset:]
        return np.lib.stride_tricks.as_strided(
            flat, tuple(size), tuple(s * flat.itemsize for s in stride)).copy()

    class Reader(pickle.Unpickler):
        def find_class(self, module, name):
            if name == "_rebuild_tensor_v2":
                return rebuild
            if name == "FloatStorage":
                return np.float32
            if name == "LongStorage":
                return np.int64
            if name == "OrderedDict":
                return collections.OrderedDict
            return super().find_class(module, name)

        def persistent_load(self, pid):
            _, dtype, key, _, _ = pid
            return np.frombuffer(z.read(f"{prefix}data/{key}"), dtype=dtype)

    return Reader(z.open(prefix + "data.pkl")).load()


def fold(sd):
    """Merge each BatchNorm into the conv before it: returns {block: [(W, b), (W, b)]} and the head."""
    layers = {}
    for blk in ("d1", "d2", "d3", "u2", "u1"):
        out = []
        for conv, bn in ((0, 1), (3, 4)):
            w = sd[f"{blk}.{conv}.weight"]
            g, beta = sd[f"{blk}.{bn}.weight"], sd[f"{blk}.{bn}.bias"]
            mean, var = sd[f"{blk}.{bn}.running_mean"], sd[f"{blk}.{bn}.running_var"]
            s = g / np.sqrt(var + BN_EPS)
            out.append(((w * s[:, None, None, None]).astype(np.float32), (beta - mean * s).astype(np.float32)))
        layers[blk] = out
    layers["head"] = (sd["head.weight"][:, :, 0, 0].astype(np.float32), sd["head.bias"].astype(np.float32))
    return layers


def conv3(x, w, b):
    """x (B, C, H, W), w (O, C, 3, 3): 3x3 convolution with zero padding 1, then ReLU."""
    xp = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)))
    win = sliding_window_view(xp, (3, 3), axis=(2, 3))            # B, C, H, W, 3, 3
    y = np.einsum("bchwij,ocij->bohw", win, w, optimize=True) + b[None, :, None, None]
    return np.maximum(y, 0)


def block(x, pair):
    return conv3(conv3(x, *pair[0]), *pair[1])


def pool(x):
    b, c, h, w = x.shape
    return x.reshape(b, c, h // 2, 2, w // 2, 2).max(axis=(3, 5))


def up(x):
    return x.repeat(2, axis=2).repeat(2, axis=3)


def forward(layers, maps, taps=None):
    """maps (B, 11, 61) in dB above the median -> logits (B, 11, 61). taps: dict filled with feature maps."""
    x = np.pad((np.asarray(maps, np.float32) / 20.0)[:, None], ((0, 0), (0, 0), (0, 1), (0, 3)))
    a = block(x, layers["d1"])
    b = block(pool(a), layers["d2"])
    c = block(pool(b), layers["d3"])
    b2 = block(np.concatenate([up(c), b], 1), layers["u2"])
    a2 = block(np.concatenate([up(b2), a], 1), layers["u1"])
    w, bias = layers["head"]
    out = np.einsum("bchw,oc->bohw", a2, w) + bias[None, :, None, None]
    if taps is not None:
        taps.update(d1=a, d2=b, d3=c, u2=b2, u1=a2)
    return out[:, 0, :11, :61]


def predict(layers, maps, chunk=256):
    maps = np.asarray(maps, np.float32)
    return np.concatenate([forward(layers, maps[i:i + chunk]) for i in range(0, len(maps), chunk)])
