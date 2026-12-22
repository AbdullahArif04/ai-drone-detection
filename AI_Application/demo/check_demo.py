"""Checks the demo's maths, so the page can be trusted:  python3 check_demo.py   (needs numpy, scipy; node optional)

1. the torch-free U-Net reproduces the published results (results/real/results.json)
2. the JavaScript engine (engine.js) gives the same U-Net scores and CFAR scores as numpy (if node is installed)
"""
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(HERE), str(ROOT / "real")]
from evaluate_real import cfar_scores, pd_at_pfa  # noqa: E402
from unet_numpy import fold, load_state_dict, predict  # noqa: E402

layers = fold(load_state_dict(ROOT / "results/real/unet_C.pt"))
d = np.load(ROOT / "data/real_test.npz")
maps, targets, sess = d["maps"], d["targets"], d["session"].astype(str)
ref = json.loads((ROOT / "results/real/results.json").read_text())
scores = predict(layers, maps)
clear = sess != "13-48"
for name, got, key in (("all test maps", pd_at_pfa(scores, targets)[0], "Real test maps"),
                       ("normal conditions", pd_at_pfa(scores[clear], targets[clear])[0], "Real test maps without clutter session")):
    want = ref[key]["AI: simulation + fine-tune"]["pd@pfa=0.001"]
    print(f"numpy U-Net, {name}: {got:.4f} (published {want:.4f})")
    assert abs(got - want) < 1e-3

node = shutil.which("node") or str(Path.home() / ".local/bin/node")
if Path(node).exists() or shutil.which("node"):
    sample = maps[::257][:5]
    w = {k: [[v[0].ravel().tolist(), v[1].tolist()] for v in layers[k]] for k in ("d1", "d2", "d3", "u2", "u1")}
    w["head"] = [layers["head"][0].ravel().tolist(), layers["head"][1].tolist()]
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "ref.json").write_text(json.dumps({"w": w, "maps": sample.tolist(), "logits": predict(layers, sample).tolist(),
                                                         "cfar": cfar_scores(sample).tolist()}))
        js = (f'const E=require({json.dumps(str(HERE / "engine.js"))});const ref=require({json.dumps(str(Path(tmp) / "ref.json"))});'
              'let a=0,b=0;ref.maps.forEach((m,i)=>{const f=Float32Array.from(m.flat());const L=E.unetForward(ref.w,f,false).logits,Lr=ref.logits[i].flat();'
              'const C=E.cfarScores(f),Cr=ref.cfar[i].flat();for(let k=0;k<L.length;k++){a=Math.max(a,Math.abs(L[k]-Lr[k]));b=Math.max(b,Math.abs(C[k]-Cr[k])/Math.max(1,Math.abs(Cr[k])));}});'
              'console.log(a.toExponential(2),b.toExponential(2));if(a>1e-3||b>1e-3)process.exit(1)')
        out = subprocess.run([node, "-e", js], capture_output=True, text=True)
        print("JavaScript vs numpy (max U-Net difference, max CFAR relative difference):", out.stdout.strip() or out.stderr.strip())
        assert out.returncode == 0
else:
    print("node not found: skipped the JavaScript check")
print("OK")
