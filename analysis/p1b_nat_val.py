"""P1b NAT checkpoints: val acc at σ = 0 and at the training σ = 0.02 (30 CRN draws), the evidence for DECISIONS #22.

    .venv/bin/python -m analysis.p1b_nat_val <dir with the F-MNIST train-images-idx3-ubyte.gz and train-labels-idx1-ubyte.gz>

Runs locally without torchvision: the official idx files (same md5 as torchvision) + sim.data.fft_features +
split_indices(60000, 5000, 0) reproduce the Kaggle val split (the σ = 0 column equals the stored val_acc).
"""
import gzip, statistics, sys
import numpy as np, torch
from sim.data import fft_features, split_indices
from sim.evaluate import mc_accuracy
from sweep import _load
from sim.train import net_from_ckpt

D = sys.argv[1]
img = np.frombuffer(gzip.open(f"{D}/train-images-idx3-ubyte.gz").read(), np.uint8, offset=16).reshape(-1, 28, 28)
lab = torch.from_numpy(np.frombuffer(gzip.open(f"{D}/train-labels-idx1-ubyte.gz").read(), np.uint8, offset=8).astype(np.int64))
x = fft_features(torch.from_numpy(img.copy()).float() / 255, 32)
_, iva = split_indices(len(lab), 5000, seed=0)
xv, yv = x[iva], lab[iva]
out = "results_kaggle/onn-p1b-s0of1/results"
for lr in ("0.0003", "0.001", "0.003"):
    by = {}
    for s in range(3):
        ck = _load(out, f"P1-fmnist-n32-clements-s{s}-nat-0.02-lr{lr}")
        acc = mc_accuracy(net_from_ckpt(ck, "clements"), xv, yv, (0.0, 0.02), 30)
        if s == 0:
            assert abs(acc[0.0][0] - ck["metrics"]["val_acc"]) < 1e-6, (acc[0.0], ck["metrics"]["val_acc"])  # split check
        for sg, a in acc.items():
            by.setdefault(sg, []).append(100 * statistics.mean(a))
    print(f"nat lr {lr}: " + "  ".join(f"val σ={sg}: {statistics.mean(v):.2f} ± {statistics.stdev(v):.2f}" for sg, v in by.items()))
