"""E8 (DECISIONS #6, #11, #12): CIFAR-10 through a CNN front end jointly trained with an FP32 W-space photonic head.

MASTER_PLAN §5: conv 32-32-64-64, 3×3, ReLU, 2×2 max-pool after layers 2 and 4, linear map to 64; features normalized to
‖x‖₂ = 1 and used as the (real-valued) complex input of the N = 64 head. The CNN is frozen after the joint FP32 run and
stored in that checkpoint under "cnn.*". Build rulings: same lr / epochs / batch as the MNIST FP32 runs, no augmentation,
per-channel CIFAR-10 normalization; features are always computed on CPU so the FP32 baseline and every head run (on
another machine) see the same inputs.
"""
import math
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from sim.data import split_indices
from sim.model import WNet

FEAT = 64
MEAN, STD = torch.tensor([0.4914, 0.4822, 0.4465]), torch.tensor([0.2470, 0.2435, 0.2616])


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        c = lambda i, o: nn.Conv2d(i, o, 3, padding=1)
        self.c1, self.c2, self.c3, self.c4 = c(3, 32), c(32, 32), c(32, 64), c(64, 64)
        self.fc = nn.Linear(64 * 8 * 8, FEAT)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.c2(F.relu(self.c1(x)))), 2)
        x = F.max_pool2d(F.relu(self.c4(F.relu(self.c3(x)))), 2)
        f = self.fc(x.flatten(1))
        return (f / f.norm(dim=1, keepdim=True).clamp(min=1e-12)).to(torch.complex64)


def load_images(root):
    from torchvision import datasets  # only on the Kaggle side
    tr, te = datasets.CIFAR10(root, train=True, download=True), datasets.CIFAR10(root, train=False, download=True)
    img = lambda d: ((torch.as_tensor(d.data).float() / 255 - MEAN) / STD).permute(0, 3, 1, 2).contiguous()
    xtr, ytr = img(tr), torch.as_tensor(tr.targets)
    itr, iva = split_indices(len(ytr), 5000, seed=0)
    return {"xtr": xtr[itr], "ytr": ytr[itr], "xval": xtr[iva], "yval": ytr[iva], "xte": img(te), "yte": torch.as_tensor(te.targets)}


def features(cnn, imgs, batch=1000):
    """The head's data dict: complex64 features of every split, on CPU."""
    cnn = cnn.cpu().eval()
    with torch.no_grad():
        f = lambda x: torch.cat([cnn(x[i:i + batch]) for i in range(0, len(x), batch)])
        return {"xtr": f(imgs["xtr"]), "ytr": imgs["ytr"], "xval": f(imgs["xval"]), "yval": imgs["yval"],
                "xte": f(imgs["xte"]), "yte": imgs["yte"]}


def cnn_from_ckpt(ck):
    cnn = CNN()
    cnn.load_state_dict({k[4:]: v for k, v in ck["state"].items() if k.startswith("cnn.")})
    return cnn


def train_joint(cfg, imgs):
    """(checkpoint, features): CNN + FP32 head trained jointly (GPU when present), then frozen."""
    from sim.train import _acc, provenance
    t0, dev = time.time(), "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(cfg["seed"])
    cnn, head = CNN(), WNet(cfg["n"])
    model = nn.Sequential(cnn, head).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    n_tr = len(imgs["ytr"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg["epochs"] * math.ceil(n_tr / cfg["batch"]))
    gen, losses = torch.Generator().manual_seed(cfg["seed"]), []
    for _ in range(cfg["epochs"]):
        tot = 0.0
        for idx in torch.randperm(n_tr, generator=gen).split(cfg["batch"]):
            loss = F.cross_entropy(model(imgs["xtr"][idx].to(dev)), imgs["ytr"][idx].to(dev))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(idx)
        losses.append(tot / n_tr)
    cnn, head = cnn.cpu(), head.cpu()
    feats = features(cnn, imgs)
    state = {**{k: v.detach().clone() for k, v in head.state_dict().items()},
             **{f"cnn.{k}": v.detach().clone() for k, v in cnn.state_dict().items()}}
    return ({"kind": "wnet", "cfg": dict(cfg, regime="fp32"), "state": state,
             "metrics": {"train_loss": losses, "val_acc": _acc(head, feats["xval"], feats["yval"]), "device": dev},
             "provenance": provenance(t0)}, feats)
