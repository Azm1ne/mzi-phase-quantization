"""Data, MASTER_PLAN §5.1: train 60k split 55k/5k (split seed 0); test 10k only for final evaluation."""
import torch

from sim.model import fft_features


def split_indices(n_total, n_val, seed=0):
    perm = torch.randperm(n_total, generator=torch.Generator().manual_seed(seed))
    return perm[n_val:], perm[:n_val]


def load(dataset, n, root):
    """dataset ∈ {mnist, fmnist} → dict of complex64 FFT features and int64 labels."""
    from torchvision import datasets  # only on the Kaggle side

    cls = {"mnist": datasets.MNIST, "fmnist": datasets.FashionMNIST}[dataset]
    tr, te = cls(root, train=True, download=True), cls(root, train=False, download=True)
    xtr, xte = fft_features(tr.data.float() / 255, n), fft_features(te.data.float() / 255, n)
    itr, iva = split_indices(len(tr.targets), 5000, seed=0)
    return {"xtr": xtr[itr], "ytr": tr.targets[itr], "xval": xtr[iva], "yval": tr.targets[iva],
            "xte": xte, "yte": te.targets}
