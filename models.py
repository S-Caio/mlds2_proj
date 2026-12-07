"""
models.py -- the deployed system under attack: preprocessing + one of two compact time-series classifiers.

A Pipeline is everything between the sensor and the predicted label:

    raw window (6 x 128)  ->  median filter (kernel k)  ->  20 Hz Butterworth low-pass (order 3)
                          ->  per-channel standardisation (train statistics)  ->  network  ->  class scores

k = 3 reproduces the UCI HAPT preprocessing (median filter + 20 Hz low-pass), so the *undefended*
baseline already contains a weak median filter. k = 1 switches it off. Larger k is the defense.
Bursts are always added to the RAW window, i.e. before any of this preprocessing.

Classifiers (both small: tens of thousands of parameters, CPU-trainable in minutes):
    cnn : 3-layer 1D-CNN with global average pooling
    gru : 2-layer GRU, head on [last hidden state, mean hidden state]
"""
import copy

import numpy as np
import torch
import torch.nn as nn
from scipy.ndimage import median_filter
from scipy.signal import butter, filtfilt

from raw_windows import FS, N_CLASSES

_B_LP, _A_LP = butter(3, 20.0 / (FS / 2))


def preprocess(X, median_k):
    """Vectorised over windows: (N, C, T) raw -> (N, C, T) filtered (float32)."""
    X = np.asarray(X, dtype=np.float32)
    if median_k > 1:
        X = median_filter(X, size=(1, 1, int(median_k)), mode="nearest")
    return filtfilt(_B_LP, _A_LP, X, axis=-1).astype(np.float32)


class SmallCNN(nn.Module):
    def __init__(self, n_ch=6, n_classes=N_CLASSES, width=32):
        super().__init__()
        w = width
        self.net = nn.Sequential(
            nn.Conv1d(n_ch, w, 7, padding=3), nn.BatchNorm1d(w), nn.ReLU(),
            nn.Conv1d(w, 2 * w, 5, padding=2), nn.BatchNorm1d(2 * w), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(2 * w, 2 * w, 5, padding=2), nn.BatchNorm1d(2 * w), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(2 * w, n_classes))

    def forward(self, x):                      # x: (B, C, T)
        return self.net(x)


class SmallGRU(nn.Module):
    def __init__(self, n_ch=6, n_classes=N_CLASSES, hidden=64):
        super().__init__()
        self.gru = nn.GRU(n_ch, hidden, num_layers=2, batch_first=True, dropout=0.2)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(2 * hidden, n_classes))

    def forward(self, x):                      # x: (B, C, T)
        h, _ = self.gru(x.transpose(1, 2))
        return self.head(torch.cat([h[:, -1], h.mean(1)], dim=1))


ARCHS = {"cnn": SmallCNN, "gru": SmallGRU}


class Pipeline:
    """Black box the attacker can query: raw windows in, class probabilities out."""

    def __init__(self, arch, net, median_k, mu, sd, train_median_k=None):
        self.arch, self.net, self.median_k = arch, net.eval(), int(median_k)
        self.train_median_k = int(train_median_k if train_median_k is not None else median_k)
        self.mu, self.sd = np.asarray(mu, np.float32), np.asarray(sd, np.float32)

    def _inputs(self, X_raw):
        return (preprocess(X_raw, self.median_k) - self.mu[:, None]) / self.sd[:, None]

    @torch.no_grad()
    def logits(self, X_raw, batch=4096):
        out = [self.net(torch.from_numpy(self._inputs(X_raw[i:i + batch]))).numpy()
               for i in range(0, len(X_raw), batch)]
        return np.concatenate(out) if out else np.zeros((0, N_CLASSES), np.float32)

    def proba(self, X_raw):
        z = self.logits(X_raw)
        z = z - z.max(1, keepdims=True)
        p = np.exp(z)
        return p / p.sum(1, keepdims=True)

    def predict(self, X_raw):
        return self.logits(X_raw).argmax(1)

    def with_median(self, k):
        """Same trained network, different test-time median kernel (defense without retraining)."""
        return Pipeline(self.arch, self.net, k, self.mu, self.sd, self.train_median_k)

    @property
    def name(self):
        return f"{self.arch}_train-k{self.train_median_k}_test-k{self.median_k}"

    def save(self, path):
        torch.save(dict(arch=self.arch, state=self.net.state_dict(), median_k=self.median_k,
                        mu=self.mu, sd=self.sd), path)

    @staticmethod
    def load(path):
        d = torch.load(path, map_location="cpu", weights_only=False) if _HAS_WEIGHTS_ONLY else \
            torch.load(path, map_location="cpu")
        net = ARCHS[d["arch"]]()
        net.load_state_dict(d["state"])
        return Pipeline(d["arch"], net, d["median_k"], d["mu"], d["sd"])


_HAS_WEIGHTS_ONLY = "weights_only" in torch.load.__code__.co_varnames


def macro_f1(y, yhat, n_classes=N_CLASSES):
    f = []
    for c in range(n_classes):
        tp = np.sum((yhat == c) & (y == c)); fp = np.sum((yhat == c) & (y != c)); fn = np.sum((yhat != c) & (y == c))
        if tp + fp + fn:
            f.append(2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f))


def train_pipeline(arch, X_tr, y_tr, X_val, y_val, median_k=3, epochs=40, batch=128, lr=1e-3, seed=0,
                   log=print):
    """Train on raw windows; model selection on macro-F1 of held-out (subject-separated) validation windows."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    P_tr = preprocess(X_tr, median_k)
    mu, sd = P_tr.mean(axis=(0, 2)), P_tr.std(axis=(0, 2)) + 1e-8
    Z_tr = torch.from_numpy((P_tr - mu[:, None]) / sd[:, None])
    t_tr = torch.from_numpy(np.asarray(y_tr, dtype=np.int64))

    net = ARCHS[arch]()
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    loss_fn = nn.CrossEntropyLoss()
    best = (-1.0, None, -1)
    for ep in range(epochs):
        net.train()
        perm = rng.permutation(len(Z_tr))
        tot = 0.0
        for i in range(0, len(perm), batch):
            idx = torch.from_numpy(perm[i:i + batch])
            opt.zero_grad()
            loss = loss_fn(net(Z_tr[idx]), t_tr[idx])
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        sched.step()
        pipe = Pipeline(arch, net, median_k, mu, sd)
        yhat = pipe.predict(X_val)
        f1, acc = macro_f1(y_val, yhat), float(np.mean(yhat == y_val))
        net.eval()
        if f1 > best[0]:
            best = (f1, copy.deepcopy(net.state_dict()), ep)
        log(f"  [{arch} k={median_k}] epoch {ep + 1:3d}/{epochs}  loss {tot / len(perm):.4f}  "
            f"val acc {acc:.4f}  val macro-F1 {f1:.4f}")
    net.load_state_dict(best[1])
    log(f"  [{arch} k={median_k}] best epoch {best[2] + 1}, val macro-F1 {best[0]:.4f}")
    return Pipeline(arch, net.eval(), median_k, mu, sd)
