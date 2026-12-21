"""Readouts and the CNN baseline.

Three models are compared on identical stimuli:

  A. flyvis + readout  : frozen connectome-constrained network (734 trained
                         parameters, frozen) -> pooled features -> readout
  B. retina + readout  : the same readout on pooled photoreceptor statistics
                         (does the network add anything over raw input?)
  C. CNN               : small 3D CNN trained end-to-end on 32 x 32 Cartesian
                         movies, with its trainable-parameter count matched to
                         the number of parameters in model A (734 + readout)

Readout = multinomial logistic regression on standardised features
(convex, deterministic, and easy to explain in a presentation).
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FLYVIS_FREE_PARAMS = 734


# ---------------------------------------------------------------- readout
def fit_readout(X_train, y_train, C: float = 1.0, seed: int = 0):
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000, random_state=seed))
    clf.fit(X_train, y_train)
    return clf


def readout_n_params(clf) -> int:
    lr = clf[-1]
    return int(lr.coef_.size + lr.intercept_.size)


def evaluate(clf, X, y) -> dict:
    pred = clf.predict(X)
    return dict(acc=accuracy_score(y, pred), cm=confusion_matrix(y, pred, labels=np.arange(4)))


# ---------------------------------------------------------------- CNN
class TinyCNN3D(nn.Module):
    """Conv3d over (time, height, width). `width` sets the parameter count."""

    def __init__(self, width: int = 4, n_classes: int = 4):
        super().__init__()
        w = width
        self.net = nn.Sequential(
            nn.Conv3d(1, w, kernel_size=(3, 5, 5), stride=(1, 2, 2), padding=(1, 2, 2)), nn.ReLU(),
            nn.Conv3d(w, 2 * w, kernel_size=(3, 3, 3), stride=(2, 2, 2), padding=1), nn.ReLU(),
            nn.Conv3d(2 * w, 2 * w, kernel_size=(3, 3, 3), stride=(2, 2, 2), padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool3d((4, 1, 1)),   # keep 4 coarse time bins: expansion is temporal
            nn.Flatten(),
            nn.Linear(2 * w * 4, n_classes),
        )

    def forward(self, x):          # x: (B, T, H, W)
        return self.net(x[:, None])


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def matched_cnn_width(target_params: int, max_width: int = 64) -> int:
    """Width whose trainable-parameter count is closest to ``target_params``."""
    widths = np.arange(1, max_width + 1)
    counts = np.array([n_params(TinyCNN3D(int(w))) for w in widths])
    return int(widths[np.argmin(np.abs(counts - target_params))])


@dataclass
class CNNResult:
    model: nn.Module
    val_acc: float
    train_time_s: float
    history: list


def train_cnn(Xtr, ytr, Xva, yva, width: int, epochs: int = 40, lr: float = 3e-3,
              batch_size: int = 32, seed: int = 0, device=None, verbose=False) -> CNNResult:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    model = TinyCNN3D(width).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    Xtr_t = torch.as_tensor(Xtr, dtype=torch.float32)
    ytr_t = torch.as_tensor(ytr, dtype=torch.long)
    best, best_state, hist = -1.0, None, []
    t0 = time.time()
    g = torch.Generator().manual_seed(seed)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xtr_t), generator=g, device="cpu")
        for i in range(0, len(perm), batch_size):
            b = perm[i:i + batch_size]
            loss = nn.functional.cross_entropy(model(Xtr_t[b].to(device)), ytr_t[b].to(device))
            opt.zero_grad(); loss.backward(); opt.step()
        acc = cnn_accuracy(model, Xva, yva, device)
        hist.append(acc)
        if acc > best:
            best, best_state = acc, {k: v.detach().clone() for k, v in model.state_dict().items()}
        if verbose:
            print(f"epoch {ep:3d}  val acc {acc:.3f}")
    model.load_state_dict(best_state)
    return CNNResult(model, best, time.time() - t0, hist)


@torch.no_grad()
def cnn_predict(model, X, device=None, batch_size=64):
    device = device or next(model.parameters()).device
    model.eval()
    out = [model(torch.as_tensor(X[i:i + batch_size], dtype=torch.float32, device=device)).argmax(1).cpu()
           for i in range(0, len(X), batch_size)]
    return torch.cat(out).numpy()


def cnn_accuracy(model, X, y, device=None) -> float:
    return float((cnn_predict(model, X, device) == y).mean())
