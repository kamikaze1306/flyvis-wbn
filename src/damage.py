"""Shared, model-agnostic damage (lesion) toolkit.

Used by BOTH halves of the project so robustness curves are directly comparable.

Any model becomes "lesionable" by wrapping it in an adapter that implements the
three methods of ``Lesionable``:

    unit_ids()        -> np.ndarray of lesionable unit ids (e.g. neurons, KCs)
    unit_degree()     -> np.ndarray, same length, used for "hub" targeting
    set_lesion(ids)   -> silence exactly these units (empty array = intact)

Damage modes
------------
random : remove a uniformly random fraction of units (seeded)
hub    : remove the highest-degree units first (targeted attack)
type   : remove every unit of the given cell types (cell-type silencing)

Pseudocode for a damage curve
-----------------------------
    for mode in modes:
        for f in fractions:
            for seed in seeds:
                ids = choose_units(model, f, mode, seed)   # O(U log U) for hub
                with lesioned(model, ids):
                    score = evaluate(model)                  # user-supplied
                record(mode, f, seed, score)
Complexity: O(|modes| * |fractions| * |seeds| * C_eval), where C_eval is the
cost of one evaluation; choosing units is negligible in comparison.
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Callable, Iterable, Optional, Protocol, Sequence

import numpy as np
import pandas as pd


class Lesionable(Protocol):
    def unit_ids(self) -> np.ndarray: ...
    def unit_degree(self) -> np.ndarray: ...
    def set_lesion(self, ids: np.ndarray) -> None: ...


def choose_units(model: Lesionable, fraction: float, mode: str = "random", seed: int = 0) -> np.ndarray:
    ids = np.asarray(model.unit_ids())
    k = int(round(fraction * len(ids)))
    if k == 0:
        return ids[:0]
    if mode == "random":
        return np.random.default_rng(seed).choice(ids, size=k, replace=False)
    if mode == "hub":
        deg = np.asarray(model.unit_degree(), dtype=float)
        # random tie-breaking so equal-degree units are not always taken in index order
        jitter = np.random.default_rng(seed).random(len(ids)) * 1e-6
        return ids[np.argsort(-(deg + jitter))[:k]]
    raise ValueError(f"unknown mode {mode!r}")


@contextmanager
def lesioned(model: Lesionable, ids: np.ndarray):
    """Temporarily silence units; always restores the intact model."""
    model.set_lesion(np.asarray(ids))
    try:
        yield model
    finally:
        model.set_lesion(np.asarray([], dtype=int))


def damage_curve(
    model: Lesionable,
    evaluate: Callable[[Lesionable], float],
    fractions: Sequence[float] = (0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5),
    modes: Iterable[str] = ("random", "hub"),
    seeds: Iterable[int] = (0, 1, 2),
    label: str = "",
) -> pd.DataFrame:
    """Evaluate ``evaluate(model)`` under increasing damage. Returns a tidy DataFrame."""
    rows = []
    for mode in modes:
        for f in fractions:
            for s in (seeds if f > 0 else [0]):
                ids = choose_units(model, f, mode, s)
                with lesioned(model, ids):
                    score = float(evaluate(model))
                rows.append(dict(model=label, mode=mode, fraction=f, seed=s, n_removed=len(ids), score=score))
    return pd.DataFrame(rows)


def plot_damage_curves(df: pd.DataFrame, ax=None, chance: Optional[float] = None):
    import matplotlib.pyplot as plt

    ax = ax or plt.gca()
    for (label, mode), g in df.groupby(["model", "mode"]):
        s = g.groupby("fraction")["score"].agg(["mean", "std"]).reset_index()
        ls = "-" if mode == "random" else "--"
        ax.errorbar(s["fraction"], s["mean"], yerr=s["std"].fillna(0), ls=ls, marker="o", ms=3,
                    capsize=2, label=f"{label} ({mode})")
    if chance is not None:
        ax.axhline(chance, color="grey", lw=0.8, ls=":", label="chance")
    ax.set_xlabel("fraction of units removed")
    ax.set_ylabel("score")
    ax.legend(fontsize=7)
    return ax


# --------------------------------------------------------------------------
# Adapter for the flyvis visual-system network
# --------------------------------------------------------------------------
class FlyvisLesionAdapter:
    """Lesion individual flyvis neurons by clamping their activity to 0.

    Implementation: a flyvis *state hook* (called after every Euler step) sets
    the activity of lesioned nodes to 0, so ReLU(activity) = 0 and they send no
    synaptic output. Photoreceptors (R1-R8) are protected by default; removing
    them just blinds the network, which is not the question we ask.

    Degree = in-degree + out-degree in the neuron-level connectome (counts of
    connected neurons, optionally weighted by synapse count).
    """

    def __init__(self, network, protect_types=("R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8"),
                 weighted_degree: bool = False):
        import torch

        self.network = network
        c = network.connectome
        self.types = np.array(c.nodes.type[:]).astype(str)
        all_ids = np.arange(len(self.types))
        self._ids = all_ids[~np.isin(self.types, list(protect_types))]
        src = np.asarray(c.edges.source_index[:])
        tar = np.asarray(c.edges.target_index[:])
        w = np.asarray(c.edges.n_syn[:], dtype=float) if weighted_degree else np.ones(len(src))
        deg = np.bincount(src, weights=w, minlength=len(all_ids)) + np.bincount(tar, weights=w, minlength=len(all_ids))
        self._deg = deg[self._ids]
        self._mask = None
        self._torch = torch

    def unit_ids(self):
        return self._ids

    def unit_degree(self):
        return self._deg

    def ids_of_types(self, cell_types: Iterable[str]) -> np.ndarray:
        return np.flatnonzero(np.isin(self.types, list(cell_types)))

    def _hook(self, state):
        act = state.nodes.activity
        state.nodes.activity = act * self._mask.to(act.device, act.dtype)
        return state

    def set_lesion(self, ids):
        self.network.clear_state_hooks()
        ids = np.asarray(ids, dtype=int)
        if len(ids) == 0:
            self._mask = None
            return
        mask = self._torch.ones(len(self.types))
        mask[self._torch.as_tensor(ids)] = 0.0
        self._mask = mask
        self.network.register_state_hook(self._hook)


# --------------------------------------------------------------------------
# Adapter for PyTorch CNN baselines
# --------------------------------------------------------------------------
class CNNLesionAdapter:
    """Lesion individual hidden 'neurons' of a CNN.

    A unit is one position (channel, t, h, w) in the output of a ReLU layer, the
    analogue of one flyvis neuron (one cell type at one column). A forward hook
    multiplies that layer's output by a 0/1 mask.

    Degree of a unit = L1 norm of the incoming + outgoing weights of its channel
    (all positions in a channel share weights, so they share a degree; ties are
    broken randomly by ``choose_units``).
    """

    def __init__(self, model, example_input):
        import torch
        import torch.nn as nn

        self.model, self._torch = model, torch
        self.layers = [m for m in model.modules() if isinstance(m, nn.ReLU)]
        convs = [m for m in model.modules() if isinstance(m, (nn.Conv3d, nn.Conv2d, nn.Linear))]
        shapes = []
        hooks = [l.register_forward_hook(lambda m, i, o: shapes.append(tuple(o.shape[1:]))) for l in self.layers]
        with torch.no_grad():
            model(example_input[:1].to(next(model.parameters()).device))
        for h in hooks:
            h.remove()
        self.shapes = shapes
        self.sizes = [int(np.prod(s)) for s in shapes]
        self.offsets = np.cumsum([0] + self.sizes)
        deg = []
        for k, s in enumerate(shapes):
            w_in = convs[k].weight.detach().abs()
            fan_in = w_in.reshape(w_in.shape[0], -1).sum(1)
            w_out = convs[k + 1].weight.detach().abs()
            if w_out.dim() == 2:   # linear after flatten: channels are blocks of columns
                fan_out = w_out.reshape(w_out.shape[0], s[0], -1).sum((0, 2))
            else:
                fan_out = w_out.transpose(0, 1).reshape(w_out.shape[1], -1).sum(1)
            per_channel = (fan_in + fan_out).cpu().numpy()
            deg.append(np.repeat(per_channel, int(np.prod(s[1:]))))
        self._deg = np.concatenate(deg)
        self._handles = []

    def unit_ids(self):
        return np.arange(self.offsets[-1])

    def unit_degree(self):
        return self._deg

    def set_lesion(self, ids):
        for h in self._handles:
            h.remove()
        self._handles = []
        ids = np.asarray(ids, dtype=int)
        if len(ids) == 0:
            return
        torch = self._torch
        for k, layer in enumerate(self.layers):
            sel = ids[(ids >= self.offsets[k]) & (ids < self.offsets[k + 1])] - self.offsets[k]
            if len(sel) == 0:
                continue
            mask = torch.ones(self.sizes[k])
            mask[torch.as_tensor(sel)] = 0
            mask = mask.reshape(self.shapes[k])
            self._handles.append(layer.register_forward_hook(
                lambda m, i, o, mask=mask: o * mask.to(o.device, o.dtype)))
