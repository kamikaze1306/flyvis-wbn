"""Frozen flyvis network -> fixed-length feature vectors for a readout.

Pipeline for one batch of movies x (B, T, 1, 721):
    1. initial state = network steady state after 1 s of grey (flyvis default)
    2. simulate -> activity (B, T, 45669) for every neuron
    3. rectify (ReLU = the synaptic output a downstream neuron would see)
    4. for every selected cell type k (default: the 34 output types):
         spatial mean and spatial max over that type's ~721 columns
    5. average over n_time_bins equal time bins
    -> feature vector of size n_types * 2 * n_time_bins (34 * 2 * 10 = 680)

The same pooling is applied to the raw photoreceptor input by
``retina_features`` (the "no-brain" baseline), so any accuracy gap between the
two isolates what the connectome-constrained network adds.

Complexity per batch: simulation is O(B * T * E) with E = 1.5 M edges (the
dominant cost; run it on CUDA); pooling is O(B * T * N).
"""
from __future__ import annotations

from typing import Iterable, Optional

import numpy as np
import torch


def cell_type_index(network) -> dict[str, np.ndarray]:
    """Map cell-type name -> array of node indices."""
    types = np.array(network.connectome.nodes.type[:]).astype(str)
    return {t: np.flatnonzero(types == t) for t in np.unique(types)}


def output_cell_types(network) -> list[str]:
    return [t.decode() if isinstance(t, bytes) else str(t) for t in network.connectome.output_cell_types[:]]


def _pool(act: torch.Tensor, groups: list[np.ndarray], n_time_bins: int) -> torch.Tensor:
    """act (B, T, N) -> (B, n_groups * 2 * n_time_bins)."""
    B, T, _ = act.shape
    feats = []
    for idx in groups:
        a = act[:, :, torch.as_tensor(idx, device=act.device)]
        feats.append(torch.stack([a.mean(-1), a.amax(-1)], -1))        # (B, T, 2)
    f = torch.stack(feats, 2)                                           # (B, T, G, 2)
    edges = np.linspace(0, T, n_time_bins + 1).astype(int)
    f = torch.stack([f[:, a:b].mean(1) for a, b in zip(edges[:-1], edges[1:])], 1)  # (B, bins, G, 2)
    return f.reshape(B, -1)


@torch.no_grad()
def flyvis_features(
    network,
    hex_movies: np.ndarray,
    cell_types: Optional[Iterable[str]] = None,
    n_time_bins: int = 10,
    batch_size: int = 16,
    dt: float = 0.02,
    device: Optional[str] = None,
) -> np.ndarray:
    """Run the (frozen, possibly lesioned) network and return pooled features."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    network.eval()
    for p in network.parameters():
        p.requires_grad_(False)
    idx = cell_type_index(network)
    cell_types = list(cell_types or output_cell_types(network))
    groups = [idx[t] for t in cell_types]
    out = []
    for i in range(0, len(hex_movies), batch_size):
        x = torch.as_tensor(hex_movies[i:i + batch_size], dtype=torch.float32, device=device)
        state = network.steady_state(1.0, dt, x.shape[0])
        act = network.simulate(x, dt, initial_state=state)            # (B, T, N)
        out.append(_pool(torch.relu(act), groups, n_time_bins).cpu())
    return torch.cat(out).numpy()


def retina_features(hex_movies: np.ndarray, n_time_bins: int = 10, n_rings: int = 1) -> np.ndarray:
    """Same pooling applied directly to photoreceptor luminance (no network).

    Uses 4 statistics (mean, max, min, std) over all 721 receptors so that the
    baseline has comparable dimensionality and a fair chance at 'darkening'
    and 'size' cues.
    """
    x = torch.as_tensor(hex_movies[:, :, 0, :], dtype=torch.float32)  # (N, T, R)
    stats = torch.stack([x.mean(-1), x.amax(-1), x.amin(-1), x.std(-1)], -1)  # (N, T, 4)
    T = x.shape[1]
    edges = np.linspace(0, T, n_time_bins + 1).astype(int)
    f = torch.stack([stats[:, a:b].mean(1) for a, b in zip(edges[:-1], edges[1:])], 1)
    # add temporal derivatives (expansion speed cue) for fairness
    d = torch.diff(f, dim=1, prepend=f[:, :1])
    return torch.cat([f, d], -1).reshape(len(x), -1).cpu().numpy()
