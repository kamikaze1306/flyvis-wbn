"""Looming-detection stimulus generator.

Every stimulus is defined analytically in degrees of visual angle and rendered
twice from the same parameters:

* ``hex``  : (N, T, 1, 721) photoreceptor input for the flyvis network, sampled
             exactly like flyvis' BoxEye (13 x 13 px box filter around each of the
             721 receptor centres; 13 px = one ommatidium ~ 5 deg).
* ``cart`` : (N, T, H, W) low-resolution Cartesian movie for the CNN baseline,
             covering the same field of view.

Classes
-------
0 LOOM      : dark disk expanding as an object approaches at constant speed
              (half-angle theta(t) = atan(lv / (t_c - t)), the classic "l/v" law).
1 RECEDE    : the same trajectory played backwards (object moving away).
2 TRANSLATE : a disk of the loom's mean size moving sideways (no collision).
3 DIM       : a disk of the loom's *final* size whose darkness ramps up so the
              total dark area x contrast follows the loom. This is the key
              control: a detector that merely responds to "the scene got darker"
              cannot separate DIM from LOOM.

Complexity: rendering is O(N * T * R * S) with R = 721 receptors and S = s^2
supersamples per receptor (default s = 5); no 391 x 391 frames are ever built.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

CLASSES = ["loom", "recede", "translate", "dim"]

PX_PER_OMMATIDIUM = 13.0        # flyvis BoxEye receptor spacing in pixels
DEG_PER_OMMATIDIUM = 5.0        # approx. Drosophila interommatidial angle
DEG_PER_PX = DEG_PER_OMMATIDIUM / PX_PER_OMMATIDIUM
BOX_KERNEL_PX = 13              # flyvis default kernel_size


def receptor_centers_deg(extent: int = 15) -> np.ndarray:
    """(R, 2) receptor centres (y, x) in degrees, identical to flyvis BoxEye."""
    from flyvis.datasets.rendering import BoxEye

    c = BoxEye(extent=extent, kernel_size=BOX_KERNEL_PX).receptor_centers.cpu().numpy()
    return c.astype(np.float32) * DEG_PER_PX


@dataclass
class StimConfig:
    n_frames: int = 50                 # 50 frames x dt 0.02 s = 1 s
    dt: float = 0.02
    background: tuple = (0.4, 0.6)     # background luminance range
    contrast: tuple = (0.6, 1.0)       # Michelson-like contrast of the disk
    lv: tuple = (0.02, 0.08)           # l/v in seconds (half-size / speed)
    t_collision: tuple = (1.02, 1.2)   # loom collision time (just after the clip)
    max_half_angle: float = 60.0       # cap on the disk's angular radius (deg)
    min_half_angle: float = 2.5        # start size
    center_jitter: float = 20.0        # deg; random position of the disk centre
    translate_speed: tuple = (40.0, 120.0)  # deg/s
    polarity: str = "dark"             # "dark", "bright" or "mixed"
    noise_std: float = 0.0             # additive Gaussian pixel noise
    supersample: int = 5               # s x s samples per receptor box
    cart_size: int = 32                # Cartesian CNN frame size (px)
    extent: int = 15


def _half_angle_loom(t, lv, tc, cfg):
    th = np.degrees(np.arctan(lv / np.clip(tc - t, 1e-3, None)))
    return np.clip(th, cfg.min_half_angle, cfg.max_half_angle)


def _sample_params(cls: int, rng: np.random.Generator, cfg: StimConfig) -> dict:
    t = np.arange(cfg.n_frames) * cfg.dt
    lv = rng.uniform(*cfg.lv)
    tc = rng.uniform(*cfg.t_collision)
    loom_r = _half_angle_loom(t, lv, tc, cfg)
    cy, cx = rng.uniform(-cfg.center_jitter, cfg.center_jitter, 2)
    bg = rng.uniform(*cfg.background)
    con = rng.uniform(*cfg.contrast)
    if cfg.polarity == "mixed":
        sign = rng.choice([-1.0, 1.0])
    else:
        sign = -1.0 if cfg.polarity == "dark" else 1.0

    T = cfg.n_frames
    radius = np.zeros(T)
    cyt = np.full(T, cy)
    cxt = np.full(T, cx)
    amp = np.ones(T)  # multiplies contrast
    if cls == 0:  # loom
        radius = loom_r
    elif cls == 1:  # recede
        radius = loom_r[::-1].copy()
    elif cls == 2:  # translate
        radius[:] = loom_r.mean()
        speed = rng.uniform(*cfg.translate_speed)
        ang = rng.uniform(0, 2 * np.pi)
        span = speed * (t - t.mean())
        cyt = cy + np.sin(ang) * span
        cxt = cx + np.cos(ang) * span
    elif cls == 3:  # dim: fixed final size, darkness follows loom's dark area
        radius[:] = loom_r[-1]
        amp = (loom_r ** 2) / (loom_r[-1] ** 2)
    else:
        raise ValueError(cls)
    return dict(radius=radius, cy=cyt, cx=cxt, amp=amp, bg=bg, con=con, sign=sign)


def _render_points(p: dict, pts_deg: np.ndarray) -> np.ndarray:
    """Luminance (T, P) of a disk stimulus at points (P, 2) given in degrees."""
    dy = pts_deg[None, :, 0] - p["cy"][:, None]
    dx = pts_deg[None, :, 1] - p["cx"][:, None]
    inside = (dy ** 2 + dx ** 2) <= (p["radius"][:, None] ** 2)
    delta = p["sign"] * p["con"] * p["bg"] * p["amp"][:, None]
    return (p["bg"] + inside * delta).astype(np.float32)


class LoomingDataset:
    """Generates paired hex + Cartesian movies with balanced labels.

    Example
    -------
    >>> ds = LoomingDataset(StimConfig(), seed=0)
    >>> hex_x, cart_x, y = ds.generate(n_per_class=100)
    """

    def __init__(self, cfg: StimConfig = StimConfig(), seed: int = 0):
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        centers = receptor_centers_deg(cfg.extent)            # (R, 2)
        s = cfg.supersample
        half = (BOX_KERNEL_PX * DEG_PER_PX) / 2.0
        off = np.linspace(-half, half, s)
        offs = np.stack(np.meshgrid(off, off, indexing="ij"), -1).reshape(-1, 2)
        self.sub_pts = (centers[:, None, :] + offs[None]).reshape(-1, 2)  # (R*S, 2)
        self.n_receptors = len(centers)
        self.S = len(offs)
        fov = np.abs(centers).max() + half
        g = np.linspace(-fov, fov, cfg.cart_size)
        self.cart_pts = np.stack(np.meshgrid(g, g, indexing="ij"), -1).reshape(-1, 2)

    def render(self, p: dict):
        cfg = self.cfg
        hx = _render_points(p, self.sub_pts).reshape(cfg.n_frames, self.n_receptors, self.S).mean(-1)
        ct = _render_points(p, self.cart_pts).reshape(cfg.n_frames, cfg.cart_size, cfg.cart_size)
        if cfg.noise_std > 0:
            hx = hx + self.rng.normal(0, cfg.noise_std, hx.shape).astype(np.float32)
            ct = ct + self.rng.normal(0, cfg.noise_std, ct.shape).astype(np.float32)
        return np.clip(hx, 0, 1), np.clip(ct, 0, 1)

    def generate(self, n_per_class: int, classes=(0, 1, 2, 3)):
        hexs, carts, ys = [], [], []
        for c in classes:
            for _ in range(n_per_class):
                hx, ct = self.render(_sample_params(c, self.rng, self.cfg))
                hexs.append(hx); carts.append(ct); ys.append(c)
        order = self.rng.permutation(len(ys))
        hex_x = np.stack(hexs)[order][:, :, None, :]   # (N, T, 1, R)
        cart_x = np.stack(carts)[order]                # (N, T, H, W)
        return hex_x.astype(np.float32), cart_x.astype(np.float32), np.array(ys)[order]


def make_split(n_train=200, n_val=50, n_test=100, cfg: Optional[StimConfig] = None, seed=0):
    """Train / val / test splits (n_* are per class) from independent seeds."""
    cfg = cfg or StimConfig()
    out = {}
    for i, (name, n) in enumerate([("train", n_train), ("val", n_val), ("test", n_test)]):
        out[name] = LoomingDataset(cfg, seed=seed * 1000 + i).generate(n)
    return out
