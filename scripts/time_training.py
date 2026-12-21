"""Decide whether the shuffled-wiring retrain (stretch goal) fits your laptop.

Measures the wall-clock time of one flyvis training iteration (forward + backward
through all 45,669 neurons, batch 4, 40 time steps = the paper's settings) and
extrapolates to the paper's 250,000 iterations and to smaller budgets.

    python scripts/time_training.py                       # real connectome
    python scripts/time_training.py --connectome results/shuffled_seed0.json

Decision rule from our plan: if a fair budget (same n_iters for real AND
shuffled) does not fit in ~2 overnight runs, drop the retrain.
"""
import argparse
import time

import numpy as np
import torch

p = argparse.ArgumentParser()
p.add_argument("--connectome", default=None, help="absolute path to a connectome JSON")
p.add_argument("--iters", type=int, default=20)
p.add_argument("--batch", type=int, default=4)
p.add_argument("--steps", type=int, default=40)
args = p.parse_args()

from datamate import Namespace  # noqa: E402
from flyvis import Network  # noqa: E402

dev = "cuda" if torch.cuda.is_available() else "cpu"
kw = {}
if args.connectome:
    kw["connectome"] = Namespace(type="ConnectomeFromAvgFilters", file=args.connectome, extent=15, n_syn_fill=1)
net = Network(**kw).to(dev)
net.train()
opt = torch.optim.Adam([q for q in net.parameters() if q.requires_grad], lr=5e-5)
x = torch.rand(args.batch, args.steps, 1, 721, device=dev)

times = []
for i in range(args.iters + 3):
    if dev == "cuda":
        torch.cuda.synchronize()
    t = time.time()
    net.stimulus.zero(args.batch, args.steps)
    net.stimulus.add_input(x)
    with net.enable_grad(True):
        act = net(net.stimulus(), 0.02)
    loss = act[:, -10:].pow(2).mean()
    opt.zero_grad(); loss.backward(); opt.step()
    if dev == "cuda":
        torch.cuda.synchronize()
    if i >= 3:  # skip warm-up
        times.append(time.time() - t)

s = float(np.median(times))
print(f"device={dev}  median {s:.3f} s / iteration  (batch {args.batch}, {args.steps} steps)")
if dev == "cuda":
    print(f"peak VRAM {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
for n in [250_000, 50_000, 20_000, 10_000, 5_000]:
    print(f"  {n:>7,} iters -> {s * n / 3600:6.1f} h   (x2 for real + shuffled)")
print("Note: excludes data loading and the flow decoder, so real training is somewhat slower.")
