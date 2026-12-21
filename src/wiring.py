"""Degree-preserving shuffle of the flyvis connectome (stretch goal).

flyvis wires 65 cell types with 605 type-to-type edges (each edge carries a
sign, a spatial kernel of offsets and synapse counts). We shuffle at this
type level with *double-edge swaps*:

    pick edges (a -> b) and (c -> d)          (a != c, b != d)
    rewire to (a -> d) and (c -> b)           if neither already exists

Every type keeps its out-degree and in-degree. Each edge keeps its sign and
spatial kernel, which travel with the *source* (Dale's law: a neuron's sign
comes from its neurotransmitter). Edges into or out of photoreceptors are never
touched, so the eye's input wiring stays intact.

Pseudocode (Maslov-Sneppen style):
    repeat n_swaps * |E| times:                       O(1) expected per attempt
        e1, e2 <- random swappable edges
        if a!=c and b!=d and (a,d),(c,b) not in E:
            swap targets; update hash set
Complexity: O(n_swaps * |E|) time, O(|E|) memory.
"""
from __future__ import annotations

import copy
import json
from collections import Counter
from pathlib import Path

import numpy as np

PHOTORECEPTORS = {f"R{i}" for i in range(1, 9)}


def load_spec(file: str | Path | None = None) -> dict:
    if file is None:
        from importlib import resources

        file = resources.files("flyvis.connectome") / "fib25-fib19_v2.2.json"
    return json.loads(Path(file).read_text())


def degree_preserving_shuffle(spec: dict, n_swaps_per_edge: int = 10, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    spec = copy.deepcopy(spec)
    edges = spec["edges"]
    swappable = [i for i, e in enumerate(edges)
                 if e["src"] not in PHOTORECEPTORS and e["tar"] not in PHOTORECEPTORS]
    pairs = {(e["src"], e["tar"]) for e in edges}
    n_done, n_try = 0, n_swaps_per_edge * len(swappable)
    for _ in range(n_try):
        i, j = rng.choice(swappable, 2, replace=False)
        a, b = edges[i]["src"], edges[i]["tar"]
        c, d = edges[j]["src"], edges[j]["tar"]
        if a == c or b == d or (a, d) in pairs or (c, b) in pairs:
            continue
        pairs -= {(a, b), (c, d)}
        pairs |= {(a, d), (c, b)}
        edges[i]["tar"], edges[j]["tar"] = d, b
        n_done += 1
    spec["_shuffle_info"] = dict(seed=seed, swaps_done=n_done, attempts=n_try)
    return spec


def check_degrees(orig: dict, shuf: dict) -> dict:
    out_o = Counter(e["src"] for e in orig["edges"]); out_s = Counter(e["src"] for e in shuf["edges"])
    in_o = Counter(e["tar"] for e in orig["edges"]); in_s = Counter(e["tar"] for e in shuf["edges"])
    po = {(e["src"], e["tar"]) for e in orig["edges"]}
    ps = {(e["src"], e["tar"]) for e in shuf["edges"]}
    return dict(out_degree_preserved=out_o == out_s, in_degree_preserved=in_o == in_s,
                n_edges=len(shuf["edges"]), fraction_edges_changed=1 - len(po & ps) / len(po))


def write_shuffled_connectome(out_path: str | Path, seed: int = 0, n_swaps_per_edge: int = 10) -> Path:
    orig = load_spec()
    shuf = degree_preserving_shuffle(orig, n_swaps_per_edge, seed)
    out_path = Path(out_path).absolute()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(shuf))
    return out_path
