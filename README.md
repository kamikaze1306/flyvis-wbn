# Wired by Nature: vision half (Achyut)

Does the fruit fly's connectome-constrained visual system (flyvis, Lappalainen et al., Nature 2024) make a better, more robust **looming detector** than parameter-matched standard networks?

```
achyut-vision/
├── scripts/
│   ├── env_check.py          step 0: Python, CUDA, flyvis, pretrained models
│   └── time_training.py      seconds per training iteration -> go/no-go for the stretch goal
├── src/
│   ├── stimuli.py            LOOM / RECEDE / TRANSLATE / DIM movies (hex for flyvis + 32x32 for the CNN)
│   ├── features.py           frozen flyvis -> pooled per-cell-type features; retina baseline
│   ├── baselines.py          logistic readout, parameter-matched 3D CNN
│   ├── damage.py             SHARED lesion toolkit (also used by the mushroom-body half)
│   └── wiring.py             degree-preserving shuffle of the connectome (stretch goal)
├── notebooks/
│   ├── 01_reproduce_flyvis.ipynb          1–7 Dec   reproduction + training-time test
│   ├── 02_looming_experiment.ipynb        8–11 Dec  main result + robustness
│   ├── 03_damage_and_cell_types.ipynb     12–14 Dec damage curves + cell-type silencing
│   └── 04_stretch_shuffled_wiring.ipynb   only if time_training allows
├── results/   (CSV, cached features, saved models; created automatically)
└── figures/   (PNG figures for the slides; created automatically)
```

## 1 · Setup (Windows or Linux, RTX 4060)

**flyvis requires Python 3.9–3.12** (it will not install on 3.13).

```bash
# create the environment (conda shown; venv with python3.12 works too)
conda create -n flyvis python=3.12 -y
conda activate flyvis

# PyTorch with CUDA. Check https://pytorch.org/get-started/locally/ for the current command;
# for an RTX 4060 any CUDA 12.x build works, e.g.:
pip install torch --index-url https://download.pytorch.org/whl/cu124

pip install -r requirements.txt

# where flyvis stores models and data (a few GB); pick a folder with space
#   Windows (PowerShell):  setx FLYVIS_ROOT_DIR "D:\flyvis_data"   (then reopen the terminal)
#   Linux/macOS:           export FLYVIS_ROOT_DIR=~/flyvis_data
flyvis download-pretrained --skip_large_files

python scripts/env_check.py        # every line should say [OK]
```

## 2 · Run order

| Date | Do this | Output |
|---|---|---|
| 6–7 Dec | `01_reproduce_flyvis.ipynb` | DSI and flash-index figures, grating tuning, s/iteration on the 4060 |
| 8–11 Dec | `02_looming_experiment.ipynb` | `results/02_main_results.csv`, `02_robustness.csv`, figures |
| 12–14 Dec | `03_damage_and_cell_types.ipynb` | `03_damage_vision.csv`, `03_celltype_silencing.csv` (send to partner for graph analysis) |
| optional | `04_stretch_shuffled_wiring.ipynb` | shuffled-wiring connectome + training commands |

Start Jupyter from the repo root (`jupyter lab`). Every notebook runs as-is.
Expected run times on the 4060 aren't measured yet; note them in this table the first time you run each notebook.

**Test mode:** `SMOKE_TEST=1 jupyter lab` (Windows: `set SMOKE_TEST=1` first) runs everything on tiny data with a random network in a few minutes. Use it after editing code; the numbers it gives are meaningless.

## 3 · Design decisions (put these in the report)

- **Frozen network + linear readout.** flyvis is *not* retrained for looming. We test whether a representation shaped by the connectome and by optic-flow training already contains looming information. The readout plays the role of LPLC2, the fly's looming detector, which flyvis does not model.
- **Features:** for each of the 34 output cell types, the spatial mean and max of ReLU(voltage) in 10 time bins → 680 numbers.
- **Baselines:**
  - (B) the same readout on raw photoreceptor statistics plus their temporal differences;
  - (C) a 3D CNN whose trainable-parameter count matches flyvis's 734 + readout;
  - (C') a 4× larger CNN.
- **DIM control:** has the same darkening over time as LOOM but no expansion. This separates looming detection from simply detecting darkening.
- **Seeds:** the top 5 ensemble models (ranked by validation loss) serve as seeds for flyvis; the CNNs use 5 training seeds.
- **Damage:** "acute" lesions. Neurons are silenced by clamping their voltage to 0 at every time step, and the readout is *not* retrained. Photoreceptors are protected. Hub = highest in+out degree in the neuron-level graph. In the CNN, a unit is one position of one channel in a hidden layer; its hub score is the channel's weight norm.
- **Shuffled wiring (stretch):** degree-preserving double-edge swaps on the 605 type-to-type edges, with signs following the source neuron. Seed 0 changes about 60% of the edges while keeping every type's in- and out-degree. It has 735 instead of 734 free parameters because the set of type pairs changes.

## 4 · Shared `damage.py` interface (agreed with partner)

Any model is lesionable if wrapped in an adapter with:

```python
unit_ids()      -> np.ndarray    # lesionable units
unit_degree()   -> np.ndarray    # for "hub" attacks
set_lesion(ids) -> None          # silence these units; empty array restores
```

Then `damage_curve(adapter, evaluate_fn, fractions, modes, seeds, label)` returns a tidy DataFrame. Both halves should save it as CSV with the same columns (`model, mode, fraction, seed, n_removed, score`), so `plot_damage_curves(pd.concat([vision, smell]))` produces the joint figure for the presentation.

## 5 · Known limitations

- flyvis is an optic-lobe model built from the FIB25/FIB19 connectomes, not the 2026 male CNS dataset. The male CNS is used in the mushroom-body half.
- The pretrained models were trained on optic flow, so looming performance measures *transfer*, not a model optimised for looming.
- Stimuli are synthetic disks, not natural scenes.
