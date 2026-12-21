<a href="https://raw.githack.com/kamikaze1306/flyvis-wbn/main/docs/index.html"><img src="assets/readme/hero.jpg" alt="Flyvis. We rebuilt a fruit fly's nose and eye from its wiring diagram, then broke both with the same lesion toolkit. The nose forgets five times less than a network its size. The eye never misses a looming threat, until 1% of its neurons go dark." width="100%"></a>

<p align="center">
  <a href="https://raw.githack.com/kamikaze1306/flyvis-wbn/main/docs/index.html"><b>Open the 3D visualizer</b></a> &nbsp;·&nbsp;
  <a href="#the-nose">The nose</a> &nbsp;·&nbsp;
  <a href="#the-eye">The eye</a> &nbsp;·&nbsp;
  <a href="#same-toolkit-opposite-answers">Damage</a> &nbsp;·&nbsp;
  <a href="#said-plainly">What did not work</a> &nbsp;·&nbsp;
  <a href="#run-it">Run it</a>
</p>

<br>

<p align="center"><i>A connectome deep-learning project by <b>Achyut</b> and <b>Hiral</b>.</i></p>

**Flyvis asks one question twice.** If you build a neural network from a real animal's wiring diagram instead of from a blank grid, does it learn better, forget less, or survive damage better than an ordinary network of the same size?

We asked it of the fruit fly's two oldest senses. **Smell**: the mushroom body, where a handful of projection neurons fan out onto thousands of Kenyon cells, built from the male CNS connectome. **Sight**: the optic lobe, simulated by [flyvis](https://github.com/TuragaLab/flyvis) and wired from the FIB25/FIB19 connectomes. Then we attacked both with **one shared lesion toolkit** ([`src/damage.py`](src/damage.py)), so the damage curves of a nose and an eye sit on the same axes.

| | The nose | The eye |
|---|---|---|
| Who | **Hiral** | **Achyut** |
| Circuit | 139 projection neurons → 1,870 Kenyon cells, 9,928 connections | 45,669 neurons, 65 cell types, 721 eye columns |
| Task | Continual learning on 36 months of drifting gas-sensor data | Tell a looming disk from recede, translate and dim |
| Rival | MLP with the same parameter budget (11,248 vs 11,220) | 3D CNN with matched parameters, and one 4× larger |
| Hardware | Intel CPU, no GPU | RTX 4060 laptop |

<br>

<a id="the-nose"></a>
<img src="assets/readme/nose.svg" alt="The nose, by Hiral: a fly nose that remembers what it smelled. Forgetting 0.038 against 0.207 for a matched MLP; +0.13 robustness to Kenyon-cell loss; a 2% sparse code learns best." width="100%">

Hiral rebuilt the fly's smell-learning circuit from the **male CNS connectome** (neuPrint): projection neurons (PNs) carry odour from the antennal lobe, each Kenyon cell (KC) samples about five of them, and the APL neuron inhibits the KCs so only a few fire per smell. On top sits a re-implementation of **FlyModel**, a mushroom-body learner for continual learning, trained on the **UCI gas-sensor drift** dataset: ten batches over three years, each shifted by sensor drift, learned in order.

**Findings**

- **It forgets far less.** Forgetting 0.038 for the fly circuit against 0.207 for an MLP with the same budget. The MLP is better on raw accuracy (0.868 against 0.801 averaged over time), so the fly trades a little accuracy for memory.
- **The benefit lives in the degree pattern, not the exact partners.** Real wiring and a degree-preserving shuffle tie (−0.002, p = 0.54); both beat fully random wiring by about 0.013 (Holm p ≤ 0.034) on the right hemisphere. The left-hemisphere replication was not significant, so this is a weak effect.
- **Sparser is better.** From 2% to 100% of KCs active, mean accuracy falls from 0.820 to 0.667 and odour codes overlap more and more.
- **It shrugs off Kenyon-cell loss, but has an Achilles heel.** Losing KCs costs the fly far less than the MLP loses (+0.13 robustness). Yet the top 10% of PNs hold 35% of all connections in the real wiring (12% in random wiring), so hub attacks on PNs hurt real wiring more than random wiring (−0.078, 19 of 20 seeds).
- **The wiring hides structure chance cannot make.** Three communities of co-converging PNs (modularity z = 38.7 against 100 shuffles); KCs sample sister PNs of one glomerulus more than chance (z = 8.6); the same five hub types top both hemispheres: DC1, DP1m, DM1, VA2, DM4.
- **Reproductions first.** FlyModel on MNIST-20 reaches 0.814 after five tasks (paper 0.86); CIFAR-100 0.509 final.

<details>
<summary><b>Hiral's experiments, 01 to 11</b></summary>

| # | Experiment | Headline |
|---|---|---|
| 01 | Connectome extraction (both hemispheres) | 139 / 138 PNs, 1,870 / 1,846 KCs, 98.8% of synapses kept |
| 02 | Reproduce FlyModel, MNIST-20 | 0.814 after 5 tasks (paper 0.86); EWC and vanilla collapse |
| 03 | Reproduce FlyModel, CIFAR-100 | 0.509 final, above the paper's 0.41 |
| 04 | Gas drift: real vs shuffled vs random wiring, plus left-side replication and 2/10/17% sparsity | real ≈ shuffled > random, right side only |
| 05 | Damage curves, PNs and KCs, hubs first and at random | KC loss: fly +0.13 over MLP; PN hubs: real wiring −0.078 vs random |
| 06 | APL inhibition sweep, 2% to 100% active | 0.820 → 0.667 |
| 07 | Graph analysis | modularity z = 38.7, KC input dispersion 0.56 vs 0.96 random |
| 09 | Glomerular inputs and PN communities | sister-PN sampling z = 8.6; 8 of 10 top hubs in one community |
| 10 | Stability vs plasticity | synaptic decay trades plasticity for forgetting (0.038 → 0.264) |
| 11 | Synapse counts as weights | −0.0175 accuracy, worse in 20 of 20 seeds |

20 seeds per condition unless noted, paired tests with Holm correction. The nose half's code and results live with Hiral; this repository holds the vision code and the shared lesion toolkit.

</details>

<br>

<a id="the-eye"></a>
<img src="assets/readme/eye.svg" alt="The eye, by Achyut: a fly eye that never misses a looming threat. 0.996 test accuracy in 5 of 5 seeds; the matched CNN learns in 2 of 5; losing 1% of neurons sends the eye to chance." width="100%">

Achyut kept the pretrained **flyvis** optic lobe ([Lappalainen et al., *Nature* 2024](https://www.nature.com/articles/s41586-024-07939-3)) **frozen**: only 734 parameters, shared per cell type, all shaped by the connectome and by optic-flow training. Movies of a disk that **looms**, **recedes**, **translates** or **dims** play across its 721 facets; the activity of its 34 output cell types is pooled into 680 features, and a linear readout plays the part of LPLC2, the fly's own looming detector, which flyvis does not model. *Dim* darkens exactly like *loom* but never expands, so a darkness detector fails it.

| Model | Trainable params | Test accuracy (chance 0.25) | Seeds that learn |
|---|---:|---:|---:|
| **Fly eye** + linear readout | 2,724 (+734 frozen) | **0.996** | **5 / 5** |
| Raw photoreceptors + readout | 324 | 0.992 | 1 / 1 |
| 3D CNN, parameter-matched | 3,044 | 0.562 | 2 / 5 |
| 3D CNN, 4× larger | 14,134 | 0.744 | 3 / 5 |

**Findings**

- **The fly eye never fails to learn.** The clean task is easy (raw photoreceptors reach 0.992 too); the eye's edge is reliability, not a higher ceiling.
- **Silence one cell type and the eye can go blind.** 19 of 57 cell types drop it to chance alone; 8 change nothing. A type's connection count barely predicts which (rank correlation 0.22).
- **It is brittle.** One percent of its 39,900 lesionable neurons, silenced at random, sends it to chance. The matched CNN still scores 0.91 with half its units gone.
- **It is the least noise-tolerant model.** 0.337 at input noise 0.05, against 0.698 for the raw-retina readout.
- **Shuffled wiring is still open.** A degree-preserving shuffle rewires 364 of 605 type-to-type edges. The real-wiring retrain finished 93,000 iterations in 5 h 40 min on the RTX 4060; the shuffled run stopped at 55,656, so there is no comparison yet.

<br>

<a id="same-toolkit-opposite-answers"></a>
<img src="assets/readme/damage.svg" alt="Damage curves. The nose bends: silencing up to half its Kenyon cells lowers accuracy from 0.83 to 0.74 while the MLP falls to 0.57. The eye snaps: 1% of neurons removed drops it from 0.995 to 0.41, and 2% to chance, while the matched CNN stays above 0.9." width="100%">

The same `damage_curve()` call, the same "silence and do not retrain" rule, two opposite answers. The mushroom body's wide, redundant fan-out degrades gracefully. The optic lobe's deep chain of specialised cell types breaks almost at once. The wiring diagram decides robustness, and it decides it differently for different circuits.

<br>

<a id="said-plainly"></a>

## Said plainly: what did not work

- Synapse counts used as weights **hurt** the nose: −0.0175 accuracy, worse in 20 of 20 seeds.
- The MLP beats the fly nose on raw accuracy; the fly wins on memory and on Kenyon-cell damage.
- Real vs shuffled wiring is never significant in the nose.
- Hub attacks on projection neurons hurt real wiring more than random wiring.
- The fly eye is the least noise-tolerant model we tested.
- The shuffled-wiring retrain of the eye did not finish in time.

<br>

## The visualizer

[**Open it in your browser**](https://raw.githack.com/kamikaze1306/flyvis-wbn/main/docs/index.html). The page, [`docs/index.html`](docs/index.html), is an interactive 3D hologram of a fruit fly with both circuits inside its head. Scroll and the camera flies in: rewire the mushroom body, lesion its hubs, turn APL inhibition up and down, play three years of sensor drift, watch a looming disk cross the 721 facets of the eye and silence optic-lobe cell types one at a time, while the readouts show the measured accuracies.

It is a single HTML file (three.js r128 and Google Fonts from CDNs), so it also runs straight from a downloaded copy of the repo. The fly and the circuit positions are drawn by hand; the counts, degrees and every number come from the results above, and the optic-lobe graph is the real flyvis `fib25-fib19_v2.2` connectome.

<br>

<a id="run-it"></a>

## Run it

<details open>
<summary><b>Repository map</b></summary>

```
flyvis-wbn/
├── scripts/
│   ├── env_check.py          step 0: Python, CUDA, flyvis, pretrained models
│   ├── time_training.py      seconds per training iteration -> go/no-go for the retrain
│   └── run_overnight.sh      real then shuffled wiring retrain, same iteration budget
├── src/
│   ├── stimuli.py            LOOM / RECEDE / TRANSLATE / DIM movies (hex for flyvis + 32x32 for the CNN)
│   ├── features.py           frozen flyvis -> pooled per-cell-type features; retina baseline
│   ├── baselines.py          logistic readout, parameter-matched 3D CNN
│   ├── damage.py             SHARED lesion toolkit (used by both halves)
│   └── wiring.py             degree-preserving shuffle of the connectome
├── notebooks/
│   ├── 01_reproduce_flyvis.ipynb          reproduction + training-time test
│   ├── 02_looming_experiment.ipynb        main result + robustness
│   ├── 03_damage_and_cell_types.ipynb     damage curves + cell-type silencing
│   ├── 04_stretch_shuffled_wiring.ipynb   shuffled-wiring connectome + training commands
│   └── 05_compare_real_vs_shuffled.ipynb  real vs shuffled, same budget
├── docs/index.html           the 3D visualizer
├── assets/readme/            art for this page
├── results/  figures/        created when the notebooks run
└── vision_results_for_slides.md   every vision result, explained
```

</details>

<details>
<summary><b>Setup (Windows or Linux, CUDA GPU)</b></summary>

flyvis needs **Python 3.9–3.12** (it will not install on 3.13).

```bash
conda create -n flyvis python=3.12 -y
conda activate flyvis

# PyTorch with CUDA: check https://pytorch.org/get-started/locally/ for the current command.
# Any CUDA 12.x build works on an RTX 4060, e.g.:
pip install torch --index-url https://download.pytorch.org/whl/cu124

pip install -r requirements.txt

# where flyvis stores models and data (a few GB)
#   Windows (PowerShell):  setx FLYVIS_ROOT_DIR "D:\flyvis_data"   (then reopen the terminal)
#   Linux/macOS:           export FLYVIS_ROOT_DIR=~/flyvis_data
flyvis download-pretrained --skip_large_files

python scripts/env_check.py        # every line should say [OK]
```

Start Jupyter from the repo root (`jupyter lab`) and run the notebooks in order:

| Notebook | Output |
|---|---|
| `01_reproduce_flyvis` | DSI and flash-index figures, grating tuning, seconds per iteration |
| `02_looming_experiment` | `results/02_main_results.csv`, `02_robustness.csv`, figures |
| `03_damage_and_cell_types` | `03_damage_vision.csv`, `03_celltype_silencing.csv` |
| `04_stretch_shuffled_wiring` | shuffled-wiring connectome + training commands |
| `05_compare_real_vs_shuffled` | real vs shuffled wiring on the same budget |

**Test mode:** `SMOKE_TEST=1 jupyter lab` (Windows: `set SMOKE_TEST=1` first) runs everything on tiny data with a random network in a few minutes. Use it after editing code; its numbers mean nothing.

</details>

<details>
<summary><b>Design decisions</b></summary>

- **Frozen network + linear readout.** flyvis is *not* retrained for looming. The question is whether a representation shaped by the connectome and by optic-flow training already holds looming information.
- **Features:** for each of the 34 output cell types, the spatial mean and max of ReLU(voltage) in 10 time bins → 680 numbers.
- **Baselines:** the same readout on raw photoreceptor statistics plus their temporal differences; a 3D CNN whose trainable-parameter count matches flyvis + readout; a 4× larger CNN.
- **Seeds:** the top 5 flyvis ensemble models (by validation loss) for the eye; 5 training seeds for the CNNs.
- **Damage:** acute lesions. Neurons are silenced by clamping their voltage to 0 at every time step and the readout is *not* retrained. Photoreceptors are protected. Hub = highest in+out degree in the neuron-level graph. In the CNN, a unit is one position of one channel in a hidden layer; its hub score is the channel's weight norm.
- **Shuffled wiring:** degree-preserving double-edge swaps on the 605 type-to-type edges, signs following the source neuron. Seed 0 changes about 60% of the edges while keeping every type's in- and out-degree.

</details>

<details>
<summary><b>The shared lesion interface</b></summary>

Any model is lesionable once wrapped in an adapter with:

```python
unit_ids()      -> np.ndarray    # lesionable units
unit_degree()   -> np.ndarray    # for "hub" attacks
set_lesion(ids) -> None          # silence these units; empty array restores
```

`damage_curve(adapter, evaluate_fn, fractions, modes, seeds, label)` returns a tidy DataFrame with the columns `model, mode, fraction, seed, n_removed, score`, so `plot_damage_curves(pd.concat([vision, smell]))` draws both halves on one figure.

</details>

<details>
<summary><b>Limitations</b></summary>

- flyvis is built from the FIB25/FIB19 optic-lobe connectomes, not the male CNS dataset used for the nose.
- The pretrained eye was trained on optic flow, so looming accuracy measures *transfer*, not a model optimised for looming.
- Stimuli are synthetic disks, not natural scenes.
- The nose's real-vs-random wiring effect holds on the right hemisphere only.

</details>

<br>

## Built on

- J. K. Lappalainen et al., "Connectome-constrained networks predict neural activity across the fly visual system", *Nature* 2024 · [TuragaLab/flyvis](https://github.com/TuragaLab/flyvis)
- Male CNS connectome of *Drosophila melanogaster*, Janelia and Google, via neuPrint
- FlyModel: Y. Shen, S. Dasgupta and S. Navlakha, [“Reducing catastrophic forgetting with associative learning: a lesson from fruit flies”](https://arxiv.org/abs/2107.07617), *Neural Computation* 2023
- UCI Gas Sensor Array Drift dataset (Vergara et al., 2012)

<p align="center"><sub>Flyvis · a fruit fly, rebuilt twice and broken on purpose.</sub></p>
