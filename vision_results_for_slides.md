# Wired by Nature: Vision half (Achyut): results explained for the presentation

> **For the Claude building the slides:** this file explains every result from the vision half of the project. It covers what each file and figure is, what the numbers mean, and which claims they support or do not support. Every number below comes from the CSV files in `achyut-vision/results/`. Figures are in `achyut-vision/figures/`. Make no claim that is stronger than the one written here. Several results **go against** the original hypothesis, and the slides should say so plainly. The professor grades ideas, ablations and analysis, not whether the model wins.

---

## 1. What the vision half asks

**Research question:** does the fruit fly's connectome-constrained visual system make a better and more **robust looming detector** than standard neural networks with a matched number of parameters?

- **Looming** means an object growing quickly on the retina, i.e. something is about to collide. Flies escape from looming stimuli. In the real fly, a neuron type called **LPLC2** (Lobula Plate / Lobula Columnar type 2) detects looming.
- **flyvis** (Lappalainen et al., *Nature* 2024) is a simulated fly optic lobe: **45,669 neurons, 65 cell types**, on a hexagonal grid of **721 columns** (one per facet of the eye). The wiring comes from the connectome (the FIB25/FIB19 electron-microscopy datasets). Only **734 parameters** were trained: resting potentials, time constants and synapse strength scales, each shared by every neuron of a type. The training task was **optic-flow** estimation on naturalistic movies (MPI Sintel). An ensemble of 50 models was trained.
- **Our approach:** keep flyvis **frozen**. Show it movies, pool the activity of its 34 output cell types into 680 features, and train a **linear readout** (logistic regression) on those features. The readout plays the role of LPLC2, which flyvis does not model. The question is whether the connectome-shaped representation already contains the information needed to detect looming.

---

## 2. Setup used for all results

### Stimuli (4 classes, so chance = 25%)
| Class | What happens | Why it is included |
|---|---|---|
| LOOM | dark disk expands, angular size θ(t) = arctan[(l/v)/(t_c − t)] | the threat |
| RECEDE | loom played backwards | same sizes, wrong time order |
| TRANSLATE | disk of mean loom size moves sideways | motion without expansion |
| DIM | disk of final size darkens like a loom does, but does not expand | **key control**: same overall darkening, no expansion |

Data: 200 train / 50 validation / 100 test clips per class (800 / 200 / 400 total). Rendered on the hex lattice for flyvis and as 32×32 frames for the CNN. Figure: `02_stimuli.png`.

### Models compared
| ID | Model | Trainable params | Seeds |
|---|---|---|---|
| A | frozen flyvis + logistic readout | 2,724 (readout) + 734 frozen | top-5 ensemble models (ranked by validation loss) |
| B | same readout on raw photoreceptor statistics (mean, max, min, std per time bin + temporal differences); "no brain" baseline | 324 | 1 (deterministic) |
| C | 3D CNN (Convolutional Neural Network) trained end-to-end, parameter count matched to A | 3,044 | 5 training seeds |
| C' | same CNN, 4× larger | 14,134 | 5 training seeds |

Readout = standardised features → multinomial logistic regression (convex, deterministic). CNN = 3 Conv3d layers + average pooling over 4 time bins + linear layer, AdamW, 40 epochs, best-validation checkpoint.

---

## 3. Results, file by file

### 3.0 Reproduction of the paper (notebook 01). Figures only.
| Figure | What it shows | Takeaway |
|---|---|---|
| `01_task_error.png` | histogram of optic-flow task error over the 50 pretrained models | ensemble downloaded and loaded correctly |
| `01_dsi.png` | DSI (Direction Selectivity Index) per cell type, all 50 models | T4a–d and T5a–d are strongly direction selective, as in the paper |
| `01_fri.png` | FRI (Flash Response Index): ON vs OFF polarity per cell type | ON pathway (e.g. Mi1, Tm3 → T4) and OFF pathway (e.g. Tm1, Tm2, Tm9 → T5) separate as in the paper |
| `01_grating_tuning.png` | our own drifting-grating test on the best model: polar plots of the central-column response of T4a–d and T5a–d to 12 directions | each subtype prefers a different cardinal direction (e.g. T4a ≈ 180°, T4b ≈ 0°, T4d ≈ 90°, T4c ≈ downward) |

**Point for the slide:** the base model was reproduced. A network trained only on optic flow, with wiring fixed by the connectome, develops real fly-like motion tuning.

### 3.1 Main looming result: `results/02_main_results.csv`
Columns: `model, seed, test_acc, trainable, frozen`. One row per model per seed. `test_acc` is accuracy on 400 clean test clips.

| Model | Mean test accuracy | Std | Seeds that learned (>90%) |
|---|---|---|---|
| A flyvis + readout | **99.6%** | 0.3% | 5 / 5 |
| B retina + readout | **99.25%** | n/a | 1 / 1 |
| C CNN (matched) | 56.2% | 37.2% | **2 / 5** (others stuck at 25–34%) |
| C' CNN (4× larger) | 74.4% | 32.7% | 3 / 5 |

Figure `02_confusion.png` (normalised confusion matrices, test set): flyvis classifies LOOM correctly 98% of the time (2% confused with DIM). Retina gets 97% (3% → DIM). The matched CNN gets 93% (6% → DIM, and 3% of DIM → LOOM). RECEDE and TRANSLATE are perfect for all three.

**What this means:**
- The frozen flyvis representation **does** contain looming information: a linear readout reaches ~99.6% with very low variance across 5 models.
- **But** the no-brain retina baseline (B) is almost as good (99.25%). On clean synthetic stimuli the task is nearly linearly solvable from raw luminance statistics, so **we cannot claim the connectome adds accuracy on clean data**.
- The difference that does show up is **training reliability**: flyvis + readout works for every seed, while the CNNs with matched parameters fail on 3 of 5 seeds (and the 4× CNN on 2 of 5). A convex readout on a fixed, structured representation is much more reliable than training a small network from scratch. Fair caveat: part of this comes from the convex optimisation, not only the connectome.
- On the LOOM/DIM control, flyvis confuses expansion with darkening slightly less (2%) than the CNN (6%). The gap is small: one test set and one model per panel.

### 3.2 Robustness to stimulus changes: `results/02_robustness.csv`
Columns: `condition, model, seed, acc`. Models were trained on clean, dark-on-light stimuli and tested **without retraining** on: Gaussian pixel noise (std 0.05 / 0.1 / 0.2), low contrast (0.2–0.35), and **bright** objects (reversed polarity). Figure: `02_robustness.png` (bar chart; dotted line = chance).

Mean accuracy across all seeds:

| Condition | A flyvis | B retina | C CNN matched | C' CNN 4× |
|---|---|---|---|---|
| clean | 100% | 100% | 56% | 75% |
| noise 0.05 | **34%** | 70% | 55% | 71% |
| noise 0.1 | 27% | 31% | 50% | 51% |
| noise 0.2 | 26% | 25% | 32% | 28% |
| low contrast | 59% | 74% | 43% | 60% |
| bright objects | 50% | 80% | 43% | 67% |

Counting only CNN seeds that trained successfully (a fairer comparison of the CNN architecture):

| Condition | C CNN matched (2 seeds) | C' CNN 4× (3 seeds) |
|---|---|---|
| noise 0.05 | 95% | 92% |
| noise 0.1 | 79% | 59% |
| low contrast | 70% | 84% |
| bright objects | 70% | 95% |

**What this means:** **this result goes against the hypothesis.** flyvis + readout is the **most fragile** model to distribution shift. Even light noise (0.05) drops it from 100% to 34%, close to chance. The retina baseline and the successfully trained CNNs degrade much more gracefully. Low contrast and bright objects also hurt flyvis more than the baselines.

Likely explanations to present as hypotheses, not facts:
- The **readout** is fitted to clean features. Noise changes the activity of many flyvis neurons at once, and the standardised linear readout does not transfer. The fragility may sit in the readout + pooling, not in the connectome itself.
- flyvis neurons are tuned to contrast and motion, so pixel noise produces strong spurious motion signals in exactly the cells the readout relies on.

### 3.3 Damage robustness (lesions): `results/03_damage_vision.csv`
Columns: `model, mode, fraction, seed, n_removed, score` (the shared format used by both halves of the project, so it can be concatenated with the mushroom-body damage CSV for one joint figure).

- **Acute lesions:** a fraction of units is silenced and the readout is **not** retrained. flyvis: a neuron is silenced by clamping its activity to 0 at every time step; photoreceptors (R1–R8) are protected; ~39,900 lesionable neurons (1% = 399). CNN: a unit is one position of one channel; ~65,660 units (1% = 657).
- **random** = remove random units; **hub** = remove the highest-degree units first (degree = in-degree + out-degree in the neuron-level graph; for the CNN, the channel's weight norm).
- 3 seeds per point; the CNN is the matched CNN, seed 0 (a seed that trained, 97.5% clean).

Mean accuracy (figure `03_damage_curves.png`):

| Fraction removed | 0 | 1% | 2% | 5% | 10% | 20% | 30% | 50% |
|---|---|---|---|---|---|---|---|---|
| flyvis, random | 99.5% | 41% | 25% | 25% | 25% | 25% | 25% | 25% |
| flyvis, hub | 99.5% | 25% | 25% | 25% | 25% | 25% | 25% | 42%* |
| CNN, random | 97.5% | 97% | 97% | 97% | 96% | 93% | 93% | 91% |
| CNN, hub | 97.5% | 98% | 97% | 97% | 95% | **25%** | 25% | 25% |

\*The rise to 42% at 50% hub removal is almost certainly an artifact: with half the network silenced the features become nearly constant, and the readout falls back to a default prediction. Do not interpret it as recovery.

**What this means:** **also against the hypothesis.** The frozen flyvis + fixed readout collapses to chance after only 1–2% of neurons are silenced. The CNN tolerates 50% random damage (91%) and up to 10% hub removal. Both systems are much more vulnerable to **hub** attacks than to random damage (CNN: cliff between 10% and 20%; flyvis: chance already at 1%), which matches the network-science idea that hubs are critical.

Important caveats for the slide:
- "Clamp to 0" is not biological silence. flyvis neurons have non-zero resting potentials, so forcing 0 is a large perturbation that spreads through recurrent connections.
- The readout is not allowed to adapt. Real brains compensate, and a retrained readout might recover a lot. This is an obvious next experiment.
- So the honest claim is: "**without adaptation, this connectome model's looming code is extremely brittle to acute lesions**". This is not "the fly brain is fragile".

### 3.4 Which cell types matter: `results/03_celltype_silencing.csv`
Columns: `cell_type, acc, degree, drop`. Each row silences **all** neurons of one cell type (photoreceptors excluded, 57 types) and measures readout accuracy. `drop` = intact accuracy (99.5%) − lesioned accuracy. `degree` = mean in+out degree of that type's neurons. Figure: `03_celltype_silencing.png` (bar chart of drop per type, T4/T5 bars highlighted in red).

- **19 of 57 types are each indispensable on their own:** silencing them drops accuracy to chance (≈25%). They include C2, CT1 (both compartments), T2, Mi1, Mi2, Mi4, Mi9, Mi10, Mi12, Tm1, Tm3, Tm4, Tm5c, Tm9, Tm30, TmY13, TmY15 and TmY18. Most are **columnar input-stage neurons** of the ON (Mi1, Tm3, Mi4, Mi9) and OFF (Tm1, Tm4, Tm9) motion pathways, plus wide-field/feedback cells (C2, CT1).
- **The motion detectors themselves matter less than predicted:** T4a 18% drop, T4b 22%, T4c 4%, T4d 66%; T5a 25%, T5b 46%, T5c 31%, T5d 9%. Biology predicted T4/T5 (the inputs to LPLC2) would be the most important.
- **No effect (0% drop):** L1, L2, Lawf1, Am, Mi11, TmY3. It is surprising that silencing L1/L2 (the main lamina inputs) has no effect while silencing their downstream partners (Mi1, Tm3, Tm1) is fatal.
- **Degree vs importance:** Spearman correlation between `degree` and `drop` = **0.22** (weak). Graph connectivity alone does not explain which types matter. This CSV is the hand-off for the partner's graph analysis (networkx metrics such as betweenness and modularity can be tested against `drop`).

Hypotheses for the strange L1/L2 result: (1) clamping L1/L2 to 0 may be close to their normal level under our stimuli, so little changes; (2) the most damaging types are those whose silencing pushes many **output** types far from the clean feature distribution the readout was fitted on. As with 3.3, interpret as "what this readout depends on", not "what the fly needs".

### 3.5 Stretch goal: shuffled wiring
Files: `results/shuffled_connectome_seed0.json`, `shuffled_connectome_seed1.json`, `train_single.log`.

- Two **degree-preserving shuffles** of the connectome were built: double-edge swaps on the 605 cell-type-to-cell-type edges. Every type keeps its in-/out-degree, and signs follow the source neuron (Dale's law). The result has 735 free parameters vs 734 for the real wiring.
- `train_single.log`: a **100-iteration test run** of flyvis training on the shuffled wiring (seed 0). It confirms the pipeline works. The MPI Sintel dataset downloaded in ~37 min, and the 100 iterations took ~27 s (≈0.27 s/iteration on the RTX 4060).
- **No full retrain and no looming result for shuffled wiring exists yet.** Present this as "pipeline built and verified; next step", with no performance claims.

---

## 4. One-paragraph summary (for a summary slide)

A frozen, connectome-constrained model of the fly optic lobe (flyvis), read out linearly, detects looming on clean synthetic stimuli at 99.6% and does so reliably across all 5 models. Parameter-matched CNNs trained from scratch fail on 3 of 5 seeds. However, a no-network retina baseline reaches 99.25%, so clean accuracy does not show an advantage for the connectome. Under distribution shift (noise, low contrast, reversed polarity) and under acute neuron lesions without readout adaptation, the flyvis pipeline is **more** fragile than the baselines: it falls to chance after 1–2% of neurons are silenced, while the CNN survives 50% random damage. Both systems are far more sensitive to hub attacks than to random damage. Cell-type silencing shows that early ON/OFF columnar inputs (Mi1, Tm3, Tm1, Tm9…) are individually indispensable, more so than the T4/T5 motion detectors, and that node degree only weakly predicts importance (Spearman 0.22).

## 5. Suggested slides for the vision half (about 6)

1. **Question & model**: looming → LPLC2; flyvis (45,669 neurons, 65 types, 734 params); frozen network + linear readout as "LPLC2". Optional diagram of the pipeline: movie → flyvis → 680 features → readout.
2. **Reproduction**: `01_grating_tuning.png` (+ `01_dsi.png`): we reproduced direction selectivity.
3. **Stimuli & controls**: `02_stimuli.png`, with the DIM control explained.
4. **Main result**: table from 3.1 + `02_confusion.png`. Message: accurate and reliable, but the retina baseline is equally accurate.
5. **Robustness**: `02_robustness.png` + the noise numbers. Message: the hypothesis was not supported; flyvis + readout is the most fragile under shift.
6. **Damage & cell types**: `03_damage_curves.png` + `03_celltype_silencing.png`. Message: brittle without adaptation; hubs matter in both; degree is a weak predictor (0.22). This links to the partner's mushroom-body damage curves (same CSV format → joint plot).
7. *(Optional)* **Limitations & next steps**: see section 6.

## 6. Limitations and next steps (be upfront about these)
- flyvis is built on the FIB25/FIB19 optic-lobe connectomes, **not** the 2026 male CNS dataset (the male CNS is used in the mushroom-body half).
- flyvis was trained for optic flow, so looming results measure **transfer**, not a looming-optimised model.
- Stimuli are synthetic disks on uniform backgrounds, not natural scenes. This is likely why the retina baseline does so well.
- One readout type (linear, fitted on clean data only). Next: train the readout with noise augmentation, or retrain it after lesions ("chronic" damage) to separate network fragility from readout fragility.
- Lesion = clamp to 0. Next: clamp to each neuron's resting potential instead.
- CNN training is unstable at this tiny size; results are reported over all seeds and also over successful seeds.
- Shuffled-wiring retrain not yet run (pipeline verified).

## 7. Abbreviations
- **CNN**: Convolutional Neural Network
- **DSI**: Direction Selectivity Index
- **FRI**: Flash Response Index
- **LPLC2**: Lobula Plate / Lobula Columnar neuron type 2 (the fly's looming detector)
- **T4 / T5**: ON / OFF motion-detecting neurons (subtypes a–d prefer four directions)
- **Mi, Tm, TmY, L, C, CT1, Lawf, Am**: fly optic-lobe cell-type families (Medulla intrinsic, Transmedullary, Transmedullary Y, Lamina monopolar, Centrifugal, CT1 amacrine, Lamina wide-field, Amacrine)
- **R1–R8**: photoreceptors
- **FIB25 / FIB19**: Focused Ion Beam electron-microscopy connectome datasets of the fly optic lobe
- **Hub**: a highest-degree node (most connections)
