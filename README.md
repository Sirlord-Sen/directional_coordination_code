# Directional Coordination Analysis Toolbox (`dcoord`)

Reference implementation of **every metric** reported in:

> Wiafe, Soleimani, Fu, Miller, Calhoun.
> *Large-scale brain dynamics are organized along a directional coordination axis of the cortical hierarchy.*

The toolbox is deliberately **data-agnostic**. Every function operates on plain NumPy arrays
(region-by-time matrices, label sequences, group tables) — never on files or on a specific
dataset. Each module ships a `_demo()` that runs the analysis end to end on synthetic data
from [`dcoord/synthetic.py`](dcoord/synthetic.py), so you can (a) verify the whole pipeline on
your machine with no data, and (b) see the exact array shape each function expects before
substituting your own data.

Author: **Sir-Lord Wiafe**

---

## Install

```bash
cd directional_coordination_code
python3 -m pip install -r requirements.txt
```

Core dependencies: `numpy`, `scipy`, `scikit-learn`, `statsmodels`, `matplotlib`.

Two analyses have **optional** dependencies that reproduce the exact manuscript pipeline; when
they are absent, `dcoord` transparently falls back to a self-contained implementation that
gives essentially the same result:

| Optional package | Used by | Falls back to |
|---|---|---|
| `brainspace` | `hierarchy_alignment` (diffusion-map gradient, Moran spectral randomization) | cosine-affinity spectral gradient + eigenbasis sign-flip surrogates |
| `enigmatoolbox` | loading the group HCP Glasser-360 FC matrix | your own group FC array, or `synthetic.group_fc` |

---

## Quickstart

Run any module's self-contained demo:

```bash
python3 -m dcoord.cvps
python3 -m dcoord.regimes
python3 -m dcoord.dhi
```

Run **every** demo at once:

```bash
python3 examples/run_all.py
```

Minimal end-to-end use with your own data:

```python
import numpy as np
from dcoord import cvps, regimes, dhi, synthetic

X = my_bold                              # (n_regions, n_time), one row per region/component
ph = cvps.gabor_phase(X, f0=0.05, half_bw=0.017, tr=my_tr)
crp, srp = cvps.crp_srp(ph)              # (n_time, n_pairs) coupling and signed lead-lag
feats = regimes.embed(crp, srp)          # [CRP | SRP]
model = regimes.fit(feats, K=3)          # k-means (K chosen by elbow in the paper)
labels = regimes.assign(feats, model)    # (n_time,) regime index

sensory, assoc = synthetic.system_labels(X.shape[0])   # replace with your atlas split
res = dhi.dhi(crp, srp, labels, sensory, assoc, regime=feedback_regime_index)
```

---

## Module → manuscript map

| Module | Reproduces | Figure |
|---|---|---|
| [`cvps`](dcoord/cvps.py) | Complex-valued phase synchrony: Gabor instantaneous phase, CRP = cos Δφ (coupling), SRP = sin(φⱼ−φᵢ) (signed lead-lag) | Fig 1a–c |
| [`regimes`](dcoord/regimes.py) | Regime embedding + k-means (Euclidean) / k-medians (cityblock) clustering, elbow selection | Fig 2 |
| [`dhi`](dcoord/dhi.py) | Directional Hierarchy Index, per-node net / Δ-weighted drivers, 50k-permutation test | Fig 2a–d |
| [`hierarchy_alignment`](dcoord/hierarchy_alignment.py) | Driver vs Margulies principal gradient (Spearman), feedback−feedforward reversal, Moran spectral-randomization null | Fig 2g |
| [`recoverability`](dcoord/recoverability.py) | Decode feedforward-vs-feedback from competing organizing principles (grouped CV, bootstrap-over-subjects CI) | Fig 2h |
| [`simulations`](dcoord/simulations.py) | Phase-estimation RMSE (Gabor vs Hilbert) + full-angle necessity (cosine t-test vs Watson U²) | Fig 1a,c |
| [`vascular_controls`](dcoord/vascular_controls.py) | Control 1 (state-dependence of CRP vs SRP, within-scan reversals) + Control 2 (frequency-scaling of directionality) | Fig 1d–e |
| [`task_contrast`](dcoord/task_contrast.py) | Within-subject regime-occupancy contrast (paired t-test, Cohen's dz) | Fig 3d |
| [`dynamics`](dcoord/dynamics.py) | Markov metrics: mean dwell time, fraction rate, transition matrix, stationary distribution, spectral gap, mixing time, entropy rate | Fig 4c |
| [`landscape`](dcoord/landscape.py) | Persistence landscape / basins of attraction (stability = stationary × self-transition) | Fig 4a–b |
| [`clinical_stats`](dcoord/clinical_stats.py) | Group / cognition / symptom GLMs (age, sex, site, motion covariates) + Benjamini-Hochberg FDR + bootstrap mediation | Fig 4d, Fig 5 |
| [`synthetic`](dcoord/synthetic.py) | Data generators used by every demo (BOLD, coupled BOLD, CVPS-with-regimes, group table, group FC) | — |

---

## Plugging in your own data — the data contracts

Everything is a NumPy array. Replace the synthetic generator with your own array of the same
shape and the pipeline is identical.

| What you provide | Shape / type | Replaces |
|---|---|---|
| Preprocessed region time courses | `(n_regions, n_time)` float | `synthetic.bold_timeseries` |
| Regime label sequence | `(n_time,)` int in `{0..K-1}` | `synthetic.regime_sequence` |
| CVPS embedding `[CRP\|SRP]` | `(n_time, 2·n_pairs)` float | `synthetic.cvps_features_with_regimes` |
| Sensory / association node indices | two int arrays | `synthetic.system_labels` |
| Subject-level metrics + covariates | dict of `(n_subjects,)` arrays | `synthetic.group_table` |
| Group functional connectivity | `(n_regions, n_regions)` float | `synthetic.group_fc` |
| Region centroids (for spatial null) | `(n_regions, 3)` float | — (pass your atlas MNI coords) |

Pairs are always taken as the **upper triangle**, one direction per pair, ordered by
`cvps.pair_indices(n_regions)` — use the same ordering for your SRP, drivers, and any per-pair
arrays so they stay aligned.

Default CVPS parameters match the paper: `f0 = 0.05 Hz`, `half_bw = 0.017 Hz`, kernel truncated
at ±3σ with unit energy. Change `tr` to your repetition time.

---

## Reproducibility notes

- Every stochastic routine takes a `seed` and uses `numpy.random.default_rng` — results are
  deterministic given the seed.
- Permutation / bootstrap / surrogate counts are exposed as arguments; the demos use reduced
  counts for speed. For publication-grade values use the manuscript settings (DHI permutations
  50,000; mediation bootstrap 10,000; Moran surrogates 1,000).
- The demos use synthetic data with effects deliberately built in, so the printed numbers
  illustrate the *direction* of each result, not the manuscript's exact effect sizes.
