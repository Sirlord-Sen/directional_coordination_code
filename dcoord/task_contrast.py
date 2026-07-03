"""
task_contrast.py -- within-subject regime-occupancy contrast between two conditions.

Used for the task/anesthesia cohort: for each regime, compare a per-subject occupancy
metric (e.g. fraction rate or mean dwell time) between two conditions measured in the
same subjects (conscious vs unconscious; rest vs imagery) with a two-tailed paired
t-test, effect size reported as paired Cohen's dz.

Reproduces: Methods "Task and anesthesia cohort" (Fig 3d).

Author: Sir-Lord Wiafe
"""
from __future__ import annotations
import numpy as np
from scipy.stats import ttest_rel


def paired_contrast(cond_a, cond_b):
    """Two-tailed paired t-test + Cohen's dz for one regime metric across subjects.

    Parameters
    ----------
    cond_a, cond_b : (n_subjects,) the same metric under the two conditions, subject-aligned.

    Returns dict: mean_a, mean_b, t, p, dz (= mean(diff)/sd(diff)), n, n_a_gt_b.
    """
    a = np.asarray(cond_a, float); b = np.asarray(cond_b, float)
    m = np.isfinite(a) & np.isfinite(b)
    a, b = a[m], b[m]
    d = a - b
    t, p = ttest_rel(a, b)
    dz = d.mean() / (d.std(ddof=1) + 1e-12)
    return dict(mean_a=float(a.mean()), mean_b=float(b.mean()), t=float(t), p=float(p),
                dz=float(dz), n=int(len(a)), n_a_gt_b=int((a > b).sum()))


def occupancy_contrast(occ_a, occ_b):
    """Paired contrast for every regime at once.

    occ_a, occ_b : (n_subjects, K) per-subject occupancy (or dwell) under each condition.
    Returns a list of per-regime result dicts (length K).
    """
    occ_a = np.asarray(occ_a, float); occ_b = np.asarray(occ_b, float)
    return [paired_contrast(occ_a[:, k], occ_b[:, k]) for k in range(occ_a.shape[1])]


def _demo():
    rng = np.random.default_rng(0)
    n, K = 26, 3
    # synthetic occupancy: condition B shifts subjects toward regime 2 (a "feedback" pole),
    # sparing regime 0 -- the double-dissociation logic of the paper.
    base = rng.dirichlet(np.ones(K) * 3, size=n)
    occ_a = base.copy()
    shift = 0.05 + 0.03 * rng.standard_normal(n)            # per-subject shift (realistic variance)
    occ_b = base.copy(); occ_b[:, 2] += shift; occ_b[:, 1] -= shift
    occ_b = np.clip(occ_b, 1e-3, None)
    occ_b = occ_b / occ_b.sum(1, keepdims=True)
    names = ["feedforward", "integrative", "feedback"]
    print("[task_contrast] regime        A     B     dz     p      (n_A>B)")
    for k, r in enumerate(occupancy_contrast(occ_a, occ_b)):
        print("[task_contrast] %-12s %.2f  %.2f  %+.2f  %.4f  (%d/%d)"
              % (names[k], r["mean_a"], r["mean_b"], r["dz"], r["p"], r["n_a_gt_b"], r["n"]))


if __name__ == "__main__":
    _demo()
