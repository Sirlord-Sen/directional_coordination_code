"""
hierarchy_alignment.py -- alignment of directional drivers with an externally defined
cortical hierarchy (the Margulies principal gradient).

We ask whether each region's net directional driver within a regime is predicted by its
position on an *independent* hierarchy, and whether that relationship reverses between the
feedforward and feedback regimes. Because the gradient is built from a different cohort's
undirected connectivity (blind to our lead-lag and grouping), any correspondence is
non-circular. Significance is assessed against a spatial-autocorrelation-preserving null
(Moran spectral randomization), since regions are not independent.

Reproduces: Methods "Testing alignment with an externally defined cortical hierarchy" (Fig 2g).

Optional dependencies (installed -> exact manuscript pipeline; absent -> self-contained fallback):
  * brainspace       : diffusion-map gradient + Moran spectral randomization
  * enigmatoolbox    : group HCP Glasser-360 functional connectivity (load_fc('glasser_360'))

Author: Sir-Lord Wiafe
"""
from __future__ import annotations
import numpy as np
from scipy.stats import spearmanr, mannwhitneyu


# --------------------------------------------------------------- principal gradient
def principal_gradient(fc, kernel="normalized_angle", n_components=5, seed=0):
    """Principal functional-connectivity gradient from a group FC matrix.

    Uses BrainSpace diffusion-map embedding when available (the manuscript pipeline);
    otherwise a self-contained cosine-affinity spectral embedding that gives an essentially
    identical first gradient. Returns a length-n_regions vector (sign is arbitrary; orient
    it with :func:`orient_gradient`)."""
    fc = np.asarray(fc, float)
    try:
        from brainspace.gradient import GradientMaps
        gm = GradientMaps(n_components=n_components, approach="dm", kernel=kernel,
                          random_state=seed).fit(fc)
        return gm.gradients_[:, 0]
    except Exception:
        # fallback: threshold top 10% per row, cosine-similarity affinity, leading eigenvector
        F = fc.copy(); np.fill_diagonal(F, 0)
        thr = np.percentile(F, 90, axis=1, keepdims=True)
        F = np.where(F >= thr, F, 0.0)
        n = np.linalg.norm(F, axis=1, keepdims=True)
        A = (F @ F.T) / (n * n.T + 1e-12)                   # cosine affinity
        A = A - A.mean(1, keepdims=True)
        return np.linalg.eigh(A)[1][:, -1]


def orient_gradient(gradient, sensory_idx, association_idx):
    """Flip the gradient so sensory regions occupy the low end, association the high end."""
    gradient = np.asarray(gradient, float)
    if np.nanmean(gradient[association_idx]) < np.nanmean(gradient[sensory_idx]):
        gradient = -gradient
    return gradient


# --------------------------------------------------------------- Moran spectral null
def _weight_matrix(coords):
    """Inverse inter-region Euclidean-distance spatial weight matrix (zero diagonal)."""
    C = np.asarray(coords, float)
    D = np.linalg.norm(C[:, None, :] - C[None, :, :], axis=2)
    W = 1.0 / (D + np.eye(len(C)))
    np.fill_diagonal(W, 0.0)
    return W


def moran_surrogates(x, coords, n_rep=1000, seed=0):
    """Spatial-autocorrelation-preserving surrogate maps (Moran spectral randomization).

    BrainSpace's MoranRandomization when available (the manuscript pipeline); otherwise a
    self-contained sign-flip randomization in the eigenbasis of the spatial weight matrix,
    which preserves the Moran spectrum (spatial-autocorrelation structure). Returns
    (n_rep, n_regions)."""
    x = np.asarray(x, float); W = _weight_matrix(coords)
    try:
        from brainspace.null_models import MoranRandomization
        msr = MoranRandomization(n_rep=n_rep, tol=1e-6, random_state=seed, procedure="singleton").fit(W)
        return msr.randomize(x)
    except Exception:
        rng = np.random.default_rng(seed)
        vals, V = np.linalg.eigh((W + W.T) / 2)             # symmetric eigenbasis
        c = V.T @ (x - x.mean())                            # spectral coefficients
        out = np.empty((n_rep, len(x)))
        for r in range(n_rep):
            s = rng.choice([-1.0, 1.0], size=len(x))        # randomize signs -> same |spectrum|
            out[r] = x.mean() + V @ (s * c)
        return out


def spearman_msr(x, y, coords, n_rep=1000, seed=0):
    """Spearman correlation of x vs y with a two-sided Moran-spectral-randomization p-value.
    Surrogates are generated for x; p = proportion of |surrogate rho| >= |observed rho|."""
    x = np.asarray(x, float); y = np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    xi, yi, ci = x[m], y[m], np.asarray(coords)[m]
    rho = spearmanr(xi, yi)[0]
    surr = moran_surrogates(xi, ci, n_rep=n_rep, seed=seed)
    null = np.array([spearmanr(surr[r], yi)[0] for r in range(n_rep)])
    p = (1 + np.sum(np.abs(null) >= abs(rho))) / (n_rep + 1)
    return float(rho), float(p), null


def align_regimes(drivers, gradient, coords, regime_order=("feedforward", "integrative", "feedback"),
                  n_rep=1000, seed=0):
    """Per-regime driver-vs-gradient alignment + the feedback-minus-feedforward reversal.

    Parameters
    ----------
    drivers  : (K, n_regions) per-region net driver for each regime, ordered as ``regime_order``.
    gradient : (n_regions,) oriented external hierarchy (sensory low -> association high).
    coords   : (n_regions, 3) region centroids for the spatial null.

    Returns dict: per-regime (rho, p_msr) keyed by name, plus 'reversal' = Spearman between the
    gradient and the per-region (feedback - feedforward) driver difference.
    """
    drivers = np.asarray(drivers, float)
    out = {}
    for k, name in enumerate(regime_order):
        rho, p, _ = spearman_msr(drivers[k], gradient, coords, n_rep=n_rep, seed=seed)
        out[name] = dict(rho=rho, p=p)
    ff = regime_order.index("feedforward"); fb = regime_order.index("feedback")
    diff = drivers[fb] - drivers[ff]
    r, p, _ = spearman_msr(diff, gradient, coords, n_rep=n_rep, seed=seed)
    out["reversal"] = dict(rho=r, p=p)
    return out


# --------------------------------------------------------------- cytoarchitectonic check
def cyto_dichotomy(driver, sensory_idx, association_idx):
    """Convergent non-connectivity check: association-minus-sensory driver difference and a
    Mann-Whitney U p-value, for one regime (using an external cytoarchitectonic class split)."""
    driver = np.asarray(driver, float)
    s = driver[sensory_idx]; a = driver[association_idx]
    s = s[np.isfinite(s)]; a = a[np.isfinite(a)]
    return dict(assoc_minus_sensory=float(a.mean() - s.mean()),
                p=float(mannwhitneyu(a, s).pvalue))


def _demo():
    from . import synthetic
    fc, hier_pos = synthetic.group_fc(n_regions=200, seed=0)
    grad = orient_gradient(principal_gradient(fc), sensory_idx=np.arange(0, 60),
                           association_idx=np.arange(140, 200))
    coords = np.c_[hier_pos, np.zeros(200), np.zeros(200)]         # 1-D layout for the demo
    # synthetic drivers: feedforward tracks -gradient, feedback +gradient, integrative flat
    z = lambda v: (v - v.mean()) / v.std()
    rng = np.random.default_rng(1)
    ff = -z(grad) + 0.6 * rng.standard_normal(200)
    fb = +z(grad) + 0.6 * rng.standard_normal(200)
    it = 0.05 * z(grad) + 0.6 * rng.standard_normal(200)
    res = align_regimes(np.array([ff, it, fb]), grad, coords, n_rep=500)
    for name in ("feedforward", "integrative", "feedback", "reversal"):
        print("[hierarchy] %-12s rho=%+.2f  p_msr=%.4f" % (name, res[name]["rho"], res[name]["p"]))


if __name__ == "__main__":
    _demo()
