"""
recoverability.py -- is the feedforward-vs-feedback state already contained in other
organizing principles?

For each competing construct we test how well the directional state can be decoded, moment
to moment, from that construct's features, with subject-grouped cross-validation and a
bootstrap-over-subjects confidence interval. Directional coordination's own lead-lag features
are the reference/upper bound; propagating-wave patterns, wave phase, the global/arousal
signal, and the principal-gradient projection are the competitors.

Reproduces: Methods "Testing whether directional coordination is reducible to other
organizing principles" (Fig 2h).

Author: Sir-Lord Wiafe
"""
from __future__ import annotations
import numpy as np
from scipy.signal import hilbert
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict, GroupKFold
from sklearn.metrics import balanced_accuracy_score


# ----------------------------------------------------------------- the decoder
def decode(features, y, groups, n_splits=5, n_boot=2000, seed=0):
    """Subject-grouped decoding of a binary label with a bootstrap-over-subjects CI.

    Parameters
    ----------
    features : (n_samples, n_features) z-scored internally.
    y        : (n_samples,) binary label (0 = feedforward, 1 = feedback).
    groups   : (n_samples,) subject id per sample (no subject spans train and test folds).

    Returns dict: accuracy (balanced), ci_low/ci_high (2.5/97.5 percentile of the bootstrap),
    boots (the bootstrap distribution). Chance = 0.50.
    """
    X = np.asarray(features, float)
    X = np.nan_to_num((X - X.mean(0)) / (X.std(0) + 1e-9))
    y = np.asarray(y).astype(int); groups = np.asarray(groups)
    uG = np.unique(groups)
    clf = LogisticRegression(max_iter=1000, class_weight="balanced")
    pred = cross_val_predict(clf, X, y, groups=groups,
                             cv=GroupKFold(min(n_splits, len(uG))), method="predict")
    acc = balanced_accuracy_score(y, pred)
    by = {g: np.where(groups == g)[0] for g in uG}
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.choice(uG, len(uG), replace=True)
        idx = np.concatenate([by[g] for g in pick])
        boots[b] = balanced_accuracy_score(y[idx], pred[idx]) if len(np.unique(y[idx])) > 1 else np.nan
    return dict(accuracy=float(acc), ci_low=float(np.nanpercentile(boots, 2.5)),
                ci_high=float(np.nanpercentile(boots, 97.5)), boots=boots)


# ----------------------------------------------------------------- feature builders
# Each takes what one construct needs and returns an (n_time, n_feat) matrix. Compute per
# subject, then stack across subjects with matching y and groups before calling decode().

def srp_features(srp):
    """(1) Directional coordination: the per-pair signed lead-lag itself (reference/upper bound)."""
    return np.asarray(srp, float)


def learn_wave_basis(analytic_concat, n_modes=6):
    """Complex-principal-component (traveling-wave) basis from concatenated analytic signals.
    analytic_concat: (n_regions, total_time) complex. Returns U: (n_regions, n_modes)."""
    A = np.asarray(analytic_concat)
    A = A - A.mean(1, keepdims=True)
    return np.linalg.svd(A, full_matrices=False)[0][:, :n_modes]


def wave_features(analytic, U):
    """(2) Propagating-wave patterns: real & imaginary mode coefficients. (n_time, 2*n_modes)."""
    A = np.asarray(analytic); A = A - A.mean(1, keepdims=True)
    coef = (U.conj().T @ A).T                               # (n_time, n_modes) complex
    return np.c_[coef.real, coef.imag]


def wave_phase_features(analytic, U):
    """(3) Propagating-wave phase: position in the dominant mode's cycle (cos/sin of theta, 2theta)."""
    A = np.asarray(analytic); A = A - A.mean(1, keepdims=True)
    th = np.angle((U[:, [0]].conj().T @ A).ravel())
    return np.c_[np.cos(th), np.sin(th), np.cos(2 * th), np.sin(2 * th)]


def arousal_features(X):
    """(4) Global/arousal signal: global mean, its temporal derivative, and its Hilbert phase."""
    X = np.asarray(X, float)
    gs = X.mean(0)
    gph = np.angle(hilbert(gs - gs.mean()))
    return np.c_[gs, np.r_[0, np.diff(gs)], np.cos(gph), np.sin(gph)]


def gradient_features(frames, gradient):
    """(5) Principal-gradient projection: each frame's projection onto the group gradient, and
    its temporal change. ``frames`` is (n_regions, n_time) BOLD activity (real; the real part is
    used if a complex analytic signal is passed)."""
    X = np.real(np.asarray(frames))
    proj = np.asarray(gradient, float) @ X                  # each frame's projection onto the gradient
    return np.c_[proj, np.gradient(proj)]


def _demo():
    # synthetic multi-subject set: the directional (srp) features carry the FF/FB label;
    # a "competitor" feature set is unrelated to it -> should decode at chance.
    rng = np.random.default_rng(0)
    n_sub, per = 40, 30
    Xs, Xc, Y, G = [], [], [], []
    for s in range(n_sub):
        y = rng.integers(0, 2, per)
        Xs.append(np.c_[y + 0.8 * rng.standard_normal(per), rng.standard_normal((per, 4))])  # informative
        Xc.append(rng.standard_normal((per, 5)))                                              # chance
        Y.append(y); G.append(np.full(per, s))
    Y = np.concatenate(Y); G = np.concatenate(G)
    d_dir = decode(np.vstack(Xs), Y, G, n_boot=500)
    d_cmp = decode(np.vstack(Xc), Y, G, n_boot=500)
    print("[recoverability] directional coordination : acc=%.3f  CI[%.3f, %.3f]"
          % (d_dir["accuracy"], d_dir["ci_low"], d_dir["ci_high"]))
    print("[recoverability] competing construct       : acc=%.3f  CI[%.3f, %.3f]  (chance = 0.50)"
          % (d_cmp["accuracy"], d_cmp["ci_low"], d_cmp["ci_high"]))


if __name__ == "__main__":
    _demo()
