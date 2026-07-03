"""
vascular_controls.py -- two controls arguing the directional structure is neural, not a
fixed hemodynamic transit delay.

Control 1 (state-dependence). A fixed delay is state-invariant: it predicts identical
direction in every regime and no within-scan reversals. We contrast the two most
directionally opposite regimes (feedforward vs feedback) and quantify (i) how similar the
coupling (CRP) vs the direction (SRP) pattern is between them, and (ii) the % of pairs that
reverse their lead-lag sign within a single scan.

Control 2 (frequency-scaling). A fixed conduction delay tau gives a phase offset 2*pi*f*tau:
directional strength should rise ~linearly with f, the implied delay should be constant, and
the directional pattern should be frequency-flat. We recompute the signed relative phase in
narrow sub-bands and derive strength, implied delay, and band-to-band pattern specificity.

Reproduces: Methods "Vascular and non-neural control analyses" (Fig 1d-e).

Author: Sir-Lord Wiafe
"""
from __future__ import annotations
import numpy as np
from .cvps import gabor_phase, pair_indices


# ----------------------------------------------------------------- Control 1
def control1_state_dependence(crp, srp, labels, regime_a, regime_b):
    """State-dependence of coupling vs direction between the two most directionally opposite
    regimes (feedforward vs feedback).

    Parameters
    ----------
    crp, srp : (n_time, n_pairs) per-pair time courses (from cvps.crp_srp).
    labels   : (n_time,) regime assignment.
    regime_a, regime_b : the two regimes to contrast (feedforward, feedback).

    Returns dict:
      crp_similarity : correlation across pairs of the regime-mean CRP patterns  (~1 if coupling preserved)
      srp_similarity : correlation across pairs of the regime-mean SRP patterns  (low if direction reorganizes)
      pct_reversal   : % of pairs whose mean SRP sign differs between the two regimes
    A fixed vascular delay predicts both similarities ~1 and pct_reversal ~0.

    Manuscript convention (how to reproduce the reported numbers): the two SIMILARITIES are
    GROUP-LEVEL statistics -- concatenate the per-pair time courses of ALL subjects (who share
    the same regime structure) along time, concatenate their labels, and call this function
    once so cA/cB/sA/sB are group regime-mean patterns (reported CRP r ~ 0.81-0.85, SRP r ~
    0.1-0.2). The percentage REVERSAL is a single-subject statistic -- call this per scan and
    average pct_reversal across subjects (reported ~42%). Do not average per-subject
    similarities: the correlation of group-pooled means is not the mean of per-subject
    correlations. :func:`dcoord.synthetic.cohort_cvps_with_regimes` provides a shared-structure
    cohort to demonstrate this.
    """
    crp = np.asarray(crp, float); srp = np.asarray(srp, float); labels = np.asarray(labels)
    ma = labels == regime_a; mb = labels == regime_b
    if ma.sum() < 2 or mb.sum() < 2:
        return dict(crp_similarity=np.nan, srp_similarity=np.nan, pct_reversal=np.nan)
    cA, cB = crp[ma].mean(0), crp[mb].mean(0)
    sA, sB = srp[ma].mean(0), srp[mb].mean(0)
    return dict(
        crp_similarity=float(np.corrcoef(cA, cB)[0, 1]),
        srp_similarity=float(np.corrcoef(sA, sB)[0, 1]),
        pct_reversal=float(np.mean(np.sign(sA) != np.sign(sB)) * 100.0),
    )


# ----------------------------------------------------------------- Control 2
def _band_mean_srp(X, tr, f0, half_bw):
    """Group-mean (time-averaged) signed relative phase per pair in one sub-band, edge-trimmed."""
    ph = gabor_phase(X, f0=f0, half_bw=half_bw, tr=tr)
    i, j = pair_indices(X.shape[0])
    sb = np.sin(ph[j] - ph[i])                              # (n_pairs, n_time)
    et = int(np.ceil(3 / (2 * np.pi * half_bw) / tr))       # trim Gabor filter edges
    et = min(et, sb.shape[1] // 3)
    return sb[:, et:sb.shape[1] - et].mean(1)               # (n_pairs,)


def control2_frequency_scaling(X, tr, bands=(0.02, 0.035, 0.05, 0.07, 0.10, 0.13),
                               half_bw=0.01, analysis_band=0.05):
    """Frequency-scaling of directionality for one subject.

    Returns dict of length-len(bands) arrays:
      strength    : mean_pairs |<sin dphi>|, normalized to the first (lowest) band
      delay       : implied delay  |arcsin(<sin dphi>)| / (2*pi*f)  averaged over pairs (seconds)
      specificity : correlation across pairs between each band's pattern and the analysis band's
    A fixed delay predicts strength ~ f, constant delay, flat specificity; a band-limited neural
    phase predicts flat strength, delay ~ 1/f, and specificity peaked in the analysis band.
    """
    bands = list(bands)
    V = np.array([_band_mean_srp(X, tr, f0, half_bw) for f0 in bands])   # (n_bands, n_pairs)
    strength = np.mean(np.abs(V), axis=1)
    strength = strength / strength[0]
    delay = np.array([np.mean(np.abs(np.arcsin(np.clip(V[bi], -1, 1)))) / (2 * np.pi * bands[bi])
                      for bi in range(len(bands))])
    ai = int(np.argmin(np.abs(np.array(bands) - analysis_band)))
    specificity = np.array([np.corrcoef(V[bi], V[ai])[0, 1] for bi in range(len(bands))])
    return dict(bands=np.array(bands), strength=strength, delay=delay, specificity=specificity)


def _demo():
    from . import synthetic
    # Control 1: a cohort that shares regime structure; contrast the two directional POLES
    # (feedforward = regime 0, feedback = regime K-1). Similarities are GROUP-level (pool all
    # subjects' time points); reversal is single-subject (averaged across subjects).
    K = 3
    cohort = synthetic.cohort_cvps_with_regimes(n_subjects=20, n_time=600, n_regions=30, K=K, seed=7)
    crp_all = np.vstack([c for c, s, l in cohort])
    srp_all = np.vstack([s for c, s, l in cohort])
    lab_all = np.concatenate([l for c, s, l in cohort])
    grp = control1_state_dependence(crp_all, srp_all, lab_all, regime_a=0, regime_b=K - 1)
    reversal = np.nanmean([control1_state_dependence(c, s, l, 0, K - 1)["pct_reversal"]
                           for c, s, l in cohort])
    print("[control1] group CRP similarity %.2f (coupling preserved) | group SRP similarity %.2f (direction reorganized)"
          % (grp["crp_similarity"], grp["srp_similarity"]))
    print("[control1] mean within-subject sign reversal: %.0f%%  (a fixed vascular delay predicts ~0%%)"
          % reversal)
    # Control 2 on a broadband directed BOLD series (single tone cannot separate phase from delay)
    X = synthetic.directed_broadband(n_regions=12, n_time=600, tr=2.0, phase_lead=0.3, seed=8)
    c2 = control2_frequency_scaling(X, tr=2.0)
    print("[control2] bands        :", np.round(c2["bands"], 3))
    print("[control2] strength(norm):", np.round(c2["strength"], 2), " (fixed delay would rise ~linearly with f)")
    print("[control2] implied delay :", np.round(c2["delay"], 2), " (fixed delay would be constant; neural ~1/f)")
    print("[control2] specificity  :", np.round(c2["specificity"], 2), " (neural: peaks in the analysis band)")


if __name__ == "__main__":
    _demo()
