"""
synthetic.py -- synthetic data generators for the Directional Coordination toolbox.

Nothing here is tied to a real dataset. Every generator returns plain NumPy arrays
with the same shapes the analysis functions expect, so the ``_demo()`` in each module
runs on your machine with no data, and you can see exactly what to substitute:

    real BOLD              -> (n_regions, n_time) array, one row per region/component
    real regime sequence   -> (n_time,) integer array in {0, ..., K-1}
    real group table        -> columns: metric(s) + 'group' + covariates

Author: Sir-Lord Wiafe
"""
from __future__ import annotations
import numpy as np
from scipy.signal import butter, filtfilt, hilbert


def bold_timeseries(n_regions=53, n_time=300, tr=2.0, seed=0):
    """BOLD-like region x time matrix: band-limited (0.01-0.1 Hz), z-scored.

    Substitute your own preprocessed region/component time courses of shape
    (n_regions, n_time). Rows are regions (e.g. the 53 NeuroMark ICNs), columns time.
    """
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n_regions, n_time))
    ny = 0.5 / tr
    hi = min(0.1 / ny, 0.99)
    b, a = butter(3, [max(0.01 / ny, 1e-3), hi], btype="band")
    x = filtfilt(b, a, x, axis=1)
    x = (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-12)
    return x


def coupled_bold(n_regions=12, n_time=400, tr=2.0, lead_lag=0.4, seed=0):
    """BOLD-like series with a *directed* lead-lag: region i leads region i+1 by
    ``lead_lag`` radians of the dominant rhythm. Useful for demonstrating that CVPS
    recovers a known signed lead-lag. Returns (n_regions, n_time)."""
    rng = np.random.default_rng(seed)
    t = np.arange(n_time) * tr
    f0 = 0.05
    base = np.sin(2 * np.pi * f0 * t)
    X = np.empty((n_regions, n_time))
    for r in range(n_regions):
        phase_shift = r * lead_lag
        X[r] = np.sin(2 * np.pi * f0 * t - phase_shift) + 0.5 * rng.standard_normal(n_time)
    X = (X - X.mean(1, keepdims=True)) / (X.std(1, keepdims=True) + 1e-12)
    return X


def directed_broadband(n_regions=12, n_time=600, tr=2.0, phase_lead=0.3, seed=8):
    """Broadband (0.01-0.1 Hz) BOLD-like series with a *frequency-flat* directed phase lead:
    region 0 leads region r by a constant phase ``r * phase_lead`` (region r lags), at every
    frequency.

    This is the genuine band-limited neural ground truth for vascular Control 2 (flat
    directional strength, implied delay ~1/f, band-specific pattern) -- unlike a single-tone
    signal, which cannot distinguish a fixed phase from a fixed conduction delay. Returns
    (n_regions, n_time)."""
    rng = np.random.default_rng(seed)
    ny = 0.5 / tr
    b, a = butter(3, [max(0.01 / ny, 1e-3), min(0.1 / ny, 0.99)], btype="band")
    base = filtfilt(b, a, rng.standard_normal(n_time))
    z = hilbert(base)                                          # analytic broadband base
    X = np.empty((n_regions, n_time))
    for r in range(n_regions):
        X[r] = np.real(z * np.exp(-1j * r * phase_lead)) + 0.5 * rng.standard_normal(n_time)
    X = (X - X.mean(1, keepdims=True)) / (X.std(1, keepdims=True) + 1e-12)
    return X


def n_pairs(n_regions):
    """Number of unique region pairs (upper triangle)."""
    return n_regions * (n_regions - 1) // 2


def regime_centroids(n_regions=53, K=3, seed=0):
    """The K latent regime templates in [CRP | SRP] space (shared across a cohort).

    Returns (cent, npair): cent is (K, 2*npair). Regime k = 0..K-1 carries a hierarchy flow
    running from feedforward (k=0, sensory leads) through integrative (flow 0) to feedback
    (k=K-1, association leads). Construction (so downstream analyses are exercised honestly,
    not by artifact):
      * one COUPLING template |C| is shared by all regimes, so cross-regime CRP is preserved
        (the vascular Control-1 coupling-preserved leg);
      * each regime carries a real sensory->association PHASE GRADIENT (sensory low,
        association high) scaled by its flow, so the DHI is genuinely label-driven
        (feedforward negative, feedback positive), not a node-index artifact;
      * plus a regime-specific directional RECONFIGURATION, so the SRP pattern reorganizes
        across regimes (Control-1 SRP similarity ~0) and the regimes are cleanly separable.
    """
    rng = np.random.default_rng(seed) if np.isscalar(seed) else seed
    npair = n_pairs(n_regions)
    i, j = np.triu_indices(n_regions, 1)
    sen, ass = system_labels(n_regions)
    pos = np.zeros(n_regions)
    pos[sen] = -1.0
    pos[ass] = +1.0
    pos = pos + 0.15 * rng.standard_normal(n_regions)          # within-pole jitter -> non-degenerate drivers
    flow = (np.arange(K) - (K - 1) / 2) / max((K - 1) / 2, 1)  # per-regime hierarchy flow, e.g. [-1,0,+1]
    coupling = 0.6 + 0.2 * rng.standard_normal(npair)          # ONE coupling template, shared by all regimes
    phase_scale = 0.7                                          # strength of the sensory<->association gradient
    cent = []
    for k in range(K):
        dphi = phase_scale * flow[k] * (pos[j] - pos[i])       # consistent per-pair sensory->association gradient
        srp_geom = coupling * np.sin(dphi)                     # label-consistent directional bias -> genuine DHI
        srp_state = 0.45 * rng.standard_normal(npair)          # regime-specific reconfiguration -> reorganized SRP
        crp = coupling * np.cos(dphi) + 0.05 * rng.standard_normal(npair)  # coupling preserved across regimes
        cent.append(np.concatenate([np.clip(crp, -1, 1), np.clip(srp_geom + srp_state, -1, 1)]))
    return np.array(cent), npair


def _dwell_labels(n_time, K, dwell, rng):
    """A first-order, sticky (dwell-structured) regime label sequence in {0..K-1}."""
    labels = np.empty(n_time, int)
    lab = rng.integers(K)
    for tpt in range(n_time):
        if rng.random() < 1.0 / dwell:
            lab = rng.integers(K)
        labels[tpt] = lab
    return labels


def cvps_features_with_regimes(n_time=600, n_regions=53, K=3, dwell=12, noise=0.6, seed=0):
    """Synthetic CVPS feature stream with K latent regimes and realistic dwell structure.

    Returns
    -------
    feats  : (n_time, 2 * n_pairs) array  -- [CRP | SRP] embedding (what regimes.embed produces)
    labels : (n_time,) ground-truth regime index in {0..K-1}  (0 = feedforward pole, K-1 = feedback)
    npair  : number of pairs

    Regime templates come from :func:`regime_centroids`; see its docstring for the design.
    """
    rng = np.random.default_rng(seed)
    cent, npair = regime_centroids(n_regions, K, rng)
    labels = _dwell_labels(n_time, K, dwell, rng)
    feats = cent[labels] + noise * rng.standard_normal((n_time, 2 * npair))
    return feats, labels, npair


def cohort_cvps_with_regimes(n_subjects=20, n_time=600, n_regions=30, K=3, dwell=12,
                             noise=0.6, seed=0):
    """A COHORT that shares one set of regime templates (as real subjects share group states).

    The centroid bank is drawn once and reused for every subject; each subject differs only
    by its dwell sequence and observation noise. Returns a list of ``n_subjects`` tuples
    ``(crp, srp, labels)`` with crp, srp of shape (n_time, n_pairs). This is what the paper's
    GROUP-LEVEL statistics (e.g. vascular Control-1 similarity) are computed over: pool the
    per-pair time courses across subjects who share the same regime structure.
    """
    rng = np.random.default_rng(seed)
    cent, npair = regime_centroids(n_regions, K, rng)          # shared across the cohort
    out = []
    for s in range(n_subjects):
        srng = np.random.default_rng(seed + 1 + s)
        labels = _dwell_labels(n_time, K, dwell, srng)
        feats = cent[labels] + noise * srng.standard_normal((n_time, 2 * npair))
        out.append((feats[:, :npair], feats[:, npair:], labels))
    return out


def system_labels(n_regions=53):
    """A sensory/association split for the DHI, mirroring the NeuroMark grouping
    (sensory = visual/sensorimotor/auditory; association = default/cognitive-control;
    subcortical & cerebellar excluded from both poles).

    Returns (sensory_idx, association_idx) as integer arrays of node indices.
    Adapt these two index lists to your own atlas.
    """
    # NeuroMark-1.0 order used in the paper: SC[0:5] AUD[5:7] SM[7:16] VIS[16:25]
    # CC[25:42] DM[42:49] CB[49:53]
    if n_regions == 53:
        sensory = list(range(16, 25)) + list(range(5, 7)) + list(range(7, 16))     # Vis + Aud + SM
        assoc = list(range(42, 49)) + list(range(25, 42))                           # DM + CC
    else:
        # generic fallback: first third sensory, last third association
        third = n_regions // 3
        sensory = list(range(0, third))
        assoc = list(range(n_regions - third, n_regions))
    return np.array(sensory), np.array(assoc)


def regime_sequence(n_time=600, K=3, dwell=15, seed=0):
    """A first-order, dwell-structured regime label sequence in {0..K-1}."""
    feats, labels, _ = cvps_features_with_regimes(n_time=n_time, n_regions=6, K=K, dwell=dwell, seed=seed)
    return labels


def group_table(n_subjects=120, seed=0):
    """Synthetic subject-level table for the clinical / mediation demos.

    Returns a dict of 1-D arrays (length n_subjects). Substitute your own per-subject
    metrics and covariates with the same keys. A weak group effect and a weak
    CPZ -> feedforward -> integrative mediation path are baked in so the demos are non-trivial.
    """
    rng = np.random.default_rng(seed)
    group = np.r_[np.zeros(n_subjects // 2), np.ones(n_subjects - n_subjects // 2)].astype(int)  # 0=HC 1=SZ
    age = rng.normal(38, 11, n_subjects)
    sex = rng.integers(1, 3, n_subjects)                     # 1/2 coding
    site = rng.integers(1, 5, n_subjects)                    # 4 sites
    motion = np.abs(rng.normal(0.2, 0.08, n_subjects))       # mean framewise displacement
    # dynamical metrics with a mild SZ effect
    fb_dwell = 8 + rng.normal(0, 2, n_subjects) - 1.2 * group
    int_dwell = 10 + rng.normal(0, 2, n_subjects) + 1.5 * group
    ff_dwell = 7 + rng.normal(0, 2, n_subjects)
    # CPZ -> ff_dwell(+) -> int metrics(-)   (only meaningful in SZ; NaN in HC)
    cpz = np.where(group == 1, np.abs(rng.normal(300, 200, n_subjects)), np.nan)
    ff_dwell = ff_dwell + np.nan_to_num(0.008 * (cpz - 300))  # path a: CPZ -> feedforward dwell (mediator)
    int_fr = 0.34 + rng.normal(0, 0.05, n_subjects) - 0.02 * (ff_dwell - 7)
    panss_pos = np.where(group == 1, rng.integers(7, 35, n_subjects), np.nan).astype(float)
    panss_neg = np.where(group == 1, rng.integers(7, 35, n_subjects), np.nan).astype(float)
    cognition = 0.5 * rng.standard_normal(n_subjects) - 0.6 * group + 0.05 * (fb_dwell - 8)
    return dict(group=group, age=age, sex=sex, site=site, motion=motion,
                feedback_mdt=fb_dwell, integrative_mdt=int_dwell, feedforward_mdt=ff_dwell,
                integrative_fr=int_fr, cpz=cpz, panss_pos=panss_pos, panss_neg=panss_neg,
                cognition=cognition)


def group_fc(n_regions=200, seed=0):
    """A group functional-connectivity matrix (n_regions x n_regions) with a smooth
    sensory->association gradient built in, for the hierarchy-alignment demo.
    Substitute an empirical group FC (e.g. the HCP Glasser-360 matrix)."""
    rng = np.random.default_rng(seed)
    pos = np.linspace(-1, 1, n_regions)                      # latent hierarchy position
    fc = np.exp(-0.5 * (pos[:, None] - pos[None, :]) ** 2 / 0.25 ** 2)
    fc = fc + 0.05 * rng.standard_normal((n_regions, n_regions))
    fc = (fc + fc.T) / 2
    np.fill_diagonal(fc, 1.0)
    return fc, pos
