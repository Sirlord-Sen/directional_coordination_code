"""
simulations.py -- the two Figure-1 simulations.

(a) Phase-estimation accuracy: on frequency-modulated, BOLD-like signals with a known
    ground-truth phase, the complex-Gabor estimate has lower RMSE than the Hilbert estimate.
(b) Necessity of the full complex angle: two families of phase-coupled sinusoids differing
    only in lag sign (+60 vs -60 deg) are indistinguishable by a cosine-based measure
    (ordinary two-sample t-test) yet clearly separable by a circular test (Watson's U2).

Reproduces: Methods "Simulation studies" (Fig 1a, 1c).

Author: Sir-Lord Wiafe
"""
from __future__ import annotations
import numpy as np
from scipy.signal import butter, filtfilt
from scipy.stats import ttest_ind
from .cvps import gabor_phase, hilbert_phase


def _wrap(a):
    return np.angle(np.exp(1j * a))


# ----------------------------------------------------------- (a) phase estimation
def simulate_fm_bold(n_time=1000, tr=0.6, f_lo=0.03, f_hi=0.08, mod_hz=0.01, snr_db=5.0, seed=0):
    """A frequency-modulated carrier with BOLD-like spectrum, amplitude envelope and noise.
    Returns (signal, ground_truth_phase), each length n_time."""
    rng = np.random.default_rng(seed)
    t = np.arange(n_time) * tr
    inst_f = 0.5 * (f_lo + f_hi) + 0.5 * (f_hi - f_lo) * np.sin(2 * np.pi * mod_hz * t)  # wobble
    phase = 2 * np.pi * np.cumsum(inst_f) * tr                                            # integrate
    env = 1 + 0.3 * np.sin(2 * np.pi * 0.005 * t + rng.uniform(0, 2 * np.pi))
    clean = env * np.sin(phase)
    # BOLD-matched noise: band-passed Gaussian at the target SNR
    ny = 0.5 / tr
    b, a = butter(3, [0.01 / ny, min(0.15 / ny, 0.99)], btype="band")
    noise = filtfilt(b, a, rng.standard_normal(n_time))
    p_sig = np.mean(clean ** 2); p_noise = np.mean(noise ** 2)
    noise *= np.sqrt(p_sig / (p_noise * 10 ** (snr_db / 10)))
    return clean + noise, _wrap(phase)


def _circ_rmse(est, truth, trim=50):
    """Circular RMSE after removing a constant offset (phase estimates have arbitrary phase)."""
    e = _wrap(est - truth)[trim:-trim]
    e = _wrap(e - np.angle(np.mean(np.exp(1j * e))))        # remove mean offset
    return float(np.sqrt(np.mean(e ** 2)))


def phase_estimation_rmse(n_sims=100, n_time=1000, tr=0.6, f0=0.05, half_bw=0.02, seed=0):
    """Compare Gabor vs Hilbert phase RMSE across ``n_sims`` FM-BOLD signals.
    Returns dict with per-method RMSE arrays and a paired summary."""
    from scipy.stats import wilcoxon
    ny = 0.5 / tr
    b, a = butter(3, [max((f0 - 3 * half_bw) / ny, 1e-3), min((f0 + 3 * half_bw) / ny, 0.99)], btype="band")
    gab, hil = [], []
    for s in range(n_sims):
        sig, truth = simulate_fm_bold(n_time=n_time, tr=tr, seed=seed + s)
        gab.append(_circ_rmse(gabor_phase(sig[None, :], f0=f0, half_bw=half_bw, tr=tr)[0], truth))
        hil.append(_circ_rmse(hilbert_phase(filtfilt(b, a, sig)[None, :])[0], truth))
    gab, hil = np.array(gab), np.array(hil)
    p = wilcoxon(gab, hil).pvalue
    return dict(gabor_rmse=gab, hilbert_rmse=hil, gabor_mean=float(gab.mean()),
               hilbert_mean=float(hil.mean()), p=float(p))


# ----------------------------------------------------------- (b) full-angle necessity
def simulate_phase_coupled(offset_deg, n_pairs=200, n_time=1000, jitter_deg=15.0, seed=0):
    """Phase-coupled sinusoid pairs: signal 2 lags signal 1 by ``offset_deg`` (+ jitter).
    Returns the per-pair (stationary) phase difference in radians (length n_pairs)."""
    rng = np.random.default_rng(seed)
    off = np.deg2rad(offset_deg)
    jit = np.deg2rad(jitter_deg) * rng.standard_normal(n_pairs)
    return _wrap(off + jit)


def watson_u2_statistic(a1, a2):
    """Watson's two-sample U^2 statistic for two sets of angles (radians)."""
    a1 = np.mod(np.asarray(a1, float), 2 * np.pi); a2 = np.mod(np.asarray(a2, float), 2 * np.pi)
    n1, n2 = len(a1), len(a2); N = n1 + n2
    comb = np.concatenate([a1, a2]); src = np.concatenate([np.zeros(n1), np.ones(n2)])
    order = np.argsort(comb); src = src[order]
    c1 = np.cumsum(src == 0) / n1                           # ECDF of sample 1 along combined order
    c2 = np.cumsum(src == 1) / n2                           # ECDF of sample 2
    d = c1 - c2
    return float((n1 * n2 / N ** 2) * (np.sum(d ** 2) - np.sum(d) ** 2 / N))


def watson_two_sample_test(a1, a2, n_perm=2000, seed=0):
    """Watson's U^2 with a permutation p-value (label shuffling). Returns (U2, p)."""
    rng = np.random.default_rng(seed)
    obs = watson_u2_statistic(a1, a2)
    pool = np.concatenate([a1, a2]); n1 = len(a1)
    null = np.empty(n_perm)
    for k in range(n_perm):
        p = rng.permutation(len(pool))
        null[k] = watson_u2_statistic(pool[p[:n1]], pool[p[n1:]])
    return obs, float((1 + np.sum(null >= obs)) / (n_perm + 1))


def phase_geometry_test(seed=0):
    """+60 vs -60 deg coupled sinusoids: cosine two-sample t-test vs circular Watson U^2.
    The cosine measure collapses the two (cos(+60) == cos(-60)) and cannot separate them."""
    a = simulate_phase_coupled(+60, seed=seed)
    b = simulate_phase_coupled(-60, seed=seed + 1)
    t, p_cos = ttest_ind(np.cos(a), np.cos(b))             # cosine synchrony: direction-blind
    U2, p_circ = watson_two_sample_test(a, b)              # full angle: direction-preserving
    return dict(cos_t=float(t), cos_p=float(p_cos), watson_U2=U2, watson_p=p_circ)


def _demo():
    r = phase_estimation_rmse(n_sims=40)
    print("[sim a] phase RMSE  Gabor=%.3f  Hilbert=%.3f  (Wilcoxon p=%.1e)"
          % (r["gabor_mean"], r["hilbert_mean"], r["p"]))
    g = phase_geometry_test()
    print("[sim b] +60 vs -60:  cosine t-test p=%.2f (blind)   Watson U2 p=%.1e (separates)"
          % (g["cos_p"], g["watson_p"]))


if __name__ == "__main__":
    _demo()
