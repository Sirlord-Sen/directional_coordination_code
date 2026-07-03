"""
cvps.py -- Complex-Valued Phase Synchrony (CVPS).

The measurement engine of the paper. Instantaneous phase is estimated with a
time/frequency-localized complex Gabor wavelet (sharper than a Hilbert band-pass for
the non-stationary BOLD spectrum), and interregional coordination is summarized per
pair and time point as the *cosine* (CRP; undirected coupling, what FNC/dFNC keep) and
the *sine* (SRP; the signed lead-lag that CVPS preserves) of the relative phase.

Reproduces: Methods "Complex-valued phase synchrony for directional coordination".

Author: Sir-Lord Wiafe
"""
from __future__ import annotations
import numpy as np
from scipy.signal import fftconvolve, hilbert


def gabor_kernel(f0, half_bw, tr):
    """Unit-energy complex Gabor wavelet sampled on the TR grid, truncated at +/-3 sigma.

    Parameters
    ----------
    f0       : center frequency (Hz)
    half_bw  : Gaussian half-bandwidth (Hz); sets sigma = 1 / (2*pi*half_bw)
    tr       : repetition time (s)
    """
    sigma = 1.0 / (2 * np.pi * half_bw)                      # temporal SD of the Gaussian envelope
    t = np.arange(-3 * sigma, 3 * sigma + tr / 2, tr)        # 3-sigma support on the TR grid
    g = np.exp(1j * 2 * np.pi * f0 * t) * np.exp(-t ** 2 / (2 * sigma ** 2))
    g /= np.sqrt(np.sum(np.abs(g) ** 2))                     # unit energy -> avoids edge/amplitude bias
    return g


def analytic_signal(X, f0=0.05, half_bw=0.017, tr=2.0):
    """Complex analytic signal per region via Gabor convolution.  X: (n_regions, n_time)."""
    g = gabor_kernel(f0, half_bw, tr)
    return fftconvolve(np.asarray(X, float), g[None, :], mode="same", axes=1)


def gabor_phase(X, f0=0.05, half_bw=0.017, tr=2.0):
    """Instantaneous phase (radians) per region, Gabor-wavelet estimate. (n_regions, n_time)."""
    return np.angle(analytic_signal(X, f0, half_bw, tr))


def hilbert_phase(X):
    """Instantaneous phase via the Hilbert transform of an (already band-passed) signal.
    Provided only for the Gabor-vs-Hilbert comparison of Fig 1c. (n_regions, n_time)."""
    return np.angle(hilbert(np.asarray(X, float), axis=1))


def pair_indices(n_regions):
    """Upper-triangle pair indices (i<j). Returns (i_array, j_array), length n_regions*(n_regions-1)/2."""
    return np.triu_indices(n_regions, 1)


def crp_srp(phase):
    """Per-pair CRP and SRP time courses from a phase matrix.

    Parameters
    ----------
    phase : (n_regions, n_time) instantaneous phase.

    Returns
    -------
    crp : (n_time, n_pairs)  cosine of relative phase  = cos(phi_i - phi_j)   [undirected coupling]
    srp : (n_time, n_pairs)  sine   of relative phase  = sin(phi_j - phi_i)   [signed lead-lag]

    The SRP sign convention (phi_j - phi_i, i<j) is the one used to define the regime
    centroids throughout the toolbox; keep it consistent when supplying your own data.
    """
    phase = np.asarray(phase, float)
    i, j = pair_indices(phase.shape[0])
    crp = np.cos(phase[i] - phase[j]).T                     # (n_time, n_pairs)
    srp = np.sin(phase[j] - phase[i]).T                     # (n_time, n_pairs)
    return crp, srp


def cvps(X, f0=0.05, half_bw=0.017, tr=2.0):
    """Convenience: raw region x time -> (crp, srp) per-pair time courses.

    Returns crp, srp each (n_time, n_pairs). This is the input to :func:`dcoord.regimes.embed`.
    """
    ph = gabor_phase(X, f0, half_bw, tr)
    return crp_srp(ph)


def _demo():
    from . import synthetic
    X = synthetic.coupled_bold(n_regions=10, n_time=400, tr=2.0, lead_lag=0.4, seed=1)
    crp, srp = cvps(X, f0=0.05, half_bw=0.017, tr=2.0)
    # By construction region i leads i+1, so the mean SRP over pairs should be systematically
    # signed rather than zero -- CVPS recovers a directed lead-lag that a magnitude-only
    # (CRP) measure would discard.
    print("[cvps] crp shape", crp.shape, "srp shape", srp.shape)
    print("[cvps] mean |CRP| = %.3f (coupling strength)" % np.mean(np.abs(crp)))
    print("[cvps] mean  SRP  = %+.3f (net directed lead-lag; ~0 would mean no direction)"
          % np.mean(srp))


if __name__ == "__main__":
    _demo()
