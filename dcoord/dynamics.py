"""
dynamics.py -- Markov-chain characterization of coordination dynamics.

Given a per-time-point regime sequence, this computes every dynamical metric reported
in the paper: mean dwell time, fraction rate (occupancy), the transition-probability
matrix, and -- from that matrix -- the stationary distribution, spectral gap, mixing
time, and entropy rate.

Reproduces: Methods "Characterizing coordination dynamics using Markov chain properties".

Author: Sir-Lord Wiafe
"""
from __future__ import annotations
import numpy as np


def _runs(seq, k):
    """Lengths of consecutive runs of state ``k`` in ``seq``."""
    seq = np.asarray(seq)
    out, c = [], 0
    for v in seq:
        if v == k:
            c += 1
        elif c > 0:
            out.append(c); c = 0
    if c > 0:
        out.append(c)
    return out


def mean_dwell_time(seq, K, tr=1.0):
    """Average number of consecutive time points spent in each regime once entered.

    Returns array (K,). Multiply by TR (``tr``) for seconds; absent regimes -> NaN.
    """
    seq = np.asarray(seq)
    out = np.full(K, np.nan)
    for k in range(K):
        r = _runs(seq, k)
        if r:
            out[k] = np.mean(r) * tr
    return out


def fraction_rate(seq, K):
    """Occupancy: proportion of time points assigned to each regime. Returns (K,)."""
    seq = np.asarray(seq)
    return np.array([np.mean(seq == k) for k in range(K)])


def transition_matrix(seq, K):
    """Row-normalized first-order transition-probability matrix (K x K), self-transitions
    included. Row i = P(next = j | current = i); rows with no visits are NaN."""
    seq = np.asarray(seq)
    P = np.full((K, K), np.nan)
    for i in range(K):
        loc = np.where(seq[:-1] == i)[0]
        if len(loc):
            nxt = seq[loc + 1]
            P[i] = np.array([np.mean(nxt == j) for j in range(K)])
    return P


def stationary_distribution(P):
    """Long-run equilibrium distribution: the left eigenvector of P for eigenvalue 1,
    normalized to sum to 1. P: (K,K) row-stochastic."""
    P = np.asarray(P, float)
    vals, vecs = np.linalg.eig(P.T)
    idx = np.argmin(np.abs(vals - 1.0))                     # eigenvalue closest to 1
    pi = np.real(vecs[:, idx])
    pi = np.abs(pi)
    return pi / pi.sum()


def spectral_gap(P):
    """1 - |second-largest eigenvalue| of P. Larger => faster convergence to equilibrium."""
    P = np.asarray(P, float)
    ev = np.sort(np.abs(np.linalg.eigvals(P)))[::-1]        # descending modulus; ev[0] ~ 1
    return float(1.0 - ev[1])


def mixing_time(P, tol=0.01, max_steps=10000):
    """Smallest t such that, from any starting state, the state distribution is within
    total-variation distance ``tol`` of the stationary distribution:
        min t : max_x || delta_x P^t - pi ||_TV <= tol.
    """
    P = np.asarray(P, float)
    K = P.shape[0]
    pi = stationary_distribution(P)
    dist = np.eye(K)                                        # rows = point masses on each state
    for t in range(1, max_steps + 1):
        dist = dist @ P
        tv = 0.5 * np.abs(dist - pi[None, :]).sum(1).max()  # worst-case TV over start states
        if tv <= tol:
            return t
    return max_steps


def entropy_rate(P, as_percent=True):
    """Entropy rate H = -sum_i pi_i sum_j P_ij log2 P_ij (bits/step). Lower => more
    predictable/stereotyped dynamics. If ``as_percent``, express as % of the maximum
    log2(K) for a K-state chain (comparable across K)."""
    P = np.asarray(P, float)
    K = P.shape[0]
    pi = stationary_distribution(P)
    Pc = np.clip(P, 1e-12, 1.0)
    H = -np.sum(pi[:, None] * P * np.log2(Pc))
    if as_percent:
        return float(100.0 * H / np.log2(K))
    return float(H)


def all_metrics(seq, K, tr=1.0):
    """Convenience: every dynamical metric for one subject's regime sequence, as a dict."""
    P = transition_matrix(seq, K)
    Pf = np.nan_to_num(P, nan=0.0)
    rs = Pf.sum(1, keepdims=True); Pf = np.divide(Pf, rs, out=np.full_like(Pf, 1.0 / K), where=rs > 0)
    return dict(
        mean_dwell_time=mean_dwell_time(seq, K, tr),
        fraction_rate=fraction_rate(seq, K),
        transition_matrix=P,
        stationary=stationary_distribution(Pf),
        spectral_gap=spectral_gap(Pf),
        mixing_time=mixing_time(Pf),
        entropy_rate=entropy_rate(Pf),
    )


def _demo():
    from . import synthetic
    seq = synthetic.regime_sequence(n_time=800, K=3, dwell=15, seed=3)
    m = all_metrics(seq, K=3, tr=2.0)
    print("[dynamics] fraction rate     :", np.round(m["fraction_rate"], 3))
    print("[dynamics] mean dwell (s)    :", np.round(m["mean_dwell_time"], 2))
    print("[dynamics] stationary dist   :", np.round(m["stationary"], 3))
    print("[dynamics] spectral gap      : %.3f" % m["spectral_gap"])
    print("[dynamics] mixing time (steps): %d" % m["mixing_time"])
    print("[dynamics] entropy rate (%%max): %.1f" % m["entropy_rate"])


if __name__ == "__main__":
    _demo()
