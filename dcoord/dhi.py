"""
dhi.py -- Directional Hierarchy Index (DHI) and per-node directional drivers.

For each regime we score every edge by how distinctively directed it is relative to the
other regimes (circular phase difference to the other centroids, weighted by the minimum
reliable magnitude), then aggregate signed contributions per node into a directional
driver (net lead-lag). The DHI is the association-minus-sensory difference of these drivers:
positive = association-leading (feedback / top-down), negative = sensory-leading
(feedforward / bottom-up), ~0 = balanced. Significance is a system-label permutation test.

Reproduces: Methods "Quantifying hierarchical directional flow within coordination regimes".

Author: Sir-Lord Wiafe
"""
from __future__ import annotations
import numpy as np


def complex_matrix(vec, n_regions):
    """Reconstruct the Hermitian complex edge matrix (n_regions x n_regions) from a
    length-n_pairs complex vector on the upper triangle (i<j).  M[j,i] = conj(M[i,j])."""
    iu = np.triu_indices(n_regions, 1)
    M = np.zeros((n_regions, n_regions), complex)
    M[iu] = np.asarray(vec)
    M = M + M.conj().T
    np.fill_diagonal(M, 1.0)
    return M


def regime_driver(complex_centroids, n_regions, k, delta_weighted=True):
    """Per-node directional driver for regime ``k``.

    Parameters
    ----------
    complex_centroids : (K, n_pairs) complex regime templates (from regimes.centroid_to_complex)
    n_regions         : number of nodes
    k                 : target regime index
    delta_weighted    : if True (default, as in the paper) down-weight edges whose relative
                        phase is shared with the other regimes, isolating regime-specific
                        directional structure; if False, the raw net lead-lag (sum of sin).

    Returns node driver (n_regions,); driver_i > 0 => node i tends to lead within the regime.
    """
    K = len(complex_centroids)
    Ct = complex_matrix(complex_centroids[k], n_regions)
    if not delta_weighted:
        # raw net lead-lag: antisymmetric imaginary part summed over partners.
        # SRP = Im(M[i,j]) = sin(phi_j - phi_i) for i<j, so a *leading* node i (phi_i larger)
        # has negative Im; negate so driver_i > 0 means node i leads (paper's convention).
        return -np.imag(Ct).sum(1)
    others = [complex_matrix(complex_centroids[j], n_regions) for j in range(K) if j != k]
    mu = np.angle(Ct)
    # delta = minimum circular difference between this regime's phase and the others'
    delta = np.min([np.abs(np.angle(np.exp(1j * (mu - np.angle(Co))))) for Co in others], axis=0)
    Rmin = np.min([np.abs(Ct)] + [np.abs(Co) for Co in others], axis=0)  # reliability = min magnitude across all regimes
    W = -delta * Rmin * np.sign(np.sin(mu))                # signed net lead-lag (driver_i>0 => node i leads)
    np.fill_diagonal(W, 0.0)
    return W.sum(1)


def dhi(driver, sensory_idx, association_idx):
    """DHI = mean driver over association nodes - mean driver over sensory nodes."""
    driver = np.asarray(driver, float)
    return float(np.mean(driver[association_idx]) - np.mean(driver[sensory_idx]))


def dhi_permutation_test(driver, sensory_idx, association_idx, n_perm=50000, seed=0):
    """Two-sided significance of the DHI against random sensory/association label swaps.

    Only the pooled sensory+association nodes are permuted (subcortical/cerebellar nodes,
    excluded from both poles, are never relabeled). Returns (observed_dhi, p_value).
    """
    driver = np.asarray(driver, float)
    obs = dhi(driver, sensory_idx, association_idx)
    pool = np.concatenate([np.asarray(sensory_idx), np.asarray(association_idx)])
    n_s = len(sensory_idx)
    rng = np.random.default_rng(seed)
    null = np.empty(n_perm)
    d_pool = driver[pool]
    for p in range(n_perm):
        perm = rng.permutation(len(pool))
        s = d_pool[perm[:n_s]]; a = d_pool[perm[n_s:]]
        null[p] = a.mean() - s.mean()
    p = (1 + np.sum(np.abs(null) >= abs(obs))) / (n_perm + 1)
    return obs, float(p)


def _demo():
    from . import synthetic, regimes
    feats, truth, npair = synthetic.cvps_features_with_regimes(n_time=600, n_regions=53, K=3, seed=2)
    lab, cent = regimes.fit(feats, K=3, metric="cityblock", n_init=8)
    C = regimes.centroid_to_complex(cent, npair)
    sen, ass = synthetic.system_labels(53)
    rows = [dhi_permutation_test(regime_driver(C, 53, k, delta_weighted=True), sen, ass, n_perm=5000)
            for k in range(3)]                                     # 5k for a fast demo; paper uses 50k
    names = ["feedforward", "integrative", "feedback"]            # sorted by DHI: sensory-leads -> association-leads
    print("[dhi] regime        DHI       p     (+ = association leads/feedback, - = sensory leads/feedforward)")
    for name, (d, p) in zip(names, sorted(rows)):
        print("[dhi] %-12s %+7.3f  %.4f" % (name, d, p))


if __name__ == "__main__":
    _demo()
