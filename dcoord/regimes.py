"""
regimes.py -- identification of recurring directional coordination regimes.

Each complex edge value is flattened to the real pair [CRP, SRP], one direction per pair
(the opposite orientation is its sign-reversed complement), giving a 2*n_pairs feature per
time point. These embeddings preserve circular phase geometry (Euclidean/city-block distance
is monotone in angular separation; the mean of embedded points is the circular mean), so
ordinary k-means (Euclidean) and k-medians (city-block) perform genuine angle clustering.
Regimes are the cluster centroids, mapped back to the complex domain.

Reproduces: Methods "Identifying recurring directional coordination regimes".

Author: Sir-Lord Wiafe
"""
from __future__ import annotations
import numpy as np
from sklearn.cluster import KMeans


def embed(crp, srp):
    """Concatenate per-pair [CRP | SRP] into the clustering feature matrix.

    crp, srp : (n_time, n_pairs)  ->  features (n_time, 2*n_pairs).
    """
    crp = np.asarray(crp, float); srp = np.asarray(srp, float)
    return np.concatenate([crp, srp], axis=1)


def kmeans_euclidean(features, K, n_init=20, max_iter=10000, seed=0):
    """Euclidean k-means. Returns (labels, centroids), centroids shape (K, 2*n_pairs)."""
    km = KMeans(n_clusters=K, n_init=n_init, max_iter=max_iter, random_state=seed).fit(features)
    return km.labels_, km.cluster_centers_


def kmedians_cityblock(features, K, n_init=20, max_iter=10000, seed=0):
    """City-block (Manhattan) k-medians -- the distance reported in the paper (more stable in
    high dimensions). Lloyd iterations with L1 assignment and coordinate-wise median update
    (20 inits, up to 10,000 iterations, matching the paper; iterations stop early at
    convergence). Returns (labels, centroids)."""
    X = np.asarray(features, float)
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(n_init):
        cent = X[rng.choice(len(X), K, replace=False)].copy()
        for _ in range(max_iter):
            d = np.abs(X[:, None, :] - cent[None, :, :]).sum(2)       # (n, K) L1 distance
            lab = d.argmin(1)
            new = np.array([np.median(X[lab == k], 0) if np.any(lab == k) else cent[k]
                            for k in range(K)])
            if np.allclose(new, cent):
                cent = new; break
            cent = new
        cost = np.abs(X - cent[lab]).sum()
        if best is None or cost < best[0]:
            best = (cost, lab, cent)
    return best[1], best[2]


def fit(features, K=3, metric="cityblock", **kw):
    """Cluster the embedded features into K regimes. metric in {'cityblock','euclidean'}."""
    if metric == "euclidean":
        return kmeans_euclidean(features, K, **kw)
    return kmedians_cityblock(features, K, **kw)


def assign(features, centroids, metric="cityblock"):
    """Assign each time point to its nearest regime centroid. Returns labels (n_time,)."""
    X = np.asarray(features, float); C = np.asarray(centroids, float)
    if metric == "euclidean":
        d = ((X[:, None, :] - C[None, :, :]) ** 2).sum(2)
    else:
        d = np.abs(X[:, None, :] - C[None, :, :]).sum(2)
    return d.argmin(1)


def centroid_to_complex(centroids, n_pairs):
    """Map real [CRP | SRP] centroids back to complex edge templates.

    centroids : (K, 2*n_pairs)  ->  complex (K, n_pairs) = CRP + i*SRP.
    """
    C = np.asarray(centroids, float)
    return C[:, :n_pairs] + 1j * C[:, n_pairs:]


def elbow_inertia(features, Ks=range(1, 11), metric="euclidean", n_init=20, seed=0):
    """Within-cluster sum of squares vs K -- the elbow criterion behind the choice of K=3
    (Supplementary Fig. 2a: k = 1..10, Euclidean WCSS, 20 initializations). Returns {K: cost}.
    Pass metric='cityblock' for the L1 within-cluster cost used in the robustness comparison."""
    out = {}
    for K in Ks:
        lab, cent = fit(features, K, metric=metric, n_init=n_init, seed=seed)
        if metric == "euclidean":
            out[K] = float(((features - cent[lab]) ** 2).sum())      # within-cluster sum of squares
        else:
            out[K] = float(np.abs(features - cent[lab]).sum())       # within-cluster L1 cost
    return out


def _demo():
    from . import synthetic
    feats, truth, npair = synthetic.cvps_features_with_regimes(n_time=600, n_regions=20, K=3, seed=2)
    lab, cent = fit(feats, K=3, metric="cityblock", n_init=10)
    Ccomplex = centroid_to_complex(cent, npair)
    # cluster agreement with ground truth (up to label permutation)
    from itertools import permutations
    acc = max(np.mean(np.vectorize({o: p for o, p in zip(range(3), perm)}.get)(lab) == truth)
              for perm in permutations(range(3)))
    print("[regimes] features", feats.shape, "-> %d regimes; complex centroids" % 3, Ccomplex.shape)
    print("[regimes] recovery of latent regimes: %.2f (1.0 = perfect)" % acc)
    print("[regimes] elbow cost by K:",
          {k: round(v, 1) for k, v in elbow_inertia(feats, range(2, 5), n_init=4).items()})


if __name__ == "__main__":
    _demo()
