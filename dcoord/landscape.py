"""
landscape.py -- persistence landscape of directional coordination dynamics.

A compact geometric picture of the three-regime system. Each regime's *stability* combines
how often it is visited (stationary probability) with how persistently it is held
(self-transition probability). Regimes are placed at the vertices of a 2-D simplex, an
isotropic Gaussian of amplitude proportional to stability is centred on each, and the summed
surface is inverted so that deeper basins mark more stable regimes.

Reproduces: Methods "Constructing a persistence landscape of directional coordination dynamics" (Fig 4a-b).

Author: Sir-Lord Wiafe
"""
from __future__ import annotations
import numpy as np
from .dynamics import stationary_distribution


def regime_stability(P):
    """Stability per regime = stationary probability x self-transition probability,
    normalized to sum to 1 (preserves relative structure). P: (K,K) row-stochastic."""
    P = np.asarray(P, float)
    pi = stationary_distribution(P)
    stab = pi * np.diag(P)
    return stab / (stab.sum() + 1e-12)


def simplex_vertices(K=3, radius=1.0):
    """Coordinates of K regimes on a regular simplex in 2-D (K=3 -> equilateral triangle)."""
    ang = np.linspace(0, 2 * np.pi, K, endpoint=False) + np.pi / 2
    return np.c_[radius * np.cos(ang), radius * np.sin(ang)]


def persistence_landscape(stability, grid_res=200, extent=1.8, sigma=0.55, ref_min=None):
    """Build the inverted persistence surface from per-regime stability.

    Parameters
    ----------
    stability : (K,) regime stabilities (from :func:`regime_stability`).
    grid_res  : samples per axis. extent: half-width of the square domain. sigma: kernel width.
    ref_min   : if given, subtract this common reference so basin depths are comparable across
                conditions (the paper scales both groups by the global minimum). If None, uses
                this surface's own minimum.

    Returns dict with 'X','Y','Z' (meshgrid + inverted surface), 'vertices', 'basin_depth'
    (surface value at each regime vertex; more negative = deeper/more stable).
    """
    stability = np.asarray(stability, float)
    K = len(stability)
    V = simplex_vertices(K)
    g = np.linspace(-extent, extent, grid_res)
    X, Y = np.meshgrid(g, g)
    Zpos = np.zeros_like(X)
    for k in range(K):
        Zpos += stability[k] * np.exp(-((X - V[k, 0]) ** 2 + (Y - V[k, 1]) ** 2) / (2 * sigma ** 2))
    ref = Zpos.min() if ref_min is None else ref_min
    Z = -(Zpos - ref)                                       # invert: deeper basin = more stable
    # depth at each vertex (nearest grid point)
    depth = []
    for k in range(K):
        ix = np.argmin(np.abs(g - V[k, 0])); iy = np.argmin(np.abs(g - V[k, 1]))
        depth.append(float(Z[iy, ix]))
    return dict(X=X, Y=Y, Z=Z, vertices=V, basin_depth=np.array(depth), Zpos_min=float(Zpos.min()))


def compare_conditions(P_list, **kw):
    """Persistence landscapes for several conditions on a *common* depth reference (global
    minimum across conditions), so basin-depth differences are directly comparable.
    P_list: list of transition matrices. Returns list of landscape dicts."""
    stabs = [regime_stability(P) for P in P_list]
    # global reference = min positive-surface value across conditions
    ref = min(persistence_landscape(s, **kw)["Zpos_min"] for s in stabs)
    return [persistence_landscape(s, ref_min=ref, **kw) for s in stabs]


def _demo():
    from . import synthetic, dynamics
    seq_hc = synthetic.regime_sequence(n_time=800, K=3, dwell=18, seed=1)
    seq_sz = synthetic.regime_sequence(n_time=800, K=3, dwell=10, seed=2)   # shallower dwell
    P_hc = np.nan_to_num(dynamics.transition_matrix(seq_hc, 3), nan=1 / 3)
    P_sz = np.nan_to_num(dynamics.transition_matrix(seq_sz, 3), nan=1 / 3)
    L_hc, L_sz = compare_conditions([P_hc, P_sz], grid_res=120)
    print("[landscape] stability HC:", np.round(regime_stability(P_hc), 3))
    print("[landscape] basin depth HC (more negative = deeper/more stable):",
          np.round(L_hc["basin_depth"], 3))
    print("[landscape] basin depth SZ:", np.round(L_sz["basin_depth"], 3))


if __name__ == "__main__":
    _demo()
