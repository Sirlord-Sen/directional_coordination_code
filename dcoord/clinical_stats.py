"""
clinical_stats.py -- group, cognitive, and symptom associations + mediation analysis.

Generalized linear models relate coordination metrics to group (HC vs SZ), cognition
(CMINDS domains), and symptoms (PANSS), always adjusting for age, sex, scanning site, and
head motion; multiple comparisons use Benjamini-Hochberg FDR. Mediation analysis tests
whether chlorpromazine-dose effects on coordination are routed through a mediator regime,
with a bootstrap confidence interval on the indirect effect.

Reproduces: Methods "Statistical framework for clinical and cognitive association" and
"Mediation analysis of pharmacological effects on coordination dynamics" (Fig 4d, Fig 5).

Author: Sir-Lord Wiafe
"""
from __future__ import annotations
import numpy as np
import statsmodels.api as sm


# ----------------------------------------------------------------- helpers
def _z(v):
    v = np.asarray(v, float)
    return (v - np.nanmean(v)) / (np.nanstd(v) + 1e-12)


def _design(predictor, covariates, categorical, zscore_predictor=True):
    """Build a design matrix: intercept + (z-scored) predictor + covariates (continuous z-scored,
    categorical dummy-coded, first level dropped). Returns (design, predictor_column_index, mask)."""
    n = len(predictor)
    cols = {"_predictor": _z(predictor) if zscore_predictor else np.asarray(predictor, float)}
    valid = np.ones(n, bool)                                # rows with a missing categorical are dropped
    for k, v in (covariates or {}).items():
        v = np.asarray(v)
        if k in categorical:
            nan_k = _isnan(v)
            valid &= ~nan_k
            levels = [u for u in np.unique(v[~nan_k])][1:]     # drop first level
            for lev in levels:
                cols[f"{k}={lev}"] = (v == lev).astype(float)
        else:
            cols[k] = _z(v)
    X = np.column_stack([cols[k] for k in cols])
    names = list(cols)
    mask = valid & np.all(np.isfinite(X), axis=1)
    X = sm.add_constant(X[mask], has_constant="add")
    return X, names.index("_predictor") + 1, mask          # +1 for the added constant


def _isnan(v):
    v = np.asarray(v)
    try:
        return np.isnan(v.astype(float))
    except Exception:
        return np.zeros(len(v), bool)


_FAMILIES = {"gaussian": sm.families.Gaussian, "poisson": sm.families.Poisson,
             "negativebinomial": sm.families.NegativeBinomial}


def association(outcome, predictor, covariates=None, categorical=("sex", "site"),
                family="gaussian"):
    """Association between ``predictor`` and ``outcome`` adjusting for covariates.

    Returns dict: beta (predictor coefficient), p, n. Use family='gaussian' for continuous
    metrics/dose, 'poisson' or 'negativebinomial' for count-like PANSS scores. Rows with any
    missing value are dropped.
    """
    outcome = np.asarray(outcome, float)
    X, pj, mask = _design(predictor, covariates, categorical)
    mask = mask & np.isfinite(outcome)
    X, pj2, m2 = _design(np.asarray(predictor)[mask], {k: np.asarray(v)[mask] for k, v in (covariates or {}).items()},
                         categorical)
    y = outcome[mask]
    fam = _FAMILIES.get(family, sm.families.Gaussian)()
    res = sm.GLM(y, X.astype(float), family=fam).fit()
    return dict(beta=float(res.params[pj2]), p=float(res.pvalues[pj2]), n=int(len(y)))


def benjamini_hochberg(pvals):
    """Benjamini-Hochberg FDR-adjusted q-values. Input/returns array of same length."""
    p = np.asarray(pvals, float); n = len(p)
    order = np.argsort(p)
    q = np.empty(n)
    prev = 1.0
    for rank, idx in enumerate(order[::-1]):
        i = n - rank                                        # rank from largest
        prev = min(prev, p[idx] * n / i)
        q[idx] = prev
    return q


# ----------------------------------------------------------------- mediation
def mediation(x, m, y, covariates=None, categorical=("sex", "site"), n_boot=10000, seed=0):
    """Simple-mediation test  x -> m -> y  with bootstrap CI on the indirect effect.

    All continuous inputs are z-scored. path a = effect of x on m; path b = effect of m on y
    adjusting for x; indirect = a*b; direct = effect of x on y adjusting for m. Returns dict
    with a, b, indirect, direct, ci_low, ci_high, p_boot. p_boot is a two-sided bootstrap
    p-value for the indirect effect.
    """
    x = _z(x); m = _z(m); y = _z(y)
    cov = {k: np.asarray(v) for k, v in (covariates or {}).items()}
    # complete-case rows
    stack = [x, m, y] + [np.asarray(v, float) if k not in categorical else np.zeros(len(x))
                         for k, v in cov.items()]
    mask = np.all([np.isfinite(s) for s in stack], axis=0)
    for k, v in cov.items():
        if k in categorical:
            mask = mask & ~_isnan(v)
    x, m, y = x[mask], m[mask], y[mask]
    cov = {k: np.asarray(v)[mask] for k, v in cov.items()}

    def _fit(pred, extra, outcome):
        covs = dict(cov);
        for k, v in extra.items():
            covs[k] = v
        X, pj, _ = _design(pred, covs, categorical + tuple(k for k in extra if k in ()), zscore_predictor=False)
        res = sm.OLS(outcome, X.astype(float)).fit()
        return float(res.params[pj])

    def _indirect(xx, mm, yy, cc):
        # a: m ~ x + cov ; b: y ~ m + x + cov
        Xa = sm.add_constant(np.column_stack([xx] + _cov_cols(cc, categorical)))
        a = sm.OLS(mm, Xa).fit().params[1]
        Xb = sm.add_constant(np.column_stack([mm, xx] + _cov_cols(cc, categorical)))
        fit = sm.OLS(yy, Xb).fit()
        b = fit.params[1]; direct = fit.params[2]
        return a, b, a * b, direct

    a, b, ind, direct = _indirect(x, m, y, cov)
    rng = np.random.default_rng(seed)
    n = len(x); boots = np.empty(n_boot)
    for i in range(n_boot):
        s = rng.integers(0, n, n)
        cc = {k: v[s] for k, v in cov.items()}
        boots[i] = _indirect(x[s], m[s], y[s], cc)[2]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    p_boot = 2 * min(np.mean(boots <= 0), np.mean(boots >= 0))
    return dict(a=float(a), b=float(b), indirect=float(ind), direct=float(direct),
                ci_low=float(lo), ci_high=float(hi), p_boot=float(min(p_boot, 1.0)))


def _cov_cols(cov, categorical):
    cols = []
    for k, v in cov.items():
        v = np.asarray(v)
        if k in categorical:
            for lev in [u for u in np.unique(v)][1:]:
                cols.append((v == lev).astype(float))
        else:
            cols.append(_z(v))
    return cols


def _demo():
    from . import synthetic
    g = synthetic.group_table(n_subjects=160, seed=1)
    cov = dict(age=g["age"], sex=g["sex"], site=g["site"], motion=g["motion"])
    # group difference in integrative dwell (HC vs SZ)
    r = association(g["integrative_mdt"], g["group"], cov)
    print("[clinical] integrative MDT ~ group: beta=%+.3f p=%.4f n=%d" % (r["beta"], r["p"], r["n"]))
    # FDR across a few metrics
    ps = [association(g[k], g["group"], cov)["p"] for k in ("feedback_mdt", "integrative_mdt", "feedforward_mdt")]
    print("[clinical] group-diff p:", np.round(ps, 4), " -> FDR q:", np.round(benjamini_hochberg(ps), 4))
    # mediation CPZ -> feedforward MDT -> integrative FR, within SZ
    sz = g["group"] == 1
    med = mediation(g["cpz"][sz], g["feedforward_mdt"][sz], g["integrative_fr"][sz],
                    covariates=dict(age=g["age"][sz], sex=g["sex"][sz], site=g["site"][sz],
                                    motion=g["motion"][sz], panss_pos=g["panss_pos"][sz],
                                    panss_neg=g["panss_neg"][sz]), n_boot=2000)
    print("[clinical] mediation CPZ->FF-MDT->INT-FR: indirect=%+.3f CI[%+.3f,%+.3f] p=%.3f"
          % (med["indirect"], med["ci_low"], med["ci_high"], med["p_boot"]))


if __name__ == "__main__":
    _demo()
