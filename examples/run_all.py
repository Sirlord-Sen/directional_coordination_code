"""
run_all.py -- run every module's self-contained demo on synthetic data.

This is the fastest way to confirm the whole toolbox works on your machine before you
substitute your own data. It simply calls the ``_demo()`` in each module, in the order the
analyses appear in the manuscript. No real data or files are required.

    python3 examples/run_all.py

Author: Sir-Lord Wiafe
"""
from __future__ import annotations
import importlib
import sys
import os

# allow running from anywhere: put the package root on the path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# modules in manuscript order (module name, one-line description)
MODULES = [
    ("simulations",         "Fig 1a,c  -- phase-estimation RMSE + full-angle necessity"),
    ("cvps",                "Fig 1a-c  -- Gabor phase, CRP (coupling), SRP (signed lead-lag)"),
    ("vascular_controls",   "Fig 1d-e  -- state-dependence + frequency-scaling controls"),
    ("regimes",             "Fig 2     -- embedding + clustering into directional regimes"),
    ("dhi",                 "Fig 2a-d  -- directional hierarchy index + permutation test"),
    ("hierarchy_alignment", "Fig 2g    -- driver vs Margulies gradient + Moran null"),
    ("recoverability",      "Fig 2h    -- decode feedforward-vs-feedback vs competitors"),
    ("task_contrast",       "Fig 3d    -- within-subject occupancy contrast"),
    ("landscape",           "Fig 4a-b  -- persistence landscape / basins"),
    ("dynamics",            "Fig 4c    -- Markov dynamical metrics"),
    ("clinical_stats",      "Fig 4d,5  -- clinical GLMs + FDR + mediation"),
]


def main():
    failures = []
    for name, desc in MODULES:
        print("\n" + "=" * 78)
        print(f"  dcoord.{name}   {desc}")
        print("=" * 78)
        try:
            mod = importlib.import_module(f"dcoord.{name}")
            mod._demo()
        except Exception as exc:                       # keep going; report at the end
            failures.append((name, repr(exc)))
            print(f"  !! {name} failed: {exc!r}")
    print("\n" + "=" * 78)
    if failures:
        print(f"  {len(failures)} module(s) failed:")
        for name, err in failures:
            print(f"    - {name}: {err}")
        sys.exit(1)
    print(f"  All {len(MODULES)} module demos ran successfully.")


if __name__ == "__main__":
    main()
