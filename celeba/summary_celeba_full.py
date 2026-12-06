"""Phase C (CelebA) -- unified 7-method comparison at 10 seeds (40-49).

Pairwise CRS+DFR vs each of the 6 baselines, BH-FDR over the
6-comparison family, both Wilcoxon and paired-t tests.

Paths handled:
  - ERM, IRM, GroupDRO, AugMix:  flat at phase_c root  OR  nested in
    checkpoints_celeba_<method>_seed{N}/  (whichever exists).
  - CRS:                          checkpoints_celeba_crs_lam05/ (seed 42)
                                  or checkpoints_celeba_crs_lam05_seed{N}/
  - JTT:                          checkpoints_celeba_jtt_seed{N}/
  - ERM-balanced:                 checkpoints_celeba_erm_balanced_seed{N}/
"""
import os
import torch
import numpy as np
from scipy.stats import wilcoxon, ttest_rel

SEEDS = list(range(40, 50))


def candidate_paths(method, seed, dfr=True):
    sfx = "_dfr_results.pt" if dfr else "_results.pt"
    paths = []
    if method == "crs":
        d = ("checkpoints_celeba_crs_lam05" if seed == 42
             else f"checkpoints_celeba_crs_lam05_seed{seed}")
        paths.append(f"{d}/crs_seed{seed}{sfx}")
    elif method == "jtt":
        paths.append(f"checkpoints_celeba_jtt_seed{seed}/jtt_seed{seed}{sfx}")
    elif method == "erm_balanced":
        paths.append(f"checkpoints_celeba_erm_balanced_seed{seed}/"
                     f"erm_balanced_seed{seed}{sfx}")
    elif method == "augmix":
        # CelebA AugMix is in checkpoints_celeba_augmix_lam05* dirs
        d = ("checkpoints_celeba_augmix_lam05" if seed == 42
             else f"checkpoints_celeba_augmix_lam05_seed{seed}")
        paths.append(f"{d}/augmix_seed{seed}{sfx}")
    else:
        # ERM, IRM, GroupDRO: try flat first, then nested
        paths.append(f"{method}_seed{seed}{sfx}")
        paths.append(f"checkpoints_celeba_{method}/{method}_seed{seed}{sfx}")
        paths.append(f"checkpoints_celeba_{method}_seed{seed}/{method}_seed{seed}{sfx}")
    return paths


def load(method, dfr=True):
    avgs, wgas = [], []
    missing = []
    for s in SEEDS:
        loaded = False
        for p in candidate_paths(method, s, dfr=dfr):
            if os.path.exists(p):
                r = torch.load(p, map_location="cpu", weights_only=True)
                avgs.append(float(r.get("test_avg",   r.get("before_avg",   np.nan))))
                wgas.append(float(r.get("test_worst", r.get("before_worst", np.nan))))
                loaded = True
                break
        if not loaded:
            avgs.append(np.nan); wgas.append(np.nan)
            missing.append(s)
    if missing:
        print(f"  [{method}] missing seeds: {missing}")
    return np.array(avgs), np.array(wgas)


def fmt(x):
    v = ~np.isnan(x)
    if v.sum() == 0: return "(no data)"
    return f"{x[v].mean():5.2f} +/- {x[v].std(ddof=1):4.2f}  (n={v.sum()})"


def bh(pvals):
    p = np.array(pvals, dtype=float)
    order = np.argsort(p); m = len(p)
    q = np.empty_like(p)
    q[order] = np.minimum.accumulate(
        (p[order] * m / np.arange(1, m + 1))[::-1])[::-1]
    return np.clip(q, 0, 1)


METHODS = [
    ("ERM", "erm"),
    ("IRM", "irm"),
    ("GroupDRO  (uses group labels)", "groupdro"),
    ("AugMix", "augmix"),
    ("JTT      ", "jtt"),
    ("ERM-balanced ", "erm_balanced"),
    ("CRS  (ours)", "crs"),
]


def main():
    print()
    print("Loading results...")
    no_dfr  = {key: load(key, dfr=False) for _, key in METHODS}
    yes_dfr = {key: load(key, dfr=True)  for _, key in METHODS}

    # ---- Table A: WGA without DFR ----
    print()
    print("=" * 78)
    print("CelebA  --  WGA without DFR  (mean +/- std over seeds 40..49)")
    print("=" * 78)
    print(f"{'Method':<35}  {'Avg accuracy':<22}  {'Worst-group acc.':<22}")
    print("-" * 78)
    for label, key in METHODS:
        a, w = no_dfr[key]
        print(f"{label:<35}  {fmt(a):<22}  {fmt(w):<22}")

    # ---- Table B: WGA with DFR ----
    print()
    print("=" * 78)
    print("CelebA  --  WGA with DFR  (mean +/- std over seeds 40..49)")
    print("=" * 78)
    print(f"{'Method':<35}  {'Avg accuracy':<22}  {'Worst-group acc.':<22}")
    print("-" * 78)
    for label, key in METHODS:
        a, w = yes_dfr[key]
        print(f"{label:<35}  {fmt(a):<22}  {fmt(w):<22}")

    # ---- DFR gain on WGA ----
    print()
    print("=" * 78)
    print("DFR gain on worst-group accuracy (with-DFR  -  without-DFR per seed)")
    print("=" * 78)
    for label, key in METHODS:
        _, w_no  = no_dfr[key]
        _, w_dfr = yes_dfr[key]
        valid = ~np.isnan(w_no) & ~np.isnan(w_dfr)
        if valid.sum() == 0:
            print(f"  {label:<35}  (no data)")
            continue
        gain = (w_dfr - w_no)[valid]
        print(f"  {label:<35}  +{gain.mean():5.2f} +/- {gain.std(ddof=1):4.2f} pp  (n={valid.sum()})")

    # ---- BH-FDR pairwise (CRS+DFR vs each baseline) ----
    print()
    print("=" * 78)
    print("Pairwise tests:  CRS+DFR  vs  each baseline+DFR  (WGA, n=10)")
    print("BH-FDR correction over the 6-comparison family")
    print("=" * 78)
    _, crs_wga = yes_dfr["crs"]
    rows = []
    for label, key in METHODS:
        if key == "crs":
            continue
        _, base_wga = yes_dfr[key]
        valid = ~np.isnan(crs_wga) & ~np.isnan(base_wga)
        if valid.sum() < 3:
            print(f"  vs {label:<32}  insufficient data")
            continue
        Xv, Yv = crs_wga[valid], base_wga[valid]
        d = (Xv - Yv).mean()
        w = wilcoxon(Xv, Yv).pvalue
        t = ttest_rel(Xv, Yv).pvalue
        rows.append((label, d, w, t))
        print(f"  vs {label:<32}  delta={d:+.3f}pp  Wilcoxon p={w:.4f}   paired-t p={t:.4f}")

    if rows:
        print()
        print("BH-FDR adjusted p-values:")
        w_bh = bh([r[2] for r in rows])
        t_bh = bh([r[3] for r in rows])
        for (lbl, d, _, _), wq, tq in zip(rows, w_bh, t_bh):
            sig = " *" if (wq < 0.05 and tq < 0.05) else ""
            print(f"  vs {lbl:<32}  Wilcoxon p_BH={wq:.4f}   paired-t p_BH={tq:.4f}{sig}")
        print()
        print("  (* = significant after BH-FDR by both Wilcoxon AND paired-t at alpha=0.05)")


if __name__ == "__main__":
    main()
