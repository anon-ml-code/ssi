"""
Paired statistical protocol used throughout the paper (Appendix N).

Given per-seed result files for a reference method and one or more
comparison methods, computes:
  * mean +- std of worst-group accuracy (WGA),
  * paired Wilcoxon signed-rank and paired t-test vs. the reference,
  * Benjamini-Hochberg FDR correction within the comparison family
    (applied separately per test; "dual-gate" significance requires
    BOTH BH-corrected tests < alpha),
  * bootstrap confidence intervals of the mean paired difference,
  * leave-one-seed-out (LOSO) sign-flip counts.

Each result file is a torch-saved dict containing the key given by
--key (default: 'test_worst'). Files for a method must be passed as a
glob whose sorted expansion aligns seeds across methods, e.g.:

  python analysis/paired_stats.py \
      --ref  "SSI=results/crs_seed*_dfr_results.pt" \
      --cmp  "ERM=results/erm_seed*_dfr_results.pt" \
      --cmp  "AugMix=results/augmix_seed*_dfr_results.pt" \
      --bootstrap 10000
"""

import argparse
import glob

import numpy as np
import torch
from scipy.stats import wilcoxon, ttest_rel


def load_series(pattern, key):
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(pattern)
    vals = []
    for f in files:
        d = torch.load(f, map_location='cpu', weights_only=False)
        vals.append(float(d[key]))
    return np.array(vals), files


def bh_adjust(p):
    p = np.asarray(p, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    prev = 1.0
    for rank in range(m, 0, -1):
        i = order[rank - 1]
        prev = min(prev, p[i] * m / rank)
        adj[i] = prev
    return adj


def main():
    ap = argparse.ArgumentParser('Dual-gate paired tests with BH-FDR')
    ap.add_argument('--ref', required=True,
                    help='NAME=glob for the reference method')
    ap.add_argument('--cmp', action='append', required=True,
                    help='NAME=glob for a comparison method (repeatable)')
    ap.add_argument('--key', default='test_worst')
    ap.add_argument('--alpha', type=float, default=0.05)
    ap.add_argument('--bootstrap', type=int, default=10000)
    ap.add_argument('--bootstrap-seed', type=int, default=0)
    args = ap.parse_args()

    ref_name, ref_glob = args.ref.split('=', 1)
    ref, _ = load_series(ref_glob, args.key)
    print(f'{ref_name}: {ref.mean():.2f} +- {ref.std(ddof=1):.2f}  '
          f'(n={len(ref)})')

    rows = []
    for spec in args.cmp:
        name, g = spec.split('=', 1)
        v, _ = load_series(g, args.key)
        assert len(v) == len(ref), f'{name}: n={len(v)} != n={len(ref)}'
        d = ref - v
        pw = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
        pt = ttest_rel(ref, v).pvalue
        rows.append(dict(name=name, v=v, d=d, pw=pw, pt=pt))
        print(f'{name}: {v.mean():.2f} +- {v.std(ddof=1):.2f}')

    aw = bh_adjust([r['pw'] for r in rows])
    at = bh_adjust([r['pt'] for r in rows])
    rng = np.random.default_rng(args.bootstrap_seed)
    print()
    for i, r in enumerate(rows):
        d = r['d']
        boots = np.array([
            rng.choice(d, size=len(d), replace=True).mean()
            for _ in range(args.bootstrap)])
        lo, hi = np.percentile(boots, [2.5, 97.5])
        loso = [np.delete(d, j).mean() for j in range(len(d))]
        flips = int(sum(np.sign(m) != np.sign(d.mean()) for m in loso))
        sig = (aw[i] < args.alpha) and (at[i] < args.alpha)
        print(f'{ref_name} vs {r["name"]}: diff={d.mean():+.2f}pp  '
              f'W p={r["pw"]:.4g} (BH {aw[i]:.4g})  '
              f't p={r["pt"]:.4g} (BH {at[i]:.4g})  '
              f'CI95=[{lo:+.2f},{hi:+.2f}]  LOSO flips={flips}/{len(d)}  '
              f'dual-gate: {"PASS" if sig else "n.s."}')


if __name__ == '__main__':
    main()
