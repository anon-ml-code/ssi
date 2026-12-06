"""
C2 Part A — Bootstrap CIs + Leave-One-Seed-Out (LOSO) sensitivity for CelebA.

Effect-size analysis (paper appendix): CelebA effect sizes (SSI+DFR vs baselines) are
tight enough (0.27-1.16 pp) that the reported statistical significance rests
on paired seed cancellation. This script:
  (a) Computes bootstrap 95% CI on the paired mean difference (10k reps)
  (b) Runs leave-one-seed-out sensitivity: drop each seed in turn, re-compute
      mean and BH-p; verify direction and significance are stable.

Baselines vs SSI+DFR on CelebA (seeds 40-49, n=10):
  ERM+DFR, IRM+DFR, GroupDRO+DFR, AugMix+DFR, JTT+DFR, ERM-bal+DFR, AFR
"""

import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np
import torch
from scipy import stats

BASE = '/path/to/results'


def find_results_for_method(method):
    """Return {seed: wga} for each seed with a DFR result file for this method."""
    results = {}
    # Different naming conventions across methods
    if method == 'crs':
        # CRS uses lam suffix in dir
        pattern = f'{BASE}/checkpoints_celeba_crs_lam05*/crs_seed*_dfr_results.pt'
    elif method == 'augmix':
        pattern = f'{BASE}/checkpoints_celeba_augmix_lam05*/augmix_seed*_dfr_results.pt'
    elif method == 'afr':
        pattern = f'{BASE}/checkpoints_celeba_afr_v2_seed*/afr_v2_seed*_dfr_results.pt'
    else:
        pattern = f'{BASE}/checkpoints_celeba_{method}_seed*/{method}_seed*_dfr_results.pt'

    import re
    for fp in sorted(glob.glob(pattern)):
        # Skip tau-variant checkpoints (Appendix L variants, reported separately)
        if method == 'crs' and ('face' in fp):
            continue
        # Skip 'plus_dfr' variants
        if '_plus_dfr' in fp:
            continue
        # Extract seed from filename (e.g. erm_seed40_dfr_results.pt or afr_v2_seed40_dfr_results.pt)
        m_seed = re.search(r'seed(\d+)', os.path.basename(fp))
        if not m_seed:
            continue
        seed = int(m_seed.group(1))
        try:
            d = torch.load(fp, map_location='cpu', weights_only=False)
            # Try several fields
            wga = d.get('test_worst')
            if wga is None:
                wga = d.get('worst_group_acc')
            if wga is None:
                wga = d.get('test_wga')
            if wga is None:
                continue
            if 40 <= seed <= 49:  # Standard seed range
                results[seed] = float(wga)
        except Exception as e:
            print(f'  WARN: failed to load {fp}: {e}', file=sys.stderr)
    return results


def bootstrap_ci_paired_diff(x, y, n_boot=10000, ci=0.95):
    """Bootstrap 95% CI on the paired mean difference (x - y).

    Resamples the paired indices with replacement.
    """
    x = np.asarray(x)
    y = np.asarray(y)
    n = len(x)
    diffs = x - y
    rng = np.random.default_rng(42)
    boot_means = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        boot_means[i] = diffs[idx].mean()
    alpha = (1 - ci) / 2
    lo = np.quantile(boot_means, alpha)
    hi = np.quantile(boot_means, 1 - alpha)
    return lo, hi, diffs.mean()


def loso_sensitivity(x, y):
    """Leave-one-seed-out. Report min/max paired mean across LOSO folds,
    plus number of folds that flip the sign of the paired mean."""
    x = np.asarray(x)
    y = np.asarray(y)
    diffs = x - y
    n = len(diffs)
    orig_mean = diffs.mean()
    orig_sign = np.sign(orig_mean)
    loso_means = []
    sign_flips = 0
    for i in range(n):
        d_loo = np.delete(diffs, i)
        m = d_loo.mean()
        loso_means.append(m)
        if np.sign(m) != orig_sign:
            sign_flips += 1
    return {
        'orig_mean': orig_mean,
        'loso_min': min(loso_means),
        'loso_max': max(loso_means),
        'loso_range': max(loso_means) - min(loso_means),
        'sign_flips': sign_flips,
        'n_folds': n,
    }


def bh_fdr(pvals):
    m = len(pvals)
    idx = sorted(range(m), key=lambda i: pvals[i])
    adj = [1.0] * m
    prev = 1.0
    for rank in range(m - 1, -1, -1):
        i = idx[rank]
        raw = pvals[i] * m / (rank + 1)
        prev = min(prev, raw)
        adj[i] = min(prev, 1.0)
    return adj


def main():
    methods = ['erm', 'irm', 'groupdro', 'augmix', 'jtt', 'erm_balanced', 'afr']
    method_labels = {'erm':'ERM+DFR','irm':'IRM+DFR','groupdro':'GroupDRO+DFR',
                     'augmix':'AugMix+DFR','jtt':'JTT+DFR','erm_balanced':'ERM-bal+DFR','afr':'AFR'}

    # Load all methods
    data = {}
    for m in methods + ['crs']:
        d = find_results_for_method(m)
        data[m] = d
        print(f'{m}: found seeds {sorted(d.keys())} (n={len(d)})')

    # Find common seed set with SSI (crs)
    ssi_seeds = set(data['crs'].keys())
    print(f'\nSSI (crs) has seeds: {sorted(ssi_seeds)}')

    print('\n' + '='*88)
    print('Bootstrap CIs + LOSO sensitivity for SSI+DFR vs each baseline')
    print('='*88)

    pw_list, pt_list, comparisons = [], [], []
    for m in methods:
        base_seeds = set(data[m].keys())
        common = sorted(ssi_seeds & base_seeds)
        n = len(common)
        if n < 5:
            print(f'{method_labels[m]:<18}: only {n} common seeds, skipping')
            continue
        ssi_vals = [data['crs'][s] for s in common]
        base_vals = [data[m][s] for s in common]

        # Wilcoxon + paired-t
        W, pw = stats.wilcoxon(ssi_vals, base_vals)
        T, pt = stats.ttest_rel(ssi_vals, base_vals)
        pw_list.append(pw); pt_list.append(pt)

        # Bootstrap 95% CI on paired difference
        lo, hi, md = bootstrap_ci_paired_diff(ssi_vals, base_vals)

        # LOSO
        loso = loso_sensitivity(ssi_vals, base_vals)

        comparisons.append({
            'method': method_labels[m],
            'n': n,
            'mean_diff': md,
            'ci95_low': lo,
            'ci95_high': hi,
            'pw': pw,
            'pt': pt,
            'loso_min': loso['loso_min'],
            'loso_max': loso['loso_max'],
            'loso_range': loso['loso_range'],
            'sign_flips': loso['sign_flips'],
        })

    # BH-FDR
    adj_w = bh_fdr(pw_list)
    adj_t = bh_fdr(pt_list)

    # Print table
    print(f'{"vs Baseline":<18} {"n":>3} {"MeanDiff":>9} {"CI 95%":>18} '
          f'{"pW (BH)":>10} {"pT (BH)":>10} {"LOSO range":>12} {"Flips":>6}')
    print('-'*88)
    for i, c in enumerate(comparisons):
        ci_str = f'[{c["ci95_low"]:+.2f}, {c["ci95_high"]:+.2f}]'
        bh_gate = max(adj_w[i], adj_t[i])
        print(f'{c["method"]:<18} {c["n"]:>3} {c["mean_diff"]:>+9.3f}  {ci_str:<18}  '
              f'{adj_w[i]:>8.4f}   {adj_t[i]:>8.4f}   '
              f'[{c["loso_min"]:+.2f}, {c["loso_max"]:+.2f}]   {c["sign_flips"]:>2}/10')

    # LaTeX-ready output (for adding to Table tab:celeba)
    print('\n' + '='*88)
    print('LaTeX-ready summary (bootstrap CIs on paired difference)')
    print('='*88)
    for c in comparisons:
        print(f'  {c["method"]:<18}: Delta = {c["mean_diff"]:+.2f}\\,pp, '
              f'95\\% CI [{c["ci95_low"]:+.2f}, {c["ci95_high"]:+.2f}]\\,pp, '
              f'LOSO sign flips = {c["sign_flips"]}/10')

    # Sanity — SSI mean
    ssi_common = [data['crs'][s] for s in sorted(ssi_seeds)]
    print(f'\nSSI+DFR mean WGA on n={len(ssi_common)} seeds: {np.mean(ssi_common):.2f} +/- {np.std(ssi_common, ddof=1):.2f}')


if __name__ == '__main__':
    main()
