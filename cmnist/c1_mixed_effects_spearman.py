"""
C1 — Mixed-effects re-analysis of the 60 CMNIST checkpoints.

Round 1 Devil's Advocate CRITICAL: The paper's headline correlations
(rho(KL,SSI)=+0.87, rho(SSI,WGA)=-0.80, rho(KL,WGA)=-0.92) are computed
on 60 checkpoints = 5 lambda values x 10 seeds + 10 ERM baselines. These
are NOT 60 independent samples; effective n is closer to 6 (lambda groups).

This script reports:
  (1) Naive Spearman on all 60 (as in the paper)
  (2) Within-lambda Spearman per level (n=10 each; report median across levels)
  (3) Between-lambda Spearman on per-lambda means (n=6)
  (4) Linear mixed-effects model with seed as random effect:
      WGA ~ SSI_ratio + (1 | seed)
  (5) Same three analyses for the other two correlation pairs
"""

import json
import sys
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy import stats

try:
    import statsmodels.formula.api as smf
    HAVE_SM = True
except ImportError:
    HAVE_SM = False


def load_data(path='/path/to/results/p13_summary.json'):
    with open(path) as f:
        d = json.load(f)
    df = pd.DataFrame(d['records'])
    print(f'Loaded {len(df)} checkpoints')
    print(f'Methods: {df["method"].unique().tolist()}')
    print(f'Lambdas (SSI/crs only): {sorted(df[df["method"]=="crs"]["lam"].unique().tolist())}')
    print(f'Seeds: {sorted(df["seed"].unique().tolist())}')
    return df


def naive_spearman(df, xcol, ycol):
    x = df[xcol].values
    y = df[ycol].values
    rho, p = stats.spearmanr(x, y)
    return rho, p, len(x)


def within_lambda_spearman(df, xcol, ycol, group_col='lam'):
    """Compute Spearman within each lambda group, then report median."""
    results = []
    for lam_val, grp in df.groupby(group_col):
        if len(grp) < 3:
            continue
        rho, p = stats.spearmanr(grp[xcol].values, grp[ycol].values)
        results.append({'lam': lam_val, 'n': len(grp), 'rho': rho, 'p': p})
    return results


def between_lambda_spearman(df, xcol, ycol, group_col='lam'):
    """Aggregate to per-lambda means, then Spearman on the means (n = # lambda values)."""
    means = df.groupby(group_col)[[xcol, ycol]].mean().reset_index()
    if len(means) < 3:
        return None, None, len(means)
    rho, p = stats.spearmanr(means[xcol].values, means[ycol].values)
    return rho, p, len(means)


def lme_analysis(df, xcol, ycol):
    """Linear mixed-effects: ycol ~ xcol + (1 | seed)."""
    if not HAVE_SM:
        return {'error': 'statsmodels not installed'}
    df_lme = df.dropna(subset=[xcol, ycol, 'seed']).copy()
    try:
        # Formula: fixed effect xcol, random intercept per seed
        formula = f'{ycol} ~ {xcol}'
        model = smf.mixedlm(formula, df_lme, groups=df_lme['seed'])
        fit = model.fit(method='lbfgs', reml=True)
        coef = fit.fe_params[xcol]
        se = fit.bse_fe[xcol]
        pval = fit.pvalues[xcol]
        conv = fit.converged
        return {
            'coef_xcol': coef,
            'std_err': se,
            'p_value': pval,
            'converged': conv,
            'n_obs': len(df_lme),
            'n_groups': df_lme['seed'].nunique(),
        }
    except Exception as e:
        return {'error': str(e)}


def analyze_pair(df, xcol, ycol, label):
    print()
    print('=' * 72)
    print(f'{label}: {xcol} vs {ycol}')
    print('=' * 72)

    # (1) Naive Spearman on all 60 (as in paper)
    rho, p, n = naive_spearman(df, xcol, ycol)
    print(f'(1) NAIVE Spearman (all {n} checkpoints, ignores dependence):')
    print(f'    rho = {rho:+.3f}, p = {p:.4g}')

    # (2) Within-lambda Spearman
    print(f'(2) WITHIN-lambda Spearman (per level, n=10 each):')
    within = within_lambda_spearman(df, xcol, ycol, 'lam')
    for r in within:
        print(f'    lam={r["lam"]:>7}  n={r["n"]}  rho={r["rho"]:+.3f}  p={r["p"]:.4g}')
    if within:
        rhos = [r['rho'] for r in within]
        median_rho = np.median(rhos)
        print(f'    Median rho across levels: {median_rho:+.3f}  '
              f'(range {min(rhos):+.3f} to {max(rhos):+.3f})')

    # (3) Between-lambda Spearman
    rho_b, p_b, n_b = between_lambda_spearman(df, xcol, ycol, 'lam')
    print(f'(3) BETWEEN-lambda Spearman (on per-lambda means, n={n_b}):')
    if rho_b is not None:
        print(f'    rho = {rho_b:+.3f}, p = {p_b:.4g}')
    else:
        print(f'    Not enough levels for Spearman')

    # (4) LME
    lme = lme_analysis(df, xcol, ycol)
    print(f'(4) LINEAR MIXED-EFFECTS: {ycol} ~ {xcol} + (1|seed):')
    if 'error' in lme:
        print(f'    ERROR: {lme["error"]}')
    else:
        print(f'    Fixed-effect slope on {xcol}: {lme["coef_xcol"]:+.4g}')
        print(f'    SE: {lme["std_err"]:.4g},  p = {lme["p_value"]:.4g}')
        print(f'    Converged: {lme["converged"]},  n_obs = {lme["n_obs"]},  '
              f'n_groups (seeds) = {lme["n_groups"]}')


def main():
    df = load_data()

    # Assign lam=0 to ERM baselines so they're a single "level" for grouping
    df['lam'] = df['lam'].fillna(0.0)
    # For ERM records where 'lam' field may be null/missing; check:
    if 'method' in df.columns:
        erm_mask = df['method'] == 'erm'
        df.loc[erm_mask, 'lam'] = 0.0

    # Rebuild list of unique lambdas for print
    lams = sorted(df['lam'].unique().tolist())
    print(f'Unique lambda levels for grouping: {lams}')

    # The three headline correlations from the paper
    analyze_pair(df, 'kl_mean', 'ssi_ratio_mean', 'PAIR A (KL ↔ SSI ratio)')
    analyze_pair(df, 'ssi_ratio_mean', 'wga', 'PAIR B (SSI ratio ↔ WGA)')
    analyze_pair(df, 'kl_mean', 'wga', 'PAIR C (KL ↔ WGA)')

    print()
    print('=' * 72)
    print('SUMMARY vs PAPER')
    print('=' * 72)
    print(f'Paper reports (naive on n=60):')
    print(f'  rho(KL, SSI) = +0.87  (Pair A)')
    print(f'  rho(SSI, WGA) = -0.80 (Pair B)')
    print(f'  rho(KL, WGA)  = -0.92 (Pair C)')


if __name__ == '__main__':
    main()
