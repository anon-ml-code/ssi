"""
Aggregate P1-3 CMNIST proxy-validation JSONs into a summary + Spearman
correlations across (method, lambda, seed) checkpoints.

Key outputs:
  - Table: (lambda, mean+/-std WGA, KL, SSI-num, SSI-den, SSI-ratio) per method
  - Spearman correlations:
      * KL vs SSI numerator      (Prop 1 empirical validation)
      * KL vs SSI ratio          (proxy validity for full ratio)
      * SSI ratio vs WGA         (empirical replacement for demoted Thm 1)
      * KL vs WGA                (direct proxy vs performance)
  - Saves aggregated summary to p13_summary.json.
"""
import glob
import json
import os
import sys
from collections import defaultdict


def spearman(xs, ys):
    """Spearman rank correlation without scipy."""
    n = len(xs)
    if n < 3:
        return float('nan')
    rank_x = _rank(xs)
    rank_y = _rank(ys)
    mean_x = sum(rank_x) / n
    mean_y = sum(rank_y) / n
    num = sum((rank_x[i] - mean_x) * (rank_y[i] - mean_y) for i in range(n))
    dx = sum((rank_x[i] - mean_x) ** 2 for i in range(n)) ** 0.5
    dy = sum((rank_y[i] - mean_y) ** 2 for i in range(n)) ** 0.5
    if dx == 0 or dy == 0:
        return float('nan')
    return num / (dx * dy)


def _rank(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    ranks = [0] * len(xs)
    i = 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        avg = (i + j) / 2 + 1  # 1-based
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def mean_std(xs):
    n = len(xs)
    if n == 0:
        return float('nan'), float('nan')
    m = sum(xs) / n
    if n < 2:
        return m, 0.0
    v = sum((x - m) ** 2 for x in xs) / (n - 1)
    return m, v ** 0.5


def main():
    metrics_dir = sys.argv[1] if len(sys.argv) > 1 else 'p13_metrics'
    files = sorted(glob.glob(os.path.join(metrics_dir, '*.json')))
    print(f"Loading {len(files)} JSON files from {metrics_dir}/")

    records = []
    for fp in files:
        with open(fp) as f:
            d = json.load(f)
        m = d['metrics']
        records.append({
            'file': os.path.basename(fp),
            'method': d.get('method') or 'erm',
            'lam': d.get('lam'),
            'seed': d['seed'],
            'wga': m['wga'],
            'mean_acc': m['mean_acc'],
            'kl_mean': m['kl_mean'],
            'ssi_num_mean': m['ssi_num_mean'],
            'ssi_den_mean': m['ssi_den_mean'],
            'ssi_ratio_mean': m['ssi_ratio_mean'],
        })

    # ── Table: mean +/- std over seeds per (method, lam) ──
    by_group = defaultdict(list)
    for r in records:
        key = (r['method'] or 'erm', r['lam'])
        by_group[key].append(r)

    print("\n" + "=" * 90)
    print(f"{'method':<10} {'lambda':>8} {'n':>3} {'WGA':>14} {'KL':>14} "
          f"{'SSI-num':>14} {'SSI-ratio':>14}")
    print("-" * 90)
    for key in sorted(by_group.keys(), key=lambda k: (k[0], k[1] if k[1] is not None else -1)):
        method, lam = key
        rs = by_group[key]
        wga_m, wga_s = mean_std([r['wga'] for r in rs])
        kl_m,  kl_s  = mean_std([r['kl_mean'] for r in rs])
        sn_m,  sn_s  = mean_std([r['ssi_num_mean'] for r in rs])
        sr_m,  sr_s  = mean_std([r['ssi_ratio_mean'] for r in rs])
        lam_s = f"{lam}" if lam is not None else "-"
        print(f"{method:<10} {lam_s:>8} {len(rs):>3} "
              f"{wga_m:>7.2f}+/-{wga_s:>4.2f} "
              f"{kl_m:>7.4f}+/-{kl_s:>4.3f} "
              f"{sn_m:>7.2f}+/-{sn_s:>4.2f} "
              f"{sr_m:>7.4f}+/-{sr_s:>4.3f}")
    print("=" * 90)

    # ── Spearman correlations across all 60 checkpoints ──
    print("\nSpearman rank correlations across all N =", len(records), "checkpoints:")
    print("-" * 60)
    kl  = [r['kl_mean'] for r in records]
    sn  = [r['ssi_num_mean'] for r in records]
    sr  = [r['ssi_ratio_mean'] for r in records]
    wga = [r['wga'] for r in records]

    pairs = [
        ('KL_proxy',        'SSI_numerator',  kl,  sn,
         'Prop 1 validation: KL should tightly upper-bound SSI num'),
        ('KL_proxy',        'SSI_ratio',      kl,  sr,
         'Proxy validity for full SSI ratio (main SSI definition)'),
        ('SSI_ratio',       'WGA',            sr,  wga,
         'Empirical replacement for demoted Theorem 1'),
        ('KL_proxy',        'WGA',            kl,  wga,
         'Direct: does the proxy we optimize predict performance?'),
        ('SSI_numerator',   'WGA',            sn,  wga,
         'Does the SSI numerator alone predict WGA?'),
    ]
    for name_x, name_y, xs, ys, note in pairs:
        rho = spearman(xs, ys)
        sign = '+' if rho > 0 else '-'
        print(f"  rho({name_x:<15}, {name_y:<15}) = {sign}{abs(rho):.3f}   [{note}]")
    print("-" * 60)

    # Save aggregated summary
    out_path = 'p13_summary.json'
    with open(out_path, 'w') as f:
        json.dump({
            'n_checkpoints': len(records),
            'records': records,
            'by_group': {
                f"{m}_lam{l}": {
                    'n': len(rs),
                    'wga': list(mean_std([r['wga'] for r in rs])),
                    'kl': list(mean_std([r['kl_mean'] for r in rs])),
                    'ssi_num': list(mean_std([r['ssi_num_mean'] for r in rs])),
                    'ssi_ratio': list(mean_std([r['ssi_ratio_mean'] for r in rs])),
                }
                for (m, l), rs in by_group.items()
            },
            'spearman': {
                f"{nx}_vs_{ny}": spearman(x, y)
                for nx, ny, x, y, _ in pairs
            },
        }, f, indent=2)
    print(f"\nSaved -> {out_path}")


if __name__ == '__main__':
    main()
