"""
Train two linear probes on frozen features for P0-3 backbone-enrichment analysis:

  Probe C (Class):      features → y  (waterbird vs landbird)
                        High test accuracy = features encode CAUSAL signal
  Probe B (Background): features → place (water vs land background)
                        Low test accuracy = features do NOT encode SPURIOUS signal

Selectivity = Probe_C_acc / Probe_B_acc
  Higher ratio = more selective toward causal, less toward spurious.

For Probe C we also report worst-group accuracy over the 4 (y, place) groups
to compare against the paper's DFR-based WGA numbers.

Inputs: pre-extracted feature caches (extract_features.py output)
Output: JSON with per-probe metrics.

Usage:
  python linear_probe.py \
      --features_dir features/crs_seed42 \
      --output metrics/probe_crs_seed42.json
"""

import argparse
import json
import os

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def load_split(feat_dir, split):
    d = np.load(os.path.join(feat_dir, f'{split}.npz'))
    return d['features'], d['y'], d['place'], d['group']


def group_accuracy(y_true, y_pred, groups, n_groups=4):
    """Per-group accuracy + worst-group + mean."""
    per_group = []
    for g in range(n_groups):
        mask = (groups == g)
        if mask.sum() == 0:
            per_group.append(float('nan'))
        else:
            per_group.append(float((y_pred[mask] == y_true[mask]).mean() * 100))
    mean_acc = float((y_pred == y_true).mean() * 100)
    valid = [a for a in per_group if not np.isnan(a)]
    wga = float(min(valid)) if valid else float('nan')
    return mean_acc, wga, per_group


def train_probe(X_train, y_train, X_val, y_val, X_test, y_test,
                groups_val, groups_test, target_name):
    """
    Train a linear probe with L2 sweep, select best by val WGA.
    Returns dict with test metrics for the selected C.
    """
    scaler = StandardScaler().fit(X_train)
    Xtr, Xv, Xte = map(scaler.transform, (X_train, X_val, X_test))

    # L2 regularization sweep (C = 1/lambda)
    C_grid = [0.01, 0.1, 1.0, 10.0, 100.0]
    best = None

    for C in C_grid:
        clf = LogisticRegression(
            C=C,
            solver='lbfgs',
            max_iter=1000,
            n_jobs=1,          # avoid loky orphans on login-node paranoia
            random_state=0,
        )
        clf.fit(Xtr, y_train)
        val_pred = clf.predict(Xv)
        val_mean, val_wga, _ = group_accuracy(y_val, val_pred, groups_val)

        if best is None or val_wga > best['val_wga']:
            test_pred = clf.predict(Xte)
            test_mean, test_wga, test_per_group = group_accuracy(
                y_test, test_pred, groups_test)
            best = {
                'target': target_name,
                'C': C,
                'val_mean': val_mean,
                'val_wga': val_wga,
                'test_mean': test_mean,
                'test_wga': test_wga,
                'test_per_group': test_per_group,
            }
        # else: probe already worse on val, keep best
    return best


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--features_dir', required=True,
                   help='Dir with train.npz, val.npz, test.npz from extract_features.py')
    p.add_argument('--output', required=True, help='Output JSON path')
    args = p.parse_args()

    print(f"Loading features from {args.features_dir}...")
    X_train, y_train, place_train, group_train = load_split(args.features_dir, 'train')
    X_val,   y_val,   place_val,   group_val   = load_split(args.features_dir, 'val')
    X_test,  y_test,  place_test,  group_test  = load_split(args.features_dir, 'test')
    print(f"  Train: X={X_train.shape}  y-hist={np.bincount(y_train)}  "
          f"group-hist={np.bincount(group_train)}")
    print(f"  Val  : X={X_val.shape}    group-hist={np.bincount(group_val)}")
    print(f"  Test : X={X_test.shape}   group-hist={np.bincount(group_test)}")

    print("\n=== Probe C (Class = waterbird/landbird) ===")
    probe_C = train_probe(
        X_train, y_train, X_val, y_val, X_test, y_test,
        group_val, group_test, target_name='class')
    print(f"  Best C={probe_C['C']}  val_wga={probe_C['val_wga']:.2f}  "
          f"test_mean={probe_C['test_mean']:.2f}  test_wga={probe_C['test_wga']:.2f}")
    print(f"  per-group: {[f'{a:.1f}' for a in probe_C['test_per_group']]}")

    print("\n=== Probe B (Background = land/water) ===")
    probe_B = train_probe(
        X_train, place_train, X_val, place_val, X_test, place_test,
        group_val, group_test, target_name='background')
    print(f"  Best C={probe_B['C']}  val_wga={probe_B['val_wga']:.2f}  "
          f"test_mean={probe_B['test_mean']:.2f}  test_wga={probe_B['test_wga']:.2f}")

    # Selectivity = C mean / B mean (higher = more class-selective)
    selectivity = probe_C['test_mean'] / probe_B['test_mean'] if probe_B['test_mean'] > 0 else float('nan')
    print(f"\n=== Selectivity ratio (C/B mean) = {selectivity:.3f} ===")

    out = {
        'features_dir': args.features_dir,
        'probe_C_class':      probe_C,
        'probe_B_background': probe_B,
        'selectivity_mean':   selectivity,
    }
    os.makedirs(os.path.dirname(args.output) or '.', exist_ok=True)
    with open(args.output, 'w') as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved → {args.output}")


if __name__ == '__main__':
    main()
