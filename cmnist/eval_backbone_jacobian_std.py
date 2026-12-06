"""
Standardized backbone Jacobian (paper Appendix D) (attribution/mechanism ablation)
=======================================================================
The raw-Jacobian measurement found that SSI training leaves the backbone's raw spurious Jacobian
norm ||J_s||_F flat while growing the causal norm ||J_c||_F. Since DFR
standardizes features before refitting the head (Kirichenko et al.),
the quantity operative for the DFR ceiling is the Jacobian of the
STANDARDIZED features z_j(x) = phi_j(x) / sigma_j, i.e. rows weighted
by 1/sigma_j where sigma_j is the per-feature std on the group-balanced
validation set.

This script computes, per checkpoint:
  std_num_i = || diag(1/sigma) P_s J_phi(x_i) ||_F
  std_den_i = || diag(1/sigma) P_c J_phi(x_i) ||_F

Prediction of the revised Prop 2: std_num decreases with lambda and
correlates negatively with WGA.

Usage mirrors eval_backbone_jacobian.py; outputs to a JSON.
"""

import argparse
import json
import os
import sys

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_cmnist import ColoredMNIST, SmallCNN
from eval_ssi_kl_wga import split_causal_spurious, evaluate_wga


@torch.no_grad()
def feature_stds(model, loader, device, n_max=4000):
    """Per-feature std of phi(x) over the (balanced) validation split."""
    feats = []
    seen = 0
    for x, _y, _c, _g in loader:
        if seen >= n_max:
            break
        x = x[: n_max - seen].to(device)
        f = model.features(x).flatten(1)
        feats.append(f.cpu())
        seen += x.size(0)
    feats = torch.cat(feats)                     # (N, D)
    sigma = feats.std(dim=0, unbiased=True)      # (D,)
    return sigma.clamp(min=1e-6)


def std_backbone_jacobian_batch(model, x_batch, inv_sigma, device):
    """Per-sample standardized Jacobian norms, split causal/spurious."""
    model.eval()
    x = x_batch.detach().clone().to(device).requires_grad_(True)
    feats = model.features(x).flatten(1)          # (B, D)
    B, D = feats.shape

    num_sq = torch.zeros(B, device=device)
    den_sq = torch.zeros(B, device=device)
    for j in range(D):
        grad_j = torch.autograd.grad(
            feats[:, j].sum(), x, retain_graph=(j < D - 1))[0]  # (B,3,28,28)
        w = inv_sigma[j]
        g_causal, g_spurious = split_causal_spurious(grad_j)
        num_sq += (w * w) * g_spurious.flatten(1).pow(2).sum(dim=1)
        den_sq += (w * w) * g_causal.flatten(1).pow(2).sum(dim=1)

    return num_sq.sqrt(), den_sq.sqrt()


def main():
    p = argparse.ArgumentParser('E2b: standardized backbone Jacobian')
    p.add_argument('--checkpoint', type=str, required=True)
    p.add_argument('--data_root', type=str, default='./data')
    p.add_argument('--output', type=str, required=True)
    p.add_argument('--seed', type=int, default=None)
    p.add_argument('--batch_size', type=int, default=128)
    p.add_argument('--n_samples', type=int, default=1000)
    p.add_argument('--gpu', type=int, default=0)
    args = p.parse_args()

    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = SmallCNN().to(device)
    model.load_state_dict(ckpt['model'])
    model.eval()

    seed = args.seed if args.seed is not None else ckpt.get('args', {}).get('seed', 42)
    lam = ckpt.get('args', {}).get('lam', None)
    method = ckpt.get('args', {}).get('method', None)
    print(f"Ckpt: {args.checkpoint}  method={method} lam={lam} seed={seed}")

    # sigma from the balanced val split (what DFR standardizes on)
    val_ds = ColoredMNIST(args.data_root, 'val', 0.5, seed)
    val_loader = DataLoader(val_ds, args.batch_size, shuffle=False)
    sigma = feature_stds(model, val_loader, device).to(device)
    inv_sigma = 1.0 / sigma
    print(f"sigma: min={sigma.min():.4f} median={sigma.median():.4f} "
          f"max={sigma.max():.4f}")

    test_ds = ColoredMNIST(args.data_root, 'test', 0.5, seed)
    test_loader = DataLoader(test_ds, args.batch_size, shuffle=False)
    mean_acc, wga, group_acc = evaluate_wga(model, test_loader, device)
    print(f"WGA: {wga:.2f}%")

    n = min(args.n_samples, len(test_ds))
    nums, dens = [], []
    seen = 0
    for x, _y, _c, _g in test_loader:
        if seen >= n:
            break
        take = min(x.size(0), n - seen)
        num_b, den_b = std_backbone_jacobian_batch(model, x[:take],
                                                   inv_sigma, device)
        nums.append(num_b.detach().cpu())
        dens.append(den_b.detach().cpu())
        seen += take
    nums = torch.cat(nums)
    dens = torch.cat(dens)
    ratios = nums / (dens + 1e-6)
    print(f"std backbone ||J_s|| : mean={nums.mean():.4f}")
    print(f"std backbone ||J_c|| : mean={dens.mean():.4f}")
    print(f"std backbone ratio   : mean={ratios.mean():.4f}")

    out = {
        'checkpoint': args.checkpoint, 'method': method, 'lam': lam,
        'seed': seed, 'n_samples': int(n),
        'metrics': {
            'wga': wga, 'mean_acc': mean_acc,
            'std_num_mean': float(nums.mean()),
            'std_num_std': float(nums.std()),
            'std_den_mean': float(dens.mean()),
            'std_den_std': float(dens.std()),
            'std_ratio_mean': float(ratios.mean()),
            'sigma_min': float(sigma.min()),
            'sigma_median': float(sigma.median()),
            'sigma_max': float(sigma.max()),
        },
    }
    os.makedirs(os.path.dirname(args.output) or '.', exist_ok=True)
    with open(args.output, 'w') as f:
        json.dump(out, f, indent=2)
    print(f"Saved -> {args.output}")


if __name__ == '__main__':
    main()
