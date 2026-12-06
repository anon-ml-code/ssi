"""
Backbone Jacobian measurement (paper Appendix D) (attribution/mechanism ablation)
====================================================================
This script closes the gap empirically: for each trained CMNIST
checkpoint it computes the BACKBONE (penultimate, 128-dim, pre-head)
feature Jacobian split into causal/spurious components:

  backbone_num_i = || P_s J_phi(x_i) ||_F   (spurious-direction)
  backbone_den_i = || P_c J_phi(x_i) ||_F   (causal-direction)

where J_phi(x) in R^{128 x (3*28*28)} is the EXACT Jacobian of
phi(x) = model.features(x).flatten(1) w.r.t. the input, and P_c / P_s
project per-pixel onto the grayscale axis u_c=(1,1,1)/sqrt(3) and its
2D orthogonal complement (same decomposition as eval_ssi_kl_wga.py).

Exact computation: one backward pass per feature coordinate per batch
(sum over batch gives per-sample rows because samples are independent).
128 backwards x ~8 batches per checkpoint -> seconds on a GPU.

Output JSON mirrors the p13 metrics format so the same aggregation /
Spearman machinery applies.

Usage:
  python eval_backbone_jacobian.py \
      --checkpoint checkpoints_cmnist_aug_lam05/crs_lam0.5_seed42.pt \
      --output e2_backbone_metrics/crs_lam05_seed42.json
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


def backbone_jacobian_batch(model, x_batch, device):
    """
    Exact per-sample backbone Jacobian norms, split causal/spurious.

    Returns (num, den) of shape (B,):
      num_i = || P_s J_phi(x_i) ||_F ,  den_i = || P_c J_phi(x_i) ||_F.
    """
    model.eval()
    x = x_batch.detach().clone().to(device).requires_grad_(True)
    feats = model.features(x).flatten(1)          # (B, D) penultimate
    B, D = feats.shape

    num_sq = torch.zeros(B, device=device)
    den_sq = torch.zeros(B, device=device)
    for j in range(D):
        # grad of sum_i feats[i, j] gives row j of each sample's Jacobian
        grad_j = torch.autograd.grad(
            feats[:, j].sum(), x, retain_graph=(j < D - 1))[0]  # (B,3,28,28)
        g_causal, g_spurious = split_causal_spurious(grad_j)
        num_sq += g_spurious.flatten(1).pow(2).sum(dim=1)
        den_sq += g_causal.flatten(1).pow(2).sum(dim=1)

    return num_sq.sqrt(), den_sq.sqrt()


def main():
    p = argparse.ArgumentParser('E2: backbone Jacobian causal/spurious split')
    p.add_argument('--checkpoint', type=str, required=True)
    p.add_argument('--data_root', type=str, default='./data')
    p.add_argument('--output', type=str, required=True)
    p.add_argument('--seed', type=int, default=None)
    p.add_argument('--batch_size', type=int, default=128)
    p.add_argument('--n_samples', type=int, default=1000,
                   help='Test samples for the Jacobian (matches p13: 1000).')
    p.add_argument('--gpu', type=int, default=0)
    args = p.parse_args()

    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    print(f"Device : {device}")
    print(f"Ckpt   : {args.checkpoint}")

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = SmallCNN().to(device)
    model.load_state_dict(ckpt['model'])
    model.eval()

    seed = args.seed
    if seed is None:
        seed = ckpt.get('args', {}).get('seed', 42)
    ckpt_args = ckpt.get('args', {})
    lam = ckpt_args.get('lam', None)
    method = ckpt_args.get('method', None)
    print(f"Method : {method}  lambda={lam}  seed={seed}")

    test_ds = ColoredMNIST(args.data_root, 'test', 0.5, seed)
    test_loader = DataLoader(test_ds, args.batch_size, shuffle=False)

    # WGA (for per-checkpoint correlation downstream)
    mean_acc, wga, group_acc = evaluate_wga(model, test_loader, device)
    print(f"WGA    : {wga:.2f}%   mean acc: {mean_acc:.2f}%")

    # Backbone Jacobian on first n_samples
    n = min(args.n_samples, len(test_ds))
    nums, dens = [], []
    seen = 0
    for x, _y, _c, _g in test_loader:
        if seen >= n:
            break
        take = min(x.size(0), n - seen)
        num_b, den_b = backbone_jacobian_batch(model, x[:take], device)
        nums.append(num_b.detach().cpu())
        dens.append(den_b.detach().cpu())
        seen += take
        print(f"  backbone Jacobian: {seen}/{n}", end='\r')
    print()
    nums = torch.cat(nums)
    dens = torch.cat(dens)
    ratios = nums / (dens + 1e-6)
    print(f"backbone ||J_s||_F : mean={nums.mean():.4f}  std={nums.std():.4f}")
    print(f"backbone ||J_c||_F : mean={dens.mean():.4f}  std={dens.std():.4f}")
    print(f"backbone ratio     : mean={ratios.mean():.4f}")

    out = {
        'checkpoint': args.checkpoint,
        'method': method, 'lam': lam, 'seed': seed,
        'n_samples': int(n),
        'metrics': {
            'wga': wga, 'mean_acc': mean_acc, 'group_acc': group_acc,
            'backbone_num_mean': float(nums.mean()),
            'backbone_num_std': float(nums.std()),
            'backbone_den_mean': float(dens.mean()),
            'backbone_den_std': float(dens.std()),
            'backbone_ratio_mean': float(ratios.mean()),
        },
        'per_sample': {
            'backbone_num': nums.tolist(),
            'backbone_den': dens.tolist(),
        },
    }
    os.makedirs(os.path.dirname(args.output) or '.', exist_ok=True)
    with open(args.output, 'w') as f:
        json.dump(out, f, indent=2)
    print(f"Saved -> {args.output}")


if __name__ == '__main__':
    main()
