"""
CMNIST SSI Proxy Validation (P1-3)
===================================
Loads a trained CMNIST checkpoint and computes 5 metrics on the test set:

  1. WGA               - Worst-group accuracy (empirical performance)
  2. mean_acc          - Overall test accuracy
  3. KL_proxy          - KL(softmax(f(x)) || softmax(f(tau(x)))) with
                         tau = channel-mean grayscale (the paper's proxy)
  4. SSI_numerator     - E_x ||nabla_{x_s} f(x)||_F, where x_s is the
                         2D per-pixel subspace orthogonal to u_c=(1,1,1)/sqrt(3)
  5. SSI_denominator   - E_x ||nabla_{x_c} f(x)||_F, projection onto u_c
  6. SSI_ratio         - E_x [ ||nabla_{x_s}||_F / (||nabla_{x_c}||_F + eps) ]

Rationale (P1-3 spec, replaces demoted Theorem 1):
  In our CMNIST the causal direction per pixel is exactly the grayscale
  axis u_c=(1,1,1)/sqrt(3) (digit intensity is invariant across R/G/B
  balance), while the spurious information lives entirely in the 2D
  orthogonal complement (which channel carries signal). This gives us
  a KNOWN causal/spurious split by construction, allowing us to measure
  the TRUE SSI ratio (Definition 1) and verify it correlates with the
  KL proxy (Prop 1) and with WGA (the empirical version of the
  demoted Theorem 1).

Usage:
  python eval_ssi_kl_wga.py \
      --checkpoint checkpoints_cmnist_aug_lam05/crs_lam0.5_seed42.pt \
      --output metrics_lam05_seed42.json

Then aggregate across all (lambda, seed) with plot_p13_correlations.py.
"""

import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_cmnist import ColoredMNIST, SmallCNN, grayscale


# ──────────────────────────────────────────────
# 1. Per-pixel causal/spurious decomposition
# ──────────────────────────────────────────────

# u_c is the per-pixel grayscale-intensity direction (1,1,1)/sqrt(3).
# All information carried by the "digit shape" projects onto u_c; the
# 2D orthogonal complement carries only "which channel is on" = color.
_U_C = torch.tensor([1.0, 1.0, 1.0]) / (3 ** 0.5)   # (3,)


def split_causal_spurious(grad_x, u_c=None):
    """
    Split a per-sample gradient nabla_x f_k(x) of shape (3, 28, 28) into
    causal (grayscale-axis) and spurious (orthogonal-plane) components.

    Args:
        grad_x: tensor of shape (..., 3, 28, 28) — gradients per pixel.
        u_c:    tensor (3,), causal direction. Default (1,1,1)/sqrt(3).

    Returns:
        grad_causal:   same shape as grad_x, projection onto u_c per pixel.
        grad_spurious: same shape, orthogonal complement per pixel.
    """
    if u_c is None:
        u_c = _U_C.to(grad_x.device)
    # inner product per pixel: sum over channel dim
    # grad_x: (..., 3, H, W) ; u_c: (3,)
    proj_scalar = torch.einsum('...chw,c->...hw', grad_x, u_c)  # (..., H, W)
    grad_causal = proj_scalar.unsqueeze(-3) * u_c.view(3, 1, 1)  # (..., 3, H, W)
    grad_spurious = grad_x - grad_causal
    return grad_causal, grad_spurious


# ──────────────────────────────────────────────
# 2. Per-sample true SSI computation
# ──────────────────────────────────────────────

def compute_true_ssi_batch(model, x_batch, device, eps=1e-6):
    """
    For each sample in the batch, compute:
      num_i = ||nabla_{x_s} f(x_i)||_F   (Frobenius over K classes and 3*H*W)
      den_i = ||nabla_{x_c} f(x_i)||_F
      ratio_i = num_i / (den_i + eps)

    Uses full Jacobian per sample (K forward-backward passes per sample).
    For SmallCNN + CMNIST this is fast: K=2, batch<=64 → seconds/batch.

    Returns: (num, den, ratio) each of shape (B,)
    """
    model.eval()
    B = x_batch.size(0)
    K = 2  # binary CMNIST

    nums = torch.zeros(B, device=device)
    dens = torch.zeros(B, device=device)

    for i in range(B):
        x = x_batch[i:i+1].detach().clone().requires_grad_(True)  # (1, 3, 28, 28)
        logits = model(x)  # (1, K)

        grad_per_class = []
        for k in range(K):
            grad_k = torch.autograd.grad(
                logits[0, k], x, retain_graph=(k < K - 1), create_graph=False)[0]
            grad_per_class.append(grad_k.squeeze(0))  # (3, 28, 28)
        J = torch.stack(grad_per_class, dim=0)  # (K, 3, 28, 28)

        g_causal, g_spurious = split_causal_spurious(J)
        nums[i] = g_spurious.norm(p='fro')
        dens[i] = g_causal.norm(p='fro')

    ratios = nums / (dens + eps)
    return nums, dens, ratios


# ──────────────────────────────────────────────
# 3. Per-sample KL proxy
# ──────────────────────────────────────────────

@torch.no_grad()
def compute_kl_proxy_batch(model, x_batch):
    """
    KL(softmax(f(x)) || softmax(f(tau(x)))) per sample.
    tau = channel-mean grayscale (same as train_cmnist.compute_crs).
    Returns tensor of shape (B,).
    """
    model.eval()
    x_gray = grayscale(x_batch)
    logits_clean = model(x_batch)
    logits_gray = model(x_gray)

    log_p_gray = F.log_softmax(logits_gray, dim=1)
    p_clean = F.softmax(logits_clean, dim=1)
    log_p_clean = F.log_softmax(logits_clean, dim=1)

    # KL(clean || gray) per sample = sum_k p_clean_k * (log p_clean_k - log p_gray_k)
    kl_per_sample = (p_clean * (log_p_clean - log_p_gray)).sum(dim=1)
    return kl_per_sample


# ──────────────────────────────────────────────
# 4. WGA / mean-acc evaluation
# ──────────────────────────────────────────────

@torch.no_grad()
def evaluate_wga(model, loader, device, n_groups=4):
    model.eval()
    g_correct = torch.zeros(n_groups)
    g_total = torch.zeros(n_groups)
    total_correct = 0
    total_n = 0
    for x, y, _c, group in loader:
        x, y = x.to(device), y.to(device)
        preds = model(x).argmax(1).cpu()
        y_cpu = y.cpu()
        for g in range(n_groups):
            mask = (group == g)
            g_correct[g] += (preds[mask] == y_cpu[mask]).sum().item()
            g_total[g] += mask.sum().item()
        total_correct += (preds == y_cpu).sum().item()
        total_n += y.size(0)
    group_acc = 100.0 * g_correct / (g_total + 1e-8)
    mean_acc = 100.0 * total_correct / total_n
    wga = group_acc[g_total > 0].min().item()
    return mean_acc, wga, group_acc.tolist()


# ──────────────────────────────────────────────
# 5. Main
# ──────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser('P1-3: SSI/KL/WGA validation on CMNIST')
    p.add_argument('--checkpoint', type=str, required=True,
                   help='Path to a CMNIST checkpoint (state_dict with "model" key)')
    p.add_argument('--data_root', type=str, default='./data')
    p.add_argument('--output', type=str, required=True,
                   help='Output JSON path')
    p.add_argument('--seed', type=int, default=None,
                   help='Test-set seed. If None, tries to read from checkpoint args.')
    p.add_argument('--batch_size', type=int, default=64,
                   help='Batch for KL/WGA. SSI-Jacobian loops per sample regardless.')
    p.add_argument('--n_ssi_samples', type=int, default=1000,
                   help='Number of test samples for SSI Jacobian computation. '
                        'Full test set has 10K; 1000 is a fast subset.')
    p.add_argument('--gpu', type=int, default=0)
    p.add_argument('--num_workers', type=int, default=0)
    args = p.parse_args()

    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    print(f"Device : {device}")
    print(f"Ckpt   : {args.checkpoint}")

    # Load checkpoint
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = SmallCNN().to(device)
    model.load_state_dict(ckpt['model'])
    model.eval()

    # Resolve seed for test-set construction
    seed = args.seed
    if seed is None:
        seed = ckpt.get('args', {}).get('seed', 42)
        print(f"Seed   : {seed} (from checkpoint)")
    else:
        print(f"Seed   : {seed} (from --seed)")

    ckpt_args = ckpt.get('args', {})
    lam = ckpt_args.get('lam', None)
    method = ckpt_args.get('method', None)
    print(f"Method : {method}  lambda={lam}")

    # Test set (WGA-style CMNIST, balanced test env)
    test_ds = ColoredMNIST(args.data_root, 'test', 0.5, seed)
    test_loader = DataLoader(test_ds, args.batch_size, shuffle=False,
                             num_workers=args.num_workers)
    print(f"Test set: {len(test_ds)} samples")

    # ── 1. WGA / mean-acc ──
    mean_acc, wga, group_acc = evaluate_wga(model, test_loader, device)
    print(f"\nWGA          : {wga:.2f}%")
    print(f"Mean acc     : {mean_acc:.2f}%")
    print(f"Group acc    : {['%.1f' % g for g in group_acc]}")

    # ── 2. KL proxy (full test set, fast) ──
    kls = []
    for x, _y, _c, _g in test_loader:
        x = x.to(device)
        kl_batch = compute_kl_proxy_batch(model, x)
        kls.append(kl_batch.cpu())
    kls = torch.cat(kls)
    print(f"\nKL proxy     : mean={kls.mean().item():.4f}  "
          f"std={kls.std().item():.4f}  n={len(kls)}")

    # ── 3. True SSI (subset for speed; per-sample Jacobian) ──
    n_ssi = min(args.n_ssi_samples, len(test_ds))
    ssi_loader = DataLoader(test_ds, args.batch_size, shuffle=False,
                            num_workers=args.num_workers)
    nums, dens, ratios = [], [], []
    seen = 0
    for x, _y, _c, _g in ssi_loader:
        if seen >= n_ssi:
            break
        take = min(args.batch_size, n_ssi - seen)
        x = x[:take].to(device)
        num_b, den_b, rat_b = compute_true_ssi_batch(model, x, device)
        nums.append(num_b.detach().cpu())
        dens.append(den_b.detach().cpu())
        ratios.append(rat_b.detach().cpu())
        seen += take
        print(f"  SSI Jacobian: {seen}/{n_ssi} done", end='\r')
    print()
    nums = torch.cat(nums)
    dens = torch.cat(dens)
    ratios = torch.cat(ratios)
    print(f"SSI num      : mean={nums.mean().item():.4f}  std={nums.std().item():.4f}")
    print(f"SSI den      : mean={dens.mean().item():.4f}  std={dens.std().item():.4f}")
    print(f"SSI ratio    : mean={ratios.mean().item():.4f}  "
          f"median={ratios.median().item():.4f}  std={ratios.std().item():.4f}")

    # ── Save JSON ──
    out = {
        'checkpoint': args.checkpoint,
        'method': method,
        'lam': lam,
        'seed': seed,
        'n_test_wga': len(test_ds),
        'n_ssi_samples': n_ssi,
        'metrics': {
            'wga': wga,
            'mean_acc': mean_acc,
            'group_acc': group_acc,
            'kl_mean': float(kls.mean()),
            'kl_std': float(kls.std()),
            'kl_median': float(kls.median()),
            'ssi_num_mean': float(nums.mean()),
            'ssi_num_std': float(nums.std()),
            'ssi_den_mean': float(dens.mean()),
            'ssi_den_std': float(dens.std()),
            'ssi_ratio_mean': float(ratios.mean()),
            'ssi_ratio_median': float(ratios.median()),
            'ssi_ratio_std': float(ratios.std()),
        },
        # Keep per-sample arrays for later Spearman correlations across
        # checkpoints (aggregate step done by a separate plotter).
        'per_sample': {
            'kl': kls.tolist(),
            'ssi_num': nums.tolist(),
            'ssi_den': dens.tolist(),
            'ssi_ratio': ratios.tolist(),
        },
    }
    os.makedirs(os.path.dirname(args.output) or '.', exist_ok=True)
    with open(args.output, 'w') as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved -> {args.output}")


if __name__ == '__main__':
    main()
