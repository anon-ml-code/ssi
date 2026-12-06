"""
CMNIST: stochastic tau-augmentation baseline (paper Appendix P) (attribution/mechanism ablation)
=========================================================================
This trains ERM where the SSI augmentation tau (channel-mean grayscale)
is applied as STANDARD stochastic data augmentation -- each image is
replaced by tau(x) with probability p_aug -- with NO consistency (KL)
term. Identical pipeline to train_cmnist.py (SmallCNN, Adam, lr 1e-3,
wd 1e-4, cosine, 50 epochs, batch 256, final-epoch checkpoint).

Isolates the question: is the KL-consistency structure needed, or does
mere exposure to tau(x) suffice?

  p_aug=0.5 : standard stochastic augmentation (primary)
  p_aug=1.0 : train entirely on tau(x) ("remove the shortcut from the
              data"); secondary reference point

Usage:
  python train_cmnist_tau_aug.py --seed 42 --p_aug 0.5 \
      --save_dir ./checkpoints_cmnist_tau_aug
"""

import argparse
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_cmnist import (ColoredMNIST, SmallCNN, grayscale,
                          evaluate, print_results)


def train_tau_aug_epoch(model, loader, optimizer, device, p_aug, gen):
    """ERM with tau applied as stochastic per-sample augmentation."""
    model.train()
    total = 0.0
    for x, y, _c, _g in loader:
        x, y = x.to(device), y.to(device)
        if p_aug >= 1.0:
            x = grayscale(x)
        elif p_aug > 0.0:
            mask = (torch.rand(x.size(0), generator=gen, device=device)
                    < p_aug)
            if mask.any():
                x = x.clone()
                x[mask] = grayscale(x[mask])
        loss = F.cross_entropy(model(x), y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += loss.item()
    return total / len(loader)


def main():
    parser = argparse.ArgumentParser('E1 CMNIST: tau-augmentation ERM')
    parser.add_argument('--data_root', type=str, default='./data')
    parser.add_argument('--save_dir', type=str,
                        default='./checkpoints_cmnist_tau_aug')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--wd', type=float, default=1e-4)
    parser.add_argument('--p_aug', type=float, default=0.5,
                        help='Probability of replacing x by tau(x).')
    parser.add_argument('--spurious_prob', type=float, default=0.95)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(f'cuda:{args.gpu}'
                          if torch.cuda.is_available() else 'cpu')
    method = f'tau_aug_p{args.p_aug}'
    print(f"Device : {device}")
    print(f"Method : {method}  seed={args.seed}")

    os.makedirs(args.save_dir, exist_ok=True)

    train_ds = ColoredMNIST(args.data_root, 'train',
                            args.spurious_prob, args.seed)
    val_ds = ColoredMNIST(args.data_root, 'val', 0.5, args.seed)
    test_ds = ColoredMNIST(args.data_root, 'test', 0.5, args.seed)

    train_loader = DataLoader(train_ds, args.batch_size, shuffle=True,
                              num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_ds, args.batch_size, shuffle=False,
                            num_workers=0, pin_memory=True)
    test_loader = DataLoader(test_ds, args.batch_size, shuffle=False,
                             num_workers=0, pin_memory=True)

    model = SmallCNN().to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr,
                           weight_decay=args.wd)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer,
                                                     T_max=args.epochs)
    gen = torch.Generator(device=device)
    gen.manual_seed(args.seed)

    print(f"{'Epoch':>6} {'Loss':>9} {'Val Avg%':>10} {'Val WGA%':>10}")
    for epoch in range(1, args.epochs + 1):
        loss = train_tau_aug_epoch(model, train_loader, optimizer,
                                   device, args.p_aug, gen)
        scheduler.step()
        if epoch % 10 == 0 or epoch == args.epochs:
            avg, worst, _ = evaluate(model, val_loader, device)
            print(f"{epoch:>6} {loss:>9.4f} {avg:>9.2f}% {worst:>9.2f}%",
                  flush=True)

    avg_val, worst_val, grp_val = evaluate(model, val_loader, device)
    avg_tst, worst_tst, grp_tst = evaluate(model, test_loader, device)
    print_results(method, avg_val, worst_val, avg_tst, worst_tst, grp_tst)

    r = dict(method=method, seed=args.seed, lam=None, p_aug=args.p_aug,
             val_avg=avg_val, val_worst=worst_val, val_group=grp_val,
             test_avg=avg_tst, test_worst=worst_tst, test_group=grp_tst)
    rpath = os.path.join(args.save_dir,
                         f'{method}_seed{args.seed}_results.pt')
    torch.save(r, rpath)
    print(f"Results saved -> {rpath}")

    ckpt = os.path.join(args.save_dir, f'{method}_seed{args.seed}.pt')
    torch.save({'model': model.state_dict(), 'args': vars(args)}, ckpt)
    print(f"Checkpoint saved -> {ckpt}")


if __name__ == '__main__':
    main()
