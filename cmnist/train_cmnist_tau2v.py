"""
CMNIST: compute-matched two-view tau baseline (paper Table 6) (Table 6 / Appendix P)
=======================================================================
ERM trained on BOTH views SSI sees on CMNIST (clean + grayscale) with
averaged cross-entropy — same data exposure and same 2x compute as
SSI's K=1 objective, no consistency term. The CMNIST analogue of the
Waterbirds erm_spu / CelebA fourview baseline.

Pipeline identical to train_cmnist.py (SmallCNN, Adam lr 1e-3, wd 1e-4,
cosine, 50 epochs, batch 256, final-epoch checkpoint).

Usage:
  python train_cmnist_tau2v.py --seed 42 --save_dir ./checkpoints_cmnist_tau2v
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


def train_tau2v_epoch(model, loader, optimizer, device):
    """ERM on clean + grayscale views with averaged CE (no consistency)."""
    model.train()
    total = 0.0
    for x, y, _c, _g in loader:
        x, y = x.to(device), y.to(device)
        loss = (F.cross_entropy(model(x), y)
                + F.cross_entropy(model(grayscale(x)), y)) / 2.0
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += loss.item()
    return total / len(loader)


def main():
    parser = argparse.ArgumentParser('E1 CMNIST: 2-view tau baseline')
    parser.add_argument('--data_root', type=str, default='./data')
    parser.add_argument('--save_dir', type=str,
                        default='./checkpoints_cmnist_tau2v')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--wd', type=float, default=1e-4)
    parser.add_argument('--spurious_prob', type=float, default=0.95)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(f'cuda:{args.gpu}'
                          if torch.cuda.is_available() else 'cpu')
    method = 'tau_aug2v'
    print(f"Device : {device}\nMethod : {method}  seed={args.seed}")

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

    print(f"{'Epoch':>6} {'Loss':>9} {'Val Avg%':>10} {'Val WGA%':>10}")
    for epoch in range(1, args.epochs + 1):
        loss = train_tau2v_epoch(model, train_loader, optimizer, device)
        scheduler.step()
        if epoch % 10 == 0 or epoch == args.epochs:
            avg, worst, _ = evaluate(model, val_loader, device)
            print(f"{epoch:>6} {loss:>9.4f} {avg:>9.2f}% {worst:>9.2f}%",
                  flush=True)

    avg_val, worst_val, grp_val = evaluate(model, val_loader, device)
    avg_tst, worst_tst, grp_tst = evaluate(model, test_loader, device)
    print_results(method, avg_val, worst_val, avg_tst, worst_tst, grp_tst)

    r = dict(method=method, seed=args.seed, lam=None,
             val_avg=avg_val, val_worst=worst_val, val_group=grp_val,
             test_avg=avg_tst, test_worst=worst_tst, test_group=grp_tst)
    torch.save(r, os.path.join(args.save_dir,
                               f'{method}_seed{args.seed}_results.pt'))
    torch.save({'model': model.state_dict(), 'args': vars(args)},
               os.path.join(args.save_dir, f'{method}_seed{args.seed}.pt'))
    print("Saved.")


if __name__ == '__main__':
    main()
