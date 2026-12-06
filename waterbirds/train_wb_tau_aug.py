"""
Waterbirds: stochastic tau-augmentation baseline (paper Appendix P) (Table 6 / Appendix P)
============================================================================
ERM where each image is replaced, w.p. p_aug=0.5, by tau_k(x) for a
uniformly chosen k in {erase, blur, grayscale} (the K=3 SSI proxy set).
No consistency term, ~1x compute. Mirrors celeba/train_celeba_tau_aug.py
mode='replace'. Pipeline identical to train_waterbirds.py (ResNet-50
ImageNet init, SGD momentum 0.9, lr 1e-3, wd 1e-4, cosine, 100 epochs,
batch 64, final-epoch checkpoint). DFR via unchanged
finetune_fc_waterbirds.py.

Usage:
  python train_wb_tau_aug.py --data_root <wb_root> --save_dir <dir> --seed 42
"""

import argparse
import os
import random
import sys

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_waterbirds import (WaterbirdsDataset, TRAIN_TF, EVAL_TF,
                              get_resnet50, proxy_erase, proxy_blur,
                              proxy_grayscale, evaluate, print_results,
                              save_results)

_DEFAULT_WORKERS = 0 if sys.platform == 'win32' else 4
_PROXIES = (proxy_erase, proxy_blur, proxy_grayscale)


def tau_augment_batch(x, p_aug):
    B = x.size(0)
    mask = torch.rand(B, device=x.device) < p_aug
    if not mask.any():
        return x
    x = x.clone()
    idx = mask.nonzero(as_tuple=True)[0]
    assign = torch.randint(0, len(_PROXIES), (idx.numel(),),
                           device=x.device)
    for k, proxy in enumerate(_PROXIES):
        sel = idx[assign == k]
        if sel.numel() > 0:
            x[sel] = proxy(x[sel])
    return x


def train_tau_aug_epoch(model, loader, optimizer, device, p_aug):
    model.train()
    total = 0.0
    for x, y, _place, _group in loader:
        x, y = x.to(device), y.to(device)
        x = tau_augment_batch(x, p_aug)
        loss = F.cross_entropy(model(x), y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += loss.item()
    return total / len(loader)


def main():
    parser = argparse.ArgumentParser('E1 Waterbirds: stochastic tau-aug ERM')
    parser.add_argument('--data_root', type=str, required=True)
    parser.add_argument('--save_dir', type=str,
                        default='./checkpoints_wb_tau_aug')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--wd', type=float, default=1e-4)
    parser.add_argument('--p_aug', type=float, default=0.5)
    parser.add_argument('--num_workers', type=int, default=_DEFAULT_WORKERS)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    device = torch.device(f'cuda:{args.gpu}'
                          if torch.cuda.is_available() else 'cpu')
    method = 'tau_aug'
    print(f"Device : {device}\nMethod : {method} (p={args.p_aug})  "
          f"seed={args.seed}")

    os.makedirs(args.save_dir, exist_ok=True)
    train_ds = WaterbirdsDataset(args.data_root, 'train', TRAIN_TF)
    val_ds = WaterbirdsDataset(args.data_root, 'val', EVAL_TF)
    test_ds = WaterbirdsDataset(args.data_root, 'test', EVAL_TF)
    print(f"  Train: {len(train_ds):,}  Val: {len(val_ds):,}  "
          f"Test: {len(test_ds):,}")

    nw = args.num_workers
    train_loader = DataLoader(train_ds, args.batch_size, shuffle=True,
                              num_workers=nw, pin_memory=True)
    val_loader = DataLoader(val_ds, args.batch_size, shuffle=False,
                            num_workers=nw, pin_memory=True)
    test_loader = DataLoader(test_ds, args.batch_size, shuffle=False,
                             num_workers=nw, pin_memory=True)

    model = get_resnet50().to(device)
    optimizer = optim.SGD(model.parameters(), lr=args.lr,
                          weight_decay=args.wd, momentum=0.9)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer,
                                                     T_max=args.epochs)

    print(f"{'Epoch':>6} {'Loss':>9} {'Val Avg%':>10} {'Val Worst%':>12}")
    for epoch in range(1, args.epochs + 1):
        loss = train_tau_aug_epoch(model, train_loader, optimizer, device,
                                   args.p_aug)
        scheduler.step()
        if epoch % 10 == 0 or epoch == args.epochs:
            avg, worst, _ = evaluate(model, val_loader, device)
            print(f"{epoch:>6} {loss:>9.4f} {avg:>9.2f}% {worst:>11.2f}%",
                  flush=True)

    avg_val, worst_val, grp_val = evaluate(model, val_loader, device)
    avg_tst, worst_tst, grp_tst = evaluate(model, test_loader, device)
    print_results(method, avg_val, worst_val, avg_tst, worst_tst, grp_tst)
    save_results(args.save_dir, method, args.seed, None,
                 avg_val, worst_val, avg_tst, worst_tst, grp_val, grp_tst)

    ckpt = os.path.join(args.save_dir, f'{method}_seed{args.seed}.pt')
    torch.save({'model': model.state_dict(), 'args': vars(args)}, ckpt)
    print(f"Checkpoint saved -> {ckpt}")


if __name__ == '__main__':
    main()
