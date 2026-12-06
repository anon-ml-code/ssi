"""
CelebA: tau-augmentation baselines (paper Table 6 / Appendix P) (attribution/mechanism ablation)
=========================================================================
ERM where the SSI tau set (erase / blur / grayscale, the K=3 'multi'
proxy used by the submitted CelebA SSI results) is applied as STANDARD
stochastic data augmentation: each image is replaced, with probability
p_aug, by tau_k(x) for a uniformly chosen k in {erase, blur, grayscale}.
NO consistency (KL) term. Identical pipeline to train_celeba.py
(ResNet-50 ImageNet init, SGD momentum 0.9, lr 1e-3, wd 1e-4, cosine,
50 epochs, batch 64, final-epoch checkpoint). DFR refit afterwards via
the unchanged finetune_fc_celeba.py.

Isolates: is the KL-consistency structure needed, or does mere
exposure to tau(x) suffice?

Usage:
  python train_celeba_tau_aug.py --data_root /path/to/data/celeba \
      --save_dir checkpoints_celeba_tau_aug_seed42 --seed 42 --p_aug 0.5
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
from train_celeba import (CelebADataset, TRAIN_TF, EVAL_TF, get_resnet50,
                          proxy_erase, proxy_blur, proxy_grayscale,
                          evaluate, print_results, save_results)

_DEFAULT_WORKERS = 0 if sys.platform == 'win32' else 4
_PROXIES = (proxy_erase, proxy_blur, proxy_grayscale)


def tau_augment_batch(x, p_aug):
    """
    Replace each sample, w.p. p_aug, by tau_k(x) with k uniform over the
    K=3 SSI proxy set. Proxies operate on normalized tensors, exactly as
    inside compute_crs during SSI training.
    """
    B = x.size(0)
    mask = torch.rand(B, device=x.device) < p_aug
    if not mask.any():
        return x
    x = x.clone()
    idx = mask.nonzero(as_tuple=True)[0]
    # Assign each selected sample to one of the 3 proxies uniformly.
    assign = torch.randint(0, len(_PROXIES), (idx.numel(),), device=x.device)
    for k, proxy in enumerate(_PROXIES):
        sel = idx[assign == k]
        if sel.numel() > 0:
            x[sel] = proxy(x[sel])
    return x


def train_tau_aug_epoch(model, loader, optimizer, device, p_aug):
    model.train()
    total = 0.0
    for x, y, _a, _group in loader:
        x, y = x.to(device), y.to(device)
        x = tau_augment_batch(x, p_aug)
        loss = F.cross_entropy(model(x), y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += loss.item()
    return total / len(loader)


def train_fourview_epoch(model, loader, optimizer, device):
    """
    ERM on the same 4 inputs SSI sees (clean + erase + blur + grayscale)
    with averaged cross-entropy — the exact 'erm_spu' baseline form
    already run on Waterbirds (phase_b). Same data distribution and
    compute as SSI, no consistency term.
    """
    model.train()
    total = 0.0
    for x, y, _a, _group in loader:
        x, y = x.to(device), y.to(device)
        loss = (F.cross_entropy(model(x), y)
                + F.cross_entropy(model(proxy_erase(x)), y)
                + F.cross_entropy(model(proxy_blur(x)), y)
                + F.cross_entropy(model(proxy_grayscale(x)), y)) / 4.0
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += loss.item()
    return total / len(loader)


def main():
    parser = argparse.ArgumentParser('E1 CelebA: tau-augmentation ERM')
    parser.add_argument('--data_root', type=str, required=True)
    parser.add_argument('--save_dir', type=str,
                        default='./checkpoints_celeba_tau_aug')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--wd', type=float, default=1e-4)
    parser.add_argument('--p_aug', type=float, default=0.5)
    parser.add_argument('--mode', type=str, default='replace',
                        choices=['replace', 'fourview'],
                        help="'replace': stochastic tau replacement w.p. "
                             "p_aug. 'fourview': erm_spu form (clean+3 "
                             "views, averaged CE; Waterbirds parity).")
    parser.add_argument('--num_workers', type=int, default=_DEFAULT_WORKERS)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--save_every', type=int, default=5,
                        help='Save a resume checkpoint every N epochs (0 = off)')
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    device = torch.device(f'cuda:{args.gpu}'
                          if torch.cuda.is_available() else 'cpu')
    print(f"Device : {device}")
    method = 'tau_aug' if args.mode == 'replace' else 'tau_aug4v'
    print(f"Method : {method} (mode={args.mode}, p={args.p_aug})  "
          f"seed={args.seed}")

    os.makedirs(args.save_dir, exist_ok=True)

    print("Loading CelebA datasets...")
    train_ds = CelebADataset(args.data_root, 'train', TRAIN_TF)
    val_ds = CelebADataset(args.data_root, 'val', EVAL_TF)
    test_ds = CelebADataset(args.data_root, 'test', EVAL_TF)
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
    start_epoch = 1

    # Resume support (mirrors train_celeba.py)
    resume_path = os.path.join(args.save_dir,
                               f'resume_{method}_seed{args.seed}.pt')
    if os.path.isfile(resume_path):
        ckpt = torch.load(resume_path, map_location=device,
                          weights_only=False)
        model.load_state_dict(ckpt['model'])
        optimizer.load_state_dict(ckpt['optimizer'])
        scheduler.load_state_dict(ckpt['scheduler'])
        start_epoch = ckpt['epoch'] + 1
        print(f"Resumed from epoch {ckpt['epoch']} ({resume_path})")

    print(f"{'Epoch':>6} {'Loss':>9} {'Val Avg%':>10} {'Val Worst%':>12}")
    for epoch in range(start_epoch, args.epochs + 1):
        if args.mode == 'fourview':
            loss = train_fourview_epoch(model, train_loader, optimizer,
                                        device)
        else:
            loss = train_tau_aug_epoch(model, train_loader, optimizer,
                                       device, args.p_aug)
        scheduler.step()
        if epoch % 10 == 0 or epoch == args.epochs:
            avg, worst, _ = evaluate(model, val_loader, device)
            print(f"{epoch:>6} {loss:>9.4f} {avg:>9.2f}% {worst:>11.2f}%",
                  flush=True)
        if args.save_every > 0 and epoch % args.save_every == 0:
            torch.save({'epoch': epoch, 'model': model.state_dict(),
                        'optimizer': optimizer.state_dict(),
                        'scheduler': scheduler.state_dict(),
                        'args': vars(args)}, resume_path)
            print(f"  [checkpoint saved at epoch {epoch}]", flush=True)

    avg_val, worst_val, grp_val = evaluate(model, val_loader, device)
    avg_tst, worst_tst, grp_tst = evaluate(model, test_loader, device)
    print_results(method, avg_val, worst_val, avg_tst, worst_tst,
                  grp_tst)
    save_results(args.save_dir, method, args.seed, None,
                 avg_val, worst_val, avg_tst, worst_tst, grp_val, grp_tst)

    ckpt_path = os.path.join(args.save_dir, f'{method}_seed{args.seed}.pt')
    torch.save({'model': model.state_dict(), 'args': vars(args)},
               ckpt_path)
    print(f"Checkpoint saved -> {ckpt_path}")


if __name__ == '__main__':
    main()
