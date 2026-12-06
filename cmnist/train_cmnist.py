"""
CMNIST — Augmentation-Based CRS Validation
===========================================
Spurious feature: digit COLOR (red vs green).
Causal feature  : digit SHAPE (the actual digit).

CRS proxy: grayscale conversion.
  x_spu = channel_mean(x).expand(3 channels)  ← removes all color information
  CRS   = KL( f_θ(x_spu) ‖ f_θ(x) )

  Minimising CRS forces f_θ to be COLOR-INVARIANT:
  predictions on grayscale must match predictions on colored input.
  A color-invariant model ignores the spurious attribute → better WGA.

Key advantage over ERM-gradient proxy:
  No ERM proxy model needed. No assumption about when/whether ERM shortcuts.
  The augmentation (grayscale) directly and perfectly removes the spurious
  attribute. Computationally: just 2 forward passes, no gradient proxy.

Dataset:
  y     = int(digit >= 5)      (binary: low / high)
  color = spurious cue          (0=red, 1=green)
  Train : P(color = y) = 0.95  (strong spurious correlation)
  Val   : P(color = y) = 0.50  (balanced)
  Test  : P(color = y) = 0.50  (balanced)

Groups: 0=(y=0,red)  1=(y=0,green)  2=(y=1,red)  3=(y=1,green)
"""

import argparse
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, transforms

_DEFAULT_WORKERS = 0 if sys.platform == 'win32' else 4


# ──────────────────────────────────────────────
# 1. Dataset
# ──────────────────────────────────────────────

class ColoredMNIST(Dataset):
    """
    Colored MNIST with spurious color-label correlation.

    Images: 3×28×28 in [0, 1].
      color=0 (red)  : R = digit grayscale, G=B=0
      color=1 (green): G = digit grayscale, R=B=0

    spurious_prob: P(color = y). Use 0.95 for train, 0.5 for val/test.
    """

    def __init__(self, root, split='train', spurious_prob=0.95, seed=42):
        rng = np.random.RandomState(seed)

        use_train = (split in ('train', 'val'))
        raw = datasets.MNIST(root, train=use_train, download=True)

        idxs = np.arange(len(raw))
        if use_train:
            rng.shuffle(idxs)
            cut = int(0.8 * len(raw))
            idxs = idxs[:cut] if split == 'train' else idxs[cut:]

        to_tensor = transforms.ToTensor()
        self.items = []
        for i in idxs:
            img_pil, digit = raw[i]
            y = int(digit >= 5)
            p = spurious_prob if split == 'train' else 0.5
            color = y if rng.random() < p else (1 - y)
            group = 2 * y + color

            img = to_tensor(img_pil)                   # (1, 28, 28) in [0,1]
            rgb = img.expand(3, -1, -1).clone()
            if color == 0:   # red
                rgb[1] = 0.0; rgb[2] = 0.0
            else:            # green
                rgb[0] = 0.0; rgb[2] = 0.0

            self.items.append((rgb, y, color, group))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.items[idx]


# ──────────────────────────────────────────────
# 2. Model
# ──────────────────────────────────────────────

class SmallCNN(nn.Module):
    """Lightweight ConvNet for 3×28×28 CMNIST images."""
    def __init__(self, num_classes=2):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Linear(128, num_classes)

    def forward(self, x):
        return self.classifier(self.features(x).flatten(1))


# ──────────────────────────────────────────────
# 3. Augmentation-Based CRS
# ──────────────────────────────────────────────

def grayscale(x):
    """
    Convert 3-channel image to grayscale (channel mean), still 3 channels.
    For CMNIST: red [v,0,0] and green [0,v,0] both become [v/3, v/3, v/3].
    Result: red and green images look identical → model forced to ignore color.
    Works in any pixel-value range (no de-normalization needed).
    """
    return x.mean(dim=1, keepdim=True).expand_as(x).detach().clone()


def compute_crs(model, x, logits_clean=None):
    """
    Augmentation-based CRS for CMNIST.

    Spurious augmentation: grayscale (removes all color information).
    CRS = KL( f_θ(grayscale(x)) ‖ f_θ(x) )

    Interpretation:
      High CRS → model predictions change when color is removed → relies on color
      Low  CRS → model predictions stable without color → uses shape instead

    Minimising CRS forces the model to make the same prediction on colored and
    grayscale inputs, i.e., to classify by digit shape (causal), not color (spurious).

    No ERM proxy, no gradient computation — just 2 forward passes.
    """
    x_gray = grayscale(x)                                  # (B, 3, 28, 28)

    if logits_clean is None:
        logits_clean = model(x).detach()
    logits_gray = model(x_gray)

    return F.kl_div(
        F.log_softmax(logits_gray, dim=1),
        F.softmax(logits_clean, dim=1),
        reduction='batchmean',
    )


# ──────────────────────────────────────────────
# 4. Training Loops
# ──────────────────────────────────────────────

def train_erm_epoch(model, loader, optimizer, device):
    model.train()
    total = 0.0
    for x, y, _c, _g in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        loss = F.cross_entropy(model(x), y)
        loss.backward()
        optimizer.step()
        total += loss.item()
    return total / len(loader)


def train_irm_epoch(model, loader, optimizer, device, lam_irm):
    model.train()
    total = 0.0
    for x, y, _c, _g in loader:
        x, y = x.to(device), y.to(device)
        B, h = x.size(0), x.size(0) // 2
        e1, e2 = torch.arange(h), torch.arange(h, B)
        erm_loss = F.cross_entropy(model(x), y)

        def _penalty(lx, ly):
            s = torch.ones(1, requires_grad=True, device=device)
            g = torch.autograd.grad(F.cross_entropy(lx * s, ly), s,
                                    create_graph=True)[0]
            return (g ** 2).sum()

        penalty = _penalty(model(x[e1]), y[e1]) + _penalty(model(x[e2]), y[e2])
        loss = erm_loss + lam_irm * penalty
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += loss.item()
    return total / len(loader)


def train_groupdro_epoch(model, loader, optimizer, device,
                         group_weights, eta=0.01, n_groups=4):
    model.train()
    total = 0.0
    for x, y, _c, group in loader:
        x, y, group = x.to(device), y.to(device), group.to(device)
        per_sample = F.cross_entropy(model(x), y, reduction='none')
        g_losses = torch.zeros(n_groups, device=device)
        for g in range(n_groups):
            mask = (group == g)
            if mask.any():
                g_losses[g] = per_sample[mask].mean()
        group_weights = group_weights * torch.exp(eta * g_losses.detach())
        group_weights = group_weights / group_weights.sum()
        loss = (group_weights * g_losses).sum()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += loss.item()
    return total / len(loader), group_weights


def train_crs_epoch(model, loader, optimizer, device, lam):
    """
    CRS: CE(f(x), y) + λ · KL(f(grayscale(x)) ‖ f(x))
    No ERM proxy needed. Two forward passes per batch.
    """
    model.train()
    total = 0.0
    for x, y, _c, _g in loader:
        x, y = x.to(device), y.to(device)
        logits    = model(x)
        task_loss = F.cross_entropy(logits, y)
        crs_loss  = compute_crs(model, x, logits_clean=logits.detach())
        loss = task_loss + lam * crs_loss
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += loss.item()
    return total / len(loader)


# ──────────────────────────────────────────────
# 4b. JTT (Liu et al., 2021): two-stage error-set upweighting
# ──────────────────────────────────────────────

@torch.no_grad()
def identify_jtt_error_set(model, dataset, device, batch_size, num_workers):
    """JTT stage 1→2: bool mask of training-set misclassifications."""
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, pin_memory=True)
    misclassified = []
    for x, y, _c, _g in loader:
        x, y = x.to(device), y.to(device)
        preds = model(x).argmax(1)
        misclassified.append((preds != y).cpu())
    return torch.cat(misclassified)


def make_jtt_stage2_loader(dataset, error_mask, batch_size, num_workers,
                           lam_up=100.0, seed=42):
    """JTT stage 2: WeightedRandomSampler upweighting error-set examples."""
    from torch.utils.data import WeightedRandomSampler
    weights = torch.where(error_mask, torch.tensor(lam_up),
                                       torch.tensor(1.0)).double()
    g = torch.Generator(); g.manual_seed(seed)
    sampler = WeightedRandomSampler(weights, len(weights),
                                    replacement=True, generator=g)
    return DataLoader(dataset, batch_size=batch_size, sampler=sampler,
                      num_workers=num_workers, pin_memory=True)


# ──────────────────────────────────────────────
# 5. Evaluation
# ──────────────────────────────────────────────

@torch.no_grad()
def evaluate(model, loader, device, n_groups=4):
    model.eval()
    g_correct = torch.zeros(n_groups)
    g_total   = torch.zeros(n_groups)
    for x, y, _c, group in loader:
        x, y = x.to(device), y.to(device)
        preds  = model(x).argmax(1).cpu()
        y_cpu  = y.cpu()
        for g in range(n_groups):
            mask         = (group == g)
            g_correct[g] += (preds[mask] == y_cpu[mask]).sum().item()
            g_total[g]   += mask.sum().item()
    group_acc = 100.0 * g_correct / (g_total + 1e-8)
    avg_acc   = 100.0 * g_correct.sum() / g_total.sum()
    worst_acc = group_acc[g_total > 0].min().item()
    return avg_acc.item(), worst_acc, group_acc.tolist()


# ──────────────────────────────────────────────
# 6. Helpers
# ──────────────────────────────────────────────

def print_results(method, avg_val, worst_val, avg_tst, worst_tst, grp_tst):
    names = ['y=0,red', 'y=0,green', 'y=1,red', 'y=1,green']
    print(f"\n{'─'*50}")
    print(f"  Method : {method.upper()}")
    print(f"  Val    : Avg={avg_val:.1f}%   WGA={worst_val:.1f}%")
    print(f"  Test   : Avg={avg_tst:.1f}%   WGA={worst_tst:.1f}%")
    print(f"  Test per-group:")
    for name, acc in zip(names, grp_tst):
        print(f"    {name}: {acc:.1f}%")
    print(f"{'─'*50}")


def save_results(save_dir, method, seed, lam,
                 avg_val, worst_val, avg_tst, worst_tst, grp_val, grp_tst):
    r = dict(method=method, seed=seed, lam=lam,
             val_avg=avg_val,  val_worst=worst_val,  val_group=grp_val,
             test_avg=avg_tst, test_worst=worst_tst, test_group=grp_tst)
    path = os.path.join(save_dir, f'{method}_seed{seed}_results.pt')
    torch.save(r, path)
    print(f"Results saved → {path}")


# ──────────────────────────────────────────────
# 7. Main
# ──────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser('CMNIST Augmentation-Based CRS')
    parser.add_argument('--method',      type=str,  default='crs',
                        choices=['erm', 'irm', 'groupdro', 'crs', 'jtt'])
    parser.add_argument('--data_root',   type=str,  default='./data')
    parser.add_argument('--save_dir',    type=str,  default='./checkpoints_cmnist')
    parser.add_argument('--epochs',      type=int,  default=50)
    parser.add_argument('--batch_size',  type=int,  default=256)
    parser.add_argument('--lr',          type=float, default=1e-3)
    parser.add_argument('--wd',          type=float, default=1e-4)
    parser.add_argument('--lam',         type=float, default=1.0,
                        help='CRS regularization weight λ')
    parser.add_argument('--lam_irm',     type=float, default=1.0)
    parser.add_argument('--dro_eta',     type=float, default=0.01)
    parser.add_argument('--jtt_t1',      type=int,   default=10,
                        help='JTT stage-1 (ERM warmup) epochs '
                             '(default 10 for 50-epoch CMNIST budget)')
    parser.add_argument('--jtt_lam_up',  type=float, default=100.0,
                        help='JTT error-set upweighting factor')
    parser.add_argument('--spurious_prob', type=float, default=0.95)
    parser.add_argument('--num_workers', type=int,  default=_DEFAULT_WORKERS)
    parser.add_argument('--gpu',         type=int,  default=0)
    parser.add_argument('--seed',        type=int,  default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    print(f"Device : {device}")
    print(f"Method : {args.method}  λ={args.lam}  seed={args.seed}")

    os.makedirs(args.save_dir, exist_ok=True)

    # ── Datasets ──
    train_ds = ColoredMNIST(args.data_root, 'train', args.spurious_prob, args.seed)
    val_ds   = ColoredMNIST(args.data_root, 'val',   0.5,                args.seed)
    test_ds  = ColoredMNIST(args.data_root, 'test',  0.5,                args.seed)

    nw = args.num_workers
    train_loader = DataLoader(train_ds, args.batch_size, shuffle=True,
                              num_workers=nw, pin_memory=True)
    val_loader   = DataLoader(val_ds,   args.batch_size, shuffle=False,
                              num_workers=nw, pin_memory=True)
    test_loader  = DataLoader(test_ds,  args.batch_size, shuffle=False,
                              num_workers=nw, pin_memory=True)

    # ── Model ──
    model     = SmallCNN().to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    group_weights = torch.ones(4, device=device) / 4

    print(f"\n{'═'*50}")
    print(f"  Training {args.method.upper()} ({args.epochs} epochs)")
    if args.method == 'crs':
        print(f"  Spurious proxy: grayscale augmentation (no ERM model needed)")
    print(f"{'═'*50}")
    print(f"{'Epoch':>6} {'Loss':>9} {'Val Avg%':>10} {'Val WGA%':>10}")
    print('─' * 42)

    for epoch in range(1, args.epochs + 1):
        if args.method == 'erm':
            loss = train_erm_epoch(model, train_loader, optimizer, device)
        elif args.method == 'irm':
            loss = train_irm_epoch(model, train_loader, optimizer, device, args.lam_irm)
        elif args.method == 'groupdro':
            loss, group_weights = train_groupdro_epoch(
                model, train_loader, optimizer, device,
                group_weights, eta=args.dro_eta)
        elif args.method == 'crs':
            loss = train_crs_epoch(model, train_loader, optimizer, device, args.lam)
        elif args.method == 'jtt':
            # Stage 1: ERM warmup for jtt_t1 epochs.
            # Stage 2: identify error set at epoch jtt_t1+1, then continue ERM
            #          with WeightedRandomSampler upweighting error examples.
            if epoch == args.jtt_t1 + 1:
                print(f"\n[JTT] Stage 1 complete (epoch {args.jtt_t1}). "
                      f"Identifying error set...", flush=True)
                error_mask = identify_jtt_error_set(
                    model, train_ds, device, args.batch_size, nw)
                n_err = int(error_mask.sum().item())
                print(f"[JTT] Error set: {n_err}/{len(train_ds)} examples "
                      f"({100.0*n_err/len(train_ds):.1f}%); "
                      f"upweighting by lam_up={args.jtt_lam_up}.", flush=True)
                train_loader = make_jtt_stage2_loader(
                    train_ds, error_mask, args.batch_size, nw,
                    lam_up=args.jtt_lam_up, seed=args.seed)
            loss = train_erm_epoch(model, train_loader, optimizer, device)

        scheduler.step()

        if epoch % 10 == 0 or epoch == args.epochs:
            avg, worst, _ = evaluate(model, val_loader, device)
            print(f"{epoch:>6} {loss:>9.4f} {avg:>9.2f}% {worst:>9.2f}%")

    avg_val,  worst_val, grp_val  = evaluate(model, val_loader,  device)
    avg_tst,  worst_tst, grp_tst  = evaluate(model, test_loader, device)
    print_results(args.method, avg_val, worst_val, avg_tst, worst_tst, grp_tst)
    save_results(args.save_dir, args.method, args.seed, args.lam,
                 avg_val, worst_val, avg_tst, worst_tst, grp_val, grp_tst)

    ckpt = os.path.join(args.save_dir, f'{args.method}_lam{args.lam}_seed{args.seed}.pt')
    torch.save({'model': model.state_dict(), 'args': vars(args)}, ckpt)
    print(f"Checkpoint saved → {ckpt}")


if __name__ == '__main__':
    main()
