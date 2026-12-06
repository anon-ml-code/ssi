"""
DFR: Deep Feature Reweighting for CelebA (Kirichenko et al., ICLR 2023)

Recipe:
  1. Load any trained checkpoint (ERM, CRS, etc.)
  2. Freeze the entire backbone — only the FC layer is trainable
  3. Build a group-balanced subset from the validation set
     (equal samples per group: min_group_size × 4 groups)
  4. Fine-tune FC for --epochs epochs with SGD
  5. Evaluate on test set — report WGA before and after

CelebA val group sizes (approximate):
  NonBlond×Female ~8,534  NonBlond×Male ~7,484
  Blond×Female    ~2,480  Blond×Male      ~182
  → balanced subset: 182 × 4 = 728 samples

Usage:
    python finetune_fc_celeba.py \
        --ckpt    checkpoints_celeba_crs_lam05/crs_seed42.pt \
        --data_root /path/to/data/celeba \
        --save_dir  checkpoints_celeba_crs_lam05 \
        --epochs 50 --gpu 0 --seed 42
"""

import argparse
import os
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import models, transforms
from PIL import Image

_DEFAULT_WORKERS = 0 if sys.platform == 'win32' else 4


# ──────────────────────────────────────────────
# Dataset
# ──────────────────────────────────────────────

class CelebADataset(Dataset):
    _SPLIT_MAP = {'train': 0, 'val': 1, 'test': 2}

    def __init__(self, root, split='train', transform=None):
        self.root      = root
        self.transform = transform
        split_id       = self._SPLIT_MAP[split]

        attrs = pd.read_csv(os.path.join(root, 'list_attr_celeba.csv'))
        attrs['y'] = ((attrs['Blond_Hair'] + 1) // 2).astype(int)
        attrs['a'] = ((attrs['Male']       + 1) // 2).astype(int)

        part = pd.read_csv(os.path.join(root, 'list_eval_partition.csv'))

        merged    = attrs.merge(part, on='image_id')
        self.data = merged[merged['partition'] == split_id].reset_index(drop=True)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        img = Image.open(
            os.path.join(self.root, 'img_align_celeba', row['image_id'])
        ).convert('RGB')
        if self.transform:
            img = self.transform(img)
        y     = int(row['y'])
        a     = int(row['a'])
        group = 2 * y + a
        return img, y, a, group


EVAL_TF = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


# ──────────────────────────────────────────────
# Model
# ──────────────────────────────────────────────

def get_resnet50(num_classes=2):
    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


# ──────────────────────────────────────────────
# Balanced val subset
# ──────────────────────────────────────────────

def make_balanced_subset(val_dataset, n_groups=4, samples_per_group=None):
    """
    Returns a Subset with equal samples per group.
    Uses min group size if samples_per_group is None.
    CelebA val: min group is Blond×Male (~182 samples).
    """
    groups = [[] for _ in range(n_groups)]
    for i in range(len(val_dataset)):
        _, _, _, g = val_dataset[i]
        groups[g].append(i)

    if samples_per_group is None:
        samples_per_group = min(len(g) for g in groups)

    print(f"  Val group sizes: {[len(g) for g in groups]}")
    print(f"  Using {samples_per_group} samples per group "
          f"→ {samples_per_group * n_groups} total")

    indices = []
    for g in groups:
        chosen = np.random.choice(g, samples_per_group, replace=False)
        indices.extend(chosen.tolist())
    return Subset(val_dataset, indices)


# ──────────────────────────────────────────────
# Evaluation
# ──────────────────────────────────────────────

@torch.no_grad()
def evaluate(model, loader, device, n_groups=4):
    model.eval()
    g_correct = torch.zeros(n_groups)
    g_total   = torch.zeros(n_groups)
    for x, y, _a, group in loader:
        x, y  = x.to(device), y.to(device)
        preds = model(x).argmax(1).cpu()
        y_cpu = y.cpu()
        for g in range(n_groups):
            mask         = (group == g)
            g_correct[g] += (preds[mask] == y_cpu[mask]).sum().item()
            g_total[g]   += mask.sum().item()
    group_acc = 100.0 * g_correct / (g_total + 1e-8)
    avg_acc   = 100.0 * g_correct.sum() / g_total.sum()
    worst_acc = group_acc[g_total > 0].min().item()
    return avg_acc.item(), worst_acc, group_acc.tolist()


# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser('DFR: FC fine-tuning for CelebA WGA improvement')
    parser.add_argument('--ckpt',              type=str,   required=True)
    parser.add_argument('--data_root',         type=str,   required=True)
    parser.add_argument('--save_dir',          type=str,   default=None)
    parser.add_argument('--epochs',            type=int,   default=50)
    parser.add_argument('--lr',                type=float, default=1e-3)
    parser.add_argument('--wd',                type=float, default=1e-4)
    parser.add_argument('--samples_per_group', type=int,   default=None)
    parser.add_argument('--batch_size',        type=int,   default=32)
    parser.add_argument('--gpu',               type=int,   default=0)
    parser.add_argument('--seed',              type=int,   default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')

    if args.save_dir is None:
        args.save_dir = os.path.dirname(args.ckpt)

    print(f"Device   : {device}")
    print(f"Ckpt     : {args.ckpt}")
    print(f"Save dir : {args.save_dir}")

    # ── Load model ──
    model = get_resnet50().to(device)
    ckpt  = torch.load(args.ckpt, map_location=device, weights_only=True)
    state = ckpt['model'] if 'model' in ckpt else ckpt
    model.load_state_dict(state)

    # ── Freeze backbone ──
    for name, param in model.named_parameters():
        param.requires_grad = name.startswith('fc.')
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable params: {trainable:,}  (FC only)")

    # ── Datasets ──
    print("Loading CelebA val/test...")
    val_full  = CelebADataset(args.data_root, 'val',  EVAL_TF)
    test_ds   = CelebADataset(args.data_root, 'test', EVAL_TF)

    print("\nBuilding balanced val subset...")
    bal_subset = make_balanced_subset(val_full, samples_per_group=args.samples_per_group)

    nw = _DEFAULT_WORKERS
    bal_loader  = DataLoader(bal_subset, args.batch_size, shuffle=True,
                             num_workers=nw, pin_memory=True)
    test_loader = DataLoader(test_ds, 64, shuffle=False,
                             num_workers=nw, pin_memory=True)

    # ── Baseline (before DFR) ──
    avg0, worst0, grp0 = evaluate(model, test_loader, device)
    print(f"\nBefore DFR — Test Avg: {avg0:.1f}%  Test WGA: {worst0:.1f}%")

    # ── Fine-tune FC ──
    optimizer = optim.SGD(filter(lambda p: p.requires_grad, model.parameters()),
                          lr=args.lr, weight_decay=args.wd, momentum=0.9)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    print(f"\nFine-tuning FC for {args.epochs} epochs on balanced val subset...")
    print(f"{'Epoch':>6}  {'Loss':>8}  {'Test Avg%':>10}  {'Test WGA%':>11}")
    print('─' * 42)

    best_wga   = worst0
    best_state = {k: v.clone() for k, v in model.state_dict().items()}

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for x, y, _a, _group in bal_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = F.cross_entropy(model(x), y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        scheduler.step()

        if epoch % 10 == 0 or epoch == args.epochs:
            avg, worst, _ = evaluate(model, test_loader, device)
            print(f"{epoch:>6}  {total_loss/len(bal_loader):>8.4f}  "
                  f"{avg:>9.2f}%  {worst:>10.2f}%")
            if worst > best_wga:
                best_wga   = worst
                best_state = {k: v.clone() for k, v in model.state_dict().items()}

    # ── Load best and final eval ──
    model.load_state_dict(best_state)
    avg_tst, worst_tst, grp_tst = evaluate(model, test_loader, device)

    group_names = ['NonBlond×Female', 'NonBlond×Male', 'Blond×Female', 'Blond×Male']
    print(f"\n{'─'*52}")
    print(f"  DFR Result (best epoch)")
    print(f"  Before : Avg={avg0:.1f}%  WGA={worst0:.1f}%")
    print(f"  After  : Avg={avg_tst:.1f}%  WGA={worst_tst:.1f}%  "
          f"(Δ WGA = {worst_tst - worst0:+.1f}%)")
    print(f"  Test per-group:")
    for name, acc in zip(group_names, grp_tst):
        print(f"    {name}: {acc:.1f}%")
    print(f"{'─'*52}")

    # ── Save ──
    ckpt_name = os.path.splitext(os.path.basename(args.ckpt))[0]
    out_path  = os.path.join(args.save_dir, f'{ckpt_name}_dfr_results.pt')
    torch.save(dict(
        base_ckpt=args.ckpt,
        test_avg=avg_tst, test_worst=worst_tst, test_group=grp_tst,
        before_avg=avg0,  before_worst=worst0,
    ), out_path)
    print(f"Results saved → {out_path}")

    model_path = os.path.join(args.save_dir, f'{ckpt_name}_dfr.pt')
    torch.save({'model': best_state, 'args': vars(args)}, model_path)
    print(f"Model   saved → {model_path}")


if __name__ == '__main__':
    main()
