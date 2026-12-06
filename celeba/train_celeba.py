"""
CelebA: SSI with augmentation-based proxy

Task:       Predict Blond_Hair (y=0 non-blond, y=1 blond)
Spurious:   Male gender (a=0 female, a=1 male)
Correlation: In CelebA, non-blond hair is correlated with males;
             ERM shortcuts to gender rather than hair color.

Groups (y × a):
  0: Non-Blond × Female  (majority)
  1: Non-Blond × Male    (majority)
  2: Blond     × Female  (majority)
  3: Blond     × Male    (minority ← worst group)

Methods: ERM, IRM, GroupDRO, CRS, AugMix
Backbone: ResNet-50 pretrained on ImageNet (full fine-tune)
Metrics:  Average accuracy + worst-group accuracy (4 groups)

CRS proxy (same as Waterbirds — domain-general):
  τ = (random erase + gaussian blur + grayscale)
  Erase disrupts spatial context; blur removes fine texture;
  grayscale removes color cues. Together they suppress the
  gender-correlated visual features without requiring knowledge
  of which specific pixels carry the spurious attribute.

Dataset: CelebA (standard GroupDRO/DFR evaluation protocol)
  data_root must contain:
    img_align_celeba/   — 202,599 aligned face images
    list_attr_celeba.txt
    list_eval_partition.txt
"""

import argparse
import os
import random
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from PIL import Image

_DEFAULT_WORKERS = 0 if sys.platform == 'win32' else 4


# ──────────────────────────────────────────────
# 1. Dataset
# ──────────────────────────────────────────────

class CelebADataset(Dataset):
    """
    CelebA dataset for spurious correlation robustness evaluation.

    Reads directly from raw CelebA files:
      list_attr_celeba.txt    — image-level attribute labels (-1 / +1)
      list_eval_partition.txt — train(0) / val(1) / test(2) splits

    Target (y)   : Blond_Hair  (0=non-blond, 1=blond)
    Spurious (a) : Male        (0=female, 1=male)
    Group        : 2 * y + a   (4 groups, 0–3)
    """
    _SPLIT_MAP = {'train': 0, 'val': 1, 'test': 2}

    def __init__(self, root, split='train', transform=None):
        self.root      = root
        self.transform = transform
        split_id       = self._SPLIT_MAP[split]

        # ── Read CSV files (Kaggle format) ──
        attrs = pd.read_csv(os.path.join(root, 'list_attr_celeba.csv'))
        # Values are -1/+1 → convert to 0/1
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


TRAIN_TF = transforms.Compose([
    transforms.RandomResizedCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1),
    transforms.RandomGrayscale(p=0.1),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

EVAL_TF = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


# ──────────────────────────────────────────────
# 2. Model
# ──────────────────────────────────────────────

def get_resnet50(num_classes=2, pretrained=True):
    weights = models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
    model   = models.resnet50(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


# ──────────────────────────────────────────────
# 3. CRS Computation (Augmentation-Based Proxy)
# ──────────────────────────────────────────────
# Same domain-general proxy as Waterbirds.
# Using identical augmentations on a different dataset strengthens
# the generality claim: CRS does not require dataset-specific τ design.

def proxy_erase(x, scale=(0.20, 0.40), ratio=(0.5, 2.0)):
    """Random rectangular erase — disrupts local spatial context."""
    B, C, H, W = x.shape
    x_out = x.detach().clone()
    area  = H * W
    for i in range(B):
        s  = area * (scale[0] + (scale[1] - scale[0]) * torch.rand(1).item())
        r  = ratio[0] * (ratio[1] / ratio[0]) ** torch.rand(1).item()
        eh = min(max(1, int(round((s * r) ** 0.5))), H)
        ew = min(max(1, int(round((s / r) ** 0.5))), W)
        top  = torch.randint(0, H - eh + 1, (1,)).item()
        left = torch.randint(0, W - ew + 1, (1,)).item()
        x_out[i, :, top:top+eh, left:left+ew] = 0.0
    return x_out


def proxy_blur(x, kernel_size=15, sigma=3.0):
    """Gaussian blur — removes high-frequency texture (spurious gender cues)."""
    x_out  = x.detach().clone()
    coords = torch.arange(kernel_size, dtype=x.dtype, device=x.device) - kernel_size // 2
    k1d    = torch.exp(-0.5 * (coords / sigma) ** 2)
    k1d    = k1d / k1d.sum()
    k2d    = (k1d[:, None] * k1d[None, :]).expand(x.shape[1], 1, kernel_size, kernel_size)
    return F.conv2d(x_out, k2d, padding=kernel_size // 2, groups=x.shape[1])


def proxy_grayscale(x):
    """Grayscale — removes color-based spurious cues (skin tone, hair color variation)."""
    weights = x.new_tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)
    gray    = (x.detach() * weights).sum(dim=1, keepdim=True)
    return gray.expand_as(x)


def proxy_face_blur(x, hair_top_frac=0.35, transition_frac=0.06,
                    kernel_size=21, sigma=8.0):
    """
    Face-region heavy Gaussian blur with a soft vertical mask. The top
    hair_top_frac of the image is preserved (hair colour, the causal
    feature for Blond-vs-Non-Blond); the remaining lower region (eyes,
    nose, mouth, jaw — where gender geometry lives) is heavily blurred.
    Targets the spurious feature (face geometry) while preserving the
    causal feature (hair colour), matching Definition 2 better than
    grayscale.

    A sigmoid transition zone of width transition_frac (default ~6% of
    H, ~13 pixels at 224x224) avoids a sharp horizontal seam at the
    cutoff that the model could shortcut on.

    On 224x224 aligned CelebA, hair_top_frac=0.35 means hair (rows
    ~0..78) is preserved and the face region (rows ~79..223) is
    blurred, with a soft blend across rows ~72..85.
    """
    B, C, H, W = x.shape
    blurred = proxy_blur(x, kernel_size=kernel_size, sigma=sigma)
    cutoff  = hair_top_frac * H
    width   = transition_frac * H
    rows    = torch.arange(H, dtype=x.dtype, device=x.device).view(1, 1, H, 1)
    # Soft mask: ~0 above cutoff (hair preserved), ~1 below (face blurred).
    # 4*sigmoid steepness factor → 90% transition spans ~width pixels.
    mask    = torch.sigmoid((rows - cutoff) * 4.0 / max(width, 1.0))
    return x * (1.0 - mask) + blurred * mask


def compute_crs(model, x, logits_clean=None, proxy_type='multi'):
    """
    SSI proxy KL term. proxy_type selects which augmentation(s) τ to use:

      'multi'      — K=3, the original Waterbirds-parity proxy used in the
                     submitted CelebA results: (erase + blur + grayscale).
                     Note: includes grayscale, which removes hair colour
                     (the causal feature for Blond-vs-Non-Blond), technically
                     violating Definition 2 on CelebA.

      'face_blur'  — K=1, heavy blur of the face region only, hair preserved.
                     Better aligned with Definition 2: removes face geometry
                     (spurious for blond ↔ female) while preserving hair
                     colour (causal). Tests SSI sensitivity to τ choice
                     under reduced K.

      'multi_face' — K=3, drop-in replacement of grayscale with face_blur:
                     (erase + blur + face_blur). Matches K of 'multi' so the
                     τ-specification axis is isolated from the K-axis. This
                     is the cleanest test of "does Def-2 alignment of one
                     τ component matter, holding K constant?"
    """
    if logits_clean is None:
        logits_clean = model(x).detach()
    p_clean = F.softmax(logits_clean, dim=1)

    def kl(x_aug):
        return F.kl_div(F.log_softmax(model(x_aug), dim=1),
                        p_clean, reduction='batchmean')

    if proxy_type == 'multi':
        return (kl(proxy_erase(x)) + kl(proxy_blur(x)) + kl(proxy_grayscale(x))) / 3.0
    elif proxy_type == 'face_blur':
        return kl(proxy_face_blur(x))
    elif proxy_type == 'multi_face':
        return (kl(proxy_erase(x)) + kl(proxy_blur(x)) + kl(proxy_face_blur(x))) / 3.0
    else:
        raise ValueError(f"Unknown proxy_type: {proxy_type!r}")


# ──────────────────────────────────────────────
# 4. AugMix-style random augmentations (ablation baseline)
# ──────────────────────────────────────────────

_IMAGENET_MEAN = [0.485, 0.456, 0.406]
_IMAGENET_STD  = [0.229, 0.224, 0.225]


def _unnorm(x):
    mean = x.new_tensor(_IMAGENET_MEAN).view(1, 3, 1, 1)
    std  = x.new_tensor(_IMAGENET_STD).view(1, 3, 1, 1)
    return (x.detach() * std + mean).clamp(0, 1)


def _renorm(x):
    mean = x.new_tensor(_IMAGENET_MEAN).view(1, 3, 1, 1)
    std  = x.new_tensor(_IMAGENET_STD).view(1, 3, 1, 1)
    return (x - mean) / std


def augmix_brightness(x):
    factor = random.uniform(0.4, 1.6)
    return _renorm((_unnorm(x) * factor).clamp(0, 1))


def augmix_contrast(x):
    factor = random.uniform(0.4, 1.6)
    x01    = _unnorm(x)
    mean   = x01.mean(dim=(2, 3), keepdim=True)
    return _renorm((mean + factor * (x01 - mean)).clamp(0, 1))


def augmix_rotate(x):
    import math
    angle_deg = random.uniform(-30, 30)
    cos_t = math.cos(math.radians(angle_deg))
    sin_t = math.sin(math.radians(angle_deg))
    mat   = x.new_tensor([[cos_t, -sin_t, 0],
                           [sin_t,  cos_t, 0]]).unsqueeze(0).expand(x.size(0), -1, -1)
    grid  = F.affine_grid(mat, x.size(), align_corners=False)
    return F.grid_sample(x.detach(), grid, align_corners=False)


def compute_augmix_loss(model, x, logits_clean=None):
    if logits_clean is None:
        logits_clean = model(x).detach()
    p_clean = F.softmax(logits_clean, dim=1)

    def kl(x_aug):
        return F.kl_div(F.log_softmax(model(x_aug), dim=1),
                        p_clean, reduction='batchmean')

    return (kl(augmix_brightness(x)) + kl(augmix_contrast(x)) + kl(augmix_rotate(x))) / 3.0


# ──────────────────────────────────────────────
# 5. IRM Penalty
# ──────────────────────────────────────────────

def irm_penalty(logits, y):
    scale = torch.ones(1, requires_grad=True, device=logits.device)
    loss  = F.cross_entropy(logits * scale, y)
    grad  = torch.autograd.grad(loss, scale, create_graph=True)[0]
    return (grad ** 2).sum()


# ──────────────────────────────────────────────
# 6. Training Loops
# ──────────────────────────────────────────────

def train_erm_epoch(model, loader, optimizer, device):
    model.train()
    total = 0.0
    for x, y, _a, _group in loader:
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
    for x, y, _a, _group in loader:
        x, y = x.to(device), y.to(device)
        B, h = x.size(0), x.size(0) // 2
        e1, e2 = torch.arange(h), torch.arange(h, B)
        erm_loss = F.cross_entropy(model(x), y)
        penalty  = (irm_penalty(model(x[e1]), y[e1])
                  + irm_penalty(model(x[e2]), y[e2]))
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
    for x, y, _a, group in loader:
        x, y, group = x.to(device), y.to(device), group.to(device)
        logits          = model(x)
        per_sample_loss = F.cross_entropy(logits, y, reduction='none')
        group_losses    = torch.zeros(n_groups, device=device)
        for g in range(n_groups):
            mask = (group == g)
            if mask.any():
                group_losses[g] = per_sample_loss[mask].mean()
        group_weights = group_weights * torch.exp(eta * group_losses.detach())
        group_weights = group_weights / group_weights.sum()
        loss = (group_weights * group_losses).sum()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += loss.item()
    return total / len(loader), group_weights


def train_crs_epoch(model, loader, optimizer, device, lam, proxy_type='multi'):
    model.train()
    total = 0.0
    for x, y, _a, _group in loader:
        x, y = x.to(device), y.to(device)
        logits    = model(x)
        task_loss = F.cross_entropy(logits, y)
        crs_loss  = compute_crs(model, x, logits_clean=logits.detach(),
                                proxy_type=proxy_type)
        loss = task_loss + lam * crs_loss
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += loss.item()
    return total / len(loader)


def train_augmix_epoch(model, loader, optimizer, device, lam):
    model.train()
    total = 0.0
    for x, y, _a, _group in loader:
        x, y = x.to(device), y.to(device)
        logits      = model(x)
        task_loss   = F.cross_entropy(logits, y)
        augmix_loss = compute_augmix_loss(model, x, logits_clean=logits.detach())
        loss = task_loss + lam * augmix_loss
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += loss.item()
    return total / len(loader)


# ──────────────────────────────────────────────
# 6b. Additional baselines: JTT (Liu et al., 2021) and class-balanced ERM
#     (Idrissi et al., 2022)
# ──────────────────────────────────────────────

def make_class_balanced_loader(dataset, batch_size, num_workers,
                               num_classes=2, seed=42):
    """Class-balanced sampler — equal per-class probability, no group labels."""
    from torch.utils.data import WeightedRandomSampler
    labels = torch.tensor([int(dataset.data.iloc[i]['y'])
                           for i in range(len(dataset))])
    counts = torch.bincount(labels, minlength=num_classes).float()
    class_w = 1.0 / counts
    sample_w = class_w[labels]
    g = torch.Generator(); g.manual_seed(seed)
    sampler = WeightedRandomSampler(sample_w.double(), len(sample_w),
                                    replacement=True, generator=g)
    return DataLoader(dataset, batch_size=batch_size, sampler=sampler,
                      num_workers=num_workers, pin_memory=True)


@torch.no_grad()
def identify_jtt_error_set(model, dataset, device, batch_size, num_workers):
    """JTT stage 1→2 transition: bool mask of training-set misclassifications."""
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, pin_memory=True)
    misclassified = []
    for x, y, _a, _group in loader:
        x, y = x.to(device), y.to(device)
        preds = model(x).argmax(1)
        misclassified.append((preds != y).cpu())
    return torch.cat(misclassified)


def make_jtt_stage2_loader(dataset, error_mask, batch_size, num_workers,
                           lam_up=100.0, seed=42):
    """JTT stage 2: WeightedRandomSampler upweighting error-set examples by λ_up."""
    from torch.utils.data import WeightedRandomSampler
    weights = torch.where(error_mask, torch.tensor(lam_up),
                                       torch.tensor(1.0)).double()
    g = torch.Generator(); g.manual_seed(seed)
    sampler = WeightedRandomSampler(weights, len(weights),
                                    replacement=True, generator=g)
    return DataLoader(dataset, batch_size=batch_size, sampler=sampler,
                      num_workers=num_workers, pin_memory=True)


# ──────────────────────────────────────────────
# 7. Evaluation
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
# 8. Helpers
# ──────────────────────────────────────────────

def print_results(method, avg_val, worst_val, avg_tst, worst_tst, grp_tst):
    group_names = ['NonBlond×Female', 'NonBlond×Male', 'Blond×Female', 'Blond×Male']
    print(f"\n{'─'*52}")
    print(f"  Method : {method.upper()}")
    print(f"  Val    : Avg={avg_val:.1f}%   Worst-Group={worst_val:.1f}%")
    print(f"  Test   : Avg={avg_tst:.1f}%   Worst-Group={worst_tst:.1f}%")
    print(f"  Test per-group:")
    for name, acc in zip(group_names, grp_tst):
        print(f"    {name}: {acc:.1f}%")
    print(f"{'─'*52}")


def save_results(save_dir, method, seed, lam,
                 avg_val, worst_val, avg_tst, worst_tst, grp_val, grp_tst):
    results = dict(
        method=method, seed=seed, lam=lam,
        val_avg=avg_val,  val_worst=worst_val,  val_group=grp_val,
        test_avg=avg_tst, test_worst=worst_tst, test_group=grp_tst,
    )
    path = os.path.join(save_dir, f'{method}_seed{seed}_results.pt')
    torch.save(results, path)
    print(f"Results saved → {path}")


# ──────────────────────────────────────────────
# 9. Main
# ──────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser('CelebA training')
    parser.add_argument('--method',      type=str,   default='crs',
                        choices=['erm', 'irm', 'groupdro', 'crs', 'augmix',
                                 'jtt', 'erm_balanced'])
    parser.add_argument('--proxy_type',  type=str,   default='multi',
                        choices=['multi', 'face_blur', 'multi_face'],
                        help="SSI proxy spec (only used when --method crs). "
                             "'multi' = K=3 erase+blur+grayscale (Waterbirds "
                             "parity, used in the submitted paper). "
                             "'face_blur' = K=1 face-region blur, hair "
                             "preserved — better aligned with Def. 2. "
                             "'multi_face' = K=3 erase+blur+face_blur "
                             "(drop-in swap of grayscale for face_blur; "
                             "isolates the τ-spec axis at constant K).")
    parser.add_argument('--data_root',   type=str,   required=True,
                        help='Path to CelebA root (contains img_align_celeba/, list_attr_celeba.txt, ...)')
    parser.add_argument('--save_dir',    type=str,   default='./checkpoints_celeba')
    parser.add_argument('--epochs',      type=int,   default=50,
                        help='Training epochs (50 is sufficient for CelebA with ImageNet init)')
    parser.add_argument('--batch_size',  type=int,   default=64)
    parser.add_argument('--lr',          type=float, default=1e-3)
    parser.add_argument('--wd',          type=float, default=1e-4)
    parser.add_argument('--lam',         type=float, default=1.0,
                        help='CRS / AugMix regularization weight λ')
    parser.add_argument('--lam_irm',     type=float, default=1.0,
                        help='IRM penalty weight')
    parser.add_argument('--dro_eta',     type=float, default=0.01,
                        help='GroupDRO group weight learning rate η')
    parser.add_argument('--jtt_t1',      type=int,   default=10,
                        help='JTT stage-1 (ERM warmup) epochs '
                             '(default 10 for 50-epoch CelebA budget)')
    parser.add_argument('--jtt_lam_up',  type=float, default=50.0,
                        help='JTT error-set upweighting factor λ_up '
                             '(default 50 for CelebA, smaller than the 100 '
                             'used on Waterbirds because CelebA is larger '
                             'and more class-imbalanced)')
    parser.add_argument('--num_workers', type=int,   default=_DEFAULT_WORKERS)
    parser.add_argument('--gpu',         type=int,   default=0)
    parser.add_argument('--seed',        type=int,   default=42)
    parser.add_argument('--save_every',  type=int,   default=5,
                        help='Save a resume checkpoint every N epochs (0 = disabled)')
    parser.add_argument('--resume',      type=str,   default=None,
                        help='Path to a resume checkpoint to continue training from')
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    print(f"Device : {device}")
    print(f"Method : {args.method}  λ={args.lam}  seed={args.seed}")

    os.makedirs(args.save_dir, exist_ok=True)

    # ── Datasets ──
    print("Loading CelebA datasets...")
    train_ds = CelebADataset(args.data_root, 'train', TRAIN_TF)
    val_ds   = CelebADataset(args.data_root, 'val',   EVAL_TF)
    test_ds  = CelebADataset(args.data_root, 'test',  EVAL_TF)
    print(f"  Train: {len(train_ds):,}  Val: {len(val_ds):,}  Test: {len(test_ds):,}")

    nw = args.num_workers
    if args.method == 'erm_balanced':
        train_loader = make_class_balanced_loader(
            train_ds, args.batch_size, nw, num_classes=2, seed=args.seed)
        print('Using class-balanced sampler (Idrissi et al. 2022).')
    else:
        train_loader = DataLoader(train_ds, args.batch_size, shuffle=True,
                                  num_workers=nw, pin_memory=True)
    val_loader   = DataLoader(val_ds,   args.batch_size, shuffle=False,
                              num_workers=nw, pin_memory=True)
    test_loader  = DataLoader(test_ds,  args.batch_size, shuffle=False,
                              num_workers=nw, pin_memory=True)

    # ══════════════════════════════════════════
    # Train
    # ══════════════════════════════════════════
    print(f"\n{'═'*50}")
    print(f"  Training {args.method.upper()} ({args.epochs} epochs)")
    print(f"{'═'*50}")

    model     = get_resnet50().to(device)
    optimizer = optim.SGD(model.parameters(), lr=args.lr,
                          weight_decay=args.wd, momentum=0.9)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    group_weights = torch.ones(4, device=device) / 4
    start_epoch = 1

    # ── Resume from checkpoint if requested ──
    resume_path = os.path.join(args.save_dir,
                               f'resume_{args.method}_seed{args.seed}.pt')
    if args.resume and os.path.isfile(args.resume):
        resume_path = args.resume
    if os.path.isfile(resume_path) and not args.resume == 'none':
        ckpt = torch.load(resume_path, map_location=device)
        model.load_state_dict(ckpt['model'])
        optimizer.load_state_dict(ckpt['optimizer'])
        scheduler.load_state_dict(ckpt['scheduler'])
        if 'group_weights' in ckpt:
            group_weights = ckpt['group_weights'].to(device)
        start_epoch = ckpt['epoch'] + 1
        print(f"Resumed from epoch {ckpt['epoch']} ({resume_path})")

    print(f"{'Epoch':>6} {'Loss':>9} {'Val Avg%':>10} {'Val Worst%':>12}")
    print('─' * 42)

    for epoch in range(start_epoch, args.epochs + 1):
        if args.method in ('erm', 'erm_balanced'):
            loss = train_erm_epoch(model, train_loader, optimizer, device)
        elif args.method == 'irm':
            loss = train_irm_epoch(model, train_loader, optimizer, device, args.lam_irm)
        elif args.method == 'groupdro':
            loss, group_weights = train_groupdro_epoch(
                model, train_loader, optimizer, device,
                group_weights, eta=args.dro_eta)
        elif args.method == 'crs':
            loss = train_crs_epoch(model, train_loader, optimizer, device,
                                   args.lam, proxy_type=args.proxy_type)
        elif args.method == 'augmix':
            loss = train_augmix_epoch(model, train_loader, optimizer, device, args.lam)
        elif args.method == 'jtt':
            if epoch == args.jtt_t1 + 1:
                print(f"\n[JTT] Stage 1 complete (epoch {args.jtt_t1}). "
                      f"Identifying error set...", flush=True)
                error_mask = identify_jtt_error_set(
                    model, train_ds, device, args.batch_size, nw)
                n_err = int(error_mask.sum().item())
                print(f"[JTT] Error set: {n_err}/{len(train_ds)} examples "
                      f"({100.0*n_err/len(train_ds):.1f}%); "
                      f"upweighting by λ_up={args.jtt_lam_up}.", flush=True)
                train_loader = make_jtt_stage2_loader(
                    train_ds, error_mask, args.batch_size, nw,
                    lam_up=args.jtt_lam_up, seed=args.seed)
            loss = train_erm_epoch(model, train_loader, optimizer, device)

        scheduler.step()

        if epoch % 10 == 0 or epoch == args.epochs:
            avg, worst, _ = evaluate(model, val_loader, device)
            print(f"{epoch:>6} {loss:>9.4f} {avg:>9.2f}% {worst:>11.2f}%", flush=True)

        # ── Periodic resume checkpoint ──
        if args.save_every > 0 and epoch % args.save_every == 0:
            resume_ckpt = {
                'epoch': epoch,
                'model': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'scheduler': scheduler.state_dict(),
                'group_weights': group_weights,
                'args': vars(args),
            }
            torch.save(resume_ckpt,
                       os.path.join(args.save_dir,
                                    f'resume_{args.method}_seed{args.seed}.pt'))
            print(f"  [checkpoint saved at epoch {epoch}]", flush=True)

    # ── Final evaluation ──
    avg_val,  worst_val, grp_val  = evaluate(model, val_loader,  device)
    avg_tst,  worst_tst, grp_tst  = evaluate(model, test_loader, device)
    print_results(args.method, avg_val, worst_val, avg_tst, worst_tst, grp_tst)
    save_results(args.save_dir, args.method, args.seed, args.lam,
                 avg_val, worst_val, avg_tst, worst_tst, grp_val, grp_tst)

    ckpt_path = os.path.join(args.save_dir, f'{args.method}_seed{args.seed}.pt')
    torch.save({'model': model.state_dict(), 'args': vars(args)}, ckpt_path)
    print(f"Checkpoint saved → {ckpt_path}")


if __name__ == '__main__':
    main()
