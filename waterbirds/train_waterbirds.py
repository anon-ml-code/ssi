"""
Phase B: Waterbirds — CRS with Augmentation-Based Proxy

Pipeline (single-stage for all methods):
  All methods train a ResNet-50 from ImageNet pretraining in one stage.

Methods: ERM, IRM, GroupDRO, CRS, AugMix
Backbone: ResNet-50 pretrained on ImageNet (full fine-tune)
Metrics:  Average accuracy + worst-group accuracy (4 groups)

Groups (bird × background):
  0: landbird × land background   (majority)
  1: landbird × water background  (minority)
  2: waterbird × land background  (minority)
  3: waterbird × water background (majority)

Dataset: waterbird_complete95_forest2water2
  Download: https://nlp.stanford.edu/data/dro/waterbird_complete95_forest2water2.tar.gz

Key design:
  CRS  -- Spurious proxy τ = (random erase + gaussian blur + grayscale)
           KL(f(τ(x)) ‖ f(x)): causal augmentations targeting the background cue.
  AugMix -- Same KL consistency loss but with generic random augmentations
           (brightness, contrast, rotation) that are NOT causally designed.
           Serves as ablation baseline: same objective form as CRS but without
           semantics-preserving spurious augmentation design.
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

# Windows requires num_workers=0 for DataLoader multiprocessing
_DEFAULT_WORKERS = 0 if sys.platform == 'win32' else 4


# ──────────────────────────────────────────────
# 1. Dataset
# ──────────────────────────────────────────────

class WaterbirdsDataset(Dataset):
    """
    Waterbirds dataset (waterbird_complete95_forest2water2).

    metadata.csv columns: img_id, img_filename, y, split, place, place_filename
      y     : 0=landbird, 1=waterbird
      place : 0=land background, 1=water background
      split : 0=train, 1=val, 2=test

    group = 2 * y + place  →  4 groups (0–3)
    """
    _SPLIT_MAP = {'train': 0, 'val': 1, 'test': 2}

    def __init__(self, root, split='train', transform=None):
        self.root      = root
        self.transform = transform
        meta = pd.read_csv(os.path.join(root, 'metadata.csv'))
        self.data = meta[meta['split'] == self._SPLIT_MAP[split]].reset_index(drop=True)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row  = self.data.iloc[idx]
        img  = Image.open(os.path.join(self.root, row['img_filename'])).convert('RGB')
        if self.transform:
            img = self.transform(img)
        y     = int(row['y'])
        place = int(row['place'])
        group = 2 * y + place
        return img, y, place, group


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
    """ResNet-50 with modified FC for binary classification.
    pretrained=True  : ImageNet weights (use for target model)
    pretrained=False : random init     (use for ERM proxy to guarantee shortcut behaviour)
    """
    weights = models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.resnet50(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


# ──────────────────────────────────────────────
# 3. CRS Computation (Augmentation-Based Proxy)
# ──────────────────────────────────────────────

def proxy_erase(x, scale=(0.20, 0.40), ratio=(0.5, 2.0)):
    """
    Intervention 1: Random erase.
    Erases a rectangular patch (20-40% of area), disrupting background
    spatial context while typically preserving the centered bird silhouette.
    Erased pixels set to 0.0 (≈ ImageNet mean in normalised space).
    """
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
    """
    Intervention 2: Gaussian blur.
    Removes high-frequency texture detail (a key cue for land/water backgrounds)
    while preserving low-frequency shape information (the bird silhouette).
    kernel_size must be odd; sigma controls blur strength.
    """
    x_out = x.detach().clone()
    # Build separable Gaussian kernel
    coords = torch.arange(kernel_size, dtype=x.dtype, device=x.device) - kernel_size // 2
    kernel_1d = torch.exp(-0.5 * (coords / sigma) ** 2)
    kernel_1d = kernel_1d / kernel_1d.sum()
    kernel_2d = kernel_1d[:, None] * kernel_1d[None, :]          # (k, k)
    kernel_2d = kernel_2d.expand(x.shape[1], 1, kernel_size, kernel_size)  # (C,1,k,k)
    pad = kernel_size // 2
    x_out = F.conv2d(x_out, kernel_2d, padding=pad, groups=x.shape[1])
    return x_out


def proxy_grayscale(x):
    """
    Intervention 3: Deterministic grayscale.
    Converts to luminance (ITU-R BT.601 weights) and broadcasts back to 3
    channels, completely removing all color information.
    Operates on normalised tensors — weights applied in that space.
    """
    # ITU-R BT.601 luma weights for RGB
    weights = x.new_tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)
    gray = (x.detach() * weights).sum(dim=1, keepdim=True)  # (B,1,H,W)
    return gray.expand_as(x)


def compute_crs(model, x, logits_clean=None):
    """
    Multi-intervention CRS proxy.

    Applies three complementary spurious-feature interventions and averages
    their KL divergences from the clean prediction:

      CRS_multi = (1/3) * [ KL(f(x_erase) ‖ f(x))
                           + KL(f(x_blur)  ‖ f(x))
                           + KL(f(x_gray)  ‖ f(x)) ]

    - x_erase : random rectangular erase  → disrupts background spatial context
    - x_blur  : Gaussian blur             → removes background texture
    - x_gray  : deterministic grayscale   → removes color spurious cues
    """
    if logits_clean is None:
        logits_clean = model(x).detach()
    p_clean = F.softmax(logits_clean, dim=1)

    def kl(x_aug):
        logits_aug = model(x_aug)
        return F.kl_div(F.log_softmax(logits_aug, dim=1), p_clean, reduction='batchmean')

    kl_erase = kl(proxy_erase(x))
    kl_blur  = kl(proxy_blur(x))
    kl_gray  = kl(proxy_grayscale(x))

    return (kl_erase + kl_blur + kl_gray) / 3.0


# ──────────────────────────────────────────────
# 4. AugMix-style random augmentations (ablation baseline)
# ──────────────────────────────────────────────
# These augmentations are semantically arbitrary: they perturb brightness,
# contrast, and orientation — none of which specifically target the
# background spurious cue in Waterbirds.  They are used with the same
# KL consistency loss as CRS to isolate the effect of causal τ design.

_IMAGENET_MEAN = [0.485, 0.456, 0.406]
_IMAGENET_STD  = [0.229, 0.224, 0.225]


def _unnorm(x):
    """Undo ImageNet normalisation → [0, 1]."""
    mean = x.new_tensor(_IMAGENET_MEAN).view(1, 3, 1, 1)
    std  = x.new_tensor(_IMAGENET_STD).view(1, 3, 1, 1)
    return (x.detach() * std + mean).clamp(0, 1)


def _renorm(x):
    """Re-apply ImageNet normalisation from [0, 1]."""
    mean = x.new_tensor(_IMAGENET_MEAN).view(1, 3, 1, 1)
    std  = x.new_tensor(_IMAGENET_STD).view(1, 3, 1, 1)
    return (x - mean) / std


def augmix_brightness(x, factor=None):
    """Random brightness scaling — generic, not spurious-targeted."""
    if factor is None:
        factor = random.uniform(0.4, 1.6)
    x01 = _unnorm(x)
    return _renorm((x01 * factor).clamp(0, 1))


def augmix_contrast(x, factor=None):
    """Random contrast adjustment — generic, not spurious-targeted."""
    if factor is None:
        factor = random.uniform(0.4, 1.6)
    x01  = _unnorm(x)
    mean = x01.mean(dim=(2, 3), keepdim=True)
    return _renorm((mean + factor * (x01 - mean)).clamp(0, 1))


def augmix_rotate(x, angle_deg=None):
    """
    Random in-plane rotation — generic, not spurious-targeted.
    Implemented via affine grid to stay on GPU without PIL round-trip.
    """
    import math
    if angle_deg is None:
        angle_deg = random.uniform(-30, 30)
    theta_rad = math.radians(angle_deg)
    cos_t = math.cos(theta_rad)
    sin_t = math.sin(theta_rad)
    # Rotation affine matrix (no translation)
    mat = x.new_tensor([[cos_t, -sin_t, 0],
                         [sin_t,  cos_t, 0]]).unsqueeze(0).expand(x.size(0), -1, -1)
    grid = F.affine_grid(mat, x.size(), align_corners=False)
    return F.grid_sample(x.detach(), grid, align_corners=False)


def compute_augmix_loss(model, x, logits_clean=None):
    """
    AugMix-style KL consistency loss with K=3 generic random augmentations.

    Same objective form as compute_crs() but τ is randomly chosen from
    {brightness, contrast, rotation} — semantically arbitrary augmentations
    that do not specifically target the spurious background attribute.

    AugMix_loss = (1/3) * [ KL(f(x_bright) ‖ f(x))
                           + KL(f(x_contrast) ‖ f(x))
                           + KL(f(x_rotate)  ‖ f(x)) ]
    """
    if logits_clean is None:
        logits_clean = model(x).detach()
    p_clean = F.softmax(logits_clean, dim=1)

    def kl(x_aug):
        logits_aug = model(x_aug)
        return F.kl_div(F.log_softmax(logits_aug, dim=1), p_clean,
                        reduction='batchmean')

    kl_bright   = kl(augmix_brightness(x))
    kl_contrast = kl(augmix_contrast(x))
    kl_rotate   = kl(augmix_rotate(x))

    return (kl_bright + kl_contrast + kl_rotate) / 3.0


# ──────────────────────────────────────────────
# 5. IRM Penalty (IRMv1)
# ──────────────────────────────────────────────

def irm_penalty(logits, y):
    """
    IRMv1 gradient penalty.
    Measures how far the optimal classifier deviates from a fixed scalar on this environment.
    """
    scale = torch.ones(1, requires_grad=True, device=logits.device)
    loss  = F.cross_entropy(logits * scale, y)
    grad  = torch.autograd.grad(loss, scale, create_graph=True)[0]
    return (grad ** 2).sum()


# ──────────────────────────────────────────────
# 5. Training Loops
# ──────────────────────────────────────────────

def train_erm_epoch(model, loader, optimizer, device):
    model.train()
    total = 0.0
    for x, y, _place, _group in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        loss = F.cross_entropy(model(x), y)
        loss.backward()
        optimizer.step()
        total += loss.item()
    return total / len(loader)


def train_irm_epoch(model, loader, optimizer, device, lam_irm):
    """
    IRM with 2 random environments per batch (no environment labels needed).
    Split each mini-batch in half and treat each half as one environment.
    """
    model.train()
    total = 0.0
    for x, y, _place, _group in loader:
        x, y = x.to(device), y.to(device)
        B  = x.size(0)
        h  = B // 2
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


def train_groupdro_epoch(model, loader, optimizer, device, group_weights, eta=0.01, n_groups=4):
    """
    GroupDRO: exponential-weight update over groups, optimise worst-group loss.
    group_weights: (n_groups,) tensor maintained across epochs.
    Returns updated group_weights.
    """
    model.train()
    total = 0.0
    for x, y, _place, group in loader:
        x, y, group = x.to(device), y.to(device), group.to(device)

        logits          = model(x)
        per_sample_loss = F.cross_entropy(logits, y, reduction='none')

        # Per-group losses (zero for empty groups in this batch)
        group_losses = torch.zeros(n_groups, device=device)
        for g in range(n_groups):
            mask = (group == g)
            if mask.any():
                group_losses[g] = per_sample_loss[mask].mean()

        # Exponentiated gradient ascent on weights
        group_weights = group_weights * torch.exp(eta * group_losses.detach())
        group_weights = group_weights / group_weights.sum()

        loss = (group_weights * group_losses).sum()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += loss.item()

    return total / len(loader), group_weights


def train_crs_epoch(model, loader, optimizer, device, lam):
    """
    CRS: task loss + λ · E[CRS(f, x)]

    Reuses clean logits from the task-loss forward pass to avoid a redundant
    forward call. No ERM proxy, no second-order gradients.
    """
    model.train()
    total = 0.0
    for x, y, _place, _group in loader:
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


def train_augmix_epoch(model, loader, optimizer, device, lam):
    """
    AugMix: task loss + λ · E[AugMix_KL(f, x)]

    Identical structure to train_crs_epoch but uses semantically arbitrary
    augmentations (brightness, contrast, rotation) rather than causal ones.
    This isolates the effect of augmentation design vs. objective form.
    """
    model.train()
    total = 0.0
    for x, y, _place, _group in loader:
        x, y = x.to(device), y.to(device)

        logits        = model(x)
        task_loss     = F.cross_entropy(logits, y)
        augmix_loss   = compute_augmix_loss(model, x, logits_clean=logits.detach())
        loss = task_loss + lam * augmix_loss

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += loss.item()
    return total / len(loader)
def train_erm_spu_epoch(model, loader, optimizer, device):
    """
    ERM trained on the same 4 inputs CRS sees (clean + erase + blur + grayscale)
    with averaged cross-entropy loss instead of KL-with-stop-gradient consistency.

    Same data distribution as CRS, same compute (4x ERM), no consistency form.
    Isolates whether the KL-stop-grad objective contributes anything beyond
    augmentation diversity alone (isolates the objective form from augmentation diversity).
    """
    model.train()
    total = 0.0
    for x, y, _place, _group in loader:
        x, y = x.to(device), y.to(device)

        x_erase = proxy_erase(x)
        x_blur  = proxy_blur(x)
        x_gray  = proxy_grayscale(x)

        loss_clean = F.cross_entropy(model(x),       y)
        loss_erase = F.cross_entropy(model(x_erase), y)
        loss_blur  = F.cross_entropy(model(x_blur),  y)
        loss_gray  = F.cross_entropy(model(x_gray),  y)

        loss = (loss_clean + loss_erase + loss_blur + loss_gray) / 4.0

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
    """
    Class-balanced sampler (Idrissi et al., 2022): each class is sampled with
    equal probability, regardless of group. No group labels required.
    """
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
    """
    JTT stage 1 → 2 transition: predict on the entire training set with the
    ERM-warmup model and return a boolean mask of misclassified examples.
    """
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, pin_memory=True)
    misclassified = []
    for x, y, _place, _group in loader:
        x, y = x.to(device), y.to(device)
        preds = model(x).argmax(1)
        misclassified.append((preds != y).cpu())
    return torch.cat(misclassified)  # shape (N,), dtype bool


def make_jtt_stage2_loader(dataset, error_mask, batch_size, num_workers,
                           lam_up=100.0, seed=42):
    """
    JTT stage 2: weighted sampler with weight=lam_up on error-set examples
    and weight=1.0 elsewhere.
    """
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
    """
    Returns:
      avg_acc   : overall accuracy (%)
      worst_acc : worst-group accuracy (%)
      group_acc : per-group accuracies (%)
    """
    model.eval()
    g_correct = torch.zeros(n_groups)
    g_total   = torch.zeros(n_groups)

    for x, y, _place, group in loader:
        x, y    = x.to(device), y.to(device)
        preds   = model(x).argmax(1).cpu()
        y_cpu   = y.cpu()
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
    group_names = ['LB×Land', 'LB×Water', 'WB×Land', 'WB×Water']
    print(f"\n{'─'*50}")
    print(f"  Method : {method.upper()}")
    print(f"  Val    : Avg={avg_val:.1f}%   Worst-Group={worst_val:.1f}%")
    print(f"  Test   : Avg={avg_tst:.1f}%   Worst-Group={worst_tst:.1f}%")
    print(f"  Test per-group:")
    for name, acc in zip(group_names, grp_tst):
        print(f"    {name}: {acc:.1f}%")
    print(f"{'─'*50}")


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
    parser = argparse.ArgumentParser('Waterbirds training')
    parser.add_argument('--method',      type=str,   default='crs',
                        choices=['erm', 'irm', 'groupdro', 'crs',
                                 'augmix', 'erm_spu', 'jtt',
                                 'erm_balanced'])
    parser.add_argument('--data_root',   type=str,   required=True,
                        help='Path to waterbird_complete95_forest2water2/ directory')
    parser.add_argument('--save_dir',    type=str,   default='./checkpoints_b')
    parser.add_argument('--epochs',      type=int,   default=100,
                        help='Training epochs')
    parser.add_argument('--batch_size',  type=int,   default=64)
    parser.add_argument('--lr',          type=float, default=1e-3)
    parser.add_argument('--wd',          type=float, default=1e-4)
    parser.add_argument('--lam',         type=float, default=1.0,
                        help='CRS regularization weight λ')
    parser.add_argument('--lam_irm',     type=float, default=1.0,
                        help='IRM penalty weight')
    parser.add_argument('--dro_eta',     type=float, default=0.01,
                        help='GroupDRO group weight learning rate η')
    parser.add_argument('--jtt_t1',      type=int,   default=20,
                        help='JTT stage-1 (ERM warmup) epochs '
                             '(default 20 for 100-epoch budget)')
    parser.add_argument('--jtt_lam_up',  type=float, default=100.0,
                        help='JTT error-set upweighting factor λ_up '
                             '(default 100 from Liu et al., 2021)')
    parser.add_argument('--num_workers', type=int,   default=_DEFAULT_WORKERS,
                        help='DataLoader workers (0 required on Windows)')
    parser.add_argument('--gpu',         type=int,   default=0)
    parser.add_argument('--seed',        type=int,   default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    print(f"Device : {device}")
    print(f"Method : {args.method}  λ={args.lam}  seed={args.seed}")

    os.makedirs(args.save_dir, exist_ok=True)

    # ── Datasets ──
    train_ds = WaterbirdsDataset(args.data_root, 'train', TRAIN_TF)
    val_ds   = WaterbirdsDataset(args.data_root, 'val',   EVAL_TF)
    test_ds  = WaterbirdsDataset(args.data_root, 'test',  EVAL_TF)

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
    # Train target method (single stage for all methods)
    # ══════════════════════════════════════════
    print(f"\n{'═'*50}")
    print(f"  Training {args.method.upper()} ({args.epochs} epochs)")
    print(f"{'═'*50}")

    model     = get_resnet50().to(device)
    optimizer = optim.SGD(model.parameters(), lr=args.lr,
                          weight_decay=args.wd, momentum=0.9)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # GroupDRO: group weights maintained across steps
    group_weights = torch.ones(4, device=device) / 4

    print(f"{'Epoch':>6} {'Loss':>9} {'Val Avg%':>10} {'Val Worst%':>12}")
    print('─' * 42)

    for epoch in range(1, args.epochs + 1):
        if args.method in ('erm', 'erm_balanced'):
            loss = train_erm_epoch(model, train_loader, optimizer, device)

        elif args.method == 'irm':
            loss = train_irm_epoch(model, train_loader, optimizer, device, args.lam_irm)

        elif args.method == 'groupdro':
            loss, group_weights = train_groupdro_epoch(
                model, train_loader, optimizer, device,
                group_weights, eta=args.dro_eta)

        elif args.method == 'crs':
            loss = train_crs_epoch(model, train_loader, optimizer, device, args.lam)

        elif args.method == 'augmix':
            loss = train_augmix_epoch(model, train_loader, optimizer, device, args.lam)

        elif args.method == 'erm_spu':
            loss = train_erm_spu_epoch(model, train_loader, optimizer, device)

        elif args.method == 'jtt':
            # Stage 1: ERM warmup for jtt_t1 epochs.
            # Stage 2: identify error set once at epoch jtt_t1+1, then
            #          continue ERM training with error-set examples upweighted
            #          by λ_up via a WeightedRandomSampler.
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
            print(f"{epoch:>6} {loss:>9.4f} {avg:>9.2f}% {worst:>11.2f}%")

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
