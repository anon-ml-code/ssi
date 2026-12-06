"""
Color Sensitivity CDF: ERM vs CRS on Colored MNIST.

For every test image we compute |P(y=1|red) - P(y=1|green)| — the color
sensitivity score. We plot the empirical CDF for ERM and CRS.

CRS curve rises faster toward 1.0 → more examples are color-invariant
at every threshold → model relies less on color.

Saves: figures/cmnist_color_sensitivity.pdf / .png

Usage:
    python plot_color_sensitivity.py
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import torch
import torch.nn.functional as F
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from torchvision.datasets import MNIST
from torchvision import transforms
from train_cmnist import SmallCNN

# ── Config ────────────────────────────────────────────────────────────────

DATA_ROOT = os.path.expanduser("/path/to/data/mnist")
ERM_CKPT  = "checkpoints_cmnist_aug/erm_lam1.0_seed42.pt"
CRS_CKPT  = "checkpoints_cmnist_aug_lam50/crs_lam5.0_seed42.pt"
DEVICE    = torch.device("cpu")

# ── Load models ───────────────────────────────────────────────────────────

def load_model(path):
    model = SmallCNN().to(DEVICE)
    ckpt  = torch.load(path, map_location=DEVICE, weights_only=True)
    state = ckpt['model'] if 'model' in ckpt else ckpt
    model.load_state_dict(state)
    model.eval()
    return model

erm_model = load_model(ERM_CKPT)
crs_model = load_model(CRS_CKPT)

# ── Build red and green versions of ALL test images ───────────────────────

raw = MNIST(DATA_ROOT, train=False, download=False,
            transform=transforms.ToTensor())

imgs_red, imgs_green = [], []

for img_gray, digit in raw:
    red    = img_gray.expand(3, -1, -1).clone()
    red[1] = 0.0;  red[2] = 0.0

    green    = img_gray.expand(3, -1, -1).clone()
    green[0] = 0.0; green[2] = 0.0

    imgs_red.append(red)
    imgs_green.append(green)

imgs_red   = torch.stack(imgs_red)
imgs_green = torch.stack(imgs_green)

# ── Compute |ΔP| for both models ─────────────────────────────────────────

@torch.no_grad()
def prob_y1(model, imgs, batch=512):
    probs = []
    for i in range(0, len(imgs), batch):
        logits = model(imgs[i:i+batch])
        probs.append(F.softmax(logits, dim=1)[:, 1])
    return torch.cat(probs).numpy()

erm_delta = np.abs(prob_y1(erm_model, imgs_green) - prob_y1(erm_model, imgs_red))
crs_delta = np.abs(prob_y1(crs_model, imgs_green) - prob_y1(crs_model, imgs_red))

# ── Empirical CDF ─────────────────────────────────────────────────────────

def ecdf(data):
    x = np.sort(data)
    y = np.arange(1, len(x) + 1) / len(x)
    return x, y

erm_x, erm_y = ecdf(erm_delta)
crs_x, crs_y = ecdf(crs_delta)

# ── Figure ────────────────────────────────────────────────────────────────

ERM_COLOR = '#ff7f0e'
CRS_COLOR = '#1f77b4'

fig, ax = plt.subplots(figsize=(6.5, 4.5))

ax.plot(erm_x, erm_y, color=ERM_COLOR, linewidth=2.0,
        label=f'ERM   (mean |ΔP| = {erm_delta.mean():.3f})')
ax.plot(crs_x, crs_y, color=CRS_COLOR, linewidth=2.0,
        label=f'CRS λ=5.0   (mean |ΔP| = {crs_delta.mean():.3f})')

# Shade the gap between curves
ax.fill_betweenx(
    np.linspace(0, 1, 500),
    np.interp(np.linspace(0, 1, 500),
              erm_y, erm_x, left=0, right=1),
    np.interp(np.linspace(0, 1, 500),
              crs_y, crs_x, left=0, right=1),
    alpha=0.12, color='grey', label='Gap (CRS more invariant)'
)

# Reference lines at key thresholds
for thresh, label_offset in [(0.1, 0.03), (0.5, 0.03)]:
    erm_frac = np.mean(erm_delta <= thresh) * 100
    crs_frac = np.mean(crs_delta <= thresh) * 100
    ax.axvline(thresh, color='grey', linestyle=':', linewidth=1.0, alpha=0.6)
    ax.annotate(
        f't={thresh}\nERM: {erm_frac:.0f}%\nCRS: {crs_frac:.0f}%',
        xy=(thresh, 0.45),
        xytext=(thresh + label_offset, 0.42),
        fontsize=8, color='#444444',
        bbox=dict(boxstyle='round,pad=0.25', facecolor='white',
                  edgecolor='grey', alpha=0.85)
    )

ax.set_xlabel('Color Sensitivity Threshold  t = |P(y=1 | red) − P(y=1 | green)|',
              fontsize=10)
ax.set_ylabel('Fraction of examples with |ΔP| ≤ t', fontsize=10)
ax.set_xlim(-0.01, 1.01)
ax.set_ylim(0, 1.05)
ax.grid(linestyle='--', linewidth=0.5, alpha=0.5)
ax.spines[['top', 'right']].set_visible(False)
ax.legend(fontsize=10, loc='lower right', framealpha=0.9)

ax.set_title(
    'CDF of Color Sensitivity — CRS curve rises faster toward 1\n'
    '(higher CDF = more examples are color-invariant at that threshold)',
    fontsize=10, pad=10
)

plt.tight_layout()

os.makedirs("figures", exist_ok=True)
fig.savefig("figures/cmnist_color_sensitivity.pdf", bbox_inches='tight', dpi=300)
fig.savefig("figures/cmnist_color_sensitivity.png", bbox_inches='tight', dpi=150)
print("Saved → figures/cmnist_color_sensitivity.pdf")
print("Saved → figures/cmnist_color_sensitivity.png")
