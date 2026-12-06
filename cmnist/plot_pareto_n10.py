"""
n=10 Pareto frontier (Clean Acc vs WGA) for CMNIST CRS λ-sweep.
Updated for R2-T1.5: multi-seed (10 seeds 42-51), with error bars.
Saves: figures/cmnist_pareto.pdf
       figures/cmnist_pareto.png
"""
import os, glob
import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def get(d, *keys):
    for k in keys:
        if k in d: return d[k]
    return None


def load_all(pat):
    out = []
    for f in sorted(glob.glob(pat)):
        d = torch.load(f, map_location='cpu', weights_only=False)
        ca = get(d, 'test_avg', 'val_avg', 'test_acc')
        wg = get(d, 'test_worst', 'val_worst', 'worst')
        if ca is not None and wg is not None:
            out.append((float(ca), float(wg)))
    return np.array(out)


def stats(arr):
    return arr[:, 0].mean(), arr[:, 0].std(ddof=1), arr[:, 1].mean(), arr[:, 1].std(ddof=1)


# ── CRS λ sweep, n=10 each ────────────────────────────────────────────────
LAM_DIR = {
    0.01: ['checkpoints_cmnist_aug_lam001/crs_seed42_results.pt',
           'checkpoints_cmnist_aug_lam001_seed*/crs_seed*_results.pt'],
    0.1:  ['checkpoints_cmnist_aug_lam01/crs_seed42_results.pt',
           'checkpoints_cmnist_aug_lam01_seed*/crs_seed*_results.pt'],
    0.5:  ['checkpoints_cmnist_aug_lam05/crs_seed42_results.pt',
           'checkpoints_cmnist_aug_lam05_seed*/crs_seed*_results.pt'],
    1.0:  ['checkpoints_cmnist_aug_lam10/crs_seed42_results.pt',
           'checkpoints_cmnist_aug_lam10_seed*/crs_seed*_results.pt'],
    5.0:  ['checkpoints_cmnist_10seed_lam50/crs_seed*_results.pt'],
}

lams = sorted(LAM_DIR.keys())
crs_data = []
for lam in lams:
    arrs = []
    for pat in LAM_DIR[lam]:
        arrs.append(load_all(pat))
    arr = np.vstack([a for a in arrs if a.size > 0])
    crs_data.append(stats(arr))
    print(f'λ={lam:>4}  n={len(arr):>2}  '
          f'clean={arr[:,0].mean():.2f}±{arr[:,0].std(ddof=1):.2f}  '
          f'WGA={arr[:,1].mean():.2f}±{arr[:,1].std(ddof=1):.2f}')

crs_clean_m  = np.array([d[0] for d in crs_data])
crs_clean_s  = np.array([d[1] for d in crs_data])
crs_wga_m    = np.array([d[2] for d in crs_data])
crs_wga_s    = np.array([d[3] for d in crs_data])

# ── Baselines (n=10, from main tab:cmnist) ───────────────────────────────
baselines = {
    'ERM':       (93.20, 0.37, 85.41, 0.70, '#888888', '--'),
    'IRM':       (93.15, 0.36, 85.40, 0.81, '#ff7f0e', '-.'),
    'JTT':       (92.72, 0.58, 83.78, 3.10, '#8c564b', (0, (3, 1, 1, 1))),
    'GroupDRO$^\\dagger$': (95.80, 0.24, 91.01, 0.63, '#2ca02c', ':'),
}

# ── Plot ──────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(6.4, 4.6))

for label, (ca_m, ca_s, wg_m, wg_s, color, ls) in baselines.items():
    ax.axhline(wg_m, color=color, linestyle=ls, linewidth=1.4,
               label=f"{label}  (WGA={wg_m:.1f}±{wg_s:.1f}%)")
    ax.errorbar(ca_m, wg_m, xerr=ca_s, yerr=wg_s,
                fmt='D', color=color, markersize=6, capsize=3, zorder=5)

# CRS Pareto curve with X/Y error bars
ax.errorbar(crs_clean_m, crs_wga_m,
            xerr=crs_clean_s, yerr=crs_wga_s,
            fmt='-o', color='#1f77b4', linewidth=2.0,
            markersize=7, capsize=3, zorder=6, label='CRS (ours, n=10)')

# Annotate each lambda
offsets = {
    0.01: (-0.5,  -3.0),
    0.1:  ( 0.20, -2.5),
    0.5:  ( 0.20, -1.8),
    1.0:  ( 0.20, -1.6),
    5.0:  ( 0.20,  0.6),
}
for lam, ca, wga in zip(lams, crs_clean_m, crs_wga_m):
    dx, dy = offsets[lam]
    ax.annotate(f"$\\lambda={lam}$",
                xy=(ca, wga), xytext=(ca + dx, wga + dy),
                fontsize=8, color='#1f77b4',
                arrowprops=dict(arrowstyle='->', color='#1f77b4',
                                lw=0.7, shrinkA=0, shrinkB=3))

# Highlight best CRS point
ax.scatter([crs_clean_m[-1]], [crs_wga_m[-1]], s=130, color='#1f77b4',
           zorder=7, edgecolors='black', linewidths=0.8)

ax.set_xlabel("Clean Accuracy (%)", fontsize=12)
ax.set_ylabel("Worst-Group Accuracy (%)", fontsize=12)
ax.set_title("CMNIST: Clean Acc vs WGA Pareto Frontier  (n=10 seeds, mean ± std)",
             fontsize=11)
ax.set_xlim(88.5, 98.7)
ax.set_ylim(72,   96)
ax.grid(True, linestyle='--', linewidth=0.5, alpha=0.6)

handles, labels = ax.get_legend_handles_labels()
handles = [handles[-1]] + handles[:-1]
labels  = [labels[-1]]  + labels[:-1]
ax.legend(handles, labels, fontsize=8.5, loc='lower right',
          framealpha=0.9, edgecolor='#cccccc')

note = "$\\dagger$ GroupDRO uses group labels (oracle)"
ax.text(0.02, 0.03, note, transform=ax.transAxes,
        fontsize=7.5, color='#444444', va='bottom')

plt.tight_layout()

os.makedirs('figures', exist_ok=True)
fig.savefig('figures/cmnist_pareto.pdf', bbox_inches='tight', dpi=300)
fig.savefig('figures/cmnist_pareto.png', bbox_inches='tight', dpi=200)
print("Saved -> figures/cmnist_pareto.pdf")
print("Saved -> figures/cmnist_pareto.png")
