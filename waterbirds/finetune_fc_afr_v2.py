"""
finetune_fc_afr_v2.py — Faithful Qiu et al. 2023 (ICML) AFR reproduction.

Stage 2 of AFR: assumes a stage-1 ERM checkpoint trained on D_ERM (first 80%
of Waterbirds train). Splits D_RW (last 20%) deterministically by --seed
matching train_erm_80.py.

Recipe (from AFR paper + AndPotap/afr GitHub):
  - D_RW = last 20% of train (held out from stage-1 ERM)
  - Compute weights on D_RW: w_i = exp(-gamma * p_y_i), normalized to sum=1
  - Residual head: logits = (frozen ERM head) + new_linear(emb), train only new_linear
  - new_linear initialized with default torch.nn.Linear (kaiming-uniform)
  - SGD, momentum=0, lr=0.01, wd=0
  - Full-batch on cached embeddings, 500 epochs
  - Loss = sum(w * CE) + reg_coeff * (|new_linear.weight|^2 + |new_linear.bias|^2)
  - Gradient clipping: L2 norm = 1.0
  - Best epoch by VAL WGA (separate held-out val set, not D_RW or test)
  - Per-seed sweep over (gamma, reg_coeff) selected by val WGA
"""
import argparse, os, sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import models, transforms
from PIL import Image

_DEFAULT_WORKERS = 0 if sys.platform == 'win32' else 2


class WaterbirdsDataset(Dataset):
    _SPLIT_MAP = {'train': 0, 'val': 1, 'test': 2}
    def __init__(self, root, split='train', transform=None):
        self.root = root; self.transform = transform
        meta = pd.read_csv(os.path.join(root, 'metadata.csv'))
        self.data = meta[meta['split'] == self._SPLIT_MAP[split]].reset_index(drop=True)
    def __len__(self): return len(self.data)
    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        img = Image.open(os.path.join(self.root, row['img_filename'])).convert('RGB')
        if self.transform: img = self.transform(img)
        return img, int(row['y']), int(row['place']), 2*int(row['y'])+int(row['place'])


EVAL_TF = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def get_resnet50():
    weights = models.ResNet50_Weights.IMAGENET1K_V1
    model = models.resnet50(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, 2)
    return model


@torch.no_grad()
def extract_embeddings(model, dataset, batch_size, device, num_workers=2):
    saved_fc = model.fc
    model.fc = nn.Identity()
    model.eval()
    loader = DataLoader(dataset, batch_size, shuffle=False,
                        num_workers=num_workers, pin_memory=True)
    embs, ys, gs = [], [], []
    for x, y, _p, g in loader:
        x = x.to(device, non_blocking=True)
        emb = model(x).cpu()
        embs.append(emb); ys.append(y); gs.append(g)
    model.fc = saved_fc
    return torch.cat(embs), torch.cat(ys), torch.cat(gs)


def evaluate_linear(W, b, emb, ys, gs):
    with torch.no_grad():
        logits = emb @ W.T + b
        preds = logits.argmax(1)
        n_groups = int(gs.max().item()) + 1
        gc = torch.zeros(n_groups); gt = torch.zeros(n_groups)
        for g in range(n_groups):
            mask = (gs == g)
            gc[g] += (preds[mask] == ys[mask]).sum().item()
            gt[g] += mask.sum().item()
        group_acc = (100.0 * gc / (gt + 1e-8)).tolist()
        avg = (100.0 * gc.sum() / gt.sum()).item()
        worst = float(min(a for a, t in zip(group_acc, gt) if t > 0))
        return avg, worst, group_acc


def train_afr_residual(W_erm_d, b_erm_d, rw_emb_d, rw_y_d, afr_w_d,
                      val_emb, val_y, val_g, test_emb, test_y, test_g,
                      reg_coeff, lr, epochs, grad_clip, init_seed, device):
    """Train residual head with given hyperparameters; return best (val_wga, test_avg, test_wga, group)."""
    torch.manual_seed(init_seed)
    in_dim = rw_emb_d.shape[1]
    linear = nn.Linear(in_dim, 2, bias=True).to(device)
    opt = optim.SGD(linear.parameters(), lr=lr, momentum=0.0, weight_decay=0.0)
    erm_logits_rw = rw_emb_d @ W_erm_d.T + b_erm_d
    val_d = val_emb.to(device); test_d = test_emb.to(device)
    erm_logits_val = val_d @ W_erm_d.T + b_erm_d
    erm_logits_test = test_d @ W_erm_d.T + b_erm_d
    best_val_wga = -1.0
    best_W = (W_erm_d).detach().cpu().clone()
    best_b = (b_erm_d).detach().cpu().clone()
    best_avg = 0.0; best_wga = 0.0; best_grp = []
    # Per AndPotap/afr: train num_epochs steps, eval AFTER each step (epoch 1..N).
    # Random-init epoch 0 is excluded from val-WGA selection so the chosen
    # checkpoint reflects actual AFR training, not init noise.
    for ep in range(1, epochs + 1):
        opt.zero_grad()
        logits = erm_logits_rw + linear(rw_emb_d)
        ce = F.cross_entropy(logits, rw_y_d, reduction='none')
        reg = linear.weight.pow(2).sum() + linear.bias.pow(2).sum()
        loss = (afr_w_d * ce).sum() + reg_coeff * reg
        loss.backward()
        torch.nn.utils.clip_grad_norm_(linear.parameters(), max_norm=grad_clip)
        opt.step()
        with torch.no_grad():
            W_eff = (W_erm_d + linear.weight).detach().cpu()
            b_eff = (b_erm_d + linear.bias).detach().cpu()
        _, val_wga, _ = evaluate_linear(W_eff, b_eff, val_emb, val_y, val_g)
        if val_wga > best_val_wga:
            best_val_wga = val_wga
            best_W = W_eff.clone(); best_b = b_eff.clone()
            best_avg, best_wga, best_grp = evaluate_linear(best_W, best_b, test_emb, test_y, test_g)
    return best_val_wga, best_avg, best_wga, best_grp, best_W, best_b


def main():
    p = argparse.ArgumentParser('AFR v2 (Qiu et al. 2023, faithful)')
    p.add_argument('--ckpt', required=True,
                   help='Stage-1 ERM checkpoint trained on D_ERM (first 80% of train).')
    p.add_argument('--data_root', required=True)
    p.add_argument('--save_dir', default=None)
    p.add_argument('--epochs', type=int, default=500)
    p.add_argument('--lr', type=float, default=0.01)
    p.add_argument('--gamma_grid', type=str, default='4,6,8,10,14',
                   help='Comma-separated gamma values to sweep.')
    p.add_argument('--reg_grid', type=str, default='0.0,0.05,0.1,0.2',
                   help='Comma-separated reg_coeff values to sweep.')
    p.add_argument('--batch_size', type=int, default=128)
    p.add_argument('--grad_clip', type=float, default=1.0)
    p.add_argument('--erm_frac', type=float, default=0.80)
    p.add_argument('--gpu', type=int, default=0)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--num_workers', type=int, default=_DEFAULT_WORKERS)
    args = p.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    if args.save_dir is None: args.save_dir = os.path.dirname(args.ckpt)
    os.makedirs(args.save_dir, exist_ok=True)
    seed = args.seed; method = "afr_v2"
    gamma_grid = [float(g) for g in args.gamma_grid.split(',')]
    reg_grid   = [float(r) for r in args.reg_grid.split(',')]

    print(f"=== AFR v2 (residual + per-seed sweep) seed={seed} ===")
    print(f"  Ckpt: {args.ckpt}")
    print(f"  gamma_grid={gamma_grid}, reg_grid={reg_grid}, lr={args.lr}, epochs={args.epochs}")

    # Load stage-1 ERM
    model = get_resnet50().to(device)
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    state = ckpt['model'] if isinstance(ckpt, dict) and 'model' in ckpt else ckpt
    model.load_state_dict(state)
    W_erm = model.fc.weight.detach().cpu().clone()
    b_erm = model.fc.bias.detach().cpu().clone()

    full_train = WaterbirdsDataset(args.data_root, 'train', EVAL_TF)
    val_ds = WaterbirdsDataset(args.data_root, 'val', EVAL_TF)
    test_ds = WaterbirdsDataset(args.data_root, 'test', EVAL_TF)

    n_total = len(full_train)
    perm = torch.randperm(n_total, generator=torch.Generator().manual_seed(args.seed)).tolist()
    n_erm = int(args.erm_frac * n_total)
    rw_idx = perm[n_erm:]
    rw_ds = Subset(full_train, rw_idx)
    print(f"D_RW: last {len(rw_idx)}/{n_total} train examples (held out from D_ERM)")

    print("Extracting embeddings...")
    rw_emb, rw_y, rw_g = extract_embeddings(model, rw_ds, args.batch_size, device, args.num_workers)
    val_emb, val_y, val_g = extract_embeddings(model, val_ds, args.batch_size, device, args.num_workers)
    test_emb, test_y, test_g = extract_embeddings(model, test_ds, args.batch_size, device, args.num_workers)
    print(f"  D_RW: {len(rw_emb)} | val: {len(val_emb)} | test: {len(test_emb)}")

    avg0, worst0, _ = evaluate_linear(W_erm, b_erm, test_emb, test_y, test_g)
    print(f"\nERM head — Test Avg: {avg0:.2f}%  Test WGA: {worst0:.2f}%")

    # Compute p_y on D_RW once (independent of gamma)
    with torch.no_grad():
        logits = rw_emb @ W_erm.T + b_erm
        p_y = F.softmax(logits, dim=1).gather(1, rw_y.unsqueeze(1)).squeeze(1)

    W_erm_d = W_erm.to(device); b_erm_d = b_erm.to(device)
    rw_emb_d = rw_emb.to(device); rw_y_d = rw_y.to(device)

    # Per-seed sweep over (gamma, reg)
    print(f"\n{'gamma':>6} {'reg':>6} {'effN':>8} {'val_WGA':>9} {'test_Avg':>9} {'test_WGA':>9}")
    print('─' * 60)
    best = None
    for gamma in gamma_grid:
        afr_w = torch.exp(-gamma * p_y)
        afr_w = afr_w / afr_w.sum()  # match official: weights sum to 1
        afr_w_d = afr_w.to(device)
        eff_n = float(1.0 / (afr_w.pow(2).sum() + 1e-12))  # entropy-based eff_N for sum-1 weights
        for reg in reg_grid:
            v, ta, tw, tg, W_b, b_b = train_afr_residual(
                W_erm_d, b_erm_d, rw_emb_d, rw_y_d, afr_w_d,
                val_emb, val_y, val_g, test_emb, test_y, test_g,
                reg, args.lr, args.epochs, args.grad_clip, init_seed=args.seed, device=device)
            print(f"{gamma:>6.1f} {reg:>6.3f} {eff_n:>8.1f} {v:>8.2f}% {ta:>8.2f}% {tw:>8.2f}%")
            if best is None or v > best['val_wga']:
                best = dict(gamma=gamma, reg=reg, val_wga=v, test_avg=ta, test_wga=tw,
                            test_group=tg, eff_n=eff_n, W=W_b, b=b_b)

    print('─' * 60)
    print(f"  Best config: gamma={best['gamma']}, reg={best['reg']}")
    print(f"  ERM head     : Avg={avg0:.2f}%  WGA={worst0:.2f}%")
    print(f"  AFR best     : Avg={best['test_avg']:.2f}%  WGA={best['test_wga']:.2f}%  "
          f"(Δ={best['test_wga']-worst0:+.2f}%)")
    for n, a in zip(['LB×Land','LB×Water','WB×Land','WB×Water'], best['test_group']):
        print(f"    {n}: {a:.2f}%")
    print(f"  best_val_WGA = {best['val_wga']:.2f}%")

    out = os.path.join(args.save_dir, f'{method}_seed{seed}_dfr_results.pt')
    torch.save(dict(method=method, seed=seed,
                    gamma=best['gamma'], reg_coeff=best['reg'],
                    before_avg=avg0, before_worst=worst0,
                    test_avg=best['test_avg'], test_worst=best['test_wga'],
                    test_group=best['test_group'],
                    best_val_wga=best['val_wga'], eff_n=best['eff_n'],
                    recipe='Qiu et al. 2023 ICML faithful (residual head, exp(-γ p_y), bias-in-reg, per-seed γ×reg sweep)',
                    hyperparams=dict(epochs=args.epochs, lr=args.lr,
                                     batch_size=args.batch_size, grad_clip=args.grad_clip,
                                     erm_frac=args.erm_frac,
                                     gamma_grid=gamma_grid, reg_grid=reg_grid)),
               out)
    torch.save({'W': best['W'], 'b': best['b'], 'args': vars(args)},
               os.path.join(args.save_dir, f'{method}_seed{seed}_dfr.pt'))
    print(f"\nSaved → {out}")


if __name__ == '__main__':
    main()
