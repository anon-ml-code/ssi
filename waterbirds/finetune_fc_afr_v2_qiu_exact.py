"""
finetune_fc_afr_v2_qiu_exact.py - AFR strictly per Qiu et al. 2023 Appendix B.3.

Protocol (Waterbirds, from Qiu 2023 Appendix B.3):
- Warm-start: init head to ERM head values ("initializing them to their values
  at the end of stage 1")
- Loss: sum_i alpha_i * CE(W^T phi(x_i), y_i) + nu * ||W||^2   (L2 on W, not delta)
- Optimizer: full-batch gradient descent, lr=1e-2, momentum=0
- Epochs: 500
- gamma grid: 33 points linearly spaced in [4, 20]
- nu (L2) grid: {0, 0.1, 0.2, 0.3, 0.4}
- Model selection: worst-group val WGA
- No grad clip mentioned in Qiu; we use grad_clip=1.0 for numerical safety.
"""
import argparse, os, sys, torch, numpy as np, pandas as pd
import torch.nn as nn, torch.nn.functional as F, torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import models, transforms
from PIL import Image

_DEFAULT_WORKERS = 0 if sys.platform == 'win32' else 4


class WBDataset(Dataset):
    def __init__(self, root, split='train', transform=None):
        self.root = root; self.transform = transform
        meta = pd.read_csv(os.path.join(root, 'metadata.csv'))
        m = {'train': 0, 'val': 1, 'test': 2}
        self.data = meta[meta['split'] == m[split]].reset_index(drop=True)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        r = self.data.iloc[i]
        img = Image.open(os.path.join(self.root, r['img_filename'])).convert('RGB')
        if self.transform:
            img = self.transform(img)
        y = int(r['y']); a = int(r['place'])
        return img, y, a, 2 * y + a


EVAL_TF = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def get_resnet50():
    w = models.ResNet50_Weights.IMAGENET1K_V1
    m = models.resnet50(weights=w)
    m.fc = nn.Linear(m.fc.in_features, 2)
    return m


@torch.no_grad()
def extract(model, ds, bs, device, nw):
    saved = model.fc
    model.fc = nn.Identity()
    model.eval()
    loader = DataLoader(ds, bs, shuffle=False, num_workers=nw, pin_memory=True)
    e, y, g = [], [], []
    for x, yy, _a, gg in loader:
        x = x.to(device, non_blocking=True)
        e.append(model(x).cpu()); y.append(yy); g.append(gg)
    model.fc = saved
    return torch.cat(e), torch.cat(y), torch.cat(g)


def evaluate_linear(W, b, emb, ys, gs):
    with torch.no_grad():
        preds = (emb @ W.T + b).argmax(1)
        ng = int(gs.max().item()) + 1
        gc = torch.zeros(ng); gt = torch.zeros(ng)
        for g in range(ng):
            m = (gs == g)
            gc[g] += (preds[m] == ys[m]).sum(); gt[g] += m.sum()
        ga = (100.0 * gc / (gt + 1e-8)).tolist()
        avg = (100.0 * gc.sum() / gt.sum()).item()
        worst = float(min(a for a, t in zip(ga, gt) if t > 0))
        return avg, worst, ga


def train_afr_qiu(W_erm_d, b_erm_d, rw_emb_d, rw_y_d, afr_w_d,
                  val_emb, val_y, val_g, test_emb, test_y, test_g,
                  nu, lr, epochs, grad_clip, device):
    """Qiu-faithful: warm-start from ERM head, full-batch GD, L2 on W itself."""
    # Warm-start: init head to ERM head values (paper: "initializing them to
    # their values at the end of stage 1")
    in_dim = rw_emb_d.shape[1]
    linear = nn.Linear(in_dim, 2, bias=True).to(device)
    with torch.no_grad():
        linear.weight.copy_(W_erm_d)
        linear.bias.copy_(b_erm_d)
    opt = optim.SGD(linear.parameters(), lr=lr, momentum=0.0, weight_decay=0.0)
    best_val_wga = -1.0
    best_W = W_erm_d.detach().cpu().clone()
    best_b = b_erm_d.detach().cpu().clone()
    best_avg = 0.0; best_wga = 0.0; best_grp = []
    for ep in range(1, epochs + 1):
        opt.zero_grad()
        # Full-batch on D_RW (Qiu Appendix B.3: "full-batch gradient descent")
        logits = linear(rw_emb_d)
        ce = F.cross_entropy(logits, rw_y_d, reduction='none')
        # L2 penalty on W directly (Qiu equation: + nu * ||W||^2)
        reg = linear.weight.pow(2).sum()
        loss = (afr_w_d * ce).sum() + nu * reg
        loss.backward()
        torch.nn.utils.clip_grad_norm_(linear.parameters(), max_norm=grad_clip)
        opt.step()
        with torch.no_grad():
            W_eff = linear.weight.detach().cpu()
            b_eff = linear.bias.detach().cpu()
        _, val_wga, _ = evaluate_linear(W_eff, b_eff, val_emb, val_y, val_g)
        if val_wga > best_val_wga:
            best_val_wga = val_wga
            best_W = W_eff.clone(); best_b = b_eff.clone()
            best_avg, best_wga, best_grp = evaluate_linear(best_W, best_b, test_emb, test_y, test_g)
    return best_val_wga, best_avg, best_wga, best_grp, best_W, best_b


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt', required=True)
    p.add_argument('--data_root', required=True)
    p.add_argument('--save_dir', default=None)
    p.add_argument('--epochs', type=int, default=500)  # Qiu B.3
    p.add_argument('--lr', type=float, default=1e-2)   # Qiu B.3
    p.add_argument('--gamma_lo', type=float, default=4.0)   # Qiu grid [4, 20]
    p.add_argument('--gamma_hi', type=float, default=20.0)
    p.add_argument('--gamma_n', type=int, default=33)       # Qiu: 33 points
    p.add_argument('--nu_grid', type=str, default='0.0,0.1,0.2,0.3,0.4')  # Qiu
    p.add_argument('--extract_batch', type=int, default=128)
    p.add_argument('--grad_clip', type=float, default=1.0)
    p.add_argument('--erm_frac', type=float, default=0.80)
    p.add_argument('--gpu', type=int, default=0)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--num_workers', type=int, default=_DEFAULT_WORKERS)
    a = p.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    device = torch.device(f'cuda:{a.gpu}' if torch.cuda.is_available() else 'cpu')
    if a.save_dir is None:
        a.save_dir = os.path.dirname(a.ckpt)
    os.makedirs(a.save_dir, exist_ok=True)
    gamma_grid = np.linspace(a.gamma_lo, a.gamma_hi, a.gamma_n).tolist()
    nu_grid = [float(v) for v in a.nu_grid.split(',')]

    print(f'=== AFR v2 QIU-EXACT seed={a.seed} ===')
    print(f'  gamma_grid=linspace({a.gamma_lo}, {a.gamma_hi}, {a.gamma_n})')
    print(f'  nu_grid={nu_grid}, lr={a.lr}, epochs={a.epochs}, full-batch, momentum=0')

    model = get_resnet50().to(device)
    ck = torch.load(a.ckpt, map_location=device, weights_only=False)
    st = ck['model'] if isinstance(ck, dict) and 'model' in ck else ck
    model.load_state_dict(st)
    W_erm = model.fc.weight.detach().cpu().clone()
    b_erm = model.fc.bias.detach().cpu().clone()

    full = WBDataset(a.data_root, 'train', EVAL_TF)
    val = WBDataset(a.data_root, 'val', EVAL_TF)
    test = WBDataset(a.data_root, 'test', EVAL_TF)
    n = len(full)
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(a.seed)).tolist()
    n_erm = int(a.erm_frac * n); rw_idx = perm[n_erm:]
    rw = Subset(full, rw_idx)
    print(f'D_RW: last {len(rw_idx)}/{n} train examples')

    print('Extracting embeddings...')
    rw_emb, rw_y, rw_g = extract(model, rw, a.extract_batch, device, a.num_workers)
    val_emb, val_y, val_g = extract(model, val, a.extract_batch, device, a.num_workers)
    test_emb, test_y, test_g = extract(model, test, a.extract_batch, device, a.num_workers)
    print(f'  D_RW={len(rw_emb)} val={len(val_emb)} test={len(test_emb)}')

    avg0, worst0, _ = evaluate_linear(W_erm, b_erm, test_emb, test_y, test_g)
    print(f'ERM head - Test Avg: {avg0:.2f}%  WGA: {worst0:.2f}%')

    with torch.no_grad():
        p_y = F.softmax(rw_emb @ W_erm.T + b_erm, dim=1).gather(1, rw_y.unsqueeze(1)).squeeze(1)
    rw_emb_d = rw_emb.to(device); rw_y_d = rw_y.to(device)
    W_erm_d = W_erm.to(device); b_erm_d = b_erm.to(device)

    n_configs = len(gamma_grid) * len(nu_grid)
    print(f'\nGrid: {len(gamma_grid)} gammas x {len(nu_grid)} nus = {n_configs} configs, {a.epochs} epochs each')
    print(f"{'gamma':>6}{'nu':>7}{'effN':>10}{'val_WGA':>10}{'test_Avg':>10}{'test_WGA':>10}")
    print('-' * 55)
    best = None
    for gamma in gamma_grid:
        w = torch.exp(-gamma * p_y); w = w / w.sum(); w_d = w.to(device)
        effN = float(1.0 / (w.pow(2).sum() + 1e-12))
        for nu in nu_grid:
            v, ta, tw, tg, Wb, bb = train_afr_qiu(W_erm_d, b_erm_d, rw_emb_d, rw_y_d, w_d,
                                                  val_emb, val_y, val_g, test_emb, test_y, test_g,
                                                  nu, a.lr, a.epochs, a.grad_clip, device)
            print(f'{gamma:>6.2f}{nu:>7.3f}{effN:>10.1f}{v:>9.2f}%{ta:>9.2f}%{tw:>9.2f}%')
            if best is None or v > best['val']:
                best = dict(gamma=gamma, nu=nu, val=v, ta=ta, tw=tw, tg=tg, W=Wb, b=bb, effN=effN)
    print('-' * 55)
    print(f"  Best: gamma={best['gamma']:.2f}  nu={best['nu']}")
    print(f'  ERM baseline: Avg={avg0:.2f}%  WGA={worst0:.2f}%')
    print(f"  AFR-Qiu-exact: Avg={best['ta']:.2f}%  WGA={best['tw']:.2f}%  (Delta={best['tw']-worst0:+.2f})")

    out = os.path.join(a.save_dir, f'afr_v2_qiu_exact_seed{a.seed}_dfr_results.pt')
    torch.save(dict(method='afr_v2_qiu_exact', seed=a.seed,
                    gamma=best['gamma'], reg_coeff=best['nu'],
                    before_avg=avg0, before_worst=worst0,
                    test_avg=best['ta'], test_worst=best['tw'], test_group=best['tg'],
                    best_val_wga=best['val'], eff_n=best['effN']), out)
    torch.save({'W': best['W'], 'b': best['b'], 'args': vars(a)},
               os.path.join(a.save_dir, f'afr_v2_qiu_exact_seed{a.seed}_dfr.pt'))
    print(f'Saved -> {out}')


if __name__ == '__main__':
    main()
