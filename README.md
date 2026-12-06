# Spurious Sensitivity Index (SSI)

Code for the TMLR submission *"Spurious Sensitivity Index:
Augmentation-Consistency Regularization for Worst-Group Robustness"*
(anonymized for review).

> **Naming note:** throughout the code the SSI method is selected with
> the flag `--method crs` (a legacy internal name). `crs` = SSI.

## Layout

```
cmnist/      Colored MNIST: training, mechanism analysis, backbone Jacobian
celeba/      CelebA: training (7 methods), DFR refit, AFR, effect sizes
waterbirds/  Waterbirds: training (8 methods), DFR refit, AFR, linear probe
analysis/    Dual-gate paired tests + BH-FDR + bootstrap/LOSO (Appendix N)
```

## Setup

Python >= 3.9, CUDA GPU recommended.

```
pip install -r requirements.txt
```

## Data

* **Colored MNIST** — built on the fly from torchvision MNIST
  (auto-download); construction follows the WGA-style protocol
  described in the paper.
* **CelebA** — place `img_align_celeba/`, `list_attr_celeba.csv`,
  `list_eval_partition.csv` under a root passed via `--data_root`.
* **Waterbirds** — the official `waterbird_complete95_forest2water2`
  release (contains `metadata.csv`), passed via `--data_root`.

## Seeds and protocol

CMNIST: seeds 42-51 (n=10). CelebA: seeds 40-49 (n=10). Waterbirds:
seeds 42-56 (n=15). All methods share the base training pipeline per
benchmark; final-epoch checkpoints are evaluated (no early stopping);
significance = dual-gate (Wilcoxon AND paired-t) with BH-FDR at
alpha=0.05 within each table family (`analysis/paired_stats.py`).

## Reproducing the paper

### Table 2 + Table 3 (CMNIST)

```
# per seed in 42..51, per method in {erm, irm, jtt, groupdro, crs}:
python cmnist/train_cmnist.py --method crs --lam 5.0 --seed 42 --save_dir out/cmnist
```

### Figure 1, Appendices B-C (mechanism validation, 60 checkpoints)

Train the lambda sweep (`--lam` in {0.01, 0.1, 0.5, 1.0, 5.0} x seeds
42-51, plus the 10 ERM runs), then:

```
python cmnist/eval_ssi_kl_wga.py --checkpoint <ckpt.pt> --output <m.json> --seed <s>
python cmnist/aggregate_p13.py            # pooled Spearman (Fig. 1)
python cmnist/c1_mixed_effects_spearman.py  # within-lambda + LME (Appendix C)
```

### Appendix D (backbone Jacobian, Table 8)

```
python cmnist/eval_backbone_jacobian.py     --checkpoint <ckpt.pt> --output <raw.json>
python cmnist/eval_backbone_jacobian_std.py --checkpoint <ckpt.pt> --output <std.json>
```

### Table 4 (CelebA, 7 methods + DFR)

```
# methods: erm, irm, groupdro, crs (lam 0.5), augmix, jtt, erm_balanced
python celeba/train_celeba.py --method crs --lam 0.5 --seed 40 --data_root <celeba>
python celeba/finetune_fc_celeba.py --ckpt <backbone.pt> --data_root <celeba> --seed 40
python celeba/finetune_fc_afr_v2_celeba.py ...   # AFR row
python celeba/summary_celeba_full.py             # aggregation + tests
python celeba/c2_bootstrap_loso.py               # effect sizes (appendix)
```

### Appendix L (tau-specification robustness, CelebA)

```
python celeba/train_celeba.py --method crs --proxy_type {multi,face_blur,multi_face} ...
```

### Table 5 (Waterbirds, 8 methods + DFR)

```
# methods: erm, irm, groupdro, crs (lam 0.5), augmix, jtt, erm_balanced
python waterbirds/train_waterbirds.py --method crs --lam 0.5 --epochs 100 --seed 42 --data_root <wb>
python waterbirds/finetune_fc_waterbirds.py --ckpt <backbone.pt> --data_root <wb> --seed 42
python waterbirds/finetune_fc_afr_v2.py ...            # AFR row (variant used in Table 5)
python waterbirds/finetune_fc_afr_v2_qiu_exact.py ...  # strict AFR reproduction (appendix)
```

### Table 6 (attribution ablation) and Appendix P (injection forms)

```
# compute-matched:
python cmnist/train_cmnist_tau2v.py --seed 42                       # CMNIST (2-view CE)
python waterbirds/train_waterbirds.py --method erm_spu ...          # Waterbirds (4-view CE)
python celeba/train_celeba_tau_aug.py --mode fourview ...           # CelebA (4-view CE)
# stochastic (Appendix P):
python cmnist/train_cmnist_tau_aug.py --p_aug 0.5 ...               # also --p_aug 1.0 (collapse)
python waterbirds/train_wb_tau_aug.py --p_aug 0.5 ...
python celeba/train_celeba_tau_aug.py --mode replace --p_aug 0.5 ...
```

### Appendix J (linear probe vs. DFR)

```
python waterbirds/linear_probe.py --ckpt <backbone.pt> --data_root <wb> --seed 42
```

### Appendix O (extended CMNIST ablations)

Lambda sweep: `--lam` sweep above. GroupDRO step size:
`--method groupdro --dro_eta` in {0.001, 0.01, 0.05, 0.1, 0.5}.
Color-sensitivity CDFs: `cmnist/plot_color_sensitivity.py`.
Pareto trace: `cmnist/plot_pareto_n10.py`.

### Statistics for any table

```
python analysis/paired_stats.py \
    --ref "SSI=out/crs_seed*_dfr_results.pt" \
    --cmp "ERM=out/erm_seed*_dfr_results.pt" --bootstrap 10000
```

## DFR implementation note

As stated in the paper (Appendix N), the DFR head refit runs with the
backbone in training mode, so BatchNorm statistics adapt to the
group-balanced subset while all backbone weights remain frozen; this
is applied uniformly to every method in every DFR comparison.
