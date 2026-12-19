# openphenom-rxrx3-deconfounding

**PS-TVN-ZCA: plate- and spatially-deconfounded TVN with post-plate control ZCA re-whitening for Recursion OpenPhenom morphology embeddings.**

This repository benchmarks post-hoc, label-free alignment of Recursion's OpenPhenom foundation-model embeddings on the public RxRx3-core dataset, using Recursion's EFAAR benchmarking protocol and ground-truth annotations.

- Blog post by Ben Mabey, M.S.: [Nothing Short of Phenomenal: New Deep Learning Model Available on NVIDIA's BioNeMo Platform](https://www.recursion.com/news/nothing-short-of-phenomenal-new-deep-learning-model-available-on-nvidias-bionemo-platform)
- RxRx3 / OpenPhenom data on Hugging Face: [recursionpharma/rxrx3-core](https://huggingface.co/datasets/recursionpharma/rxrx3-core) and [recursionpharma/OpenPhenom](https://huggingface.co/recursionpharma/OpenPhenom)
- Evaluation protocol and annotations: [recursionpharma/EFAAR_benchmarking](https://github.com/recursionpharma/EFAAR_benchmarking)

## Summary

PS-TVN-ZCA extends Recursion's Typical Variation Normalization (TVN) with three additions: control-calibrated spatial well-position regression, robust per-plate median/MAD normalization, and a regularized partial ZCA re-whitening fitted on negative-control wells after the plate step. None of these steps uses biological relationship or target labels.

On RxRx3-core, compared with Recursion TVN:

- Mean two-tailed recall across the five EFAAR sources rises from **0.203 to 0.272** at 5% and from **0.287 to 0.359** at 10% (paired gene bootstrap, p < 0.001 for both).
- CORUM, HuMAP and StringDB recall improve significantly; Reactome and SIGNOR recall are slightly lower (not significant). See [Caveats](#caveats).
- Mean AUROC across six sources rises from 0.614 to 0.665 (p < 0.001).
- Compound-gene retrieval (signed cosine): macro AP 0.0256 to 0.0342 (p = 0.022) and Recall@5% 0.0674 to 0.0928 (p = 0.024); macro AUROC is not significantly different.
- Experiment-identity probe accuracy on wells drops from 0.262 to 0.073, plate-within-experiment probe accuracy from 0.445 to 0.280, and well-position R-squared from about 0.19-0.37 to about 0.
- Hubness skew (k = 10) drops from 8.63 to 4.43 and effective rank rises from 4.98 to 7.53.

## Method

![PS-TVN-ZCA pipeline](figures/fig1_pipeline.png)

1. **Stage 1 - global control standardization and spatial deconfounding.** Features are standardized with the mean and standard deviation of `EMPTY_control` wells. A ridge regression (`alpha = 100`) on a polynomial basis of well row, column and edge distance is fitted on control wells separately for each assay type and subtracted from all wells.
2. **Stage 2 - experiment-level TVN.** Control PCA, per-experiment control CenterScale, and regularized CORAL alignment of each experiment's control covariance to the global control covariance (`coral_reg = 0.25`).
3. **Stage 3 - robust plate median/MAD normalization.** Each plate is centered by its per-feature median and scaled by its per-feature MAD (x 1.4826), computed over all wells on the plate. This removes plate drift and experiment-dependent shifts relative to controls.
4. **Stage 4 - post-plate control ZCA re-whitening.** A regularized partial ZCA transform, `W = (C + lambda * mean_eig(C) * I)^(-0.5)` with `lambda = 0.05`, is fitted on the negative-control wells after the plate step and applied to all wells.

Wells are then aggregated to gene or compound mean profiles and compared with cosine similarity, as in EFAAR. The optional column-Z scoring (`colz_compound_gene_sim`) z-scores each gene column of the compound-gene similarity matrix.

## Figures

### Biological relationship recall

![Biological relationship recall](figures/fig2_biological_recall.png)

### Compound-gene retrieval, technical confounding and embedding geometry

![Compound-gene retrieval, confounding and geometry](figures/fig3_compound_batch_geometry.png)

### Paired bootstrap comparison against Recursion TVN

![Paired bootstrap forest plot vs TVN](figures/fig4_bootstrap_forest_vs_tvn.png)

## Results


Benchmark of post-hoc, label-free embedding alignment for Recursion OpenPhenom-S/16 morphology embeddings, evaluated with Recursion's EFAAR benchmark protocol and ground-truth annotations.

## Dataset

- Recursion `rxrx3-core`, public OpenPhenom embeddings: **222,601 wells × 384 dimensions** (126,900 CRISPR wells, 95,701 compound wells), cell type HUVEC.
- 180 experiments, 1,744 plates; **735 CRISPR query genes** used for gene–gene retrieval.
- Known gene–gene relationships among those genes (Recursion `EFAAR_benchmarking` annotations): CORUM 1,209, HuMAP 958, Reactome 569, SIGNOR 495, StringDB 1,737, OpenTargets_HighConfDisease 2,226.
- Compound–gene interactions: 2,921 records (779 compounds, 351 genes); evaluation uses the 487 compounds with ≥1 active target (≤ 1 µM) among the 735 genes.

Metrics: EFAAR two-tailed recall (a known pair counts if its cosine is in the bottom or top tail of all gene pairs; "recall @5%" = 2.5% per tail, "recall @10%" = 5% per tail, the EFAAR default `recall_0.05_0.95`), AUROC/AUPRC of known pairs vs. all other pairs.

## Biological relationship recall

| Method | CORUM R@5% / R@10% | HuMAP R@5% / R@10% | Reactome R@5% / R@10% | SIGNOR R@5% / R@10% | StringDB R@5% / R@10% | Mean-5 R@5% | Mean-5 R@10% | Mean AUROC (6) | Mean AUPRC (6) |
|---|---|---|---|---|---|---|---|---|---|
| Raw OpenPhenom | 0.0695 / 0.1166 | 0.0741 / 0.1399 | 0.0545 / 0.1054 | 0.0586 / 0.1051 | 0.0633 / 0.1209 | 0.0640 | 0.1176 | 0.4958 | 0.0044 |
| Standard ZCA Sphering | 0.1530 / 0.2589 | 0.1837 / 0.3038 | 0.0808 / 0.1353 | 0.0606 / 0.1253 | 0.1480 / 0.2470 | 0.1252 | 0.2140 | 0.6052 | 0.0119 |
| Recursion PCA-CenterScale (Exp) | 0.2126 / 0.3259 | 0.2599 / 0.3883 | 0.1037 / 0.1705 | 0.0909 / 0.1556 | 0.2055 / 0.2965 | 0.1745 | 0.2673 | 0.6072 | 0.0206 |
| Recursion TVN (Exp) | 0.2663 / 0.3788 | 0.3163 / 0.4415 | 0.1090 / 0.1582 | 0.0889 / 0.1455 | 0.2349 / 0.3126 | 0.2031 | 0.2873 | 0.6144 | 0.0323 |
| Ablation 1: + Spatial Deconfounding | 0.2696 / 0.3821 | 0.3246 / 0.4426 | 0.1107 / 0.1547 | 0.0889 / 0.1495 | 0.2401 / 0.3115 | 0.2068 | 0.2881 | 0.6145 | 0.0310 |
| Ablation 2: + Plate Median/MAD | 0.3821 / 0.4880 | 0.4656 / 0.5741 | 0.0721 / 0.1125 | 0.0566 / 0.1071 | 0.3086 / 0.3805 | 0.2570 | 0.3324 | 0.6568 | 0.0517 |
| PS-TVN-ZCA (Ours, Full) | 0.3970 / 0.5244 | 0.4875 / 0.6002 | 0.0879 / 0.1441 | 0.0687 / 0.1192 | 0.3184 / 0.4093 | 0.2719 | 0.3594 | 0.6650 | 0.0631 |

### Paired gene bootstrap (1,000 replicates, resampling the 735 genes): PS-TVN-ZCA − Recursion TVN (Exp)

| Metric | Δ [95% CI], p |
|---|---|
| Mean-5 recall @5% | +0.0699 [+0.0312, +0.1032], p < 0.001 |
| Mean-5 recall @10% | +0.0721 [+0.0283, +0.1134], p < 0.001 |
| CORUM recall @5% | +0.1337 [+0.0814, +0.1880], p < 0.001 |
| CORUM recall @10% | +0.1446 [+0.0831, +0.2089], p < 0.001 |
| CORUM AUROC | +0.0403 [+0.0091, +0.0713], p=0.006 |
| HuMAP recall @5% | +0.1671 [+0.1028, +0.2382], p < 0.001 |
| HuMAP recall @10% | +0.1607 [+0.0789, +0.2394], p=0.002 |
| HuMAP AUROC | +0.0421 [-0.0102, +0.0891], p=0.096 |
| Reactome recall @5% | -0.0165 [-0.0664, +0.0344], p=0.552 |
| Reactome recall @10% | -0.0151 [-0.0753, +0.0491], p=0.618 |
| Reactome AUROC | +0.0373 [-0.0114, +0.0881], p=0.138 |
| SIGNOR recall @5% | -0.0197 [-0.0892, +0.0370], p=0.620 |
| SIGNOR recall @10% | -0.0263 [-0.1105, +0.0437], p=0.538 |
| SIGNOR AUROC | +0.0478 [-0.0022, +0.1017], p=0.072 |
| StringDB recall @5% | +0.0847 [+0.0390, +0.1309], p < 0.001 |
| StringDB recall @10% | +0.0965 [+0.0477, +0.1432], p < 0.001 |
| StringDB AUROC | +0.0603 [+0.0327, +0.0876], p < 0.001 |
| OpenTargets_HighConfDisease recall @5% | -0.0214 [-0.0489, +0.0004], p=0.062 |
| OpenTargets_HighConfDisease recall @10% | -0.0256 [-0.0618, +0.0078], p=0.138 |
| OpenTargets_HighConfDisease AUROC | +0.0743 [+0.0351, +0.1141], p < 0.001 |
| Mean AUROC (6 sources) | +0.0503 [+0.0259, +0.0735], p < 0.001 |
| Mean AUPRC (6 sources) | +0.0306 [+0.0176, +0.0483], p < 0.001 |

### Paired gene bootstrap (1,000 replicates, resampling the 735 genes): PS-TVN-ZCA − Recursion PCA-CenterScale (Exp)

| Metric | Δ [95% CI], p |
|---|---|
| Mean-5 recall @5% | +0.0991 [+0.0539, +0.1434], p < 0.001 |
| Mean-5 recall @10% | +0.0939 [+0.0435, +0.1412], p=0.002 |
| CORUM recall @5% | +0.1883 [+0.1252, +0.2527], p < 0.001 |
| CORUM recall @10% | +0.1973 [+0.1262, +0.2754], p < 0.001 |
| CORUM AUROC | +0.0603 [+0.0258, +0.0959], p < 0.001 |
| HuMAP recall @5% | +0.2274 [+0.1435, +0.3152], p < 0.001 |
| HuMAP recall @10% | +0.2185 [+0.1314, +0.3079], p < 0.001 |
| HuMAP AUROC | +0.0573 [+0.0016, +0.1092], p=0.040 |
| Reactome recall @5% | -0.0130 [-0.0701, +0.0392], p=0.692 |
| Reactome recall @10% | -0.0286 [-0.1012, +0.0407], p=0.432 |
| Reactome AUROC | +0.0420 [-0.0074, +0.0959], p=0.098 |
| SIGNOR recall @5% | -0.0235 [-0.0972, +0.0339], p=0.566 |
| SIGNOR recall @10% | -0.0335 [-0.1306, +0.0480], p=0.478 |
| SIGNOR AUROC | +0.0426 [-0.0106, +0.0979], p=0.106 |
| StringDB recall @5% | +0.1163 [+0.0606, +0.1741], p < 0.001 |
| StringDB recall @10% | +0.1159 [+0.0558, +0.1753], p=0.002 |
| StringDB AUROC | +0.0700 [+0.0404, +0.0999], p < 0.001 |
| OpenTargets_HighConfDisease recall @5% | -0.0245 [-0.0523, +0.0000], p=0.052 |
| OpenTargets_HighConfDisease recall @10% | -0.0335 [-0.0720, +0.0022], p=0.064 |
| OpenTargets_HighConfDisease AUROC | +0.0729 [+0.0359, +0.1118], p < 0.001 |
| Mean AUROC (6 sources) | +0.0575 [+0.0327, +0.0812], p < 0.001 |
| Mean AUPRC (6 sources) | +0.0424 [+0.0228, +0.0706], p < 0.001 |

### Paired gene bootstrap (1,000 replicates, resampling the 735 genes): PS-TVN-ZCA − Raw OpenPhenom

| Metric | Δ [95% CI], p |
|---|---|
| Mean-5 recall @5% | +0.2093 [+0.1586, +0.2630], p < 0.001 |
| Mean-5 recall @10% | +0.2393 [+0.1809, +0.2946], p < 0.001 |
| CORUM recall @5% | +0.3311 [+0.2368, +0.4287], p < 0.001 |
| CORUM recall @10% | +0.4019 [+0.2976, +0.5011], p < 0.001 |
| CORUM AUROC | +0.3284 [+0.2536, +0.4015], p < 0.001 |
| HuMAP recall @5% | +0.4114 [+0.3041, +0.5292], p < 0.001 |
| HuMAP recall @10% | +0.4612 [+0.3414, +0.5781], p < 0.001 |
| HuMAP AUROC | +0.3732 [+0.2871, +0.4501], p < 0.001 |
| Reactome recall @5% | +0.0374 [-0.0235, +0.1111], p=0.288 |
| Reactome recall @10% | +0.0348 [-0.0479, +0.1214], p=0.460 |
| Reactome AUROC | +0.0337 [-0.0260, +0.0974], p=0.264 |
| SIGNOR recall @5% | +0.0108 [-0.0502, +0.0729], p=0.718 |
| SIGNOR recall @10% | +0.0114 [-0.0661, +0.0949], p=0.804 |
| SIGNOR AUROC | +0.0340 [-0.0248, +0.0921], p=0.300 |
| StringDB recall @5% | +0.2558 [+0.1838, +0.3294], p < 0.001 |
| StringDB recall @10% | +0.2872 [+0.2089, +0.3717], p < 0.001 |
| StringDB AUROC | +0.2441 [+0.1852, +0.3079], p < 0.001 |
| OpenTargets_HighConfDisease recall @5% | -0.0073 [-0.0277, +0.0142], p=0.492 |
| OpenTargets_HighConfDisease recall @10% | -0.0150 [-0.0442, +0.0170], p=0.360 |
| OpenTargets_HighConfDisease AUROC | -0.0041 [-0.0409, +0.0318], p=0.854 |
| Mean AUROC (6 sources) | +0.1682 [+0.1343, +0.2018], p < 0.001 |
| Mean AUPRC (6 sources) | +0.0601 [+0.0323, +0.1014], p < 0.001 |

### Held-out gene 5-fold CV (pairs with both genes in the held-out 20%)

| Representation | Mean-5 R@5% (fold mean ± SD) | Mean-5 R@10% | Mean AUROC | Mean AUPRC |
|---|---|---|---|---|
| tvn | 0.2210 ± 0.0683 | 0.3264 | 0.6154 | 0.0362 |
| ps_tvn_zca | 0.2857 ± 0.0484 | 0.3870 | 0.6662 | 0.0731 |
| ps_tvn_zca_gsp | 0.2780 ± 0.0491 | 0.3687 | 0.6599 | 0.0765 |

`ps_tvn_zca_gsp` adds an optional gene-level spectral transform fitted only on training-fold genes; it does not help recall and is not part of the final method.

## Compound → gene target retrieval

Same scoring applied to every method. Signed cosine is the cosine between compound and gene profiles; |cosine| is the scoring used in the EFAAR compound–gene benchmark; column-Z is an optional label-free per-gene z-score of the similarity column.

### Signed cosine

| Method | Macro AUROC | Macro AP | Recall@5% |
|---|---|---|---|
| Raw OpenPhenom | 0.5346 | 0.0156 | 0.0664 |
| Recursion PCA-CenterScale (Exp) | 0.5249 | 0.0256 | 0.0830 |
| Recursion TVN (Exp) | 0.5208 | 0.0256 | 0.0674 |
| Ablation 1: + Spatial Deconfounding | 0.5207 | 0.0256 | 0.0715 |
| Ablation 2: + Plate Median/MAD | 0.5353 | 0.0307 | 0.0759 |
| PS-TVN-ZCA (Ours, Full) | 0.5331 | 0.0342 | 0.0928 |

PS-TVN-ZCA − Raw OpenPhenom (paired compound bootstrap, 2,000 replicates): AUROC -0.0014 [-0.0268, +0.0246], p=0.925; AP +0.0186 [+0.0079, +0.0305], p < 0.001; Recall@5% +0.0264 [-0.0006, +0.0540], p=0.055.

PS-TVN-ZCA − Recursion PCA-CenterScale (Exp) (paired compound bootstrap, 2,000 replicates): AUROC +0.0083 [-0.0138, +0.0301], p=0.444; AP +0.0087 [+0.0024, +0.0163], p=0.004; Recall@5% +0.0098 [-0.0141, +0.0336], p=0.446.

PS-TVN-ZCA − Recursion TVN (Exp) (paired compound bootstrap, 2,000 replicates): AUROC +0.0124 [-0.0071, +0.0330], p=0.226; AP +0.0087 [+0.0014, +0.0166], p=0.022; Recall@5% +0.0254 [+0.0033, +0.0465], p=0.024.

### |cosine| (EFAAR scoring)

| Method | Macro AUROC | Macro AP | Recall@5% |
|---|---|---|---|
| Raw OpenPhenom | 0.5346 | 0.0156 | 0.0664 |
| Recursion PCA-CenterScale (Exp) | 0.5232 | 0.0255 | 0.0830 |
| Recursion TVN (Exp) | 0.5177 | 0.0254 | 0.0633 |
| Ablation 1: + Spatial Deconfounding | 0.5183 | 0.0255 | 0.0694 |
| Ablation 2: + Plate Median/MAD | 0.5293 | 0.0300 | 0.0745 |
| PS-TVN-ZCA (Ours, Full) | 0.5185 | 0.0338 | 0.0909 |

PS-TVN-ZCA − Raw OpenPhenom (paired compound bootstrap, 2,000 replicates): AUROC -0.0161 [-0.0432, +0.0124], p=0.258; AP +0.0182 [+0.0075, +0.0302], p < 0.001; Recall@5% +0.0245 [-0.0019, +0.0517], p=0.080.

PS-TVN-ZCA − Recursion PCA-CenterScale (Exp) (paired compound bootstrap, 2,000 replicates): AUROC -0.0047 [-0.0284, +0.0193], p=0.748; AP +0.0083 [+0.0021, +0.0159], p=0.006; Recall@5% +0.0079 [-0.0155, +0.0311], p=0.552.

PS-TVN-ZCA − Recursion TVN (Exp) (paired compound bootstrap, 2,000 replicates): AUROC +0.0008 [-0.0210, +0.0235], p=0.923; AP +0.0084 [+0.0011, +0.0164], p=0.027; Recall@5% +0.0276 [+0.0061, +0.0485], p=0.010.

### Column-Z cosine

| Method | Macro AUROC | Macro AP | Recall@5% |
|---|---|---|---|
| Raw OpenPhenom | 0.4961 | 0.0103 | 0.0362 |
| Recursion PCA-CenterScale (Exp) | 0.5395 | 0.0337 | 0.1060 |
| Recursion TVN (Exp) | 0.5448 | 0.0346 | 0.1122 |
| Ablation 1: + Spatial Deconfounding | 0.5479 | 0.0354 | 0.1068 |
| Ablation 2: + Plate Median/MAD | 0.5537 | 0.0414 | 0.0924 |
| PS-TVN-ZCA (Ours, Full) | 0.5570 | 0.0393 | 0.0983 |

PS-TVN-ZCA − Raw OpenPhenom (paired compound bootstrap, 2,000 replicates): AUROC +0.0609 [+0.0376, +0.0861], p < 0.001; AP +0.0291 [+0.0180, +0.0417], p < 0.001; Recall@5% +0.0621 [+0.0371, +0.0860], p < 0.001.

PS-TVN-ZCA − Recursion PCA-CenterScale (Exp) (paired compound bootstrap, 2,000 replicates): AUROC +0.0175 [-0.0032, +0.0389], p=0.105; AP +0.0056 [-0.0009, +0.0120], p=0.087; Recall@5% -0.0077 [-0.0283, +0.0132], p=0.467.

PS-TVN-ZCA − Recursion TVN (Exp) (paired compound bootstrap, 2,000 replicates): AUROC +0.0121 [-0.0077, +0.0331], p=0.211; AP +0.0047 [-0.0001, +0.0099], p=0.056; Recall@5% -0.0140 [-0.0359, +0.0063], p=0.184.

## Technical confounding and geometry

| Method | Experiment probe acc. ↓ | Plate-within-exp. probe acc. ↓ | Spatial R² row / col / edge ↓ | Control experiment silhouette | Hubness skew (k=10) ↓ | Max k=10 occurrence ↓ | Mean cosine (anisotropy) | Effective rank ↑ |
|---|---|---|---|---|---|---|---|---|
| Raw OpenPhenom | 0.2148 | 0.4880 | 0.031 / 0.052 / 0.035 | -0.3098 | 0.78 | 37 | 0.977 | 1.19 |
| Standard ZCA Sphering | 0.2953 | 0.5118 | 0.210 / 0.330 / 0.199 | -0.0113 | 0.26 | 27 | 0.133 | 4.24 |
| Recursion PCA-CenterScale (Exp) | 0.2319 | 0.4614 | 0.221 / 0.384 / 0.315 | -0.0409 | 5.80 | 131 | 0.192 | 4.11 |
| Recursion TVN (Exp) | 0.2616 | 0.4449 | 0.189 / 0.373 / 0.282 | -0.0413 | 8.63 | 201 | 0.162 | 4.98 |
| Ablation 1: + Spatial Deconfounding | 0.2763 | 0.4389 | -0.056 / -0.044 / -0.039 | -0.0413 | 9.06 | 212 | 0.154 | 5.26 |
| Ablation 2: + Plate Median/MAD | 0.0722 | 0.2720 | -0.059 / -0.051 / -0.050 | -0.0053 | 6.71 | 230 | 0.017 | 4.86 |
| PS-TVN-ZCA (Ours, Full) | 0.0725 | 0.2795 | -0.065 / -0.055 / -0.056 | -0.0016 | 4.43 | 142 | 0.029 | 7.53 |

Probe accuracies are 5-fold CV linear probes; chance is well below the raw values shown (experiment probe on raw is already partly confounded by biology/plate layout). Negative spatial R² means the well position cannot be predicted better than the mean.

## Ablations (effect of each PS-TVN-ZCA stage)

| Stage | Mean-5 R@5% | Mean-5 R@10% | Mean AUROC | Exp. probe | Plate probe | Hubness skew | Effective rank |
|---|---|---|---|---|---|---|---|
| Recursion TVN (Exp) | 0.2031 | 0.2873 | 0.6144 | 0.2616 | 0.4449 | 8.63 | 4.98 |
| Ablation 1: + Spatial Deconfounding | 0.2068 | 0.2881 | 0.6145 | 0.2763 | 0.4389 | 9.06 | 5.26 |
| Ablation 2: + Plate Median/MAD | 0.2570 | 0.3324 | 0.6568 | 0.0722 | 0.2720 | 6.71 | 4.86 |
| PS-TVN-ZCA (Ours, Full) | 0.2719 | 0.3594 | 0.6650 | 0.0725 | 0.2795 | 4.43 | 7.53 |

Spatial deconfounding mainly removes well-position signal (spatial R² ≈ 0.19–0.37 → ≈ 0) with little recall change. Plate median/MAD gives most of the recall gain and the drop in experiment/plate probe accuracy. Post-plate control ZCA improves CORUM/HuMAP AUROC, hubness (6.71 → 4.44) and effective rank (4.86 → 7.53), but its recall gain over Ablation 2 is not significant (Δ mean-5 R@5% +0.0144 [-0.0071, +0.0354], p=0.202).

## Caveats

- **Reactome and SIGNOR recall are not beaten.** PS-TVN-ZCA is lower than TVN on Reactome (R@5% 0.0879 vs 0.1090) and SIGNOR (0.0687 vs 0.0889); the differences are not significant (p = 0.55 and 0.62), and AUROC on both is higher (Reactome 0.5805 vs 0.5424; SIGNOR 0.5566 vs 0.5083). The loss is in the negative tail of the two-tailed metric, largely TP53-partner pairs; the positive tail improves. Open Targets disease-gene recall is also lower, though not part of the five EFAAR sources.
- **Compound–gene AUROC is not significantly better** (signed cosine 0.5331 vs TVN 0.5208, p = 0.23; |cosine| 0.5185 vs 0.5177). Macro AP and Recall@5% are significantly better than TVN. With column-Z applied to both methods, the AUROC gain over TVN is +0.012 (p = 0.21) and Recall@5% is lower (0.098 vs 0.112, n.s.).
- **Hubness:** PS-TVN-ZCA roughly halves TVN hubness skew (8.63 → 4.44) but is more hubby than raw OpenPhenom (0.78) and standard ZCA (0.26); raw embeddings are extremely anisotropic (mean cosine 0.977, effective rank 1.19), so low hubness there reflects collapse rather than good geometry.
- **Plate median/MAD uses all wells on each plate**, not only controls. It uses no biological labels, but it assumes plate composition is not dominated by a few perturbations, and it centers compound plates and CRISPR plates separately.
- Hyperparameters (CORAL regularization 0.25, ZCA power 0.5, ridge alpha 100) were chosen in exploratory sweeps on this same benchmark, so absolute numbers may be optimistic; the held-out gene CV supports the gain over TVN but does not remove this selection effect.
- Evaluation uses precomputed public OpenPhenom embeddings; no model retraining.

## Repository layout

```
src/
  data_utils.py     loaders for RxRx3-core embeddings, metadata and EFAAR annotations
  baselines.py      Recursion PCA-CenterScale, Recursion TVN, standard ZCA sphering, gene aggregation
  method.py         PS-TVN-ZCA and its spatial, plate and ZCA stages
  metrics.py        EFAAR recall, AUROC/AUPRC, compound-gene retrieval, probes, hubness and geometry
run_benchmark.py    runs all baselines, ablations, PS-TVN-ZCA and bootstraps; writes results/results.json
make_figures.py     regenerates the 300-DPI figures in figures/ from results/results.json
results/results.json  structured results
RESULTS.md          full results and caveats
figures/            300-DPI PNG figures
tests/              unit tests (pytest)
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Data

The large data files are not included in this repository. Download:

1. From [recursionpharma/rxrx3-core](https://huggingface.co/datasets/recursionpharma/rxrx3-core): `OpenPhenom_rxrx3_core_embeddings.parquet` and `metadata_rxrx3_core.csv`, placed in `data/`.
2. From [recursionpharma/EFAAR_benchmarking](https://github.com/recursionpharma/EFAAR_benchmarking): the files in `efaar_benchmarking/benchmark_annotations/` (`CORUM.txt`, `HuMAP.txt`, `Reactome.txt`, `SIGNOR.txt`, `StringDB.txt`, `compound_gene_interactions.csv`), placed in `data/annotations/`.

The sixth evaluation source, `OpenTargets_HighConfDisease.txt` (high-confidence Open Targets disease-gene pairs, used only as an additional diagnostic source and excluded from the mean over the five EFAAR sources), is included in this repository at `data/annotations/OpenTargets_HighConfDisease.txt`.

Expected layout:

```
data/
  OpenPhenom_rxrx3_core_embeddings.parquet
  metadata_rxrx3_core.csv
  annotations/
    CORUM.txt
    HuMAP.txt
    Reactome.txt
    SIGNOR.txt
    StringDB.txt
    OpenTargets_HighConfDisease.txt
    compound_gene_interactions.csv
```

The annotation files are subject to the licenses listed in the `EFAAR_benchmarking` annotations directory.

## Reproducing

```bash
python -u run_benchmark.py      # writes results/results.json
python make_figures.py          # writes figures/*.png
python -m pytest -q tests       # unit tests
```

`run_benchmark.py` computes the main benchmark, bootstraps against Recursion TVN and the held-out gene cross-validation. The committed `results/results.json` additionally contains paired bootstraps against Raw OpenPhenom and PCA-CenterScale, the positive/negative tail decomposition of the two-tailed recall, and compound-gene comparisons under matched scoring.

The unit tests use a small synthetic RxRx3-like layout and check output shape and finiteness, determinism, independence from gene names (no biological labels), plate median removal, reduction of spatial trends and plate structure, ablation flags, gene aggregation, and column-Z scoring.

## Author

Sarwan Ali

## License

MIT License. See [LICENSE](LICENSE).
