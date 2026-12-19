import numpy as np
import pandas as pd
from scipy.stats import skew
from sklearn.metrics import roc_auc_score, average_precision_score, silhouette_score
from sklearn.linear_model import RidgeClassifier, Ridge
from sklearn.model_selection import StratifiedKFold, KFold, cross_val_score


def cosine_sim_matrix(X: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    Xn = X / norms
    S = Xn @ Xn.T
    return np.clip(S, -1.0, 1.0)


def evaluate_similarity_matrix(S: np.ndarray, gene_names: list[str], pairs_by_source: dict) -> dict:
    """
    Evaluate a symmetric gene x gene similarity matrix S on Recursion's EFAAR known-relationship benchmarks
    plus Open Targets human disease genetics.
    """
    idx = {g: i for i, g in enumerate(gene_names)}
    n = len(gene_names)
    triu_i, triu_j = np.triu_indices(n, k=1)
    null_vals = S[triu_i, triu_j]
    sorted_null = np.sort(null_vals)
    n_null = len(sorted_null)

    # Build pair index lookup
    pair_to_flat = {}
    # Fast vectorized lookup: just index S[i, j] directly
    results = {}
    r5_list, r10_list, auroc_list, auprc_list = [], [], [], []
    efaar_r5_list, efaar_r10_list = [], []

    for src, pairs in pairs_by_source.items():
        pi = np.array([idx[a] for a, b in pairs if a in idx and b in idx], dtype=np.int32)
        pj = np.array([idx[b] for a, b in pairs if a in idx and b in idx], dtype=np.int32)
        q_vals = S[pi, pj]

        # Recursion EFAAR exact two-tailed recall at 5% (2.5% each tail) and 10% (5% each tail)
        ranks_left = np.searchsorted(sorted_null, q_vals, side="left") / n_null
        ranks_right = np.searchsorted(sorted_null, q_vals, side="right") / n_null
        recall_5_2tail = float(np.mean((ranks_right <= 0.025) | (ranks_left >= 0.975)))
        recall_10_2tail = float(np.mean((ranks_right <= 0.05) | (ranks_left >= 0.95)))
        recall_5_pos = float(np.mean(ranks_left >= 0.95))

        # Binary AUROC / AUPRC against all other pairs
        pos_mask = np.zeros((n, n), dtype=bool)
        pos_mask[pi, pj] = True
        pos_mask[pj, pi] = True
        y_true = pos_mask[triu_i, triu_j].astype(np.int8)
        auroc = float(roc_auc_score(y_true, null_vals))
        auprc = float(average_precision_score(y_true, null_vals))
        # Also |S| AUROC since biological relationships can be opposing
        auroc_abs = float(roc_auc_score(y_true, np.abs(null_vals)))

        results[src] = {
            "n_pairs": int(len(q_vals)),
            "recall_5": recall_5_2tail,
            "recall_10": recall_10_2tail,
            "recall_5_pos": recall_5_pos,
            "auroc": auroc,
            "auroc_abs": auroc_abs,
            "auprc": auprc,
        }
        r5_list.append(recall_5_2tail)
        r10_list.append(recall_10_2tail)
        auroc_list.append(auroc)
        auprc_list.append(auprc)
        if src != "OpenTargets_HighConfDisease":
            efaar_r5_list.append(recall_5_2tail)
            efaar_r10_list.append(recall_10_2tail)

    results["MEAN_EFAAR_5"] = {
        "recall_5": float(np.mean(efaar_r5_list)),
        "recall_10": float(np.mean(efaar_r10_list)),
    }
    results["MEAN_ALL_6"] = {
        "recall_5": float(np.mean(r5_list)),
        "recall_10": float(np.mean(r10_list)),
        "auroc": float(np.mean(auroc_list)),
        "auprc": float(np.mean(auprc_list)),
    }
    return results


def evaluate_geometry_and_hubness(S: np.ndarray, X_gene: np.ndarray, k: int = 10) -> dict:
    n = S.shape[0]
    S_no_diag = S.copy()
    np.fill_diagonal(S_no_diag, -np.inf)
    topk = np.argpartition(-S_no_diag, k, axis=1)[:, :k]
    counts = np.bincount(topk.ravel(), minlength=n)
    hubness_skew = float(skew(counts))
    max_k_occ = int(counts.max())
    pct_never_nn = float(np.mean(counts == 0))

    triu = S[np.triu_indices(n, k=1)]
    anisotropy = float(np.mean(triu))
    sim_std = float(np.std(triu))

    # Effective rank (participation ratio of covariance eigenvalues)
    Xc = X_gene - X_gene.mean(axis=0, keepdims=True)
    cov = np.cov(Xc, rowvar=False)
    eigvals = np.maximum(np.linalg.eigvalsh(cov), 0.0)
    eff_rank = float((eigvals.sum() ** 2) / (np.sum(eigvals ** 2) + 1e-12))

    return {
        "hubness_skew_k10": hubness_skew,
        "max_k10_occurrence": max_k_occ,
        "pct_zero_k10_occurrence": pct_never_nn,
        "anisotropy_mean_sim": anisotropy,
        "sim_std": sim_std,
        "effective_rank": eff_rank,
    }


def evaluate_batch_leakage(X_wells: np.ndarray, meta: pd.DataFrame, seed: int = 42) -> dict:
    """
    Quantify technical confounding in well-level CRISPR embeddings:
    1. Experiment linear probe accuracy on CRISPR gene wells (subsampled stratified 12,000 wells for speed)
    2. Plate-within-experiment linear probe accuracy (across top 15 largest experiments, averaged)
    3. Spatial well-position R^2 (row_idx, col_idx, edge_dist) on EMPTY_control wells
    4. Experiment silhouette on EMPTY_control wells
    """
    rng = np.random.default_rng(seed)
    crispr_mask = (meta["perturbation_type"] == "CRISPR").values
    gene_mask = crispr_mask & (~meta["perturbation"].str.contains("control").values)
    ctrl_mask = crispr_mask & (meta["perturbation"] == "EMPTY_control").values

    # 1. Experiment linear probe on CRISPR gene wells (subsample 10,000 wells)
    gene_idx = np.where(gene_mask)[0]
    sub_idx = rng.choice(gene_idx, size=min(10000, len(gene_idx)), replace=False)
    X_sub = X_wells[sub_idx]
    y_exp = pd.factorize(meta["experiment_name"].to_numpy()[sub_idx])[0]
    # Keep experiments with >= 5 wells in subsample
    vc = pd.Series(y_exp).value_counts()
    valid = np.isin(y_exp, vc[vc >= 5].index)
    clf = RidgeClassifier(alpha=10.0)
    exp_acc = float(
        cross_val_score(clf, X_sub[valid], y_exp[valid], cv=StratifiedKFold(5, shuffle=True, random_state=seed), n_jobs=4).mean()
    )

    # 2. Plate-within-experiment linear probe on CRISPR gene wells (sample 12 experiments)
    exps = meta.loc[gene_mask, "experiment_name"].unique()
    rng_exps = rng.choice(exps, size=min(12, len(exps)), replace=False)
    plate_accs = []
    for e in rng_exps:
        emask = gene_mask & (meta["experiment_name"].values == e)
        Xe = X_wells[emask]
        yp = pd.factorize(meta["plate"].to_numpy()[emask])[0]
        pvc = pd.Series(yp).value_counts()
        pvalid = np.isin(yp, pvc[pvc >= 5].index)
        if len(pvc[pvc >= 5]) >= 3:
            acc = cross_val_score(
                RidgeClassifier(alpha=10.0), Xe[pvalid], yp[pvalid],
                cv=StratifiedKFold(5, shuffle=True, random_state=seed), n_jobs=4
            ).mean()
            plate_accs.append(acc)
    plate_within_exp_acc = float(np.mean(plate_accs)) if plate_accs else np.nan

    # 3. Spatial well-position R^2 on EMPTY_control wells (subsample 8,000)
    ctrl_idx = np.where(ctrl_mask)[0]
    csub = rng.choice(ctrl_idx, size=min(8000, len(ctrl_idx)), replace=False)
    Xc = X_wells[csub]
    kf = KFold(5, shuffle=True, random_state=seed)
    r2_row = float(cross_val_score(Ridge(alpha=100.0), Xc, meta["row_idx"].values[csub], cv=kf, scoring="r2", n_jobs=4).mean())
    r2_col = float(cross_val_score(Ridge(alpha=100.0), Xc, meta["col_idx"].values[csub], cv=kf, scoring="r2", n_jobs=4).mean())
    r2_edge = float(cross_val_score(Ridge(alpha=100.0), Xc, meta["edge_dist"].values[csub], cv=kf, scoring="r2", n_jobs=4).mean())

    # 4. Control experiment silhouette (subsample 3,000)
    sil_idx = rng.choice(ctrl_idx, size=min(3000, len(ctrl_idx)), replace=False)
    exp_sil = float(silhouette_score(X_wells[sil_idx], pd.factorize(meta["experiment_name"].to_numpy()[sil_idx])[0], metric="cosine"))

    return {
        "exp_probe_acc": exp_acc,
        "plate_within_exp_probe_acc": plate_within_exp_acc,
        "spatial_r2_row": r2_row,
        "spatial_r2_col": r2_col,
        "spatial_r2_edge": r2_edge,
        "ctrl_exp_silhouette": exp_sil,
    }


def evaluate_compound_gene(
    X_aligned: np.ndarray,
    meta: pd.DataFrame,
    cg_df: pd.DataFrame,
    sim_fn=None,
) -> dict:
    """
    Evaluate compound-to-gene target retrieval on RxRx3-core:
    For each compound (aggregated at max-signal or per-concentration) against all 735 genes,
    compute macro AUROC and macro AP for retrieving known active targets (nM_value <= 1000 nM).
    """
    # Filter to non-control genes and non-control compounds
    gene_mask = (meta["perturbation_type"] == "CRISPR") & (~meta["perturbation"].str.contains("control"))
    comp_mask = (meta["perturbation_type"] == "COMPOUND") & (~meta["perturbation"].str.contains("control"))

    # Aggregate genes by mean
    g_meta = meta.loc[gene_mask].reset_index(drop=True)
    Xg = X_aligned[gene_mask.values]
    gene_groups = g_meta.groupby("perturbation").indices
    gene_names = sorted(gene_groups.keys())
    G = np.vstack([Xg[gene_groups[g]].mean(axis=0) for g in gene_names])
    g2i = {g: i for i, g in enumerate(gene_names)}

    # Aggregate compounds across all concentrations (or per compound-concentration, taking max score per compound-gene)
    c_meta = meta.loc[comp_mask].reset_index(drop=True)
    Xc = X_aligned[comp_mask.values]
    c_meta["cc"] = c_meta["perturbation"].astype(str) + "||" + c_meta["concentration"].astype(str)
    cc_groups = c_meta.groupby("cc").indices
    cc_keys = sorted(cc_groups.keys())
    C = np.vstack([Xc[cc_groups[k]].mean(axis=0) for k in cc_keys])
    cc_comp = [k.split("||")[0] for k in cc_keys]

    # Similarity matrix (n_cc x n_genes)
    if sim_fn is None:
        Gn = G / np.maximum(np.linalg.norm(G, axis=1, keepdims=True), 1e-12)
        Cn = C / np.maximum(np.linalg.norm(C, axis=1, keepdims=True), 1e-12)
        S_cc = Cn @ Gn.T
    else:
        S_cc = sim_fn(C, G)

    # Collapse per compound by max similarity across concentrations (standard dose-response pooling)
    comp_to_rows = {}
    for idx_r, comp in enumerate(cc_comp):
        comp_to_rows.setdefault(comp, []).append(idx_r)

    # Known active compound-gene interactions (<= 1000 nM, matching EFAAR activity threshold)
    active = cg_df[(cg_df["gene_symbol"].isin(g2i)) & (cg_df["treatment"].isin(comp_to_rows)) & (cg_df["nM_value"] <= 1000.0)]
    comp_targets = active.groupby("treatment")["gene_symbol"].apply(set).to_dict()

    aucs, aps, top5_hits = [], [], []
    n_genes = len(gene_names)
    for comp, targets in comp_targets.items():
        rows = comp_to_rows[comp]
        scores = np.max(S_cc[rows], axis=0)
        y = np.zeros(n_genes, dtype=np.int8)
        for t in targets:
            y[g2i[t]] = 1
        if y.sum() == 0 or y.sum() == n_genes:
            continue
        aucs.append(roc_auc_score(y, scores))
        aps.append(average_precision_score(y, scores))
        # Recall@5% (top 37 genes out of 735)
        k5 = max(1, int(0.05 * n_genes))
        top_idx = np.argpartition(-scores, k5)[:k5]
        top5_hits.append(y[top_idx].sum() / y.sum())

    return {
        "n_compounds": len(aucs),
        "macro_auroc": float(np.mean(aucs)),
        "macro_ap": float(np.mean(aps)),
        "recall_at_5pct": float(np.mean(top5_hits)),
    }
