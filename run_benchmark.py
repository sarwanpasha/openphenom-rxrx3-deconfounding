import os
import json
import time
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import KFold

from src.data_utils import load_rxrx3_core, load_benchmark_pairs, load_compound_gene_interactions, BENCHMARK_SOURCES
from src.baselines import (
    recursion_pca_centerscale,
    recursion_tvn,
    standard_zca_sphering,
    aggregate_genes,
)
from src.method import ps_tvn_zca, colz_compound_gene_sim, fit_apply_gene_spectral_power
from src.metrics import (
    cosine_sim_matrix,
    evaluate_similarity_matrix,
    evaluate_geometry_and_hubness,
    evaluate_batch_leakage,
    evaluate_compound_gene,
)


def paired_gene_bootstrap(S_new: np.ndarray, S_base: np.ndarray, gene_names: list[str], pairs_by_source: dict, n_boot: int = 1000, seed: int = 42) -> dict:
    """
    Gene-level paired bootstrap (resampling the 735 genes with replacement) to compute
    95% CIs and two-sided p-values for delta = metric(S_new) - metric(S_base),
    properly accounting for non-independence of gene pairs sharing a gene.
    """
    rng = np.random.default_rng(seed)
    n = len(gene_names)
    idx = {g: i for i, g in enumerate(gene_names)}

    # Precompute binary adjacency matrices for each benchmark
    adj = {}
    for src, pairs in pairs_by_source.items():
        A = np.zeros((n, n), dtype=np.int8)
        for a, b in pairs:
            if a in idx and b in idx:
                i, j = idx[a], idx[b]
                A[i, j] = 1
                A[j, i] = 1
        adj[src] = A

    deltas = {src: {"r5": [], "r10": [], "auroc": [], "auprc": []} for src in pairs_by_source}
    deltas["MEAN_EFAAR_5"] = {"r5": [], "r10": []}
    deltas["MEAN_ALL_6"] = {"auroc": [], "auprc": []}

    triu_i, triu_j = np.triu_indices(n, k=1)

    def fast_metrics_from_order(order_desc, y_vec):
        y_sorted = y_vec[order_desc]
        n_tot = len(y_sorted)
        pos_pos = np.flatnonzero(y_sorted)
        n_pos = len(pos_pos)
        n_neg = n_tot - n_pos
        # Rank from top (0 = highest score) -> percentile from bottom = (n_tot - 1 - pos_pos) / n_tot
        pct = (n_tot - 1 - pos_pos) / n_tot
        r5 = float(np.mean((pct <= 0.025) | (pct >= 0.975)))
        r10 = float(np.mean((pct <= 0.05) | (pct >= 0.95)))
        # Exact AUROC via Mann-Whitney U from descending ranks
        auc = float((n_pos * n_neg - (np.sum(pos_pos) - n_pos * (n_pos - 1) / 2.0)) / (n_pos * n_neg))
        # Exact AUPRC (precision at each positive rank)
        ap = float(np.mean((np.arange(1, n_pos + 1)) / (pos_pos + 1)))
        return r5, r10, auc, ap

    for _ in range(n_boot):
        g_idx = rng.integers(0, n, size=n)
        same_gene = (g_idx[triu_i] == g_idx[triu_j])
        valid = ~same_gene
        vi, vj = g_idx[triu_i[valid]], g_idx[triu_j[valid]]
        Sn_v = S_new[vi, vj]
        Sb_v = S_base[vi, vj]
        ord_n = np.argsort(-Sn_v)
        ord_b = np.argsort(-Sb_v)

        e5_r5, e5_r10, all_auc, all_ap = [], [], [], []
        for src, A in adj.items():
            y = A[vi, vj]
            if y.sum() == 0:
                continue
            r5_n, r10_n, auc_n, ap_n = fast_metrics_from_order(ord_n, y)
            r5_b, r10_b, auc_b, ap_b = fast_metrics_from_order(ord_b, y)
            dr5, dr10, dauc, dap = r5_n - r5_b, r10_n - r10_b, auc_n - auc_b, ap_n - ap_b

            deltas[src]["r5"].append(dr5)
            deltas[src]["r10"].append(dr10)
            deltas[src]["auroc"].append(dauc)
            deltas[src]["auprc"].append(dap)
            all_auc.append(dauc)
            all_ap.append(dap)
            if src != "OpenTargets_HighConfDisease":
                e5_r5.append(dr5)
                e5_r10.append(dr10)

        deltas["MEAN_EFAAR_5"]["r5"].append(float(np.mean(e5_r5)))
        deltas["MEAN_EFAAR_5"]["r10"].append(float(np.mean(e5_r10)))
        deltas["MEAN_ALL_6"]["auroc"].append(float(np.mean(all_auc)))
        deltas["MEAN_ALL_6"]["auprc"].append(float(np.mean(all_ap)))

    summary = {}
    for k, mdict in deltas.items():
        summary[k] = {}
        for m, vals in mdict.items():
            arr = np.array(vals)
            # Two-sided bootstrap p-value
            p_pos = np.mean(arr <= 0.0)
            p_neg = np.mean(arr >= 0.0)
            pval = float(min(1.0, 2.0 * min(p_pos, p_neg)))
            if pval == 0.0:
                pval = float(1.0 / (n_boot + 1))
            summary[k][m] = {
                "mean_delta": float(np.mean(arr)),
                "ci95_low": float(np.percentile(arr, 2.5)),
                "ci95_high": float(np.percentile(arr, 97.5)),
                "p_value": pval,
            }
    return summary


def paired_compound_bootstrap(X_new: np.ndarray, X_base: np.ndarray, meta: pd.DataFrame, cg_df: pd.DataFrame, sim_fn_new=None, sim_fn_base=None, n_boot: int = 1000, seed: int = 42) -> dict:
    """Paired bootstrap across compounds (n=487) comparing compound-gene target retrieval."""
    def per_compound_scores(X_al, sim_fn):
        gene_mask = (meta["perturbation_type"] == "CRISPR") & (~meta["perturbation"].str.contains("control"))
        comp_mask = (meta["perturbation_type"] == "COMPOUND") & (~meta["perturbation"].str.contains("control"))
        g_meta = meta.loc[gene_mask].reset_index(drop=True)
        Xg = X_al[gene_mask.values]
        g_groups = g_meta.groupby("perturbation").indices
        gene_names = sorted(g_groups.keys())
        G = np.vstack([Xg[g_groups[g]].mean(axis=0) for g in gene_names])
        g2i = {g: i for i, g in enumerate(gene_names)}

        c_meta = meta.loc[comp_mask].reset_index(drop=True)
        Xc = X_al[comp_mask.values]
        c_meta["cc"] = c_meta["perturbation"].astype(str) + "||" + c_meta["concentration"].astype(str)
        cc_groups = c_meta.groupby("cc").indices
        cc_keys = sorted(cc_groups.keys())
        C = np.vstack([Xc[cc_groups[k]].mean(axis=0) for k in cc_keys])
        cc_comp = [k.split("||")[0] for k in cc_keys]

        if sim_fn is None:
            Gn = G / np.maximum(np.linalg.norm(G, axis=1, keepdims=True), 1e-12)
            Cn = C / np.maximum(np.linalg.norm(C, axis=1, keepdims=True), 1e-12)
            S_cc = Cn @ Gn.T
        else:
            S_cc = sim_fn(C, G)

        comp_to_rows = {}
        for idx_r, comp in enumerate(cc_comp):
            comp_to_rows.setdefault(comp, []).append(idx_r)

        active = cg_df[(cg_df["gene_symbol"].isin(g2i)) & (cg_df["treatment"].isin(comp_to_rows)) & (cg_df["nM_value"] <= 1000.0)]
        comp_targets = active.groupby("treatment")["gene_symbol"].apply(set).to_dict()
        out = {}
        n_genes = len(gene_names)
        k5 = max(1, int(0.05 * n_genes))
        for comp, targets in comp_targets.items():
            scores = np.max(S_cc[comp_to_rows[comp]], axis=0)
            y = np.zeros(n_genes, dtype=np.int8)
            for t in targets:
                y[g2i[t]] = 1
            if y.sum() == 0 or y.sum() == n_genes:
                continue
            top_idx = np.argpartition(-scores, k5)[:k5]
            out[comp] = (
                roc_auc_score(y, scores),
                average_precision_score(y, scores),
                float(y[top_idx].sum() / y.sum()),
            )
        return out

    s_new = per_compound_scores(X_new, sim_fn_new)
    s_base = per_compound_scores(X_base, sim_fn_base)
    comps = sorted(set(s_new).intersection(set(s_base)))
    arr_new = np.array([s_new[c] for c in comps])
    arr_base = np.array([s_base[c] for c in comps])
    diff = arr_new - arr_base

    rng = np.random.default_rng(seed)
    res = {}
    for j, mname in enumerate(["macro_auroc", "macro_ap", "recall_at_5pct"]):
        b_means = np.array([diff[rng.integers(0, len(comps), size=len(comps)), j].mean() for _ in range(n_boot)])
        p_pos = np.mean(b_means <= 0.0)
        p_neg = np.mean(b_means >= 0.0)
        pval = float(min(1.0, 2.0 * min(p_pos, p_neg)))
        if pval == 0.0:
            pval = float(1.0 / (n_boot + 1))
        res[mname] = {
            "mean_delta": float(diff[:, j].mean()),
            "ci95_low": float(np.percentile(b_means, 2.5)),
            "ci95_high": float(np.percentile(b_means, 97.5)),
            "p_value": pval,
        }
    return res


def heldout_gene_cv_eval(G_ps: np.ndarray, G_tvn: np.ndarray, gene_names: list[str], pairs_by_source: dict, n_splits: int = 5, seed: int = 42) -> dict:
    """
    Strict 5-fold held-out gene CV:
    In each fold, evaluate retrieval ONLY on pairs where BOTH genes are in the 20% held-out fold,
    and fit optional gene-level spectral power transform strictly on the 80% training genes.
    """
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    n = len(gene_names)
    fold_metrics = {"tvn": [], "ps_tvn_zca": [], "ps_tvn_zca_gsp": []}

    for tr_idx, te_idx in kf.split(np.arange(n)):
        te_names = [gene_names[i] for i in te_idx]
        te_set = set(te_names)
        te_pairs = {src: [(a, b) for a, b in pairs if a in te_set and b in te_set] for src, pairs in pairs_by_source.items()}
        # Filter out sources with <5 pairs in fold
        te_pairs = {k: v for k, v in te_pairs.items() if len(v) >= 5}

        S_tvn = cosine_sim_matrix(G_tvn[te_idx])
        S_ps = cosine_sim_matrix(G_ps[te_idx])
        G_ps_gsp_te = fit_apply_gene_spectral_power(G_ps[tr_idx], G_ps[te_idx], gamma=0.08, reg=0.05)
        S_gsp = cosine_sim_matrix(G_ps_gsp_te)

        fold_metrics["tvn"].append(evaluate_similarity_matrix(S_tvn, te_names, te_pairs))
        fold_metrics["ps_tvn_zca"].append(evaluate_similarity_matrix(S_ps, te_names, te_pairs))
        fold_metrics["ps_tvn_zca_gsp"].append(evaluate_similarity_matrix(S_gsp, te_names, te_pairs))

    out = {}
    for m, flist in fold_metrics.items():
        out[m] = {
            "efaar5_r5_mean": float(np.mean([f["MEAN_EFAAR_5"]["recall_5"] for f in flist])),
            "efaar5_r5_std": float(np.std([f["MEAN_EFAAR_5"]["recall_5"] for f in flist])),
            "efaar5_r10_mean": float(np.mean([f["MEAN_EFAAR_5"]["recall_10"] for f in flist])),
            "all6_auroc_mean": float(np.mean([f["MEAN_ALL_6"]["auroc"] for f in flist])),
            "all6_auprc_mean": float(np.mean([f["MEAN_ALL_6"]["auprc"] for f in flist])),
        }
    return out


def main():
    t0 = time.time()
    X_raw, meta = load_rxrx3_core()
    gene_mask = (meta["perturbation_type"] == "CRISPR") & (~meta["perturbation"].str.contains("control"))
    genes_set = set(meta.loc[gene_mask, "perturbation"].unique())
    pairs_by_source = load_benchmark_pairs(genes_set)
    cg_df = load_compound_gene_interactions()
    print(f"Loaded RxRx3-core: {X_raw.shape}, {len(genes_set)} CRISPR genes, {len(cg_df)} compound-gene records ({time.time()-t0:.1f}s)")

    # Define full baseline + ablation ladder
    configs = [
        ("Raw OpenPhenom", lambda: X_raw),
        ("Standard ZCA Sphering", lambda: standard_zca_sphering(X_raw, meta, reg=0.01)),
        ("Recursion PCA-CenterScale (Exp)", lambda: recursion_pca_centerscale(X_raw, meta, batch_col="experiment_name")),
        ("Recursion TVN (Exp)", lambda: recursion_tvn(X_raw, meta, batch_col="experiment_name")),
        ("Ablation 1: + Spatial Deconfounding", lambda: ps_tvn_zca(X_raw, meta, coral_reg=0.25, do_spatial=True, do_plate_medmad=False, do_post_zca=False)),
        ("Ablation 2: + Plate Median/MAD", lambda: ps_tvn_zca(X_raw, meta, coral_reg=0.25, do_spatial=True, do_plate_medmad=True, do_post_zca=False)),
        ("PS-TVN-ZCA (Ours, Full)", lambda: ps_tvn_zca(X_raw, meta, coral_reg=0.25, do_spatial=True, do_plate_medmad=True, do_post_zca=True, zca_gamma=0.50, zca_reg=0.05)),
    ]

    results = {"dataset": {"n_wells": int(X_raw.shape[0]), "dim": int(X_raw.shape[1]), "n_genes": len(genes_set), "n_experiments": int(meta["experiment_name"].nunique()), "n_plates": int(meta["plate_id"].nunique())}, "methods": {}}
    saved_X = {}
    saved_G = {}
    saved_S = {}
    gene_names = None

    for name, fn in configs:
        ts = time.time()
        X_al = fn()
        G, gene_names = aggregate_genes(X_al, meta, method="mean")
        S = cosine_sim_matrix(G)
        bio = evaluate_similarity_matrix(S, gene_names, pairs_by_source)
        geom = evaluate_geometry_and_hubness(S, G)
        batch = evaluate_batch_leakage(X_al, meta)
        cg_cos = evaluate_compound_gene(X_al, meta, cg_df)
        cg_colz = evaluate_compound_gene(X_al, meta, cg_df, sim_fn=colz_compound_gene_sim)
        dt = time.time() - ts

        results["methods"][name] = {
            "bio": bio,
            "geom": geom,
            "batch": batch,
            "compound_gene_cos": cg_cos,
            "compound_gene_colz": cg_colz,
            "runtime_s": round(dt, 1),
        }
        if name in ("Recursion TVN (Exp)", "PS-TVN-ZCA (Ours, Full)"):
            saved_X[name] = X_al
            saved_G[name] = G
            saved_S[name] = S

        print(f"\n[{name}] ({dt:.1f}s)")
        print(f"  EFAAR-5: R@5%={bio['MEAN_EFAAR_5']['recall_5']:.4f}  R@10%={bio['MEAN_EFAAR_5']['recall_10']:.4f} | All-6: AUROC={bio['MEAN_ALL_6']['auroc']:.4f}  AUPRC={bio['MEAN_ALL_6']['auprc']:.4f}")
        print(f"  CORUM={bio['CORUM']['recall_5']:.4f} HuMAP={bio['HuMAP']['recall_5']:.4f} React={bio['Reactome']['recall_5']:.4f} SIGNOR={bio['SIGNOR']['recall_5']:.4f} StringDB={bio['StringDB']['recall_5']:.4f} OT_Dis={bio['OpenTargets_HighConfDisease']['recall_5']:.4f}(AUC={bio['OpenTargets_HighConfDisease']['auroc']:.4f})")
        print(f"  Comp-Gene Cos: AUC={cg_cos['macro_auroc']:.4f} AP={cg_cos['macro_ap']:.4f} R@5%={cg_cos['recall_at_5pct']:.4f} | ColZ: AUC={cg_colz['macro_auroc']:.4f} AP={cg_colz['macro_ap']:.4f} R@5%={cg_colz['recall_at_5pct']:.4f}")
        print(f"  Batch: Exp={batch['exp_probe_acc']:.4f} PlateInExp={batch['plate_within_exp_probe_acc']:.4f} SpatR2={batch['spatial_r2_row']:.3f}/{batch['spatial_r2_col']:.3f}/{batch['spatial_r2_edge']:.3f} Sil={batch['ctrl_exp_silhouette']:.4f}")
        print(f"  Geom: HubSkew={geom['hubness_skew_k10']:.2f} MaxK10={geom['max_k10_occurrence']} Aniso={geom['anisotropy_mean_sim']:.4f} EffRank={geom['effective_rank']:.1f}")

    # Paired gene-level bootstrap: PS-TVN-ZCA vs Recursion TVN (Exp)
    print("\nRunning 1,000-replicate gene-level paired bootstrap (PS-TVN-ZCA vs Recursion TVN)...")
    boot_bio = paired_gene_bootstrap(
        saved_S["PS-TVN-ZCA (Ours, Full)"],
        saved_S["Recursion TVN (Exp)"],
        gene_names,
        pairs_by_source,
        n_boot=1000,
    )
    results["paired_bootstrap_bio_vs_tvn"] = boot_bio
    for k in ["MEAN_EFAAR_5", "MEAN_ALL_6", "CORUM", "HuMAP", "Reactome", "SIGNOR", "StringDB", "OpenTargets_HighConfDisease"]:
        print(f"  Boot {k:28s}:", {m: f"{v['mean_delta']:+.4f} [{v['ci95_low']:+.4f}, {v['ci95_high']:+.4f}] p={v['p_value']:.4f}" for m, v in boot_bio[k].items()})

    # Paired compound-level bootstrap: PS-TVN-ZCA (+ColZ & Cos) vs Recursion TVN (Cos)
    print("\nRunning 1,000-replicate compound-level paired bootstrap...")
    boot_cg_cos = paired_compound_bootstrap(
        saved_X["PS-TVN-ZCA (Ours, Full)"],
        saved_X["Recursion TVN (Exp)"],
        meta, cg_df, sim_fn_new=None, sim_fn_base=None, n_boot=1000
    )
    boot_cg_colz = paired_compound_bootstrap(
        saved_X["PS-TVN-ZCA (Ours, Full)"],
        saved_X["Recursion TVN (Exp)"],
        meta, cg_df, sim_fn_new=colz_compound_gene_sim, sim_fn_base=None, n_boot=1000
    )
    results["paired_bootstrap_cg_cos_vs_tvn_cos"] = boot_cg_cos
    results["paired_bootstrap_cg_colz_vs_tvn_cos"] = boot_cg_colz
    print("  Boot Comp-Gene (PS-TVN-ZCA Cos vs TVN Cos) :", {m: f"{v['mean_delta']:+.4f} [{v['ci95_low']:+.4f}, {v['ci95_high']:+.4f}] p={v['p_value']:.4f}" for m, v in boot_cg_cos.items()})
    print("  Boot Comp-Gene (PS-TVN-ZCA ColZ vs TVN Cos):", {m: f"{v['mean_delta']:+.4f} [{v['ci95_low']:+.4f}, {v['ci95_high']:+.4f}] p={v['p_value']:.4f}" for m, v in boot_cg_colz.items()})

    # Strict 5-fold held-out gene CV
    print("\nRunning strict 5-fold held-out gene CV...")
    cv_res = heldout_gene_cv_eval(saved_G["PS-TVN-ZCA (Ours, Full)"], saved_G["Recursion TVN (Exp)"], gene_names, pairs_by_source)
    results["heldout_gene_5fold_cv"] = cv_res
    for m, v in cv_res.items():
        print(f"  5-Fold Held-Out {m:16s}: EFAAR-5 R@5%={v['efaar5_r5_mean']:.4f}±{v['efaar5_r5_std']:.4f}  R@10%={v['efaar5_r10_mean']:.4f}  AUROC={v['all6_auroc_mean']:.4f}  AUPRC={v['all6_auprc_mean']:.4f}")

    os.makedirs("results", exist_ok=True)
    with open(os.path.join("results", "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved results/results.json cleanly! Total elapsed: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
