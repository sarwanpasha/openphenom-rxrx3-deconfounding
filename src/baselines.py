import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


def _sym_mat_pow(A: np.ndarray, power: float) -> np.ndarray:
    vals, vecs = np.linalg.eigh(A)
    vals = np.maximum(vals, 1e-12)
    return (vecs * (vals ** power)) @ vecs.T


def centerscale_on_controls(
    X: np.ndarray,
    meta: pd.DataFrame,
    pert_col: str = "perturbation",
    control_key: str = "EMPTY_control",
    batch_col: str | None = None,
) -> np.ndarray:
    out = X.astype(np.float64, copy=True)
    is_ctrl = (meta[pert_col].values == control_key)
    if batch_col is None:
        mu = out[is_ctrl].mean(axis=0)
        sd = out[is_ctrl].std(axis=0, ddof=0)
        sd = np.where(sd == 0, 1.0, sd)
        out = (out - mu) / sd
    else:
        batches = meta[batch_col].values
        for b in np.unique(batches):
            b_mask = (batches == b)
            bc_mask = b_mask & is_ctrl
            if bc_mask.sum() < 2:
                bc_mask = b_mask
            mu = out[bc_mask].mean(axis=0)
            sd = out[bc_mask].std(axis=0, ddof=0)
            sd = np.where(sd == 0, 1.0, sd)
            out[b_mask] = (out[b_mask] - mu) / sd
    return out


def recursion_pca_centerscale(
    X: np.ndarray,
    meta: pd.DataFrame,
    pert_col: str = "perturbation",
    control_key: str = "EMPTY_control",
    batch_col: str = "experiment_name",
) -> np.ndarray:
    """Exact Recursion EFAAR pca_centerscale_on_controls baseline."""
    is_ctrl = (meta[pert_col].values == control_key)
    X64 = X.astype(np.float64, copy=False)
    pca = PCA()
    pca.fit(X64[is_ctrl])
    Z = pca.transform(X64)
    Z = centerscale_on_controls(Z, meta, pert_col=pert_col, control_key=control_key, batch_col=batch_col)
    return Z.astype(np.float32)


def recursion_tvn(
    X: np.ndarray,
    meta: pd.DataFrame,
    pert_col: str = "perturbation",
    control_key: str = "EMPTY_control",
    batch_col: str = "experiment_name",
    coral_reg: float = 0.5,
) -> np.ndarray:
    """Exact Recursion EFAAR tvn_on_controls (PCA + per-batch centerscale + per-batch CORAL)."""
    is_ctrl = (meta[pert_col].values == control_key)
    Z = centerscale_on_controls(X, meta, pert_col=pert_col, control_key=control_key, batch_col=None)
    pca = PCA()
    pca.fit(Z[is_ctrl])
    Z = pca.transform(Z)
    Z = centerscale_on_controls(Z, meta, pert_col=pert_col, control_key=control_key, batch_col=batch_col)

    d = Z.shape[1]
    eye = np.eye(d, dtype=np.float64)
    target_cov = np.cov(Z[is_ctrl], rowvar=False, ddof=1) + coral_reg * eye
    target_sqrt = _sym_mat_pow(target_cov, 0.5)

    batches = meta[batch_col].values
    for b in np.unique(batches):
        b_mask = (batches == b)
        bc_mask = b_mask & is_ctrl
        if bc_mask.sum() < 2:
            continue
        source_cov = np.cov(Z[bc_mask], rowvar=False, ddof=1) + coral_reg * eye
        src_inv_sqrt = _sym_mat_pow(source_cov, -0.5)
        Z[b_mask] = (Z[b_mask] @ src_inv_sqrt) @ target_sqrt

    return Z.astype(np.float32)


def standard_zca_sphering(
    X: np.ndarray,
    meta: pd.DataFrame,
    pert_col: str = "perturbation",
    control_key: str = "EMPTY_control",
    reg: float = 1e-2,
) -> np.ndarray:
    """Standard ZCA sphering fitted on EMPTY_control wells."""
    is_ctrl = (meta[pert_col].values == control_key)
    X64 = X.astype(np.float64, copy=False)
    mu = X64[is_ctrl].mean(axis=0)
    Xc = X64 - mu
    cov = np.cov(Xc[is_ctrl], rowvar=False, ddof=1)
    # Regularize proportional to mean eigenvalue
    mean_eig = np.trace(cov) / cov.shape[0]
    W = _sym_mat_pow(cov + reg * mean_eig * np.eye(cov.shape[0]), -0.5)
    return (Xc @ W).astype(np.float32)


def aggregate_genes(X: np.ndarray, meta: pd.DataFrame, method: str = "mean"):
    gene_mask = (meta["perturbation_type"] == "CRISPR") & (~meta["perturbation"].str.contains("control"))
    g_meta = meta.loc[gene_mask].reset_index(drop=True)
    Xg = X[gene_mask.values]
    groups = g_meta.groupby("perturbation").indices
    gene_names = sorted(groups.keys())
    if method == "mean":
        G = np.vstack([Xg[groups[g]].mean(axis=0) for g in gene_names])
    elif method == "median":
        G = np.vstack([np.median(Xg[groups[g]], axis=0) for g in gene_names])
    else:
        raise ValueError(method)
    return G, gene_names
