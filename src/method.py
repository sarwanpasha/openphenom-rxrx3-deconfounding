import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.decomposition import PCA
from src.baselines import centerscale_on_controls, _sym_mat_pow


def make_spatial_basis(meta: pd.DataFrame) -> np.ndarray:
    """1536-well plate spatial basis capturing linear/quadratic/cubic illumination & edge evaporation."""
    r = (meta["row_idx"].to_numpy(dtype=np.float64) - 16.5) / 15.0
    c = (meta["col_idx"].to_numpy(dtype=np.float64) - 24.5) / 23.0
    e = meta["edge_dist"].to_numpy(dtype=np.float64)
    return np.column_stack([
        r, c, r**2, c**2, r * c, r**3, c**3,
        e, 1.0 / (e + 1.0), (e == 0).astype(np.float64), (e <= 1).astype(np.float64),
    ])


def spatial_deconfound_on_controls(
    X: np.ndarray,
    meta: pd.DataFrame,
    control_key: str = "EMPTY_control",
    alpha: float = 100.0,
) -> np.ndarray:
    """Fit spatial well-position Ridge regression strictly on EMPTY_control wells per assay type."""
    Z = X.astype(np.float64, copy=True)
    is_ctrl = (meta["perturbation"].to_numpy() == control_key)
    B = make_spatial_basis(meta)
    for ptype in meta["perturbation_type"].unique():
        pm = (meta["perturbation_type"].to_numpy() == ptype)
        pmc = pm & is_ctrl
        if pmc.sum() > 50:
            reg = Ridge(alpha=alpha).fit(B[pmc], Z[pmc])
            pred = reg.predict(B[pm])
            pred -= reg.predict(B[pmc]).mean(axis=0, keepdims=True)
            Z[pm] -= pred
    return Z


def ps_tvn_zca(
    X: np.ndarray,
    meta: pd.DataFrame,
    control_key: str = "EMPTY_control",
    spatial_alpha: float = 100.0,
    coral_reg: float = 0.25,
    zca_reg: float = 0.05,
    zca_gamma: float = 0.50,
    do_spatial: bool = True,
    do_plate_medmad: bool = True,
    do_post_zca: bool = True,
) -> np.ndarray:
    """
    PS-TVN-ZCA: Plate- and Spatially-Deconfounded TVN with Post-Plate Control ZCA Re-Whitening.
    100% unsupervised with respect to biological labels (uses only EMPTY_control wells and
    technical metadata: experiment_name, plate_id, well row/col address).
    """
    is_ctrl = (meta["perturbation"].to_numpy() == control_key)

    # Stage 1: Global control standardization + control-calibrated spatial well-position deconfounding
    Z = centerscale_on_controls(X, meta, "perturbation", control_key, batch_col=None)
    if do_spatial:
        Z = spatial_deconfound_on_controls(Z, meta, control_key=control_key, alpha=spatial_alpha)

    # Stage 2: Experiment-level TVN (control PCA + per-experiment control centerscale + regularized CORAL)
    pca = PCA().fit(Z[is_ctrl])
    Z = pca.transform(Z)

    exp_groups = meta.groupby("experiment_name").indices
    for _, idxs in exp_groups.items():
        c_idxs = idxs[is_ctrl[idxs]]
        if len(c_idxs) < 2:
            c_idxs = idxs
        mu = Z[c_idxs].mean(axis=0)
        sd = Z[c_idxs].std(axis=0, ddof=0)
        sd = np.where(sd == 0, 1.0, sd)
        Z[idxs] = (Z[idxs] - mu) / sd

    d = Z.shape[1]
    eye = np.eye(d, dtype=np.float64)
    target_cov = np.cov(Z[is_ctrl], rowvar=False, ddof=1) + coral_reg * eye
    target_sqrt = _sym_mat_pow(target_cov, 0.5)
    for _, idxs in exp_groups.items():
        c_idxs = idxs[is_ctrl[idxs]]
        if len(c_idxs) < 2:
            continue
        src_cov = np.cov(Z[c_idxs], rowvar=False, ddof=1) + coral_reg * eye
        Z[idxs] = (Z[idxs] @ _sym_mat_pow(src_cov, -0.5)) @ target_sqrt

    # Stage 3: Robust Plate-Level Median/MAD Normalization
    # Removes plate-within-experiment drift AND experiment-dependent Cas9/sgRNA shift relative to EMPTY_control
    if do_plate_medmad:
        plate_groups = meta.groupby("plate_id").indices
        for _, idxs in plate_groups.items():
            if len(idxs) < 10:
                continue
            med = np.median(Z[idxs], axis=0)
            Z[idxs] -= med
            mad = np.median(np.abs(Z[idxs]), axis=0) * 1.4826
            mad = np.where(mad < 1e-3, 1.0, mad)
            Z[idxs] /= mad

    # Stage 4: Post-Plate Regularized Control ZCA Re-Whitening
    # Suppresses residual correlated technical variance in post-plate EMPTY_control wells
    if do_post_zca:
        cov_post = np.cov(Z[is_ctrl], rowvar=False, ddof=1)
        mean_eig = np.trace(cov_post) / d
        W = _sym_mat_pow(cov_post + zca_reg * mean_eig * eye, -zca_gamma)
        Z = Z @ W

    return Z.astype(np.float32)


def colz_compound_gene_sim(C: np.ndarray, G: np.ndarray) -> np.ndarray:
    """Cross-domain column-Z-scored cosine similarity eliminating gene hubness in drug-target retrieval."""
    Gn = G / np.maximum(np.linalg.norm(G, axis=1, keepdims=True), 1e-12)
    Cn = C / np.maximum(np.linalg.norm(C, axis=1, keepdims=True), 1e-12)
    S = Cn @ Gn.T
    mu_g = S.mean(axis=0, keepdims=True)
    sd_g = np.maximum(S.std(axis=0, keepdims=True), 1e-8)
    return (S - mu_g) / sd_g


def fit_apply_gene_spectral_power(G_train: np.ndarray, G_eval: np.ndarray, gamma: float = 0.08, reg: float = 0.05) -> np.ndarray:
    """Fit gentle spectral power transform ONLY on training genes and transform eval genes (zero leakage)."""
    Xt = G_train.astype(np.float64)
    M = (Xt.T @ Xt) / Xt.shape[0]
    mean_eig = np.trace(M) / M.shape[0]
    W = _sym_mat_pow(M + reg * mean_eig * np.eye(M.shape[0]), -gamma)
    return (G_eval.astype(np.float64) @ W).astype(np.float32)
