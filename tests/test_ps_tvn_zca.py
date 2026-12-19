import numpy as np
import pandas as pd
import pytest

from src.baselines import recursion_tvn, aggregate_genes
from src.method import ps_tvn_zca, colz_compound_gene_sim, spatial_deconfound_on_controls
from src.metrics import cosine_sim_matrix, evaluate_similarity_matrix


def make_synthetic(seed=0, n_exp=4, plates_per_exp=3, n_genes=12):
    """Small synthetic RxRx3-like layout: CRISPR experiments with EMPTY_control wells on 1536-well addresses."""
    rng = np.random.default_rng(seed)
    rows = []
    genes = [f"GENE{g}" for g in range(n_genes)]
    effects = {g: rng.normal(size=32) * 1.5 for g in genes}
    for e in range(n_exp):
        for p in range(1, plates_per_exp + 1):
            wells = [("EMPTY_control", None)] * 12 + [(g, None) for g in rng.choice(genes, size=24)]
            for k, (pert, _) in enumerate(wells):
                r = 2 + (k * 7) % 28
                c = 2 + (k * 11) % 44
                rows.append({
                    "experiment_name": f"gene-{e:03d}",
                    "plate": p,
                    "perturbation": pert,
                    "perturbation_type": "CRISPR",
                    "row_idx": float(r),
                    "col_idx": float(c),
                })
    meta = pd.DataFrame(rows)
    meta["plate_id"] = meta["experiment_name"] + "_" + meta["plate"].astype(str)
    r_min, r_max = meta["row_idx"].min(), meta["row_idx"].max()
    c_min, c_max = meta["col_idx"].min(), meta["col_idx"].max()
    meta["edge_dist"] = np.minimum(np.minimum(meta["row_idx"] - r_min, r_max - meta["row_idx"]),
                                   np.minimum(meta["col_idx"] - c_min, c_max - meta["col_idx"])).astype(np.float32)
    d = 32
    X = rng.normal(size=(len(meta), d))
    exp_shift = {f"gene-{e:03d}": rng.normal(size=d) * 2.0 for e in range(n_exp)}
    plate_shift = {pid: rng.normal(size=d) * 1.0 for pid in meta["plate_id"].unique()}
    spatial = np.outer((meta["col_idx"] - 24.0) / 23.0, rng.normal(size=d) * 1.5)
    for i, m in meta.iterrows():
        X[i] += exp_shift[m["experiment_name"]] + plate_shift[m["plate_id"]] + spatial[i]
        if m["perturbation"] != "EMPTY_control":
            X[i] += effects[m["perturbation"]]
    return X.astype(np.float32), meta, genes


@pytest.fixture(scope="module")
def synth():
    return make_synthetic()


def test_output_shape_dtype_and_finite(synth):
    X, meta, _ = synth
    Z = ps_tvn_zca(X, meta)
    assert Z.shape == X.shape
    assert Z.dtype == np.float32
    assert np.isfinite(Z).all()


def test_deterministic(synth):
    X, meta, _ = synth
    assert np.array_equal(ps_tvn_zca(X, meta), ps_tvn_zca(X, meta))


def test_does_not_modify_input(synth):
    X, meta, _ = synth
    X0 = X.copy()
    ps_tvn_zca(X, meta)
    assert np.array_equal(X, X0)


def test_invariant_to_biological_label_names(synth):
    """Renaming genes (i.e. changing any biological identity) leaves the transform unchanged: no label is used."""
    X, meta, genes = synth
    Z1 = ps_tvn_zca(X, meta)
    renamed = meta.copy()
    mapping = {g: f"RENAMED_{i}" for i, g in enumerate(genes)}
    renamed["perturbation"] = renamed["perturbation"].map(lambda p: mapping.get(p, p))
    Z2 = ps_tvn_zca(X, renamed)
    assert np.allclose(Z1, Z2)


def test_plate_step_removes_plate_offsets(synth):
    """After plate median/MAD normalization, per-plate medians of the embedding are ~0."""
    X, meta, _ = synth
    Z = ps_tvn_zca(X, meta, do_post_zca=False)
    for _, idx in meta.groupby("plate_id").indices.items():
        assert np.abs(np.median(Z[idx], axis=0)).max() < 1e-4


def test_spatial_step_reduces_positional_trend(synth):
    X, meta, _ = synth
    before = np.abs(np.corrcoef(meta["col_idx"], X[:, 0])[0, 1])
    Z = spatial_deconfound_on_controls(X, meta)
    ctrl = (meta["perturbation"] == "EMPTY_control").values
    after = np.abs(np.corrcoef(meta.loc[ctrl, "col_idx"], Z[ctrl, 0])[0, 1])
    assert after < before


def test_ablation_flags_run(synth):
    X, meta, _ = synth
    for kw in [dict(do_spatial=False), dict(do_plate_medmad=False), dict(do_post_zca=False),
               dict(do_spatial=False, do_plate_medmad=False, do_post_zca=False)]:
        Z = ps_tvn_zca(X, meta, **kw)
        assert Z.shape == X.shape and np.isfinite(Z).all()


def test_reduces_batch_structure_relative_to_raw(synth):
    """Experiment identity should be less predictable from controls after alignment than plate offsets in raw data."""
    X, meta, _ = synth
    Z = ps_tvn_zca(X, meta)
    ctrl = (meta["perturbation"] == "EMPTY_control").values
    def between_plate_variance(A):
        A = A[ctrl]
        pid = meta.loc[ctrl, "plate_id"].values
        overall = A.mean(0)
        means = np.vstack([A[pid == p].mean(0) for p in np.unique(pid)])
        return float(((means - overall) ** 2).sum() / ((A - overall) ** 2).sum())
    assert between_plate_variance(Z) < between_plate_variance(X)


def test_gene_aggregation_and_similarity(synth):
    X, meta, genes = synth
    Z = ps_tvn_zca(X, meta)
    G, names = aggregate_genes(Z, meta)
    assert G.shape == (len(genes), X.shape[1])
    S = cosine_sim_matrix(G)
    assert S.shape == (len(genes), len(genes))
    assert np.allclose(S, S.T)
    assert np.allclose(np.diag(S), 1.0, atol=1e-5)
    pairs = {"toy": [(names[0], names[1]), (names[2], names[3])]}
    res = evaluate_similarity_matrix(S, names, pairs)
    assert 0.0 <= res["toy"]["recall_5"] <= 1.0


def test_colz_similarity_zero_column_mean(synth):
    rng = np.random.default_rng(1)
    C = rng.normal(size=(20, 8))
    G = rng.normal(size=(15, 8))
    S = colz_compound_gene_sim(C, G)
    assert S.shape == (20, 15)
    assert np.allclose(S.mean(axis=0), 0.0, atol=1e-8)


def test_tvn_baseline_runs(synth):
    X, meta, _ = synth
    Z = recursion_tvn(X, meta, batch_col="experiment_name")
    assert Z.shape == X.shape and np.isfinite(Z).all()
