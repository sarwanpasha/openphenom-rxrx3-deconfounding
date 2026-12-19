import os
import re
import numpy as np
import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
ANNOT_DIR = os.path.join(DATA_DIR, "annotations")

BENCHMARK_SOURCES = [
    "CORUM",
    "HuMAP",
    "Reactome",
    "SIGNOR",
    "StringDB",
    "OpenTargets_HighConfDisease",
]

COMPOUND_CONCENTRATIONS = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0]


def _row_to_int(row_str: str) -> int:
    val = 0
    for ch in row_str:
        val = val * 26 + (ord(ch) - ord("A") + 1)
    return val


def load_rxrx3_core():
    meta = pd.read_csv(os.path.join(DATA_DIR, "metadata_rxrx3_core.csv"), low_memory=False)
    embs = pd.read_parquet(os.path.join(DATA_DIR, "OpenPhenom_rxrx3_core_embeddings.parquet"))

    # Align order by well_id
    if not (meta["well_id"].values == embs["well_id"].values).all():
        embs = embs.set_index("well_id").loc[meta["well_id"]].reset_index()

    feature_cols = [c for c in embs.columns if c.startswith("feature_")]
    X = embs[feature_cols].to_numpy(dtype=np.float32)

    meta["perturbation"] = meta["treatment"].apply(
        lambda x: x.split("_")[0] if "_control" not in str(x) else str(x)
    )
    meta["plate_id"] = meta["experiment_name"].astype(str) + "_" + meta["plate"].astype(str)

    # Parse 1536-well spatial coordinates (row 2..31, col 2..47)
    row_strs = meta["address"].str.extract(r"^([A-Z]+)")[0]
    row_map = {r: _row_to_int(r) for r in row_strs.unique()}
    meta["row_idx"] = row_strs.map(row_map).astype(np.float32)
    meta["col_idx"] = meta["address"].str.extract(r"([0-9]+)$")[0].astype(np.float32)

    r_min, r_max = meta["row_idx"].min(), meta["row_idx"].max()
    c_min, c_max = meta["col_idx"].min(), meta["col_idx"].max()
    meta["edge_dist"] = np.minimum(
        np.minimum(meta["row_idx"] - r_min, r_max - meta["row_idx"]),
        np.minimum(meta["col_idx"] - c_min, c_max - meta["col_idx"]),
    ).astype(np.float32)

    return X, meta


def load_benchmark_pairs(genes_set, sources=BENCHMARK_SOURCES):
    pairs_by_source = {}
    for src in sources:
        path = os.path.join(ANNOT_DIR, f"{src}.txt")
        df = pd.read_csv(path)
        g1, g2 = df.columns[0], df.columns[1]
        sub = df[df[g1].isin(genes_set) & df[g2].isin(genes_set)]
        pairs = sorted(
            set(
                (a, b) if a < b else (b, a)
                for a, b in zip(sub[g1], sub[g2])
                if a != b
            )
        )
        pairs_by_source[src] = pairs
    return pairs_by_source


def load_compound_gene_interactions():
    return pd.read_csv(os.path.join(ANNOT_DIR, "compound_gene_interactions.csv"))
