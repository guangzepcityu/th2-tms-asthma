from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import PROJECT_ROOT, ensure_dirs


DISCOVERY = "GSE43696"
RANDOM_STATE = 20260503


def main() -> None:
    ensure_dirs()
    expr = pd.read_csv(PROJECT_ROOT / f"data_processed/expression/{DISCOVERY}_gene_expression.csv", index_col=0)
    meta = pd.read_csv(PROJECT_ROOT / f"data_processed/metadata/{DISCOVERY}_metadata.csv")
    candidates = pd.read_csv(PROJECT_ROOT / f"results/tables/{DISCOVERY}_candidate_genes_DEG_correlation.csv")

    selected_pool = candidates.loc[candidates["passes_nominal"], "gene_symbol"].tolist()
    if len(selected_pool) < 8:
        selected_pool = candidates.head(min(20, len(candidates)))["gene_symbol"].tolist()

    asthma_meta = meta[meta["inferred_group"].isin(["mild_moderate_asthma", "severe_asthma"])].copy()
    sample_ids = [x for x in asthma_meta["sample_id"] if x in expr.columns]
    genes = [g for g in selected_pool if g in expr.index]
    X = expr.loc[genes, sample_ids].T
    y = asthma_meta.set_index("sample_id").loc[sample_ids, "inferred_group"].eq("severe_asthma").astype(int)

    splitter = StratifiedShuffleSplit(n_splits=200, test_size=0.25, random_state=RANDOM_STATE)
    counts = pd.Series(0, index=genes, dtype=float)
    coefs = pd.Series(0.0, index=genes, dtype=float)

    for train_idx, _ in splitter.split(X, y):
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                penalty="l1",
                solver="liblinear",
                C=0.5,
                class_weight="balanced",
                random_state=RANDOM_STATE,
                max_iter=1000,
            ),
        )
        model.fit(X.iloc[train_idx], y.iloc[train_idx])
        coef = pd.Series(model.named_steps["logisticregression"].coef_[0], index=genes)
        nonzero = coef.abs() > 1e-8
        counts.loc[nonzero] += 1
        coefs += coef

    freq = (counts / splitter.get_n_splits()).rename("selection_frequency")
    mean_coef = (coefs / splitter.get_n_splits()).rename("mean_l1_coefficient")
    out = pd.concat([freq, mean_coef], axis=1).reset_index().rename(columns={"index": "gene_symbol"})
    out = out.merge(candidates, on="gene_symbol", how="left")
    out = out.sort_values(["selection_frequency", "priority_score"], ascending=[False, False])
    out.to_csv(PROJECT_ROOT / "results/tables/signature_gene_selection_frequency.csv", index=False)

    # TMS is intentionally defined as a severity-upregulated epithelial remodeling score.
    # Downregulated L1-selected genes are retained in the selection-frequency table but
    # excluded from the final score to keep score direction and single-cell interpretation simple.
    up_candidates = out[(out["log2FC"] > 0) & (out["selection_frequency"] >= 0.50)].copy()
    if len(up_candidates) >= 5:
        final = up_candidates.head(8).copy()
    else:
        final = out[out["log2FC"] > 0].head(8).copy()
    final["direction"] = np.where(final["log2FC"] >= 0, "up", "down")
    final[["gene_symbol", "direction", "selection_frequency", "mean_l1_coefficient", "log2FC", "p_value", "adj_p_value"]].to_csv(
        PROJECT_ROOT / "results/tables/final_TMS_signature_genes.csv", index=False
    )
    qc = pd.DataFrame(
        [
            {
                "selection_strategy": "upregulated genes with selection_frequency >= 0.50; max 8 genes",
                "n_final_genes": len(final),
                "n_nominal_p_lt_0_05": int((final["p_value"] < 0.05).sum()),
                "n_fdr_lt_0_10": int((final["adj_p_value"] < 0.10).sum()),
                "min_adj_p_value": float(final["adj_p_value"].min()),
                "statistical_limitation": "Final genes are stability-selected from a curated prior pool; most individual genes do not pass genome-wide FDR and should be interpreted as a module, not independent DE biomarkers.",
            }
        ]
    )
    qc.to_csv(PROJECT_ROOT / "results/qc/signature_selection_qc.csv", index=False)
    print("Candidate pool:", len(genes))
    print("Final signature:")
    print(final[["gene_symbol", "direction", "selection_frequency", "log2FC", "p_value"]].to_string(index=False))


if __name__ == "__main__":
    main()
