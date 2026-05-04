from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from common import PROJECT_ROOT, ensure_dirs


DISCOVERY = "GSE43696"


def zscore(df: pd.DataFrame) -> pd.DataFrame:
    return df.sub(df.mean(axis=1), axis=0).div(df.std(axis=1).replace(0, np.nan), axis=0)


def main() -> None:
    ensure_dirs()
    expr = pd.read_csv(PROJECT_ROOT / f"data_processed/expression/{DISCOVERY}_gene_expression.csv", index_col=0)
    meta = pd.read_csv(PROJECT_ROOT / f"data_processed/metadata/{DISCOVERY}_metadata.csv")
    deg = pd.read_csv(PROJECT_ROOT / f"results/tables/{DISCOVERY}_DEG_intersect_prior_pool.csv")

    asthma_meta = meta[meta["inferred_group"].isin(["mild_moderate_asthma", "severe_asthma"])].copy()
    asthma_ids = [x for x in asthma_meta["sample_id"] if x in expr.columns]
    severity = asthma_meta.set_index("sample_id").loc[asthma_ids, "inferred_group"].eq("severe_asthma").astype(int)

    genes = [g for g in deg["gene_symbol"] if g in expr.index]
    rows = []
    zexpr = zscore(expr.loc[genes, asthma_ids])
    for gene in genes:
        rho, p = stats.spearmanr(zexpr.loc[gene], severity)
        drow = deg.loc[deg["gene_symbol"] == gene].iloc[0].to_dict()
        drow.update({"severity_spearman_r": rho, "severity_spearman_p": p})
        rows.append(drow)

    out = pd.DataFrame(rows)
    out["priority_score"] = (
        out["abs_log2FC"].rank(pct=True)
        + (-np.log10(out["p_value"].clip(lower=1e-300))).rank(pct=True)
        + out["severity_spearman_r"].abs().rank(pct=True)
    )
    out = out.sort_values("priority_score", ascending=False)
    out.to_csv(PROJECT_ROOT / f"results/tables/{DISCOVERY}_candidate_genes_DEG_correlation.csv", index=False)
    print(out[["gene_symbol", "log2FC", "p_value", "adj_p_value", "severity_spearman_r", "priority_score"]].head(20).to_string(index=False))


if __name__ == "__main__":
    main()
