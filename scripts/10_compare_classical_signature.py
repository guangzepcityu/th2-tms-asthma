from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from common import PROJECT_ROOT, core_bulk_accessions, ensure_dirs


CLASSICAL = ["POSTN", "CLCA1", "SERPINB2"]


def zscore_by_gene(expr: pd.DataFrame) -> pd.DataFrame:
    return expr.sub(expr.mean(axis=1), axis=0).div(expr.std(axis=1).replace(0, np.nan), axis=0)


def main() -> None:
    ensure_dirs()
    tms = pd.read_csv(PROJECT_ROOT / "results/tables/TMS_scores_all_bulk_cohorts.csv")
    rows = []
    corr_rows = []
    for accession in core_bulk_accessions():
        expr = pd.read_csv(PROJECT_ROOT / f"data_processed/expression/{accession}_gene_expression.csv", index_col=0)
        expr.index = expr.index.str.upper()
        genes = [g for g in CLASSICAL if g in expr.index]
        if not genes:
            continue
        score = zscore_by_gene(expr.loc[genes]).mean(axis=0)
        ds = tms[tms["accession"] == accession].copy()
        ds["classical_type2_score"] = ds["sample_id"].map(score)
        rows.append(ds[["accession", "sample_id", "classical_type2_score"]])
        valid = ds[["TMS", "classical_type2_score"]].dropna()
        rho, p = stats.spearmanr(valid["TMS"], valid["classical_type2_score"])
        corr_rows.append(
            {
                "accession": accession,
                "available_classical_genes": ";".join(genes),
                "n": len(valid),
                "spearman_r": rho,
                "p_value": p,
            }
        )

    pd.concat(rows, ignore_index=True).to_csv(PROJECT_ROOT / "results/tables/classical_type2_scores_all_cohorts.csv", index=False)
    out = pd.DataFrame(corr_rows)
    out.to_csv(PROJECT_ROOT / "results/tables/TMS_vs_classical_signature_correlations.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
