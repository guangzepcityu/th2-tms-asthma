from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from common import PROJECT_ROOT, ensure_dirs


DISCOVERY = "GSE43696"


def bh(pvalues: pd.Series) -> np.ndarray:
    return multipletests(pvalues.fillna(1.0).to_numpy(), method="fdr_bh")[1]


def contrast(expr: pd.DataFrame, meta: pd.DataFrame, case: str, control: str) -> pd.DataFrame:
    case_ids = meta.loc[meta["inferred_group"] == case, "sample_id"].tolist()
    control_ids = meta.loc[meta["inferred_group"] == control, "sample_id"].tolist()
    case_ids = [x for x in case_ids if x in expr.columns]
    control_ids = [x for x in control_ids if x in expr.columns]
    if len(case_ids) < 3 or len(control_ids) < 3:
        raise ValueError(f"Too few samples for {case} vs {control}: {len(case_ids)}, {len(control_ids)}")

    case_mat = expr[case_ids]
    control_mat = expr[control_ids]
    logfc = case_mat.mean(axis=1) - control_mat.mean(axis=1)
    stat, pval = stats.ttest_ind(case_mat.T, control_mat.T, equal_var=False, nan_policy="omit")
    out = pd.DataFrame(
        {
            "gene_symbol": expr.index,
            "case_group": case,
            "control_group": control,
            "n_case": len(case_ids),
            "n_control": len(control_ids),
            "log2FC": logfc.to_numpy(),
            "t_stat": stat,
            "p_value": pval,
        }
    )
    out["adj_p_value"] = bh(out["p_value"])
    out["abs_log2FC"] = out["log2FC"].abs()
    return out.sort_values(["adj_p_value", "abs_log2FC"], ascending=[True, False])


def main() -> None:
    ensure_dirs()
    expr = pd.read_csv(PROJECT_ROOT / f"data_processed/expression/{DISCOVERY}_gene_expression.csv", index_col=0)
    meta = pd.read_csv(PROJECT_ROOT / f"data_processed/metadata/{DISCOVERY}_metadata.csv")
    prior = pd.read_csv(PROJECT_ROOT / "data_processed/annotations/th2_mucus_prior_gene_pool.csv")

    contrasts = {
        "severe_vs_mildmoderate": ("severe_asthma", "mild_moderate_asthma"),
        "asthma_vs_control": ("asthma", "control"),
        "severe_vs_control": ("severe_asthma", "control"),
    }

    outputs = {}
    for name, (case, control) in contrasts.items():
        if case == "asthma":
            meta_tmp = meta.copy()
            meta_tmp.loc[
                meta_tmp["inferred_group"].isin(["mild_moderate_asthma", "severe_asthma"]),
                "inferred_group",
            ] = "asthma"
            res = contrast(expr, meta_tmp, case, control)
        else:
            res = contrast(expr, meta, case, control)
        path = PROJECT_ROOT / f"results/tables/{DISCOVERY}_DEG_{name}.csv"
        res.to_csv(path, index=False)
        outputs[name] = res

    primary = outputs["severe_vs_mildmoderate"]
    if "eligible_for_signature" in prior.columns:
        eligible = prior[prior["eligible_for_signature"].astype(bool)].copy()
    else:
        eligible = prior.copy()
    prior_genes = set(eligible["gene_symbol"].str.upper())
    candidate = primary[primary["gene_symbol"].str.upper().isin(prior_genes)].copy()
    candidate["passes_nominal"] = (candidate["p_value"] < 0.05) & (candidate["abs_log2FC"] > 0.25)
    candidate["passes_fdr"] = (candidate["adj_p_value"] < 0.10) & (candidate["abs_log2FC"] > 0.25)
    candidate.to_csv(PROJECT_ROOT / f"results/tables/{DISCOVERY}_DEG_intersect_prior_pool.csv", index=False)

    summary = pd.DataFrame(
        [
            {
                "contrast": name,
                "n_genes": len(res),
                "n_fdr_0_05_absfc_0_5": int(((res["adj_p_value"] < 0.05) & (res["abs_log2FC"] > 0.5)).sum()),
                "n_nominal_0_05_absfc_0_25": int(((res["p_value"] < 0.05) & (res["abs_log2FC"] > 0.25)).sum()),
            }
            for name, res in outputs.items()
        ]
    )
    summary.to_csv(PROJECT_ROOT / "results/qc/discovery_deg_summary.csv", index=False)
    print(summary.to_string(index=False))
    print("Prior-pool candidates:", len(candidate))


if __name__ == "__main__":
    main()
