from __future__ import annotations

import math
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import PROJECT_ROOT, ensure_dirs


warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

DISCOVERY = "GSE43696"
RANDOM_STATE = 20260504
TMS_GENES = ["DUOX1", "BPIFB1", "CEACAM6", "CST1", "NOS2", "IL13RA2"]
PRIMARY_EFFECT_ROWS = [
    ("GSE67472", "type2_high", "type2_low", "type-2-high vs type-2-low"),
    ("GSE43696", "severe_asthma", "mild_moderate_asthma", "severe vs mild/moderate"),
    ("GSE63142", "severe_asthma", "mild_moderate_asthma", "severe vs mild/moderate"),
    ("GSE41861", "severe_asthma", "mild_moderate_asthma", "severe vs mild/moderate"),
    ("GSE4302", "asthma_unspecified", "control", "asthma vs control"),
    ("GSE152004", "asthma_unspecified", "control", "asthma vs control"),
    ("GSE76226", "severe_asthma", "mild_moderate_asthma", "severe vs mild/moderate"),
]


def bh_adjust(p_values: pd.Series) -> pd.Series:
    p = p_values.astype(float).to_numpy()
    order = np.argsort(p)
    ranked = p[order]
    n = len(ranked)
    adjusted = ranked * n / np.arange(1, n + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    adjusted = np.minimum(adjusted, 1.0)
    out = np.empty_like(adjusted)
    out[order] = adjusted
    return pd.Series(out, index=p_values.index)


def cliff_delta(x: np.ndarray, y: np.ndarray) -> float:
    greater = (x[:, None] > y[None, :]).sum()
    less = (x[:, None] < y[None, :]).sum()
    return float((greater - less) / (len(x) * len(y)))


def cohens_d(x: np.ndarray, y: np.ndarray) -> float:
    nx, ny = len(x), len(y)
    pooled = math.sqrt(((nx - 1) * np.var(x, ddof=1) + (ny - 1) * np.var(y, ddof=1)) / (nx + ny - 2))
    if pooled == 0:
        return float("nan")
    return float((np.mean(x) - np.mean(y)) / pooled)


def bootstrap_cliff_ci(x: np.ndarray, y: np.ndarray, rng: np.random.Generator, n_boot: int = 2000) -> tuple[float, float]:
    values = np.empty(n_boot)
    for i in range(n_boot):
        xb = rng.choice(x, size=len(x), replace=True)
        yb = rng.choice(y, size=len(y), replace=True)
        values[i] = cliff_delta(xb, yb)
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def run_r13_effect_ci_and_bh() -> tuple[pd.DataFrame, pd.DataFrame]:
    scores = pd.read_csv(PROJECT_ROOT / "results/tables/TMS_scores_all_bulk_cohorts.csv")
    rng = np.random.default_rng(RANDOM_STATE)
    rows = []
    for accession, group_a, group_b, contrast in PRIMARY_EFFECT_ROWS:
        sub = scores[scores["accession"] == accession]
        x = sub.loc[sub["inferred_group"] == group_a, "TMS"].dropna().to_numpy()
        y = sub.loc[sub["inferred_group"] == group_b, "TMS"].dropna().to_numpy()
        if len(x) < 3 or len(y) < 3:
            continue
        _, p_value = stats.mannwhitneyu(x, y, alternative="two-sided")
        ci_low, ci_high = bootstrap_cliff_ci(x, y, rng)
        rows.append(
            {
                "accession": accession,
                "contrast": contrast,
                "group_a": group_a,
                "group_b": group_b,
                "n_a": len(x),
                "n_b": len(y),
                "median_delta": float(np.median(x) - np.median(y)),
                "cliffs_delta": cliff_delta(x, y),
                "cliffs_delta_ci_low": ci_low,
                "cliffs_delta_ci_high": ci_high,
                "cohens_d": cohens_d(x, y),
                "p_value": float(p_value),
                "evidence_role": "construction_descriptive" if accession == DISCOVERY else "external_validation",
            }
        )
    primary = pd.DataFrame(rows)
    primary["bh_adj_p_value_primary_external_6"] = np.nan
    external_mask = primary["evidence_role"] == "external_validation"
    primary.loc[external_mask, "bh_adj_p_value_primary_external_6"] = bh_adjust(primary.loc[external_mask, "p_value"])
    primary.to_csv(PROJECT_ROOT / "results/tables/R13_effect_sizes_primary_with_bootstrap_ci.csv", index=False)

    all_tests = pd.read_csv(PROJECT_ROOT / "results/tables/TMS_all_group_tests.csv")
    construction_primary = all_tests[
        (all_tests["accession"] == DISCOVERY)
        & (all_tests["comparison"] == "severe_asthma_vs_mild_moderate_asthma")
    ].copy()
    external_tests = all_tests[all_tests["dataset_role"] != "discovery"].copy()
    full_13 = pd.concat([construction_primary, external_tests], ignore_index=True)
    full_13["test_family_role"] = np.where(
        full_13["dataset_role"] == "discovery",
        "construction_descriptive_included_for_13_test_sensitivity",
        "external_validation",
    )
    full_13["bh_adj_p_value_13_tests"] = bh_adjust(full_13["p_value"])
    full_13["fdr_0_05_13_tests"] = full_13["bh_adj_p_value_13_tests"] < 0.05
    full_13.to_csv(PROJECT_ROOT / "results/tables/R13_full_13_test_bh_adjustment.csv", index=False)
    return primary, full_13


def fisher_power_two_sided(n: int, rho: float, alpha: float = 0.05) -> float:
    if n <= 3:
        return float("nan")
    mu = math.atanh(rho) * math.sqrt(n - 3)
    zcrit = stats.norm.ppf(1 - alpha / 2)
    return float((1 - stats.norm.cdf(zcrit - mu)) + stats.norm.cdf(-zcrit - mu))


def rho_for_target_power(n: int, target: float = 0.80, alpha: float = 0.05) -> float:
    grid = np.linspace(0.01, 0.99, 990)
    powers = np.array([fisher_power_two_sided(n, rho, alpha) for rho in grid])
    return float(grid[np.argmin(np.abs(powers - target))])


def run_r14_pseudobulk_power() -> pd.DataFrame:
    raw = pd.read_csv(PROJECT_ROOT / "results/tables/pseudobulk_compositional_analysis.csv")
    rows = []
    n = len(raw)
    for col in [c for c in raw.columns if c.startswith("prop_")]:
        cell_type = col.replace("prop_", "")
        rho, p_value = stats.spearmanr(raw["pseudobulk_tms"], raw[col], nan_policy="omit")
        rows.append(
            {
                "cell_type": cell_type,
                "n_channels": n,
                "spearman_rho": float(rho),
                "p_value": float(p_value),
                "approx_power_at_observed_abs_rho": fisher_power_two_sided(n, abs(float(rho))),
                "approx_power_at_rho_0_4": fisher_power_two_sided(n, 0.4),
                "rho_needed_for_80_percent_power": rho_for_target_power(n, 0.80),
            }
        )
    out = pd.DataFrame(rows).sort_values("p_value")
    out.to_csv(PROJECT_ROOT / "results/tables/R14_pseudobulk_composition_power.csv", index=False)
    return out


def run_l1_for_c(expr: pd.DataFrame, meta: pd.DataFrame, candidates: pd.DataFrame, c_value: float) -> pd.DataFrame:
    selected_pool = candidates.loc[candidates["passes_nominal"], "gene_symbol"].tolist()
    if len(selected_pool) < 8:
        selected_pool = candidates.head(min(20, len(candidates)))["gene_symbol"].tolist()

    asthma_meta = meta[meta["inferred_group"].isin(["mild_moderate_asthma", "severe_asthma"])].copy()
    sample_ids = [x for x in asthma_meta["sample_id"] if x in expr.columns]
    genes = [g for g in selected_pool if g in expr.index]
    x_matrix = expr.loc[genes, sample_ids].T
    y = asthma_meta.set_index("sample_id").loc[sample_ids, "inferred_group"].eq("severe_asthma").astype(int)

    splitter = StratifiedShuffleSplit(n_splits=200, test_size=0.25, random_state=RANDOM_STATE)
    counts = pd.Series(0, index=genes, dtype=float)
    coefs = pd.Series(0.0, index=genes, dtype=float)
    for train_idx, _ in splitter.split(x_matrix, y):
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                penalty="l1",
                solver="liblinear",
                C=c_value,
                class_weight="balanced",
                random_state=RANDOM_STATE,
                max_iter=1000,
            ),
        )
        model.fit(x_matrix.iloc[train_idx], y.iloc[train_idx])
        coef = pd.Series(model.named_steps["logisticregression"].coef_[0], index=genes)
        nonzero = coef.abs() > 1e-8
        counts.loc[nonzero] += 1
        coefs += coef

    out = pd.DataFrame(
        {
            "C": c_value,
            "gene_symbol": genes,
            "selection_frequency": counts / splitter.get_n_splits(),
            "mean_l1_coefficient": coefs / splitter.get_n_splits(),
        }
    )
    out = out.merge(candidates, on="gene_symbol", how="left")
    out["is_tms_gene"] = out["gene_symbol"].isin(TMS_GENES)
    out["upregulated"] = out["log2FC"] > 0
    out["selected_up_freq_ge_0_50"] = out["upregulated"] & (out["selection_frequency"] >= 0.50)
    out["selected_up_freq_ge_0_70"] = out["upregulated"] & (out["selection_frequency"] >= 0.70)
    return out.sort_values(["C", "selection_frequency", "priority_score"], ascending=[True, False, False])


def run_r15_l1_sensitivity() -> tuple[pd.DataFrame, pd.DataFrame]:
    expr = pd.read_csv(PROJECT_ROOT / f"data_processed/expression/{DISCOVERY}_gene_expression.csv", index_col=0)
    meta = pd.read_csv(PROJECT_ROOT / f"data_processed/metadata/{DISCOVERY}_metadata.csv")
    candidates = pd.read_csv(PROJECT_ROOT / f"results/tables/{DISCOVERY}_candidate_genes_DEG_correlation.csv")
    c_values = [0.1, 0.25, 0.5, 1.0, 2.0]
    long = pd.concat([run_l1_for_c(expr, meta, candidates, c_value) for c_value in c_values], ignore_index=True)
    long.to_csv(PROJECT_ROOT / "results/tables/R15_l1_C_sensitivity_selection_frequencies.csv", index=False)

    summary_rows = []
    for c_value, sub in long.groupby("C"):
        selected_50 = sub[sub["selected_up_freq_ge_0_50"]]["gene_symbol"].tolist()
        selected_70 = sub[sub["selected_up_freq_ge_0_70"]]["gene_symbol"].tolist()
        tms_sub = sub[sub["is_tms_gene"]]
        summary_rows.append(
            {
                "C": c_value,
                "n_nonzero_any_gene_mean": int((sub["selection_frequency"] > 0).sum()),
                "upregulated_genes_freq_ge_0_50": ";".join(selected_50),
                "n_upregulated_freq_ge_0_50": len(selected_50),
                "upregulated_genes_freq_ge_0_70": ";".join(selected_70),
                "n_upregulated_freq_ge_0_70": len(selected_70),
                "n_tms_genes_freq_ge_0_50": int((tms_sub["selection_frequency"] >= 0.50).sum()),
                "n_tms_genes_freq_ge_0_70": int((tms_sub["selection_frequency"] >= 0.70).sum()),
                "min_tms_selection_frequency": float(tms_sub["selection_frequency"].min()),
                "median_tms_selection_frequency": float(tms_sub["selection_frequency"].median()),
            }
        )
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(PROJECT_ROOT / "results/tables/R15_l1_C_sensitivity_summary.csv", index=False)
    return long, summary


def main() -> None:
    ensure_dirs()
    primary, full_13 = run_r13_effect_ci_and_bh()
    power = run_r14_pseudobulk_power()
    l1_long, l1_summary = run_r15_l1_sensitivity()

    print("\nR13 primary effect sizes with bootstrap 95% CI:")
    print(
        primary[
            [
                "accession",
                "contrast",
                "cliffs_delta",
                "cliffs_delta_ci_low",
                "cliffs_delta_ci_high",
                "p_value",
                "bh_adj_p_value_primary_external_6",
                "evidence_role",
            ]
        ].to_string(index=False)
    )
    print("\nR13 full 13-test BH adjustment:")
    print(
        full_13[
            [
                "accession",
                "comparison",
                "p_value",
                "bh_adj_p_value_13_tests",
                "fdr_0_05_13_tests",
                "test_family_role",
            ]
        ].to_string(index=False)
    )
    print("\nR14 pseudobulk power:")
    print(power[["cell_type", "spearman_rho", "p_value", "approx_power_at_observed_abs_rho", "approx_power_at_rho_0_4"]].to_string(index=False))
    print("\nR15 L1 C sensitivity summary:")
    print(l1_summary.to_string(index=False))
    print("\nTier 3 remaining analytical checks complete.")


if __name__ == "__main__":
    main()
