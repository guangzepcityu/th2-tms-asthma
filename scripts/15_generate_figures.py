from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

from common import PROJECT_ROOT, ensure_dirs


sns.set_theme(style="whitegrid", context="paper")
FIG_DIR = PROJECT_ROOT / "results/figures/final"

GROUP_LABELS = {
    "control": "Control",
    "mild_moderate_asthma": "Mild/mod.",
    "severe_asthma": "Severe",
    "type2_low": "T2-low",
    "type2_high": "T2-high",
    "asthma_unspecified": "Asthma",
}


def savefig(name: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ["pdf", "png"]:
        plt.savefig(FIG_DIR / f"{name}.{ext}", bbox_inches="tight", dpi=300)
    plt.close()


def validation_boxplots() -> None:
    scores = pd.read_csv(PROJECT_ROOT / "results/tables/TMS_scores_all_bulk_cohorts.csv")
    tests = pd.read_csv(PROJECT_ROOT / "results/tables/TMS_validation_group_tests.csv")
    keep = {
        "GSE63142": ["control", "mild_moderate_asthma", "severe_asthma"],
        "GSE67472": ["control", "type2_low", "type2_high"],
        "GSE152004": ["control", "asthma_unspecified"],
        "GSE41861": ["control", "mild_moderate_asthma", "severe_asthma"],
    }
    panels = []
    for ds, groups in keep.items():
        sub = scores[(scores["accession"] == ds) & (scores["inferred_group"].isin(groups))].copy()
        sub["group_order"] = pd.Categorical(sub["inferred_group"], groups, ordered=True)
        sub["group_label"] = sub["inferred_group"].map(GROUP_LABELS)
        panels.append(sub)
    plot_df = pd.concat(panels, ignore_index=True)
    category_order = []
    for groups in keep.values():
        for group in groups:
            label = GROUP_LABELS[group]
            if label not in category_order:
                category_order.append(label)
    plot_df["group_label"] = pd.Categorical(
        plot_df["group_label"],
        category_order,
        ordered=True,
    )
    g = sns.catplot(
        data=plot_df,
        x="group_label",
        y="TMS",
        col="accession",
        kind="box",
        col_wrap=2,
        sharex=False,
        sharey=True,
        color="#9ecae1",
        fliersize=1,
        height=3,
        aspect=1.3,
    )
    g.map_dataframe(sns.stripplot, x="group_label", y="TMS", color="black", size=1.5, alpha=0.45)
    g.set_axis_labels("", "TMS")
    for ax in g.axes.flat:
        ax.tick_params(axis="x", rotation=35)
        ds = ax.get_title().replace("accession = ", "")
        subtests = tests[tests["accession"] == ds]
        primary = subtests.iloc[0] if not subtests.empty else None
        if primary is not None:
            flag = primary.get("signature_completeness_flag", "")
            p = primary["p_value"]
            suffix = f"; {int(primary['n_signature_genes_available'])}/6 genes" if flag != "complete" else ""
            ax.set_title(f"{ds}: p={p:.1e}{suffix}")
    savefig("Figure_validation_TMS_boxplots")


def single_cell_barplot() -> None:
    df = pd.read_csv(PROJECT_ROOT / "results/tables/GSE193816_TMS_by_celltype.csv")
    df = df.sort_values("median", ascending=False)
    colors = ["#238b45" if x == "Goblet" else "#bdbdbd" for x in df["chosen_celltype"]]
    plt.figure(figsize=(7, 4.5))
    sns.barplot(data=df, x="median", y="chosen_celltype", palette=colors, hue="chosen_celltype", legend=False)
    plt.xlabel("Median single-cell TMS")
    plt.ylabel("Cell type")
    plt.title("GSE193816 epithelial cell localization: highest in Goblet cells")
    savefig("Figure_single_cell_TMS_by_celltype")


def signature_heatmap() -> None:
    sig = pd.read_csv(PROJECT_ROOT / "results/tables/final_TMS_signature_genes.csv")
    genes = sig["gene_symbol"].str.upper().tolist()
    expr = pd.read_csv(PROJECT_ROOT / "data_processed/expression/GSE43696_gene_expression.csv", index_col=0)
    expr.index = expr.index.str.upper()
    scores = pd.read_csv(PROJECT_ROOT / "results/tables/TMS_scores_all_bulk_cohorts.csv")
    meta = scores[scores["accession"] == "GSE43696"].set_index("sample_id")
    sample_order = meta.sort_values("TMS").index.tolist()
    z = expr.loc[genes, sample_order]
    z = z.sub(z.mean(axis=1), axis=0).div(z.std(axis=1), axis=0)
    fig, axes = plt.subplots(
        2,
        1,
        figsize=(10, 3.5),
        gridspec_kw={"height_ratios": [0.18, 1], "hspace": 0.05},
    )
    group_palette = {
        "control": "#bdbdbd",
        "mild_moderate_asthma": "#9ecae1",
        "severe_asthma": "#de2d26",
    }
    group_codes = meta.loc[sample_order, "inferred_group"].map(group_palette)
    axes[0].imshow([pd.Series(group_codes).map(lambda c: tuple(int(c.lstrip("#")[i : i + 2], 16) / 255 for i in (0, 2, 4))).tolist()], aspect="auto")
    axes[0].set_axis_off()
    sns.heatmap(z, cmap="vlag", center=0, xticklabels=False, yticklabels=True, cbar_kws={"label": "Gene z-score"}, ax=axes[1])
    axes[1].set_xlabel("GSE43696 samples ordered by TMS")
    axes[1].set_ylabel("TMS genes")
    savefig("Figure_signature_heatmap_GSE43696")


def classical_correlation() -> None:
    tms = pd.read_csv(PROJECT_ROOT / "results/tables/TMS_scores_all_bulk_cohorts.csv")
    classical = pd.read_csv(PROJECT_ROOT / "results/tables/classical_type2_scores_all_cohorts.csv")
    df = tms.merge(classical, on=["accession", "sample_id"], how="inner")
    datasets = ["GSE63142", "GSE67472", "GSE152004", "GSE41861"]
    fig, axes = plt.subplots(2, 2, figsize=(7, 6), sharex=False, sharey=False)
    for ax, ds in zip(axes.flat, datasets):
        sub = df[df["accession"] == ds]
        sns.regplot(
            data=sub,
            x="classical_type2_score",
            y="TMS",
            ax=ax,
            scatter_kws={"s": 12, "alpha": 0.55},
            line_kws={"color": "#de2d26", "linewidth": 1},
            ci=None,
        )
        rho, p = stats.spearmanr(sub["classical_type2_score"], sub["TMS"], nan_policy="omit")
        ax.set_title(f"{ds}: rho={rho:.2f}, p={p:.1e}")
        ax.set_xlabel("Classical type-2 score")
        ax.set_ylabel("TMS")
    plt.tight_layout()
    savefig("Figure_TMS_vs_classical_type2")


def enrichment_barplot() -> None:
    path = PROJECT_ROOT / "results/enrichment/GSE43696_high_TMS_local_pathway_enrichment.csv"
    df = pd.read_csv(path).sort_values("mean_t_stat", ascending=False)
    df = df[df["gene_set"] != "TMS_final_signature"].copy()
    df["display_name"] = df["gene_set"].str.replace("_", " ", regex=False)
    df["minus_log10_fdr"] = -np.log10(df["hypergeom_adj_p_value"].clip(lower=1e-300))
    plt.figure(figsize=(7, 4))
    sns.barplot(data=df, x="minus_log10_fdr", y="display_name", color="#fdae6b")
    plt.xlabel("-log10 ORA FDR")
    plt.ylabel("Local biology gene set")
    plt.title("High-TMS enrichment, excluding circular final-signature set")
    savefig("Figure_local_pathway_enrichment")


def main() -> None:
    ensure_dirs()
    validation_boxplots()
    single_cell_barplot()
    signature_heatmap()
    classical_correlation()
    enrichment_barplot()
    generated = sorted(p.name for p in FIG_DIR.glob("Figure_*.*"))
    pd.DataFrame({"figure_file": generated}).to_csv(PROJECT_ROOT / "results/qc/generated_figures.csv", index=False)
    print("\n".join(generated))


if __name__ == "__main__":
    main()
