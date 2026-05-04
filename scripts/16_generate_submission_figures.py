from __future__ import annotations

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from scipy import sparse, stats

from common import PROJECT_ROOT, ensure_dirs


sns.set_theme(style="white", context="paper")
FIG_DIR = PROJECT_ROOT / "results/figures/submission"
PALETTE = {
    "Control": "#9e9e9e",
    "Mild/mod.": "#6baed6",
    "Severe": "#de2d26",
    "T2-low": "#9ecae1",
    "T2-high": "#31a354",
    "Asthma": "#756bb1",
}
GROUP_LABELS = {
    "control": "Control",
    "mild_moderate_asthma": "Mild/mod.",
    "severe_asthma": "Severe",
    "type2_low": "T2-low",
    "type2_high": "T2-high",
    "asthma_unspecified": "Asthma",
}
SIGNATURE = ["DUOX1", "BPIFB1", "CEACAM6", "CST1", "NOS2", "IL13RA2"]


def savefig(name: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ["pdf", "png"]:
        plt.savefig(FIG_DIR / f"{name}.{ext}", bbox_inches="tight", dpi=600 if ext == "png" else None)
    plt.close()


def p_label(p: float) -> str:
    if p < 1e-4:
        return f"p={p:.1e}"
    if p < 0.001:
        return f"p={p:.2e}"
    return f"p={p:.3g}"


def panel_label(ax, label: str) -> None:
    ax.text(-0.12, 1.08, label, transform=ax.transAxes, fontsize=13, fontweight="bold", va="top")


def zscore_rows(df: pd.DataFrame) -> pd.DataFrame:
    return df.sub(df.mean(axis=1), axis=0).div(df.std(axis=1).replace(0, np.nan), axis=0)


def add_boxplot(ax, data: pd.DataFrame, x: str, y: str, order: list[str], title: str, p: float | None = None) -> None:
    sns.boxplot(data=data, x=x, y=y, order=order, ax=ax, palette=PALETTE, hue=x, legend=False, fliersize=0, linewidth=0.8)
    sns.stripplot(data=data, x=x, y=y, order=order, ax=ax, color="black", size=1.7, alpha=0.45)
    ax.set_xlabel("")
    ax.set_ylabel("TMS")
    ax.set_title(title if p is None else f"{title}\n{p_label(p)}", fontsize=9)
    ax.tick_params(axis="x", rotation=25)
    sns.despine(ax=ax)


def figure1_overview() -> None:
    fig = plt.figure(figsize=(11, 7))
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.2, 1], height_ratios=[1, 1], wspace=0.32, hspace=0.38)
    ax_flow = fig.add_subplot(gs[:, 0])
    ax_ds = fig.add_subplot(gs[0, 1])
    ax_sig = fig.add_subplot(gs[1, 1])

    ax_flow.set_axis_off()
    ax_flow.set_xlim(0, 1)
    ax_flow.set_ylim(0, 1)
    steps = [
        ("Prior gene pool", "Curated epithelial\nTh2-mucus genes", "biologic input", 0.78, "#fee8c8"),
        ("Discovery", "GSE43696\n108 bronchial samples", "DE + stability selection", 0.61, "#e0ecf4"),
        ("TMS module", "DUOX1 BPIFB1 CEACAM6\nCST1 NOS2 IL13RA2", "6 upregulated genes", 0.44, "#fdd0a2"),
        ("Bulk validation", "6 independent cohorts\n1,310 non-discovery samples", "severity, T2 status, asthma", 0.27, "#d9f0d3"),
        ("Single-cell map", "GSE193816\n20,410 epithelial cells", "goblet/secretory localization", 0.10, "#e5d8f2"),
    ]
    x0, width, height = 0.18, 0.70, 0.115
    ax_flow.plot([0.10, 0.10], [0.10, 0.78], color="#737373", linewidth=1.2, zorder=0)
    for i, (title, body, gate, y, color) in enumerate(steps, start=1):
        ax_flow.scatter([0.10], [y], s=360, color=color, edgecolor="#525252", linewidth=1, zorder=3)
        ax_flow.text(0.10, y, str(i), ha="center", va="center", fontsize=9, fontweight="bold")
        box = FancyBboxPatch(
            (x0, y - height / 2),
            width,
            height,
            boxstyle="round,pad=0.015,rounding_size=0.018",
            facecolor=color,
            edgecolor="#525252",
            linewidth=0.9,
        )
        ax_flow.add_patch(box)
        ax_flow.text(x0 + 0.03, y + 0.027, title, ha="left", va="center", fontsize=9.5, fontweight="bold")
        ax_flow.text(x0 + 0.03, y - 0.010, body, ha="left", va="center", fontsize=8.2)
        ax_flow.text(x0 + width - 0.03, y - 0.035, gate, ha="right", va="center", fontsize=7, color="#525252")
    for (_, _, _, y1, _), (_, _, _, y2, _) in zip(steps[:-1], steps[1:]):
        ax_flow.add_patch(FancyArrowPatch((0.53, y1 - height / 2), (0.53, y2 + height / 2), arrowstyle="-|>", mutation_scale=11, color="#525252", linewidth=0.8))
    ax_flow.text(0.18, 0.975, "Analysis workflow", fontsize=12, fontweight="bold", ha="left", va="top")
    ax_flow.text(
        0.18,
        0.925,
        "Prior-constrained discovery, external validation, and single-cell mapping",
        fontsize=8.2,
        color="#525252",
        ha="left",
        va="top",
    )
    panel_label(ax_flow, "A")

    dataset_rows = pd.DataFrame(
        [
            ("GSE43696", "Discovery", 108, "Bronchial"),
            ("GSE63142", "Validation", 155, "Bronchial"),
            ("GSE76226*", "Sensitivity", 99, "Bronchial"),
            ("GSE67472", "T2 validation", 105, "Airway"),
            ("GSE4302", "Support", 118, "Airway"),
            ("GSE41861*", "Sensitivity", 138, "Nasal/bronchial"),
            ("GSE152004", "Large validation", 695, "Nasal"),
            ("GSE193816", "Single-cell", 20410, "Lower airway cells"),
        ],
        columns=["dataset", "role", "n", "sample_type"],
    )
    role_colors = {
        "Discovery": "#756bb1",
        "Validation": "#3182bd",
        "T2 validation": "#31a354",
        "Large validation": "#3182bd",
        "Support": "#9ecae1",
        "Sensitivity": "#bdbdbd",
        "Single-cell": "#fd8d3c",
    }
    dataset_rows = dataset_rows.sort_values("n")
    ax_ds.barh(dataset_rows["dataset"], dataset_rows["n"], color=[role_colors[r] for r in dataset_rows["role"]])
    ax_ds.set_xscale("log")
    ax_ds.set_xlabel("Samples or cells, log scale", labelpad=8)
    ax_ds.set_ylabel("")
    ax_ds.set_title("Dataset scale and role", fontsize=11, fontweight="bold", pad=8)
    for _, row in dataset_rows.iterrows():
        label = f"{row['n']:,} | {row['sample_type']}"
        ax_ds.text(row["n"] * 1.08, row["dataset"], label, va="center", fontsize=7)
    ax_ds.set_xlim(50, 60000)
    sns.despine(ax=ax_ds)
    panel_label(ax_ds, "B")

    freq = pd.read_csv(PROJECT_ROOT / "results/tables/signature_gene_selection_frequency.csv").copy()
    freq["is_final"] = freq["gene_symbol"].isin(SIGNATURE)
    freq = freq.head(14).sort_values("selection_frequency")
    colors = ["#de2d26" if x else "#bdbdbd" for x in freq["is_final"]]
    ax_sig.barh(freq["gene_symbol"], freq["selection_frequency"], color=colors)
    ax_sig.set_xlabel("Bootstrap selection frequency")
    ax_sig.set_ylabel("")
    ax_sig.set_title("Bootstrap stability selection", fontsize=11, fontweight="bold", pad=8)
    ax_sig.set_xlim(0, 1.05)
    sns.despine(ax=ax_sig)
    panel_label(ax_sig, "C")
    savefig("Figure1_workflow_and_signature")


def figure2_discovery() -> None:
    fig = plt.figure(figsize=(11, 7))
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.35, 1], height_ratios=[1, 1], wspace=0.35, hspace=0.45)
    ax_heat = fig.add_subplot(gs[:, 0])
    ax_box = fig.add_subplot(gs[0, 1])
    ax_gene = fig.add_subplot(gs[1, 1])

    expr = pd.read_csv(PROJECT_ROOT / "data_processed/expression/GSE43696_gene_expression.csv", index_col=0)
    expr.index = expr.index.str.upper()
    scores = pd.read_csv(PROJECT_ROOT / "results/tables/TMS_scores_all_bulk_cohorts.csv")
    meta = scores[scores["accession"] == "GSE43696"].copy()
    sample_order = meta.sort_values("TMS")["sample_id"].tolist()
    z = zscore_rows(expr.loc[SIGNATURE, sample_order])
    sns.heatmap(z, cmap="vlag", center=0, xticklabels=False, yticklabels=True, ax=ax_heat, cbar_kws={"label": "z-score"})
    ax_heat.set_title("Construction cohort GSE43696: final TMS genes ordered by TMS", fontsize=11, fontweight="bold")
    ax_heat.set_xlabel("Samples ordered by TMS")
    ax_heat.set_ylabel("")
    panel_label(ax_heat, "A")

    meta["group_label"] = meta["inferred_group"].map(GROUP_LABELS)
    order = ["Control", "Mild/mod.", "Severe"]
    add_boxplot(ax_box, meta, "group_label", "TMS", order, "Construction cohort TMS distribution")
    panel_label(ax_box, "B")

    sig = pd.read_csv(PROJECT_ROOT / "results/tables/final_TMS_signature_genes.csv").copy()
    sig = sig.sort_values("selection_frequency")
    ax_gene.barh(sig["gene_symbol"], sig["selection_frequency"], color="#de2d26")
    ax_gene.set_xlabel("Selection frequency")
    ax_gene.set_xlim(0, 1.05)
    ax_gene.set_title("Final 6-gene TMS module", fontsize=11, fontweight="bold")
    for _, row in sig.iterrows():
        ax_gene.text(row["selection_frequency"] + 0.02, row["gene_symbol"], f"logFC={row['log2FC']:.2f}", va="center", fontsize=7)
    sns.despine(ax=ax_gene)
    panel_label(ax_gene, "C")
    savefig("Figure2_discovery_TMS")


def figure3_external_validation() -> None:
    scores = pd.read_csv(PROJECT_ROOT / "results/tables/TMS_scores_all_bulk_cohorts.csv")
    tests = pd.read_csv(PROJECT_ROOT / "results/tables/TMS_validation_group_tests.csv")
    fig = plt.figure(figsize=(11, 8))
    gs = GridSpec(3, 3, figure=fig, height_ratios=[1, 1, 0.9], wspace=0.38, hspace=0.62)
    comparisons = [
        ("GSE63142", "severe_asthma_vs_mild_moderate_asthma", ["Control", "Mild/mod.", "Severe"], "Bronchial validation"),
        ("GSE67472", "type2_high_vs_type2_low", ["Control", "T2-low", "T2-high"], "Type-2 validation"),
        ("GSE152004", "asthma_unspecified_vs_control", ["Control", "Asthma"], "Large nasal RNA-seq"),
        ("GSE4302", "asthma_unspecified_vs_control", ["Control", "Asthma"], "Airway support"),
        ("GSE41861", "severe_asthma_vs_mild_moderate_asthma", ["Control", "Mild/mod.", "Severe"], "Upper/lower airway*"),
        ("GSE76226", "severe_asthma_vs_mild_moderate_asthma", ["Mild/mod.", "Severe"], "U-BIOPRED severity*"),
    ]
    primary_contrasts = {ds: contrast for ds, contrast, _, _ in comparisons}
    for i, (ds, contrast, order, title) in enumerate(comparisons):
        ax = fig.add_subplot(gs[i // 3, i % 3])
        sub = scores[scores["accession"] == ds].copy()
        sub["group_label"] = sub["inferred_group"].map(GROUP_LABELS)
        sub = sub[sub["group_label"].isin(order)]
        primary = tests[(tests["accession"] == ds) & (tests["comparison"] == contrast)].iloc[0]
        title = f"{title}\n{p_label(primary['p_value'])}; {int(primary['n_signature_genes_available'])}/6 genes"
        add_boxplot(ax, sub, "group_label", "TMS", order, title)
        if i == 0:
            panel_label(ax, "A")

    ax_forest = fig.add_subplot(gs[2, :2])
    primary = tests[
        tests.apply(lambda row: primary_contrasts.get(row["accession"]) == row["comparison"], axis=1)
    ].copy()
    primary["label"] = primary["accession"] + " (" + primary["n_signature_genes_available"].astype(str) + "/6)"
    primary = primary.sort_values("delta_median")
    colors = ["#bdbdbd" if x != "complete" else "#3182bd" for x in primary["signature_completeness_flag"]]
    ax_forest.barh(primary["label"], primary["delta_median"], color=colors)
    ax_forest.axvline(0, color="black", linewidth=0.8)
    ax_forest.set_xlabel("Median TMS difference in primary validation contrast")
    ax_forest.set_title("External validation effect-size summary", fontsize=11, fontweight="bold")
    sns.despine(ax=ax_forest)
    panel_label(ax_forest, "B")

    ax_bubble = fig.add_subplot(gs[2, 2])
    bubble = primary.copy()
    bubble["minus_log10_p"] = -np.log10(bubble["p_value"].clip(lower=1e-300))
    bubble["complete"] = bubble["signature_completeness_flag"].eq("complete")
    sns.scatterplot(
        data=bubble,
        x="delta_median",
        y="minus_log10_p",
        hue="complete",
        size="n_signature_genes_available",
        palette={True: "#3182bd", False: "#bdbdbd"},
        sizes=(70, 180),
        legend=False,
        ax=ax_bubble,
        edgecolor="black",
        linewidth=0.4,
    )
    for _, row in bubble.iterrows():
        ax_bubble.text(row["delta_median"] + 0.01, row["minus_log10_p"], row["accession"], fontsize=6.5, va="center")
    ax_bubble.axhline(-np.log10(0.05), color="#737373", linestyle="--", linewidth=0.8)
    ax_bubble.set_xlabel("Median TMS difference")
    ax_bubble.set_ylabel("-log10 p")
    ax_bubble.set_title("Effect size and statistical evidence", fontsize=11, fontweight="bold")
    sns.despine(ax=ax_bubble)
    panel_label(ax_bubble, "C")
    savefig("Figure3_external_validation")


def get_single_cell_scores() -> tuple[ad.AnnData, pd.DataFrame, pd.DataFrame]:
    adata = ad.read_h5ad(PROJECT_ROOT / "data_processed/single_cell/GSE193816_AEC_data.h5ad")
    var_names = pd.Index([str(x).upper() for x in adata.var_names])
    idx = [var_names.get_loc(g) for g in SIGNATURE if g in set(var_names)]
    genes = [g for g in SIGNATURE if g in set(var_names)]
    X = adata[:, idx].X
    if sparse.issparse(X):
        X = X.toarray()
    expr = pd.DataFrame(X, index=adata.obs_names, columns=genes)
    z = (expr - expr.mean(axis=0)) / expr.std(axis=0).replace(0, np.nan)
    obs = adata.obs.copy()
    obs["TMS"] = z.mean(axis=1)
    obs["UMAP1"] = adata.obsm["X_umap"][:, 0]
    obs["UMAP2"] = adata.obsm["X_umap"][:, 1]
    return adata, obs, expr


def figure4_single_cell() -> None:
    adata, obs, expr = get_single_cell_scores()
    fig = plt.figure(figsize=(12, 9))
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1, 1.15], height_ratios=[1, 1], wspace=0.32, hspace=0.36)
    ax_type = fig.add_subplot(gs[0, 0])
    ax_tms = fig.add_subplot(gs[0, 1])
    ax_violin = fig.add_subplot(gs[1, 0])
    ax_dot = fig.add_subplot(gs[1, 1])

    cell_order = obs.groupby("annotation", observed=True)["TMS"].median().sort_values(ascending=False).index.tolist()
    pal = dict(zip(cell_order, sns.color_palette("tab20", n_colors=len(cell_order))))
    sns.scatterplot(data=obs, x="UMAP1", y="UMAP2", hue="annotation", s=2, linewidth=0, alpha=0.75, ax=ax_type, palette=pal)
    ax_type.set_title("Epithelial cell annotations", fontsize=11, fontweight="bold")
    ax_type.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=6, frameon=False, markerscale=3)
    ax_type.set_xlabel("UMAP1")
    ax_type.set_ylabel("UMAP2")
    panel_label(ax_type, "A")

    vmin, vmax = np.nanpercentile(obs["TMS"], [1, 99])
    sc = ax_tms.scatter(obs["UMAP1"], obs["UMAP2"], c=obs["TMS"], s=2, cmap="viridis", linewidths=0, alpha=0.8, vmin=vmin, vmax=vmax)
    ax_tms.set_title("Single-cell TMS projection", fontsize=11, fontweight="bold")
    ax_tms.set_xlabel("UMAP1")
    ax_tms.set_ylabel("UMAP2")
    cb = fig.colorbar(sc, ax=ax_tms, fraction=0.046, pad=0.04)
    cb.set_label("TMS, clipped at 1st/99th percentiles")
    panel_label(ax_tms, "B")

    top_cells = cell_order[:8]
    sub = obs[obs["annotation"].isin(top_cells)].copy()
    sns.violinplot(
        data=sub,
        x="TMS",
        y="annotation",
        order=top_cells,
        ax=ax_violin,
        palette=pal,
        hue="annotation",
        hue_order=top_cells,
        legend=False,
        cut=0,
        linewidth=0.5,
    )
    ax_violin.set_title("TMS enrichment across epithelial cell states", fontsize=11, fontweight="bold")
    ax_violin.set_ylabel("")
    ax_violin.set_xlim(vmin, vmax)
    panel_label(ax_violin, "C")

    dot_rows = []
    for ct in top_cells:
        mask = obs["annotation"] == ct
        for gene in SIGNATURE:
            vals = expr.loc[mask, gene]
            dot_rows.append(
                {
                    "celltype": ct,
                    "gene": gene,
                    "mean_expression": vals.mean(),
                    "fraction_detected": (vals > 0).mean(),
                }
            )
    dot = pd.DataFrame(dot_rows)
    dot["mean_z"] = dot.groupby("gene")["mean_expression"].transform(lambda s: (s - s.mean()) / (s.std() if s.std() else 1))
    sns.scatterplot(
        data=dot,
        x="gene",
        y="celltype",
        size="fraction_detected",
        hue="mean_z",
        palette="vlag",
        sizes=(20, 180),
        ax=ax_dot,
        edgecolor="black",
        linewidth=0.25,
    )
    ax_dot.set_title("Signature gene expression by cell type", fontsize=11, fontweight="bold")
    ax_dot.set_xlabel("")
    ax_dot.set_ylabel("")
    ax_dot.tick_params(axis="x", rotation=35)
    ax_dot.legend(bbox_to_anchor=(1.03, 1), loc="upper left", fontsize=6, frameon=False)
    panel_label(ax_dot, "D")
    savefig("Figure4_single_cell_localization")


def figure5_mechanism_and_classical() -> None:
    fig = plt.figure(figsize=(11, 7))
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.1, 1], height_ratios=[1, 1], wspace=0.36, hspace=0.42)
    ax_enrich = fig.add_subplot(gs[:, 0])
    ax_corr = fig.add_subplot(gs[0, 1])
    ax_overlap = fig.add_subplot(gs[1, 1])

    enrich = pd.read_csv(PROJECT_ROOT / "results/enrichment/GSE43696_high_TMS_local_pathway_enrichment_non_circular.csv")
    enrich["display"] = enrich["gene_set"].str.replace("_", " ", regex=False)
    enrich["minus_log10_fdr"] = -np.log10(enrich["hypergeom_adj_p_value"].clip(lower=1e-300))
    enrich = enrich.sort_values("minus_log10_fdr")
    ax_enrich.barh(enrich["display"], enrich["minus_log10_fdr"], color="#fdae6b")
    ax_enrich.set_xlabel("-log10 enrichment FDR")
    ax_enrich.set_ylabel("")
    ax_enrich.set_title("Non-circular enrichment after removing TMS genes", fontsize=11, fontweight="bold")
    sns.despine(ax=ax_enrich)
    panel_label(ax_enrich, "A")

    tms = pd.read_csv(PROJECT_ROOT / "results/tables/TMS_scores_all_bulk_cohorts.csv")
    classical = pd.read_csv(PROJECT_ROOT / "results/tables/classical_type2_scores_all_cohorts.csv")
    df = tms.merge(classical, on=["accession", "sample_id"])
    sub = df[df["accession"].isin(["GSE63142", "GSE67472", "GSE152004"])].copy()
    sns.scatterplot(data=sub, x="classical_type2_score", y="TMS", hue="accession", s=12, alpha=0.55, ax=ax_corr)
    rho, p = stats.spearmanr(sub["classical_type2_score"], sub["TMS"], nan_policy="omit")
    ax_corr.set_title(f"TMS tracks classical type-2 score\nSpearman rho={rho:.2f}, {p_label(p)}", fontsize=10, fontweight="bold")
    ax_corr.set_xlabel("POSTN/CLCA1/SERPINB2 score")
    ax_corr.set_ylabel("TMS")
    ax_corr.legend(fontsize=7, frameon=False)
    sns.despine(ax=ax_corr)
    panel_label(ax_corr, "B")

    strict = pd.read_csv(PROJECT_ROOT / "results/tables/strict_stability_TMS_primary_tests.csv")
    strict = strict[strict["accession"] != "GSE43696"].copy()
    strict["label"] = strict["accession"] + " (" + strict["n_strict_genes_available"].astype(str) + "/3)"
    strict = strict.sort_values("delta_median")
    colors = ["#3182bd" if x == 1.0 else "#bdbdbd" for x in strict["strict_signature_completeness"]]
    ax_overlap.barh(strict["label"], strict["delta_median"], color=colors)
    ax_overlap.axvline(0, color="black", linewidth=0.8)
    x_min = min(-0.12, strict["delta_median"].min() - 0.08)
    x_max = max(0.62, strict["delta_median"].max() + 0.12)
    ax_overlap.set_xlim(x_min, x_max)
    for _, row in strict.iterrows():
        x = row["delta_median"]
        text_x = x + 0.02 if x >= 0 else 0.02
        ax_overlap.text(text_x, row["label"], p_label(row["p_value"]), va="center", ha="left", fontsize=6.5)
    ax_overlap.set_title("Strict >=70% stability sensitivity", fontsize=10, fontweight="bold")
    ax_overlap.set_xlabel("Median strict-TMS difference")
    ax_overlap.set_ylabel("")
    sns.despine(ax=ax_overlap)
    panel_label(ax_overlap, "C")
    savefig("Figure5_mechanism_and_classical")


def main() -> None:
    ensure_dirs()
    figure1_overview()
    figure2_discovery()
    figure3_external_validation()
    figure4_single_cell()
    figure5_mechanism_and_classical()
    generated = sorted(p.name for p in FIG_DIR.glob("Figure*.pdf")) + sorted(p.name for p in FIG_DIR.glob("Figure*.png"))
    pd.DataFrame({"figure_file": generated}).to_csv(PROJECT_ROOT / "results/qc/submission_figures.csv", index=False)
    panel_audit = [
        ("Figure1_workflow_and_signature", "A", "graphical workflow schematic", False),
        ("Figure1_workflow_and_signature", "B", "dataset sample/cell count bar plot", False),
        ("Figure1_workflow_and_signature", "C", "bootstrap selection frequency bar plot", False),
        ("Figure2_discovery_TMS", "A", "signature-gene expression heatmap", False),
        ("Figure2_discovery_TMS", "B", "discovery cohort TMS box/strip plot", False),
        ("Figure2_discovery_TMS", "C", "final-gene selection frequency bar plot", False),
        ("Figure3_external_validation", "A", "external validation TMS box/strip plots", False),
        ("Figure3_external_validation", "B", "validation effect-size bar plot", False),
        ("Figure3_external_validation", "C", "effect-size by statistical-evidence bubble plot", False),
        ("Figure4_single_cell_localization", "A", "cell-type UMAP", False),
        ("Figure4_single_cell_localization", "B", "TMS UMAP", False),
        ("Figure4_single_cell_localization", "C", "cell-type TMS violin plot", False),
        ("Figure4_single_cell_localization", "D", "signature-gene dot plot", False),
        ("Figure5_mechanism_and_classical", "A", "non-circular pathway enrichment bar plot", False),
        ("Figure5_mechanism_and_classical", "B", "TMS versus classical type-2 score scatter plot", False),
        ("Figure5_mechanism_and_classical", "C", "strict-stability sensitivity bar plot", False),
    ]
    pd.DataFrame(panel_audit, columns=["figure", "panel", "panel_type", "text_only"]).to_csv(
        PROJECT_ROOT / "results/qc/submission_figure_panel_audit.csv", index=False
    )
    print("\n".join(generated))


if __name__ == "__main__":
    main()
