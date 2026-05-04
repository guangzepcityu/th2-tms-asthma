from __future__ import annotations

import pandas as pd

from common import PROJECT_ROOT, ensure_dirs


# eligible_for_signature=False genes are retained for interpretation/QC but cannot be
# selected into the final TMS signature.
GENE_ROWS = [
    ("POSTN", "classical_type2", "Woodruff epithelial type-2 signature", True),
    ("CLCA1", "classical_type2;mucus_secretion", "Woodruff signature and mucus biology", True),
    ("SERPINB2", "classical_type2", "Woodruff epithelial type-2 signature", True),
    ("ALOX15", "type2_epithelial_response", "IL-13-responsive epithelial gene", True),
    ("DPP4", "type2_epithelial_response", "Type-2-high asthma epithelial biology", True),
    ("CDHR3", "epithelial_remodeling", "Asthma-associated epithelial biology", True),
    ("CST1", "type2_mucus_epithelial_response", "Type-2/mucus-associated cystatin", True),
    ("CST2", "type2_mucus_epithelial_response", "Type-2/mucus-associated cystatin", True),
    ("CST4", "type2_mucus_epithelial_response", "Type-2/mucus-associated cystatin", True),
    ("IL4R", "type2_signaling", "IL-4/IL-13 receptor pathway", True),
    ("IL13RA1", "type2_signaling", "IL-13 receptor pathway", True),
    ("IL13RA2", "type2_signaling", "IL-13 receptor pathway", True),
    ("STAT6", "type2_signaling", "IL-4/IL-13 transcriptional signaling", True),
    ("CCL26", "type2_epithelial_chemokine", "Eotaxin-3/type-2 airway inflammation", True),
    ("CCL17", "immune_chemokine_context", "Th2-associated chemokine; interpretive only", False),
    ("CCL22", "immune_chemokine_context", "Th2-associated chemokine; interpretive only", False),
    ("MUC5AC", "mucin", "Goblet-cell mucin", True),
    ("MUC5B", "mucin", "Airway mucin", True),
    ("MUC2", "mucin", "Secretory mucin", True),
    ("MUC1", "epithelial_mucin_barrier", "Airway epithelial mucin/barrier biology", True),
    ("MUC4", "epithelial_mucin_barrier", "Airway epithelial mucin/barrier biology", True),
    ("SPDEF", "goblet_differentiation", "Goblet-cell differentiation regulator", True),
    ("FOXA3", "goblet_differentiation", "Goblet-cell differentiation regulator", True),
    ("AGR2", "mucin_folding_secretory", "Mucin folding and goblet-cell biology", True),
    ("TFF2", "mucus_secretory", "Secretory/goblet-associated factor", True),
    ("TFF3", "mucus_secretory", "Secretory/goblet-associated factor", True),
    ("FCGBP", "mucus_barrier", "Mucus barrier and secretory epithelial biology", True),
    ("BPIFB1", "secretory_epithelial", "Airway secretory epithelial biology", True),
    ("BPIFA1", "secretory_epithelial", "Airway secretory epithelial biology", True),
    ("CEACAM5", "epithelial_secretory_remodeling", "Airway epithelial remodeling/secretory biology", True),
    ("CEACAM6", "epithelial_secretory_remodeling", "Airway epithelial remodeling/secretory biology", True),
    ("DUOX1", "epithelial_type2_barrier", "IL-13-associated epithelial redox/barrier biology", True),
    ("DUOX2", "epithelial_type2_barrier", "Epithelial redox/barrier biology", True),
    ("PIGR", "epithelial_barrier_immunity", "Mucosal epithelial immune transport", True),
    ("LTF", "epithelial_secretory_immunity", "Secretory epithelial innate defense", True),
    ("LCN2", "epithelial_inflammation", "Inflammatory epithelial response", True),
    ("NOS2", "type2_airway_inflammation", "FeNO-related epithelial inflammatory biology", True),
    ("POSTN", "type2_remodeling", "Type-2 extracellular matrix remodeling", True),
    ("COL17A1", "epithelial_remodeling", "Epithelial remodeling/barrier biology", True),
    ("KRT5", "basal_epithelial_marker", "Airway basal cell marker; interpretive only", False),
    ("KRT14", "basal_epithelial_marker", "Airway basal cell marker; interpretive only", False),
    ("TP63", "basal_epithelial_marker", "Airway basal cell regulator; interpretive only", False),
    ("FOXJ1", "ciliated_epithelial_marker", "Ciliated cell regulator; interpretive only", False),
    ("PIFO", "ciliated_epithelial_marker", "Ciliated cell marker; interpretive only", False),
    ("SCGB1A1", "club_secretory_marker", "Club cell marker; interpretive only", False),
    ("SCGB3A1", "club_secretory_marker", "Secretory epithelial marker; interpretive only", False),
    ("EPCAM", "pan_epithelial_marker", "Pan-epithelial marker; interpretive only", False),
    ("KRT8", "pan_epithelial_marker", "Epithelial marker; interpretive only", False),
    ("KRT18", "pan_epithelial_marker", "Epithelial marker; interpretive only", False),
    ("ERLEC1", "er_secretory_context", "ER protein handling; interpretive only", False),
    ("XBP1", "er_secretory_context", "Secretory-cell ER stress pathway; interpretive only", False),
    ("PDIA3", "er_secretory_context", "Protein folding; interpretive only", False),
]


def main() -> None:
    ensure_dirs()
    df = pd.DataFrame(
        GENE_ROWS,
        columns=["gene_symbol", "category", "source", "eligible_for_signature"],
    )
    df["gene_symbol"] = df["gene_symbol"].str.upper()
    df["evidence_type"] = "seed_curated"
    df["notes"] = "Initial seed list; expand by formal literature/pathway curation before final manuscript submission"
    df = df.drop_duplicates("gene_symbol").sort_values(["eligible_for_signature", "gene_symbol"], ascending=[False, True])
    out = PROJECT_ROOT / "data_processed/annotations/th2_mucus_prior_gene_pool.csv"
    df.to_csv(out, index=False)
    df.to_excel(PROJECT_ROOT / "results/tables/table_prior_gene_pool_by_category.xlsx", index=False)
    print(f"Wrote {out} with {len(df)} genes; eligible={int(df['eligible_for_signature'].sum())}")


if __name__ == "__main__":
    main()
