from __future__ import annotations

import argparse
import re
from pathlib import Path

import GEOparse
import pandas as pd

from common import PROJECT_ROOT, all_core_accessions, ensure_dirs


def update_summary(path: Path, rows: list[dict], key: str = "accession") -> None:
    new = pd.DataFrame(rows)
    if path.exists():
        old = pd.read_csv(path)
        old = old[~old[key].astype(str).isin(new[key].astype(str))]
        new = pd.concat([old, new], ignore_index=True)
    new.sort_values(key).to_csv(path, index=False)


def find_soft(accession: str) -> Path:
    folder = PROJECT_ROOT / "data_raw" / "geo" / accession
    matches = sorted(folder.glob("*family.soft.gz")) + sorted(folder.glob("*.soft.gz"))
    if not matches:
        raise FileNotFoundError(f"No SOFT file found for {accession} in {folder}")
    return matches[0]


def flatten(value) -> str:
    if value is None:
        return ""
    if isinstance(value, list):
        return "; ".join(str(x) for x in value)
    return str(value)


def infer_group(text: str) -> str:
    s = text.lower()
    if re.search(r"th2[\s_-]*high|t2[\s_-]*high", s):
        return "type2_high"
    if re.search(r"th2[\s_-]*low|t2[\s_-]*low", s):
        return "type2_low"
    if re.search(r"\bnot\s*sa\b|\bnot-sa\b|\bmma\b|mild|moderate|mild-moderate", s):
        return "mild_moderate_asthma"
    if re.search(r"\bsa\b|severe asth|severe", s):
        return "severe_asthma"
    if re.search(r"normal control|\bnc\b|healthy|control", s):
        return "control"
    if "asthma" in s or "asthmatic" in s:
        return "asthma_unspecified"
    return "unknown"


def parse_characteristics(characteristics: str) -> dict[str, str]:
    fields = {}
    for part in characteristics.split(";"):
        if ":" not in part:
            continue
        key, value = part.split(":", 1)
        key = key.strip().lower()
        value = value.strip()
        if key:
            fields[key] = value
    return fields


def infer_structured_group(title: str, source: str, characteristics: str) -> str:
    fields = parse_characteristics(characteristics)
    individual = fields.get("individual", "").lower()
    diagnosis = fields.get("diagnosis", "").lower()
    phenotype_match = re.search(r"phenotype .*?:\s*(AA|ANA)\b", characteristics, flags=re.I)
    phenotype = phenotype_match.group(1).upper() if phenotype_match else ""

    if individual == "control":
        return "control"
    if individual == "not severe asthmatic":
        return "mild_moderate_asthma"
    if individual == "severe asthmatic":
        return "severe_asthma"

    if diagnosis == "moderate_asthma":
        return "mild_moderate_asthma"
    if diagnosis == "severe_asthma":
        return "severe_asthma"

    if phenotype == "AA":
        return "allergic_asthma"
    if phenotype == "ANA":
        return "allergic_non_asthmatic_control"

    return infer_group(" ; ".join([title, source, characteristics]))


def infer_challenge_state(characteristics: str) -> str:
    sample_match = re.search(r"sample .*?:\s*(Ag|Dil|Pre)\b", characteristics, flags=re.I)
    sample = sample_match.group(1).lower() if sample_match else ""
    if sample == "ag":
        return "allergen_challenge"
    if sample == "dil":
        return "diluent_control"
    if sample == "pre":
        return "baseline"
    return "unknown"


def infer_type2_label(text: str) -> str:
    s = text.lower()
    if re.search(r"th2[\s_-]*high|t2[\s_-]*high", s):
        return "type2_high"
    if re.search(r"th2[\s_-]*low|t2[\s_-]*low", s):
        return "type2_low"
    return "unknown"


def metadata_for_gse(accession: str) -> pd.DataFrame:
    gse = GEOparse.get_GEO(filepath=str(find_soft(accession)))
    rows = []
    for gsm_id, gsm in gse.gsms.items():
        md = {k: flatten(v) for k, v in gsm.metadata.items()}
        characteristics = flatten(gsm.metadata.get("characteristics_ch1", []))
        all_text = " ; ".join(md.values())
        row = {
            "accession": accession,
            "sample_id": gsm_id,
            "title": flatten(gsm.metadata.get("title", [])),
            "source_name_ch1": flatten(gsm.metadata.get("source_name_ch1", [])),
            "characteristics_ch1": characteristics,
            "inferred_group": infer_structured_group(
                flatten(gsm.metadata.get("title", [])),
                flatten(gsm.metadata.get("source_name_ch1", [])),
                characteristics,
            ),
            "inferred_type2_label": infer_type2_label(all_text),
            "inferred_challenge_state": infer_challenge_state(characteristics),
            "raw_metadata_text": all_text,
        }
        row.update({f"geo_{k}": v for k, v in md.items()})
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="*", default=all_core_accessions())
    args = parser.parse_args()

    ensure_dirs()
    summaries = []
    for accession in args.datasets:
        print(f"Extracting metadata for {accession}")
        df = metadata_for_gse(accession)
        df.to_csv(PROJECT_ROOT / f"data_processed/metadata/{accession}_metadata.csv", index=False)
        counts = df["inferred_group"].value_counts(dropna=False).to_dict()
        summaries.append(
            {
                "accession": accession,
                "n_samples": len(df),
                "n_inferred_groups": df["inferred_group"].nunique(),
                "group_counts": counts,
                "n_type2_labeled": int((df["inferred_type2_label"] != "unknown").sum()),
            }
        )

    update_summary(PROJECT_ROOT / "results/qc/metadata_completeness_table.csv", summaries)
    print("Wrote metadata files and completeness table")


if __name__ == "__main__":
    main()
