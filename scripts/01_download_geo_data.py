from __future__ import annotations

import argparse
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


def download_gse(accession: str) -> dict:
    dest = PROJECT_ROOT / "data_raw" / "geo" / accession
    dest.mkdir(parents=True, exist_ok=True)
    gse = GEOparse.get_GEO(geo=accession, destdir=str(dest), annotate_gpl=False)
    return {
        "accession": accession,
        "n_samples": len(gse.gsms),
        "platforms": ";".join(gse.gpls.keys()),
        "title": "; ".join(gse.metadata.get("title", [])),
        "status": "; ".join(gse.metadata.get("status", [])),
        "path": str(dest),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="*", default=all_core_accessions())
    args = parser.parse_args()

    ensure_dirs()
    rows = []
    for accession in args.datasets:
        print(f"Downloading {accession}")
        rows.append(download_gse(accession))

    out = PROJECT_ROOT / "results/qc/geo_download_summary.csv"
    update_summary(out, rows)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
