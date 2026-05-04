from __future__ import annotations

import pandas as pd

from common import (
    PROJECT_ROOT,
    core_bulk_accessions,
    ensure_dirs,
    load_config,
    single_cell_accessions,
    write_package_versions,
    write_session_info,
)


def main() -> None:
    ensure_dirs()
    config = load_config()

    bulk = pd.DataFrame.from_dict(config["core_bulk_datasets"], orient="index")
    bulk.insert(0, "accession", bulk.index)
    bulk.to_csv(PROJECT_ROOT / "results/qc/core_bulk_dataset_plan.csv", index=False)

    single = pd.DataFrame.from_dict(config["single_cell_datasets"], orient="index")
    single.insert(0, "accession", single.index)
    single.to_csv(PROJECT_ROOT / "results/qc/single_cell_dataset_plan.csv", index=False)

    excluded = pd.DataFrame.from_dict(config["excluded_datasets"], orient="index")
    excluded.insert(0, "accession", excluded.index)
    excluded.to_csv(PROJECT_ROOT / "results/qc/excluded_dataset_log.csv", index=False)

    write_package_versions(PROJECT_ROOT / "results/qc/package_versions.csv")
    write_session_info(PROJECT_ROOT / "results/qc/session_info_initial.json")

    print("Project:", config["project"]["name"])
    print("Bulk datasets:", ", ".join(core_bulk_accessions()))
    print("Single-cell datasets:", ", ".join(single_cell_accessions()))
    print("Outputs written to results/qc/")


if __name__ == "__main__":
    main()
