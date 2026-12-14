"""Recheck the 1213 eye-file correction from the files themselves.

The correction record (verification.json, CSV_SHA256_plan.csv) was written when 25 first-round
C1-WWR75 CSVs, byte copies of the same participants' C0-WWR75 files, were replaced by a new
aSee export. This script hashes the backup and the current data folder again and checks:
every plan row's old hash is the backup file, its new hash is the current file, replaced rows
changed and all others did not, the 684 current CSVs are distinct, and the non-CSV files
(scene images, AOI JSON) are unchanged. It then compares its counts with verification.json.

Usage: python verify_correction.py <outdir>   (paths from $SUPP1213_CONFIG; needs "backup_dir"
and "eye_data_dir" besides the common keys)
"""
import hashlib
import json
import os
import sys
from pathlib import Path

import pandas as pd

CONFIG = json.loads(Path(os.environ["SUPP1213_CONFIG"]).read_text(encoding="utf-8"))
CORRECTION = Path(CONFIG["correction_dir"])
BACKUP, TARGET = Path(CONFIG["backup_dir"]), Path(CONFIG["eye_data_dir"])
RUN = Path(CONFIG["run_local"])


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main(outdir: Path) -> None:
    outdir.mkdir(parents=True, exist_ok=False)
    plan = pd.read_csv(CORRECTION / "CSV_SHA256_plan.csv", encoding="utf-8-sig")
    recorded = json.loads((CORRECTION / "verification.json").read_text(encoding="utf-8"))
    mapping = pd.read_excel(json.loads((RUN / "eye.json").read_text(encoding="utf-8"))["trial_order_mapping"])
    codes = pd.read_csv(CONFIG["code_map"], encoding="utf-8-sig").set_index("OriginalCode")["PackageCode"]
    mapping["code"] = mapping["Participant"].astype(str).map(codes)
    rows = plan.merge(mapping[["code", "GlobalTrialOrder", "CSVFile"]],
                      left_on=["code", "trial"], right_on=["code", "GlobalTrialOrder"], how="left", validate="one_to_one")
    assert rows["CSVFile"].notna().all(), "plan rows without a mapped file"
    replace = rows["replace"].astype(str).str.lower().eq("true")
    current, backup = [], []
    for path in rows["CSVFile"].map(Path):
        current.append(sha(path))
        backup.append(sha(BACKUP / path.relative_to(TARGET)))
    rows["current_sha256"], rows["backup_sha256"] = current, backup
    others = sorted(p for p in TARGET.rglob("*") if p.is_file() and p.suffix.lower() != ".csv")
    backup_others = sorted(p for p in BACKUP.rglob("*") if p.is_file() and p.suffix.lower() != ".csv")
    unchanged_other = [p for p in others if (BACKUP / p.relative_to(TARGET)).is_file()
                       and sha(p) == sha(BACKUP / p.relative_to(TARGET))]
    current_csv = sorted(p for p in TARGET.rglob("*") if p.is_file() and p.suffix.lower() == ".csv")
    backup_files = sum(1 for p in BACKUP.rglob("*") if p.is_file())
    checks = {
        "plan_old_equals_backup": bool((rows["old"] == rows["backup_sha256"]).all()),
        "plan_new_equals_current": bool((rows["new"] == rows["current_sha256"]).all()),
        "replaced_rows_changed": bool((rows.loc[replace, "old"] != rows.loc[replace, "new"]).all()),
        "other_rows_unchanged": bool((rows.loc[~replace, "old"] == rows.loc[~replace, "new"]).all()),
        "csv_count": int(len(rows)),
        "replaced_1_C1W75": int((replace & rows["scene"].eq("1-C1W75")).sum()),
        "replaced_total": int(replace.sum()),
        "unchanged_csv": int((~replace).sum()),
        "distinct_csv_sha256": int(rows["current_sha256"].nunique()),
        "duplicate_groups": int((rows["current_sha256"].value_counts() > 1).sum()),
        "non_csv_files": len(others),
        "non_csv_unchanged": len(unchanged_other),
        "backup_files": backup_files,
        # Booleans below are the pass conditions; counts above are reported for the record.
        "plan_covers_every_current_csv": len(current_csv) == len(rows)
                                         and {p.resolve() for p in current_csv} == {Path(p).resolve() for p in rows["CSVFile"]},
        "non_csv_all_unchanged": len(unchanged_other) == len(others),
        "non_csv_same_set_as_backup": [p.relative_to(TARGET) for p in others] == [p.relative_to(BACKUP) for p in backup_others],
        "csv_all_distinct": int(rows["current_sha256"].nunique()) == len(rows),
    }
    recorded_as = {"files": len(rows) + len(others), "backup_verified": backup_files}
    keys = ("csv_count", "replaced_1_C1W75", "unchanged_csv", "distinct_csv_sha256", "duplicate_groups",
            "files", "backup_verified")
    compared = {key: (recorded[key], checks.get(key, recorded_as.get(key))) for key in keys if key in recorded}
    checks["verification_json_keys_compared"] = sorted(compared)
    checks["agrees_with_verification_json"] = all(a == b for a, b in compared.values())
    (outdir / "correction_recheck.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
    print(json.dumps(checks, indent=2))
    failed = [k for k, v in checks.items() if v is False]
    if failed:
        raise SystemExit("correction recheck failed: " + ", ".join(failed))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
