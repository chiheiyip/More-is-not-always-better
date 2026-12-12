"""Checks shared by the two reviewer refit stages."""
from pathlib import Path

import numpy as np
import pandas as pd

from paper_analysis.teacher.state import StageBlockedError


def compare_coefficients(refit: pd.DataFrame, sealed: pd.DataFrame, tolerance: float,
                         label: str, expected=()) -> pd.DataFrame:
    """Compare both directions. A missing, duplicated or nonfinite term cannot pass."""
    if not np.isfinite(tolerance) or tolerance < 0:
        raise StageBlockedError("refit_tolerance must be finite and non-negative")
    keys = ["outcome", "term"]
    columns = [*keys, "estimate"]
    for name, frame in (("refit", refit), ("sealed", sealed)):
        if not set(columns).issubset(frame) or frame[keys].isna().any().any():
            raise StageBlockedError(f"{label}: invalid {name} coefficient table")
    # Pair duplicates by occurrence to avoid a Cartesian product in the audit.
    def indexed(frame):
        return frame[columns].assign(occurrence=frame.groupby(keys).cumcount())

    rows = indexed(refit).merge(indexed(sealed), on=keys + ["occurrence"], how="outer",
                                suffixes=("_refit", "_sealed"), indicator=True)
    a = pd.to_numeric(rows["estimate_refit"], errors="coerce")
    b = pd.to_numeric(rows["estimate_sealed"], errors="coerce")
    rows["abs_difference"] = (a - b).abs()
    rows["status"] = np.select(
        [rows.duplicated(keys, keep=False), rows["_merge"].eq("left_only"),
         rows["_merge"].eq("right_only"), ~np.isfinite(a) | ~np.isfinite(b),
         rows["abs_difference"].le(tolerance)],
        ["duplicate_term", "missing_in_sealed", "missing_in_refit", "nonfinite", "reproduced"],
        default="NOT_REPRODUCED")
    missing = sorted(set(expected) - set(rows["outcome"]))
    if missing or rows.empty:
        rows = pd.concat([rows, pd.DataFrame({"outcome": missing or ["*"], "status": "missing_both"})],
                         ignore_index=True)
    return rows.drop(columns=["_merge", "occurrence"]).assign(check=label)


def require_reproduction(checks: pd.DataFrame, outdir: Path, tables: list[str]) -> None:
    failed = checks.loc[checks["status"].ne("reproduced")]
    if not checks.empty and failed.empty:
        return
    for name in tables:
        path = outdir / name
        if path.is_file():
            path.rename(outdir / f"WITHHELD_{name}")
    raise StageBlockedError("Refitted models do not reproduce the sealed coefficients. "
                            f"Contrasts withheld: {failed['status'].value_counts().to_dict()}")
