"""Checks shared by the two reviewer refit stages."""
from pathlib import Path

import numpy as np
import pandas as pd

from paper_analysis.teacher.state import StageBlockedError

# A sealed fit that failed and whose refit also produced no coefficients is a
# reproduced result: neither run reports estimates for that outcome.
PASSING = {"reproduced", "fit_failed_in_both"}


def _failed_fits(frame: pd.DataFrame) -> pd.DataFrame:
    """Rows recording a failed fit: a non-fit status or an outcome without a term."""
    failed = frame["term"].isna()
    if "status" in frame:
        failed |= frame["status"].notna() & frame["status"].astype(str).ne("fit")
    return frame.loc[failed]


def compare_coefficients(refit: pd.DataFrame, sealed: pd.DataFrame, tolerance: float,
                         label: str, expected=()) -> pd.DataFrame:
    """Compare both directions. A missing, duplicated or nonfinite term cannot pass."""
    if not np.isfinite(tolerance) or tolerance < 0:
        raise StageBlockedError("refit_tolerance must be finite and non-negative")
    keys = ["outcome", "term"]
    columns = [*keys, "estimate"]
    for name, frame in (("refit", refit), ("sealed", sealed)):
        absent = sorted(set(columns) - set(frame))
        if absent and not frame.empty:
            raise StageBlockedError(f"{label}: {name} coefficient table lacks columns {absent}")
        if not frame.empty and frame["outcome"].isna().any():
            raise StageBlockedError(f"{label}: {name} coefficient table has rows without an outcome")
    # Unique positional index: inputs are often filtered or concatenated slices.
    refit = refit.reindex(columns=list(dict.fromkeys([*columns, *refit.columns]))).reset_index(drop=True)
    sealed = sealed.reindex(columns=list(dict.fromkeys([*columns, *sealed.columns]))).reset_index(drop=True)

    sealed_failed = _failed_fits(sealed)
    # A failed refit contributes no coefficients; its outcome then counts as absent.
    refit = refit.drop(index=_failed_fits(refit).index)
    sealed = sealed.drop(index=sealed_failed.index)
    failure_rows = []
    for outcome, group in sealed_failed.groupby("outcome", sort=True):
        detail = "; ".join(str(v) for v in group.get("diagnostic", pd.Series(dtype=object)).dropna().unique())
        refit_terms = int(refit["outcome"].eq(outcome).sum())
        failure_rows.append({
            "outcome": outcome,
            "status": "fit_failed_in_both" if refit_terms == 0 else "sealed_fit_failed",
            "sealed_diagnostic": detail or "sealed model recorded as not fitted",
        })
        # A refit that succeeded where the sealed fit failed has nothing to be checked against.
        refit = refit.loc[refit["outcome"].ne(outcome)]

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
    rows = rows.drop(columns=["_merge", "occurrence"])
    if failure_rows:
        rows = pd.concat([rows, pd.DataFrame(failure_rows)], ignore_index=True)
    missing = sorted(set(expected) - set(rows["outcome"]))
    if missing or rows.empty:
        rows = pd.concat([rows, pd.DataFrame({"outcome": missing or ["*"], "status": "missing_both"})],
                         ignore_index=True)
    return rows.assign(check=label)


def _describe(failed: pd.DataFrame, limit: int = 8) -> str:
    parts = []
    for row in failed.head(limit).to_dict("records"):
        where = " / ".join(str(row[k]) for k in ("check", "outcome", "term")
                           if k in row and pd.notna(row[k]) and str(row[k]))
        text = f"{where}: {row['status']}"
        if row.get("sealed_diagnostic") and pd.notna(row.get("sealed_diagnostic")):
            text += f" ({row['sealed_diagnostic']})"
        parts.append(text)
    if len(failed) > limit:
        parts.append(f"... {len(failed) - limit} more")
    return "; ".join(parts)


def require_reproduction(checks: pd.DataFrame, outdir: Path, tables: list[str]) -> None:
    failed = checks.loc[~checks["status"].isin(PASSING)]
    if not checks.empty and failed.empty:
        return
    for name in tables:
        path = outdir / name
        if path.is_file():
            path.rename(outdir / f"WITHHELD_{name}")
    hint = ""
    if failed["status"].eq("sealed_fit_failed").any():
        hint = (" A sealed model failed to fit where the refit succeeded, so that refit cannot be verified;"
                " inspect the sealed diagnostics before trusting either.")
    raise StageBlockedError("Refitted models do not reproduce the sealed coefficients. "
                            f"Contrasts withheld: {failed['status'].value_counts().to_dict()}. "
                            f"{_describe(failed)}.{hint}")
