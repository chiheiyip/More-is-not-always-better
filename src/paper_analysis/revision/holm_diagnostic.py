"""Which multiplicity family reproduces the manuscript's adjusted p values?

For the questionnaire, the manuscript only says that Holm correction was
applied "within prespecified families of questionnaire tests" (Section 2.7.3);
it does not name the WWR family. "Separately within outcome" belongs to the
eye-tracking section (2.7.2) and is not a statement about S1-S5. Every other
questionnaire family uses the same contrast or term across S1-S5. The default WWR family is therefore the same contrast across S1-S5
(``DEFAULT_WWR_FAMILY``), consistent with those families; the configured family is
marked ``Registered``. When some printed adjusted p values do not match,
the cause can be the family, the p-value source (Kenward-Roger t, asymptotic z,
CR2) or the adjustment method. This diagnostic recombines the unadjusted p
values R already wrote under every candidate scheme and reconciles each variant
against the manuscript. It never changes the registered primary values in Q09.

Satterthwaite degrees of freedom are not reconstructed here: they need a
separate R run with ``emmeans_df_method: "satterthwaite"``.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from scipy import stats

from .targets import Target, matches

WWR = "WWR_pairwise"
OTHER_FAMILIES = ("Complexity", "ExperienceGroup", "Round")


def holm(p: pd.Series) -> pd.Series:
    """Holm step-down adjustment, identical to R ``p.adjust(p, "holm")``."""
    values = p.to_numpy(dtype=float)
    out = np.full(values.shape, np.nan)
    finite = np.isfinite(values)
    m = int(finite.sum())
    if m:
        order = np.argsort(values[finite], kind="mergesort")
        ranked = values[finite][order] * (m - np.arange(m))
        adjusted = np.minimum(np.maximum.accumulate(ranked), 1.0)
        target = np.empty(m)
        target[order] = adjusted
        out[finite] = target
    return pd.Series(out, index=p.index)


def _grouped(frame: pd.DataFrame, p: pd.Series, keys: Callable[[pd.Series], object]) -> pd.Series:
    groups = frame.apply(keys, axis=1)
    result = pd.Series(np.nan, index=frame.index)
    for _, index in groups.groupby(groups).groups.items():
        result.loc[index] = holm(p.loc[index])
    return result


def _tukey_within_outcome(frame: pd.DataFrame) -> pd.Series:
    """Tukey HSD for the three WWR levels: P(q_{3,df} > sqrt(2)|t|)."""
    t = frame["t.ratio"].astype(float).abs()
    df = pd.to_numeric(frame.get("df"), errors="coerce").fillna(np.inf)
    return pd.Series([float(stats.studentized_range.sf(np.sqrt(2) * value, 3, dof)) if np.isfinite(value)
                      else np.nan for value, dof in zip(t, df)], index=frame.index)


DEFAULT_WWR_FAMILY = "same_contrast_across_outcomes"
# configuration value -> diagnostic scheme
CONFIG_SCHEMES = {"within_outcome": "wwr_within_outcome",
                  "same_contrast_across_outcomes": "wwr_same_contrast_across_outcomes",
                  "all15": "wwr_all15"}

SCHEMES: dict[str, str] = {
    "wwr_within_outcome": "WWR: three contrasts within each outcome; other contrasts: same "
                          "contrast across S1-S5 as registered",
    "wwr_all15": "WWR: all 15 outcome x contrast tests pooled; others as registered",
    "wwr_same_contrast_across_outcomes": "WWR: same contrast across S1-S5 (5 tests); others as registered",
    "all_contrasts_within_outcome": "every contrast of one outcome pooled (WWR 3 + Complexity + Group + Round)",
    "wwr_tukey_within_outcome": "WWR: Tukey HSD within outcome; others as registered",
    "unadjusted": "no multiplicity adjustment",
}


def adjust(frame: pd.DataFrame, p: pd.Series, scheme: str) -> pd.Series:
    is_wwr = frame["family"].eq(WWR)
    registered_other = _grouped(frame.loc[~is_wwr], p.loc[~is_wwr], lambda row: row["family"])
    wwr = frame.loc[is_wwr]
    if scheme == "unadjusted":
        return p.copy()
    if scheme == "all_contrasts_within_outcome":
        return _grouped(frame, p, lambda row: row["outcome"])
    if scheme == "wwr_within_outcome":
        wwr_adj = _grouped(wwr, p.loc[is_wwr], lambda row: row["outcome"])
    elif scheme == "wwr_all15":
        wwr_adj = holm(p.loc[is_wwr])
    elif scheme == "wwr_same_contrast_across_outcomes":
        wwr_adj = _grouped(wwr, p.loc[is_wwr], lambda row: row["contrast"])
    elif scheme == "wwr_tukey_within_outcome":
        wwr_adj = _tukey_within_outcome(wwr)
    else:
        raise ValueError(f"Unknown Holm scheme {scheme!r}")
    return pd.concat([wwr_adj, registered_other]).reindex(frame.index)


def p_sources(contrasts: pd.DataFrame, cr2: pd.DataFrame | None) -> dict[str, pd.Series]:
    sources = {"kenward_roger_t": contrasts["p.value"].astype(float).rename("kenward_roger_t")}
    z = contrasts["estimate"].astype(float) / contrasts["SE"].astype(float)
    sources["asymptotic_z"] = pd.Series(2 * stats.norm.sf(z.abs()), index=contrasts.index, name="asymptotic_z")
    if cr2 is not None and {"outcome", "contrast", "p.value"}.issubset(cr2.columns):
        lookup = cr2.set_index(["outcome", "contrast"])["p.value"].astype(float)
        lookup = lookup[~lookup.index.duplicated()]
        keys = list(zip(contrasts["outcome"], contrasts["contrast"]))
        sources["cr2"] = pd.Series([lookup.get(key, np.nan) for key in keys], index=contrasts.index, name="cr2")
    return sources


def diagnose(contrasts: pd.DataFrame, cr2: pd.DataFrame | None, targets: list[Target],
             family: str = DEFAULT_WWR_FAMILY) -> tuple[pd.DataFrame, pd.DataFrame]:
    registered_scheme = CONFIG_SCHEMES[family]
    keys = "LMM|" + contrasts["outcome"].astype(str) + "|" + contrasts["contrast"].astype(str) + "|p_holm"
    wanted = {target.key: target for target in targets if target.key.endswith("|p_holm")
              and target.key.startswith("LMM|")}
    rows, summary = [], []
    for source, p in p_sources(contrasts, cr2).items():
        for scheme, description in SCHEMES.items():
            if scheme == "wwr_tukey_within_outcome" and source != "kenward_roger_t":
                continue  # Tukey is computed from the fitted t ratio and df only
            adjusted = adjust(contrasts, p, scheme)
            if adjusted.isna().all():
                continue
            values = dict(zip(keys, adjusted))
            statuses = []
            for key, target in wanted.items():
                value = values.get(key)
                status = ("missing_computed_value" if value is None or not np.isfinite(value) else
                          "match" if matches(target, float(value)) else "mismatch")
                statuses.append(status)
                rows.append({"Variant": f"{source}|{scheme}", "PSource": source, "Scheme": scheme,
                             "Key": key, "ManuscriptValue": target.text, "Computed": value, "Status": status})
            mismatched = [row["Key"] for row in rows[-len(wanted):] if row["Status"] != "match"] if wanted else []
            summary.append({
                "Variant": f"{source}|{scheme}", "PSource": source, "Scheme": scheme,
                "Registered": source == "kenward_roger_t" and scheme == registered_scheme,
                "Matched": statuses.count("match"), "Total": len(statuses),
                "MismatchedKeys": "; ".join(mismatched), "Description": description,
            })
    summary_frame = pd.DataFrame(summary, columns=["Variant", "PSource", "Scheme", "Registered", "Matched",
                                                   "Total", "MismatchedKeys", "Description"])
    if len(summary_frame):
        summary_frame = summary_frame.sort_values(["Matched", "Registered"], ascending=[False, False],
                                                  kind="mergesort").reset_index(drop=True)
    by_key = pd.DataFrame(rows, columns=["Variant", "PSource", "Scheme", "Key", "ManuscriptValue",
                                         "Computed", "Status"])
    return summary_frame, by_key


def run_diagnostic(outdir: Path, targets: list[Target], family: str = DEFAULT_WWR_FAMILY) -> dict[str, object]:
    contrasts_path = outdir / "Q05e_contrasts_holm.csv"
    if not contrasts_path.is_file():
        return {"status": "not_run_no_r_contrasts"}
    contrasts = pd.read_csv(contrasts_path, encoding="utf-8-sig")
    cr2_path = outdir / "Q06e_cr2_marginal_contrasts.csv"
    cr2 = pd.read_csv(cr2_path, encoding="utf-8-sig") if cr2_path.is_file() else None
    summary, by_key = diagnose(contrasts, cr2, targets, family)
    summary.to_csv(outdir / "Q09b_holm_family_diagnostic.csv", index=False, encoding="utf-8-sig")
    by_key.to_csv(outdir / "Q09c_holm_family_by_key.csv", index=False, encoding="utf-8-sig")
    if not len(summary) or not summary["Total"].max():
        return {"status": "no_adjusted_p_targets"}
    registered = summary.loc[summary["Registered"]].iloc[0]
    best = summary.iloc[0]
    complete = summary.loc[summary["Matched"].eq(summary["Total"]), "Variant"].tolist()
    return {"status": "complete", "registered_matched": int(registered["Matched"]),
            "total": int(registered["Total"]), "best_variant": str(best["Variant"]),
            "best_matched": int(best["Matched"]), "fully_matching_variants": complete}
