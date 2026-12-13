from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from paper_analysis.revision.holm_diagnostic import adjust, diagnose, holm, run_diagnostic
from paper_analysis.revision.targets import parse_target

OUTCOMES = ["S1", "S2", "S3", "S4", "S5"]
WWR = ["WWR45 - WWR15", "WWR75 - WWR15", "WWR75 - WWR45"]


def test_holm_matches_r_p_adjust():
    # R: p.adjust(c(0.01, 0.04, 0.03, 0.005, NA), "holm") -> 0.03 0.06 0.06 0.02 NA
    result = holm(pd.Series([0.01, 0.04, 0.03, 0.005, np.nan]))
    assert result.iloc[:4].tolist() == pytest.approx([0.03, 0.06, 0.06, 0.02])
    assert np.isnan(result.iloc[4])
    assert holm(pd.Series([0.6, 0.9])).tolist() == [1.0, 1.0]


def _contrasts() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    rows = []
    for outcome in OUTCOMES:
        for contrast in WWR:
            rows.append({"outcome": outcome, "contrast": contrast, "family": "WWR_pairwise"})
        rows.append({"outcome": outcome, "contrast": "C1 - C0", "family": "Complexity"})
        rows.append({"outcome": outcome, "contrast": "High - Low", "family": "ExperienceGroup"})
    frame = pd.DataFrame(rows)
    frame["p.value"] = rng.uniform(0.0005, 0.03, len(frame))
    frame["df"] = 600.0
    frame["SE"] = 0.1
    frame["t.ratio"] = stats_t(frame["p.value"], frame["df"])
    frame["estimate"] = frame["t.ratio"] * frame["SE"]
    return frame


def stats_t(p: pd.Series, df: pd.Series) -> pd.Series:
    from scipy import stats

    return pd.Series(stats.t.isf(p / 2, df), index=p.index)


def _targets_from(frame: pd.DataFrame, adjusted: pd.Series) -> list:
    targets = []
    for row, value in zip(frame.itertuples(), adjusted):
        if row.family == "WWR_pairwise":
            text = "<0.001" if value < 0.001 else f"{value:.3f}"
            targets.append(parse_target(f"LMM|{row.outcome}|{row.contrast}|p_holm", text))
    return targets


def test_diagnostic_identifies_the_family_without_changing_the_registered_one(tmp_path):
    frame = _contrasts()
    p = frame["p.value"].rename("kenward_roger_t")
    printed = adjust(frame, p, "wwr_all15")
    targets = _targets_from(frame, printed)
    summary, by_key = diagnose(frame, None, targets, family="within_outcome")
    best = summary.iloc[0]
    assert best["Variant"] == "kenward_roger_t|wwr_all15"
    assert best["Matched"] == best["Total"] == 15
    registered = summary.loc[summary["Registered"]].iloc[0]
    assert registered["Scheme"] == "wwr_within_outcome"
    assert registered["Matched"] < 15 and registered["MismatchedKeys"]
    assert set(by_key["Variant"]) == set(summary["Variant"])
    assert "asymptotic_z|wwr_tukey_within_outcome" not in set(summary["Variant"])

    registered_values = adjust(frame, p, "wwr_within_outcome")
    within = registered_values[frame["family"].eq("WWR_pairwise")].to_numpy().reshape(5, 3)
    raw = frame.loc[frame["family"].eq("WWR_pairwise"), "p.value"].to_numpy().reshape(5, 3)
    for got, values in zip(within, raw):
        assert got == pytest.approx(holm(pd.Series(values)).to_numpy())
    complexity = registered_values[frame["family"].eq("Complexity")]
    assert complexity.to_numpy() == pytest.approx(holm(frame.loc[frame["family"].eq("Complexity"), "p.value"]).to_numpy())

    frame.to_csv(tmp_path / "Q05e_contrasts_holm.csv", index=False)
    cr2 = frame[["outcome", "contrast", "p.value"]].assign(**{"p.value": frame["p.value"] * 2})
    cr2.to_csv(tmp_path / "Q06e_cr2_marginal_contrasts.csv", index=False)
    result = run_diagnostic(tmp_path, targets, "within_outcome")
    assert result["best_variant"] == "kenward_roger_t|wwr_all15"
    assert result["fully_matching_variants"] == ["kenward_roger_t|wwr_all15"]
    written = pd.read_csv(tmp_path / "Q09b_holm_family_diagnostic.csv")
    assert {"cr2", "asymptotic_z", "kenward_roger_t"} == set(written["PSource"])
    assert (tmp_path / "Q09c_holm_family_by_key.csv").is_file()


def test_tukey_is_one_minus_studentized_range_cdf():
    frame = pd.DataFrame({"outcome": ["S1"] * 3, "contrast": WWR, "family": "WWR_pairwise",
                          "t.ratio": [2.0, 2.5, 0.5], "df": [600.0] * 3, "p.value": [0.04, 0.01, 0.6]})
    tukey = adjust(frame, frame["p.value"].rename("kenward_roger_t"), "wwr_tukey_within_outcome")
    # emmeans adjust="tukey" for 3 levels: ptukey(sqrt(2)*|t|, 3, df, lower.tail=FALSE)
    assert tukey.iloc[0] == pytest.approx(0.1130694, abs=1e-5)  # R ptukey value
    assert tukey.iloc[0] > 0.04 and tukey.iloc[1] > 0.01


def test_default_family_is_the_same_contrast_across_outcomes():
    frame = _contrasts()
    p = frame["p.value"].rename("kenward_roger_t")
    targets = _targets_from(frame, adjust(frame, p, "wwr_same_contrast_across_outcomes"))
    summary, _ = diagnose(frame, None, targets)
    registered = summary.loc[summary["Registered"]]
    assert len(registered) == 1
    assert registered.iloc[0]["Scheme"] == "wwr_same_contrast_across_outcomes"
    assert registered.iloc[0]["Matched"] == registered.iloc[0]["Total"] == 15
