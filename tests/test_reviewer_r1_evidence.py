from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from paper_analysis.revision import r1_evidence as stage
from paper_analysis.teacher.eeg_audit import FACTOR_LEVELS
from paper_analysis.teacher.state import StageBlockedError

REPO = Path(__file__).resolve().parents[1]
CONDITIONS = [("C1", "WWR45"), ("C0", "WWR15"), ("C1", "WWR75"), ("C0", "WWR45"), ("C1", "WWR15"), ("C0", "WWR75")]
ORDERS = ["order1", "order2", "new order2"]


def _design(participants: int):
    rows = []
    for index in range(participants):
        for scene in range(1, 13):
            block = 1 if scene <= 6 else 2
            position = scene - (block - 1) * 6
            complexity, wwr = CONDITIONS[(position - 1 + index) % 6]
            rows.append({"Participant": f"P{index:02d}", "GlobalTrialOrder": scene, "WWR": wwr,
                         "Complexity": complexity, "Block": block, "PositionWithinBlock": position,
                         "PositionWithinBlockCentered": position - 3.5, "OrderGroup": ORDERS[index % 3],
                         "Gender": "Male" if (index // 3) % 2 else "Female",
                         "ExperienceGroup": "Low" if index % 2 else "High"})
    frame = pd.DataFrame(rows)
    grouped = frame.groupby(["Participant", "Block"])
    frame["PreviousWWR"] = grouped["WWR"].shift(1)
    frame["PreviousComplexity"] = grouped["Complexity"].shift(1)
    return frame


def _sources(root: Path, participants: int = 18, seed: int = 5) -> Path:
    rng = np.random.default_rng(seed)
    design = _design(participants)
    design.to_csv(root / "trials.csv", index=False, encoding="utf-8-sig")
    eye = root / "teacher" / "02_eye_stage2"
    eye.mkdir(parents=True)
    qc, aoi_rows, levels, exclusions = [], [], [], []
    for row in design.itertuples():
        ratio = float(rng.uniform(0.4, 1.0))
        duration = 60.0
        tfd = {"Table": rng.uniform(5000, 15000),
               "Window": 0.0 if rng.random() < 0.15 else rng.uniform(0, 400) * {"WWR15": 1, "WWR45": 8, "WWR75": 15}[row.WWR],
               "Background": rng.uniform(8000, 20000),
               "Equipment": rng.uniform(1000, 6000) if row.Complexity == "C1" else np.nan,
               "OffStimulus": rng.uniform(0, 1500)}
        scene_total = sum(v for k, v in tfd.items() if k != "OffStimulus" and not np.isnan(v))
        for category, value in tfd.items():
            aoi_rows.append({"Participant": row.Participant, "GlobalTrialOrder": row.GlobalTrialOrder,
                             "AOICategory": category, "TFD": value,
                             "Visited": np.nan if np.isnan(value) else float(value > 0)})
        included = ratio >= 0.6
        table_share, window_share = tfd["Table"] / scene_total, tfd["Window"] / scene_total
        area_window = {"WWR15": 0.02, "WWR45": 0.06, "WWR75": 0.1}[row.WWR]
        log_window = np.log(window_share / area_window) if window_share > 0 else np.nan
        log_table = np.log(table_share / 0.08)
        levels.append({**row._asdict(), "IncludedPrimary": included, "ValidTrackingRatio": ratio,
                       "TableShare": table_share, "WindowShare": window_share,
                       "RawCompetition": table_share - window_share, "LogTableEnrichment": log_table,
                       "LogWindowEnrichment": log_window, "AdjustedCompetition": log_table - log_window,
                       "EligibleNonTracking": True})
        total = 7201  # 60 s at 120 Hz: a regular sampling interval
        gap = float(rng.uniform(0, 3))  # timestamp-based columns as written by the eye QC
        qc.append({"Participant": row.Participant, "GlobalTrialOrder": row.GlobalTrialOrder,
                   "RecordingDuration": duration, "ValidTrackingRatio": ratio, "TotalSamples": total,
                   "ValidSamples": round(ratio * total), "SoftwareTrackingRatio": min(1.0, ratio + 0.02),
                   "TrackingPass_0.50": ratio >= 0.5, "TrackingPass_0.70": ratio >= 0.7,
                   "MeanSampleInterval": 1 / 120, "ValidTrackingDuration": round(ratio * total) / 120,
                   "MappedSampleDuration": total / 120, "LongestGap": gap,
                   "GapDuration": gap, "GapCount": int(gap > 0), "GapDuration_gt6ms": gap,
                   "GapDuration_gt50ms": gap, "GapDuration_gt100ms": gap, "RepeatedTimestamps": 0,
                   "TimestampStatus": "measured"})
        if not included:
            exclusions.append({"Participant": row.Participant, "GlobalTrialOrder": row.GlobalTrialOrder,
                               "Reason": "ValidTrackingRatio_below_60_percent"})
    trial_level = pd.DataFrame(levels).drop(columns="Index")
    pd.DataFrame(qc).to_excel(eye / "02_trial_quality_control.xlsx", index=False)
    pd.DataFrame(exclusions).to_excel(eye / "03_exclusion_log.xlsx", index=False)
    pd.DataFrame(aoi_rows).to_excel(eye / "05_trial_AOI_level_data.xlsx", index=False)
    trial_level.to_excel(eye / "06_trial_level_eye_tracking_data.xlsx", index=False)
    trial_level.to_csv(eye / "eye_stage2_model_input.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame([{"outcome": "TableShare", "term": "(Intercept)", "estimate": 0.0}]).to_csv(
        eye / "09_familyA_primary_models.csv", index=False)

    eeg = root / "formal" / "10_eeg_denominator_sensitivity"
    for trim in stage.TRIMS:
        folder = eeg / "main_1_45" / f"trim_{trim}s"
        folder.mkdir(parents=True)
        frame = design.copy()
        frame["onset_trim_s"] = trim
        for roi in stage.ROIS:
            total = rng.lognormal(3, 0.3, len(frame)) * np.where(frame["Complexity"].eq("C1"), 1.05, 1.0)
            for band, share in zip(stage.BANDS, (0.2, 0.3, 0.25)):
                absolute = total * share * rng.uniform(0.8, 1.2, len(frame))
                frame[f"{roi}_{band}_absolute"] = absolute
                frame[f"{roi}_{band}_relative"] = absolute / total
                frame[f"log10_{roi}_{band}_absolute"] = np.log10(absolute)
        frame.to_csv(folder / "input.csv", index=False, encoding="utf-8-sig")
    factors = []
    for trim in stage.TRIMS:
        for family, outcome in (("factor_core_relative", "O_theta_relative"),
                                ("factor_expanded_absolute", "log10_O_theta_absolute")):
            factors.append({"family_id": family, "outcome": outcome, "model": "Model1", "term": "Complexity",
                            "onset_trim_s": trim, "estimate": 0.005, "CI_low": 0.003, "CI_high": 0.007,
                            "p.value": 0.0001, "joint_q": 0.002})
    pd.DataFrame(factors).to_csv(eeg / "main_1_45" / "family_factors.csv", index=False)
    (eeg / "analysis_contract.json").write_text(json.dumps({"factor_levels": FACTOR_LEVELS, "seed": 1}),
                                               encoding="utf-8")
    config = {"trial_order_mapping": str(root / "trials.csv"), "eye_stage2_dir": str(eye),
              "eeg_denominator_dir": str(eeg), "rscript": "Rscript",
              "r1_evidence": {"manuscript": {"results": [
                  {"key": "Eye|Registered|trials", "value": str(len(design))}]}}}
    path = root / "r1.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    return path


def test_python_evidence_tables(tmp_path):
    config = stage.load_config(_sources(tmp_path))
    assert set(stage.preflight(config))
    summary = stage.run(config, tmp_path / "out", REPO, r_required=False)
    out = tmp_path / "out"
    assert summary["status"] == "python_complete_r_skipped"
    qa = pd.read_csv(out / "R01c_fixation_seconds_QA.csv", encoding="utf-8-sig")
    assert qa["MaxAbsTableShareDifference"].item() < 1e-9
    assert qa["MaxAbsConservationResidual_s"].item() < 1e-9
    seconds = pd.read_csv(out / "R01a_fixation_seconds_by_condition.csv", encoding="utf-8-sig")
    c0_equipment = seconds.loc[seconds["Complexity"].eq("C0") & seconds["Measure"].eq("Equipment_s"), "Mean"]
    assert c0_equipment.isna().all()
    zero = pd.read_csv(out / "R03a_zero_window_fixation_by_condition_round.csv", encoding="utf-8-sig")
    by_round = zero.loc[zero["Block"].astype(str).ne("both")]
    assert (by_round["LogWindowEnrichmentUndefined"] == by_round["ZeroWindowTrials"]).all()
    retention = pd.read_csv(out / "R06c_eye_retention_overall.csv", encoding="utf-8-sig")
    assert retention["RegisteredTrials"].item() == 18 * 12
    reasons = pd.read_csv(out / "R06b_eye_exclusion_reasons_by_condition_round.csv", encoding="utf-8-sig")
    assert set(reasons["Reason"]) == {"ValidTrackingRatio_below_60_percent"}
    total_qa = pd.read_csv(out / "R04_total_power_derivation_QA.csv", encoding="utf-8-sig")
    assert total_qa["status"].eq("consistent").all()
    sequences = pd.read_csv(out / "R07_sequence_group_counts.csv", encoding="utf-8-sig")
    assert set(sequences["Modality"]) == {"registered_all", "eye_primary", "eeg_common_qc"}
    # Supervisor Command 01: full trial table, descriptives with participant bootstrap, differences.
    full = pd.read_csv(out / "R01f_trial_table_primary.csv", encoding="utf-8-sig")
    assert len(full) == summary["eye_trials"]
    # Durations are copied from the timestamp-based QC columns, with no acceptance threshold.
    expected = full["ValidTrackingRatio"] * full["RecordingDuration_s"]
    assert np.allclose(full["ValidTrackingDuration_s"], expected, atol=2 * 60 / 7200)
    assert full["ValidTrackingDuration_status"].str.startswith("measured from per-sample timestamps").all()
    assert {"GapDuration_s", "GapCount", "SampleInterval_s", "GapDuration_gt100ms_s"} <= set(full.columns)
    assert {"Table_Visited", "Window_Visited", "Table_per_MappedTime"} <= set(full.columns)
    # A01 divides by mapped sample time (all exported samples), not by valid-sample time.
    assert np.allclose(full["Table_per_MappedTime"], full["Table_s"] / full["MappedSampleDuration_s"])
    assert (full["MappedSampleDuration_s"] >= full["ValidTrackingDuration_s"]).all()
    assert full.loc[full["Complexity"].eq("C0"), "Equipment_Visited"].isna().all()
    qc_frame = pd.read_excel(tmp_path / "teacher" / "02_eye_stage2" / "02_trial_quality_control.xlsx")
    # Irregular recording spans no longer matter: nothing is derived from the span.
    irregular = qc_frame.assign(RecordingDuration=qc_frame["RecordingDuration"] * np.linspace(0.5, 1.5, len(qc_frame)))
    assert stage.valid_tracking_duration(irregular)["ValidTrackingDuration_s"].notna().all()
    # A QC written before the timestamp columns existed stays NA with the reason, never approximated.
    legacy = stage.valid_tracking_duration(qc_frame.drop(columns=["ValidTrackingDuration", "GapDuration"]))
    assert legacy["ValidTrackingDuration_s"].isna().all() and legacy["GapDuration_s"].isna().all()
    assert legacy["ValidTrackingDuration_status"].str.contains("predates").all()
    status = pd.read_csv(out / "R06d_eye_trial_status.csv", encoding="utf-8-sig")
    assert status["GapDuration_s"].notna().all() and len(status) == 18 * 12
    quality = pd.read_csv(out / "R06t_tracking_quality_by_condition_round.csv", encoding="utf-8-sig")
    assert {"retained_primary", "not_retained_ratio_available"} <= set(
        quality.loc[quality["Measure"].eq("GapDuration_s"), "Sample"])
    described = pd.read_csv(out / "R01h_seconds_descriptives_bootstrap.csv", encoding="utf-8-sig")
    table = described.loc[described["Measure"].eq("Table_s")]
    assert (table["BootIterations"] == 5000).all() and (table["BootValid"] == 5000).all()
    assert (table["BootCI95Low"] < table["Mean"]).all() and (table["Mean"] < table["BootCI95High"]).all()
    assert described.loc[described["Measure"].eq("Equipment_s") & described["Complexity"].eq("C0"),
                         "NParticipants"].eq(0).all()
    seconds_means = seconds.set_index(["WWR", "Complexity", "Measure"])["Mean"]
    for row in table.itertuples():               # same convention as R01a
        assert abs(row.Mean - seconds_means[(row.WWR, row.Complexity, "Table_s")]) < 1e-12
    differences = pd.read_csv(out / "R01i_WWR_differences_condition_and_paired.csv", encoding="utf-8-sig")
    paired = pd.read_csv(out / "R01j_paired_differences_participant_level.csv", encoding="utf-8-sig")
    row = differences.loc[differences["Measure"].eq("Window_s") & differences["Complexity"].eq("C0")
                          & differences["Contrast"].eq("WWR75 - WWR15")
                          & differences["Type"].str.startswith("paired")].iloc[0]
    pairs = paired.loc[paired["Measure"].eq("Window_s") & paired["Complexity"].eq("C0")
                       & paired["Contrast"].eq("WWR75 - WWR15"), "Difference"]
    assert row["NPairs"] == len(pairs) and abs(row["Estimate"] - pairs.mean()) < 1e-12
    margins = pd.read_csv(out / "R06r_retention_margins.csv", encoding="utf-8-sig")
    assert margins["CountsConsistent"].all()
    overall = margins.loc[margins["Margin"].eq("overall") & margins["Denominator"].eq("all_registered")].iloc[0]
    assert overall["RegisteredTrials"] == 18 * 12
    status = pd.read_csv(out / "R06d_eye_trial_status.csv", encoding="utf-8-sig")
    assert set(status["ExclusionLevel"]) <= {"retained", "single trial excluded",
                                             "participant without any retained trial"}
    audit = pd.read_csv(out / "R01k_fixation_deduplication_audit.csv", encoding="utf-8-sig")
    assert "De-duplication rule" in set(audit["Check"])
    theta = pd.read_csv(out / "R05b_occipital_theta_relative_absolute_total.csv", encoding="utf-8-sig")
    assert len(theta) == 8 and theta["analysis_status"].eq("post hoc factor-level analysis").all()
    reconciliation = pd.read_csv(out / "R09_manuscript_reconciliation.csv", encoding="utf-8-sig")
    assert reconciliation["Status"].tolist() == ["match"]


def test_inconsistent_denominators_block(tmp_path):
    config = stage.load_config(_sources(tmp_path))
    path = Path(config["eeg_denominator_dir"]) / "main_1_45" / "trim_5s" / "input.csv"
    frame = pd.read_csv(path, encoding="utf-8-sig")
    frame["O_alpha_relative"] *= 1.01
    frame.to_csv(path, index=False, encoding="utf-8-sig")
    with pytest.raises(StageBlockedError, match="shared denominator"):
        stage.run(config, tmp_path / "out", REPO, r_required=False)


def _r_ready() -> bool:
    if not shutil.which("Rscript"):
        return False
    probe = subprocess.run(["Rscript", "-e", "q(status=!all(sapply(c('lme4','emmeans','clubSandwich',"
                                             "'broom.mixed','glmmTMB','jsonlite'),requireNamespace,quietly=TRUE)))"],
                           capture_output=True)
    return probe.returncode == 0


@pytest.mark.skipif(not _r_ready(), reason="R analysis packages are not installed")
def test_r_contrasts_require_reproduced_refit_and_total_power_models(tmp_path, monkeypatch, contract_r):
    config = stage.load_config(_sources(tmp_path))

    def stub_support(stage_dir, repo_root):
        for name in ("eeg_audit.R", "eeg_factor_tests.R", "common.R"):
            shutil.copyfile(repo_root / "analysis/r" / name, stage_dir / name)
        (stage_dir / "runtime_profile.R").write_text(
            "configure_locked_runtime <- function(...) invisible(NULL)\n", encoding="utf-8")
        (stage_dir / "runtime-versions.lock.json").write_text("{}", encoding="utf-8")

    monkeypatch.setattr(stage, "_stage_r_support", stub_support)
    # A sealed table that does not match the refit must withhold the contrasts.
    with pytest.raises(StageBlockedError, match="do not reproduce"):
        stage.run(config, tmp_path / "first", REPO, r_required=True)
    for name in ("R02b_share_WWR_contrasts.csv", "R02c_share_WWR_contrasts_CR2.csv",
                 "R02d_share_marginal_means.csv"):
        assert not (tmp_path / "first" / name).exists()
        assert (tmp_path / "first" / f"WITHHELD_{name}").is_file()
    refit = pd.read_csv(tmp_path / "first" / "R02a_refit_fixed_effects.csv")
    sealed = refit.loc[refit["model"].eq("teacher_eye_ordered_beta_mixed"), ["outcome", "term", "estimate"]]
    sealed.to_csv(Path(config["eye_stage2_dir"]) / "09_familyA_primary_models.csv", index=False)
    summary = stage.run(config, tmp_path / "second", REPO, r_required=True)
    out = tmp_path / "second"
    assert summary["refit_status"] == "reproduced"
    contrasts = pd.read_csv(out / "R02b_share_WWR_contrasts.csv")
    lmm = contrasts.loc[contrasts["outcome"].eq("TableShare") & contrasts["model"].eq("lmm_companion")]
    assert set(lmm["Complexity"].astype(str)) == {"marginal", "C0", "C1"}
    assert {"ci_low", "ci_high", "p.value.holm"} <= set(contrasts.columns)
    cr2 = pd.read_csv(out / "R02c_share_WWR_contrasts_CR2.csv")
    assert len(cr2) == 2 * 9
    theta = pd.read_csv(out / "R05b_occipital_theta_relative_absolute_total.csv", encoding="utf-8-sig")
    assert theta["family"].eq("revision_companion_unregistered").sum() == 4
