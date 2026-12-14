"""Reviewer 1 evidence from sealed eye and EEG outputs (revision batch 1).

R01  fixation time in seconds by AOI and condition (Table, Window, Equipment,
     Background, off-scene fixations, non-fixation time); full trial table,
     participant x condition means, descriptives with a participant bootstrap,
     WWR differences (condition-mean and paired), fixation de-duplication audit
R02  Table/Window Share WWR contrasts with 95% CIs (ordered beta and companion
     LMM, marginal and within C0/C1), after verifying the refit reproduces the
     sealed primary coefficients
R03  zero window-fixation trials by condition x round, and model sample sizes
R04  1-45 Hz total power derived as absolute / relative band power (three bands
     must agree), per ROI and onset trim
R05  occipital theta: relative, log10 absolute and log10 total power C1-C0
     equal-weight CR2 contrasts across the four onset trims (post hoc family)
R06  eye-tracking retention and exclusion reasons by condition x round; margins
     with registered and eye-sample denominators
R07  participants per presentation sequence for each modality's sample
R09  reconciliation with the manuscript's printed numbers

Inputs are read-only; every run writes a new directory.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from paper_analysis.teacher.contracts import normalize_complexity, normalize_order_group, normalize_wwr
from paper_analysis.teacher.state import (
    StageBlockedError,
    file_sha256,
    stage_fingerprint,
    write_input_hashes,
    write_run_manifest,
)
from paper_analysis.utils.io import is_truthy, read_table

from .validation import compare_coefficients, require_reproduction
from .targets import reconcile, targets_from_config

STAGE = "reviewer-r1-evidence"
EYE_R_SCRIPT = "analysis/r/revision_r1_eye_contrasts.R"
EEG_R_FILES = ("eeg_audit.R", "eeg_factor_tests.R", "common.R", "runtime_profile.R",
               "runtime-versions.lock.json")
TRIMS = (0, 5, 10, 15)
ROIS = ("F", "P", "O")
BANDS = ("theta", "alpha", "beta")
AOI_ORDER = ["Table", "Window", "Equipment", "Background", "OffStimulus"]
PATH_KEYS = {"outputs_root", "trial_order_mapping", "participant_information", "eye_stage2_dir",
             "eeg_denominator_dir", "eeg_analysis_contract", "questionnaire_sample_decision"}


def load_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path).resolve()
    config = json.loads(config_path.read_text(encoding="utf-8-sig"))
    for key in PATH_KEYS:
        value = config.get(key)
        if isinstance(value, str) and value.strip():
            candidate = Path(value)
            config[key] = str(candidate if candidate.is_absolute() else (config_path.parent / candidate).resolve())
    rscript = config.get("rscript")
    if isinstance(rscript, str) and rscript and not Path(rscript).is_absolute() \
            and (config_path.parent / rscript).exists():
        config["rscript"] = str((config_path.parent / rscript).resolve())
    config["_config_path"] = str(config_path)
    return config


def _eye_files(config: dict[str, Any]) -> dict[str, Path]:
    root = Path(config["eye_stage2_dir"])
    return {
        "qc": root / "02_trial_quality_control.xlsx",
        "exclusions": root / "03_exclusion_log.xlsx",
        "trial_aoi": root / "05_trial_AOI_level_data.xlsx",
        "trial_level": root / "06_trial_level_eye_tracking_data.xlsx",
        "model_input": root / "eye_stage2_model_input.csv",
        "family_a": root / "09_familyA_primary_models.csv",
    }


# Optional sealed eye outputs: read when present, reported as unavailable otherwise.
OPTIONAL_EYE_FILES = {"events": "01_fixation_event_level_data.xlsx", "conflicts": "fixation_conflicts.xlsx"}
BOOTSTRAP_ITERATIONS = 5000
BOOTSTRAP_SEED = 20261212
WWR_STEPS = (("WWR15", "WWR45"), ("WWR45", "WWR75"), ("WWR15", "WWR75"))
TFD_MEASURES = ["Table_s", "Window_s", "Equipment_s", "Background_s", "SceneRemainder_s", "ValidSceneFixation_s",
                "OffStimulus_s", "NonFixation_s", "RecordingDuration_s", "ValidTrackingRatio",
                "ValidTrackingDuration_s", "MappedSampleDuration_s", "Table_per_MappedTime",
                "Window_per_MappedTime", "ValidSceneFixation_per_MappedTime"]
CORE_OUTCOMES = ["TableShare", "WindowShare", "RawCompetition", "LogTableEnrichment", "LogWindowEnrichment",
                 "AdjustedCompetition"]


def _eeg_files(config: dict[str, Any]) -> dict[str, Path]:
    """Sealed EEG model folder and contract, whichever run layout produced them (eeg_layout)."""
    from .eeg_layout import resolve_eeg_layout

    if not config.get("eeg_denominator_dir"):
        raise StageBlockedError("eeg_denominator_dir is not configured (run root, its "
                                "10_eeg_denominator_sensitivity folder, or the main_1_45 model folder)")
    return resolve_eeg_layout(config["eeg_denominator_dir"], config.get("eeg_analysis_contract"))["files"]


def preflight(config: dict[str, Any]) -> dict[str, Any]:
    required = {"trial_order_mapping": Path(config.get("trial_order_mapping", "")),
                **_eye_files(config), **_eeg_files(config)}
    missing = [f"{name}: {path}" for name, path in required.items()
               if not path.is_file() and name != "exclusions"]  # no exclusion log = no exclusions
    if missing:
        raise StageBlockedError("Missing reviewer-R1 inputs:\n" + "\n".join(missing))
    return {name: str(path) for name, path in required.items()}


def _canonical(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out = out.rename(columns={"participant_id": "Participant", "scene_id": "GlobalTrialOrder"})
    out["Participant"] = out["Participant"].astype(str)
    out["GlobalTrialOrder"] = pd.to_numeric(out["GlobalTrialOrder"]).astype(int)
    if "WWR" in out:
        out["WWR"] = out["WWR"].map(lambda v: normalize_wwr(v) if pd.notna(v) else "")
    if "Complexity" in out:
        out["Complexity"] = out["Complexity"].map(normalize_complexity)
    if "OrderGroup" in out:
        out["OrderGroup"] = out["OrderGroup"].map(normalize_order_group)
    return out


def _condition_mean_table(frame: pd.DataFrame, values: list[str]) -> pd.DataFrame:
    """Participant x condition means, then condition means across participants."""
    per_participant = frame.groupby(["Participant", "WWR", "Complexity"])[values].mean().reset_index()
    rows = []
    for (wwr, complexity), sub in per_participant.groupby(["WWR", "Complexity"]):
        for value in values:
            series = pd.to_numeric(sub[value], errors="coerce").dropna()
            n = len(series)
            se = series.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
            margin = float(pd.Series([se]).iloc[0]) * _t975(n - 1) if n > 1 else np.nan
            rows.append({"WWR": wwr, "Complexity": complexity, "Measure": value, "NParticipants": n,
                         "Mean": series.mean() if n else np.nan, "SD": series.std(ddof=1) if n > 1 else np.nan,
                         "CI95Low": series.mean() - margin if n > 1 else np.nan,
                         "CI95High": series.mean() + margin if n > 1 else np.nan})
    return pd.DataFrame(rows)


def _t975(df: int) -> float:
    from scipy.stats import t
    return float(t.ppf(0.975, df))


def fixation_seconds(trial_aoi: pd.DataFrame, qc: pd.DataFrame, trial_level: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """R01: seconds per AOI category; shares re-derived for the QA cross-check."""
    primary = trial_level.loc[trial_level["IncludedPrimary"].map(is_truthy),
                              ["Participant", "GlobalTrialOrder", "WWR", "Complexity", "Block"]]
    aoi = trial_aoi.loc[trial_aoi["AOICategory"].isin(AOI_ORDER)].copy()
    aoi["TFD_s"] = pd.to_numeric(aoi["TFD"], errors="coerce") / 1000.0
    wide = aoi.pivot_table(index=["Participant", "GlobalTrialOrder"], columns="AOICategory",
                           values="TFD_s", aggfunc="sum")
    wide.columns = [f"{c}_s" for c in wide.columns]
    wide = wide.reset_index()
    duration = qc[["Participant", "GlobalTrialOrder", "RecordingDuration"]].rename(
        columns={"RecordingDuration": "RecordingDuration_s"})
    trials = primary.merge(wide, on=["Participant", "GlobalTrialOrder"], how="left", validate="one_to_one")
    trials = trials.merge(duration, on=["Participant", "GlobalTrialOrder"], how="left", validate="one_to_one")
    for category in AOI_ORDER:
        column = f"{category}_s"
        if column not in trials:
            trials[column] = np.nan
    # C0 equipment is structural NA (no equipment AOI), not zero fixation time.
    trials.loc[trials["Complexity"].eq("C0"), "Equipment_s"] = np.nan
    fixated = trials[[f"{c}_s" for c in AOI_ORDER]].sum(axis=1, min_count=1)
    trials["AllFixations_s"] = fixated
    trials["ValidSceneFixation_s"] = trials[[f"{c}_s" for c in AOI_ORDER if c != "OffStimulus"]].sum(axis=1, min_count=1)
    trials["NonFixation_s"] = trials["RecordingDuration_s"] - fixated
    trials["SceneRemainder_s"] = trials[["Equipment_s", "Background_s"]].sum(axis=1, min_count=1)
    trials["TableShare_check"] = trials["Table_s"] / trials["ValidSceneFixation_s"]
    trials["WindowShare_check"] = trials["Window_s"] / trials["ValidSceneFixation_s"]
    trials["ConservationResidual_s"] = trials["RecordingDuration_s"] - trials["AllFixations_s"] - trials["NonFixation_s"]
    measures = ["Table_s", "Window_s", "Equipment_s", "Background_s", "SceneRemainder_s", "OffStimulus_s",
                "ValidSceneFixation_s", "NonFixation_s", "RecordingDuration_s"]
    summary = _condition_mean_table(trials, measures)
    qa = pd.DataFrame([{
        "Trials": len(trials),
        "TrialsMissingDuration": int(trials["RecordingDuration_s"].isna().sum()),
        "TrialsNegativeNonFixation": int((trials["NonFixation_s"] < -1e-6).sum()),
        "MaxAbsConservationResidual_s": float(trials["ConservationResidual_s"].abs().max()),
    }])
    index = pd.MultiIndex.from_frame(trials[["Participant", "GlobalTrialOrder"]])
    sealed = trial_level.set_index(["Participant", "GlobalTrialOrder"]).loc[index]
    for aoi_name in ("Table", "Window"):
        field = aoi_name + "Share"
        difference = (trials[field + "_check"] - sealed[field].to_numpy()).abs()
        qa["MaxAbs" + field + "Difference"] = difference.max()
        if not len(difference) or not difference.le(1e-9).all():
            raise StageBlockedError(f"Fixation seconds do not reproduce {field}")
    return {"trials": trials, "summary": summary, "qa": qa}


def zero_window_and_n(model_input: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """R03: zero window fixation by condition x round; finite N per outcome."""
    primary = model_input.loc[model_input["IncludedPrimary"].map(is_truthy)].copy()
    window = pd.to_numeric(primary["WindowShare"], errors="coerce")
    primary["WindowZero"] = window.eq(0)
    primary["LogWindowEnrichmentMissing"] = ~np.isfinite(pd.to_numeric(primary["LogWindowEnrichment"], errors="coerce"))
    zero = (primary.groupby(["WWR", "Complexity", "Block"])
            .agg(Trials=("WindowZero", "size"), ZeroWindowTrials=("WindowZero", "sum"),
                 LogWindowEnrichmentUndefined=("LogWindowEnrichmentMissing", "sum"),
                 Participants=("Participant", "nunique"))
            .reset_index())
    zero["ZeroWindowPercent"] = 100 * zero["ZeroWindowTrials"] / zero["Trials"]
    totals = (primary.groupby(["WWR", "Complexity"])
              .agg(Trials=("WindowZero", "size"), ZeroWindowTrials=("WindowZero", "sum"))
              .reset_index().assign(Block="both"))
    totals["ZeroWindowPercent"] = 100 * totals["ZeroWindowTrials"] / totals["Trials"]
    rows = []
    for outcome in ["TableShare", "WindowShare", "RawCompetition", "LogTableEnrichment",
                    "LogWindowEnrichment", "AdjustedCompetition"]:
        finite = np.isfinite(pd.to_numeric(primary[outcome], errors="coerce"))
        rows.append({"Outcome": outcome, "Trials": int(finite.sum()),
                     "Participants": int(primary.loc[finite, "Participant"].nunique()),
                     "ExcludedNonFinite": int((~finite).sum()),
                     "ZeroHandling": ("log undefined at zero share; trial omitted, no pseudoconstant"
                                      if "Enrichment" in outcome or outcome == "AdjustedCompetition"
                                      else "zeros retained (ordered-beta boundary)" if "Share" in outcome
                                      else "zeros retained")})
    return {"zero": pd.concat([zero, totals], ignore_index=True), "model_n": pd.DataFrame(rows)}


def retention(mapping: pd.DataFrame, qc: pd.DataFrame, trial_level: pd.DataFrame,
              exclusions: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """R06: every registered trial, its eye status and the reason for loss."""
    base = mapping[["Participant", "GlobalTrialOrder", "WWR", "Complexity", "Block", "PositionWithinBlock"]
                   + (["OrderGroup"] if "OrderGroup" in mapping else [])].drop_duplicates(
        ["Participant", "GlobalTrialOrder"])
    status = trial_level[["Participant", "GlobalTrialOrder", "IncludedPrimary", "ValidTrackingRatio"]]
    base = base.merge(status, on=["Participant", "GlobalTrialOrder"], how="left", validate="one_to_one")
    # Gap time lets R06t show unmappable time in retained and excluded trials alike (R1-6).
    timing = valid_tracking_duration(qc)[["Participant", "GlobalTrialOrder", "ValidTrackingDuration_s",
                                          "GapDuration_s", "GapCount"]]
    base = base.merge(timing, on=["Participant", "GlobalTrialOrder"], how="left", validate="one_to_one")
    reasons = (exclusions.groupby(["Participant", "GlobalTrialOrder"])["Reason"]
               .agg(lambda r: ";".join(sorted({str(v) for v in r if str(v) and str(v) != "nan"})))
               .reset_index())
    base = base.merge(reasons, on=["Participant", "GlobalTrialOrder"], how="left", validate="one_to_one")
    included = base["IncludedPrimary"].map(is_truthy)
    base["EyeStatus"] = np.where(included, "included_primary",
                                 np.where(base["Reason"].notna() & base["Reason"].ne(""), base["Reason"],
                                          np.where(base["IncludedPrimary"].isna(), "not_eye_candidate_or_no_file",
                                                   "excluded_unspecified")))
    base["Included"] = included
    by_condition = (base.groupby(["WWR", "Complexity", "Block"])
                    .agg(RegisteredTrials=("Included", "size"), IncludedTrials=("Included", "sum"),
                         MeanValidTrackingRatio=("ValidTrackingRatio", "mean"))
                    .reset_index())
    by_condition["RetentionPercent"] = 100 * by_condition["IncludedTrials"] / by_condition["RegisteredTrials"]
    reason_table = (base.loc[~included].assign(Reason=base.loc[~included, "EyeStatus"].str.split(";"))
                    .explode("Reason").groupby(["WWR", "Complexity", "Block", "Reason"]).size()
                    .rename("Trials").reset_index())
    overall = pd.DataFrame([{
        "RegisteredParticipants": base["Participant"].nunique(),
        "RegisteredTrials": len(base),
        "IncludedParticipants": base.loc[included, "Participant"].nunique(),
        "IncludedTrials": int(included.sum()),
        "RetentionPercent": 100 * included.mean() if len(base) else np.nan,
    }])
    return {"trials": base, "by_condition": by_condition, "reasons": reason_table, "overall": overall}


def shared_eeg_sample(frames: dict[int, pd.DataFrame]) -> pd.DataFrame:
    keys = ["Participant", "GlobalTrialOrder"]
    design = ["WWR", "Complexity", "Block", "OrderGroup", "ExperienceGroup"]
    if set(frames) != set(TRIMS):
        raise StageBlockedError("Expected four EEG onset trims")
    reference = None
    for trim in TRIMS:
        frame = frames[trim]
        if frame.empty or frame.duplicated(keys).any() or frame[keys].isna().any().any():
            raise StageBlockedError(f"Empty, missing or duplicate EEG trial keys at trim {trim}")
        if "onset_trim_s" in frame and not frame["onset_trim_s"].eq(trim).all():
            raise StageBlockedError(f"Wrong onset_trim_s for trim {trim}")
        current = frame.set_index(keys)[design].sort_index()
        if reference is not None and not current.equals(reference):
            raise StageBlockedError(f"EEG trial keys or design differ across trims at trim {trim}")
        reference = current
    return frames[0]


def total_power_inputs(frames: dict[int, pd.DataFrame]) -> tuple[dict[int, pd.DataFrame], pd.DataFrame]:
    """R04: total = absolute / relative; the three bands must imply the same total."""
    out, qa_rows = {}, []
    for trim, frame in frames.items():
        frame = frame.copy()
        for roi in ROIS:
            implied = []
            for band in BANDS:
                absolute = pd.to_numeric(frame[f"{roi}_{band}_absolute"], errors="coerce")
                relative = pd.to_numeric(frame[f"{roi}_{band}_relative"], errors="coerce")
                implied.append(absolute / relative)
            stacked = np.vstack([series.to_numpy(float) for series in implied])
            total = stacked.mean(axis=0)
            spread = (stacked.max(axis=0) - stacked.min(axis=0)) / total
            if not np.all(np.isfinite(total)) or np.any(total <= 0):
                raise StageBlockedError(f"Non-positive or missing derived total power ({roi}, trim {trim})")
            frame[f"{roi}_total_1_45_absolute"] = total
            frame[f"log10_{roi}_total_1_45_absolute"] = np.log10(total)
            qa_rows.append({"onset_trim_s": trim, "roi": roi, "rows": len(frame),
                            "max_relative_band_disagreement": float(np.max(spread)),
                            "status": "consistent" if np.max(spread) < 1e-8 else "inconsistent"})
        out[trim] = frame
    qa = pd.DataFrame(qa_rows)
    if qa["status"].ne("consistent").any():
        raise StageBlockedError("Bands imply different 1-45 Hz totals; relative power was not "
                                "computed with a shared denominator")
    return out, qa


def _stage_r_support(stage: Path, repo_root: Path) -> None:
    for name in EEG_R_FILES:
        shutil.copyfile(repo_root / "analysis/r" / name, stage / name)


def run_eeg_total_models(config: dict[str, Any], frames: dict[int, pd.DataFrame], contract: Path,
                         outdir: Path, repo_root: Path) -> pd.DataFrame:
    """R05: production eeg_audit.R (unchanged) on the derived total-power outcomes."""
    from paper_analysis.teacher.runtime_lock import locked_r_environment

    spec = pd.DataFrame([{"outcome": f"log10_{roi}_total_1_45_absolute", "metric": f"{roi}_total_1_45",
                          "scale": "log10_total_power", "core": False} for roi in ROIS])
    tables = []
    scratch = repo_root / ".codex_tmp"
    scratch.mkdir(exist_ok=True)
    for trim, frame in frames.items():
        dest = outdir / "R05_eeg_total_power_models" / f"trim_{trim}s"
        dest.mkdir(parents=True)
        frame.to_csv(dest / "input.csv", index=False, encoding="utf-8-sig")
        spec.to_csv(dest / "outcomes.csv", index=False)
        with tempfile.TemporaryDirectory(prefix="r1_eeg_", dir=scratch) as temporary:
            stage = Path(temporary)
            shutil.copyfile(dest / "input.csv", stage / "input.csv")
            shutil.copyfile(dest / "outcomes.csv", stage / "outcomes.csv")
            shutil.copyfile(contract, stage / "contract.json")
            _stage_r_support(stage, repo_root)
            with (dest / "R_execution.log").open("w", encoding="utf-8") as log:
                subprocess.run([config["rscript"], "eeg_audit.R", "input.csv", ".", "outcomes.csv", "contract.json"],
                               cwd=stage, stdout=log, stderr=subprocess.STDOUT, check=True,
                               env=locked_r_environment(repo_root))
            for name in ("factor_tests.csv", "coefficients.csv", "diagnostics.csv", "R_session_info.txt"):
                if (stage / name).is_file():
                    shutil.copyfile(stage / name, dest / name)
        table = pd.read_csv(dest / "factor_tests.csv")
        diagnostics = pd.read_csv(dest / "diagnostics.csv")
        table["onset_trim_s"] = trim
        table = table.merge(diagnostics.loc[diagnostics["model"].eq("Model1"),
                                            ["outcome", "converged", "singular", "rank_deficient", "cr2_status"]],
                            on="outcome", how="left")
        tables.append(table)
    return pd.concat(tables, ignore_index=True)


def occipital_theta_table(family_factors: pd.DataFrame, total_tests: pd.DataFrame | None) -> pd.DataFrame:
    """R05: C1-C0 for occipital theta on three scales across the onset trims."""
    sealed = family_factors.loc[family_factors["term"].eq("Complexity") & family_factors["model"].eq("Model1")]
    parts = []
    for family, outcome, label in (("factor_core_relative", "O_theta_relative", "relative theta power (1-45 Hz)"),
                                   ("factor_expanded_absolute", "log10_O_theta_absolute", "log10 absolute theta power")):
        part = sealed.loc[sealed["family_id"].eq(family) & sealed["outcome"].eq(outcome)]
        parts.append(pd.DataFrame({
            "Measure": label, "onset_trim_s": part["onset_trim_s"], "estimate_C1_minus_C0": part["estimate"],
            "CI_low": part["CI_low"], "CI_high": part["CI_high"], "p": part["p.value"], "joint_q": part["joint_q"],
            "family": family, "source": "sealed family_factors.csv"}))
    if total_tests is not None and len(total_tests):
        part = total_tests.loc[total_tests["term"].eq("Complexity")
                               & total_tests["outcome"].eq("log10_O_total_1_45_absolute")]
        parts.append(pd.DataFrame({
            "Measure": "log10 total power 1-45 Hz (relative-power denominator)", "onset_trim_s": part["onset_trim_s"],
            "estimate_C1_minus_C0": part["estimate"], "CI_low": part["CI_low"], "CI_high": part["CI_high"],
            "p": part["p.value"], "joint_q": np.nan, "family": "revision_companion_unregistered",
            "source": "production eeg_audit.R on derived total power"}))
    out = pd.concat(parts, ignore_index=True)
    out["analysis_status"] = "post hoc factor-level analysis"
    return out.sort_values(["family", "onset_trim_s"]).reset_index(drop=True)


def _describe_rows(frame: pd.DataFrame, by: list[str], measures: list[str], sample: str) -> list[dict]:
    rows = []
    for key, sub in frame.groupby(by, sort=True):
        key = key if isinstance(key, tuple) else (key,)
        for measure in measures:
            values = pd.to_numeric(sub[measure], errors="coerce")
            ok = values.dropna()
            rows.append({**dict(zip(by, key)), "Sample": sample, "Measure": measure, "Trials": len(sub),
                         "TrialsWithValue": len(ok),
                         "Participants": int(sub.loc[values.notna(), "Participant"].nunique()),
                         "Mean": ok.mean() if len(ok) else np.nan,
                         "SD": ok.std(ddof=1) if len(ok) > 1 else np.nan,
                         "Median": ok.median() if len(ok) else np.nan,
                         "Q1": ok.quantile(0.25) if len(ok) else np.nan,
                         "Q3": ok.quantile(0.75) if len(ok) else np.nan,
                         "Min": ok.min() if len(ok) else np.nan, "Max": ok.max() if len(ok) else np.nan})
    return rows


def tracking_quality(status: pd.DataFrame, seconds: pd.DataFrame) -> pd.DataFrame:
    """R06t: tracking quality by condition x round, separately for retained and non-retained trials.

    Retention alone cannot show loss *within* retained trials (e.g. while turned to a
    lateral window); the valid-tracking ratio and the valid scene fixation time can.
    """
    keys = ["Participant", "GlobalTrialOrder"]
    frame = status.merge(seconds[keys + ["RecordingDuration_s", "ValidSceneFixation_s"]], on=keys,
                         how="left", validate="one_to_one")
    timing = [c for c in ("ValidTrackingDuration_s", "GapDuration_s") if c in frame and frame[c].notna().any()]
    by = ["WWR", "Complexity", "Block"]
    rows = []
    groups = (("retained_primary", frame.loc[frame["Included"]],
               ["ValidTrackingRatio", "RecordingDuration_s", "ValidSceneFixation_s", *timing]),
              ("not_retained_ratio_available", frame.loc[~frame["Included"] & frame["ValidTrackingRatio"].notna()],
               ["ValidTrackingRatio", *timing]))
    for sample, sub, measures in groups:
        if sub.empty:
            continue
        sub = sub.assign(Block=sub["Block"].astype(str))
        rows += _describe_rows(sub, by, measures, sample)
        rows += _describe_rows(sub.assign(Block="both"), by, measures, sample)
    return pd.DataFrame(rows)


def sequence_counts(eye_primary: pd.DataFrame, eeg_common: pd.DataFrame,
                    questionnaire: pd.DataFrame | None, registered: pd.DataFrame) -> pd.DataFrame:
    rows = []
    sources = [("registered_all", registered), ("eye_primary", eye_primary), ("eeg_common_qc", eeg_common)]
    if questionnaire is not None:
        sources.append(("questionnaire_manuscript", questionnaire))
    for modality, frame in sources:
        people = frame.drop_duplicates("Participant")
        if "OrderGroup" not in people:
            rows.append({"Modality": modality, "OrderGroup": "not recorded", "Participants": int(len(people))})
            continue
        for level, count in people["OrderGroup"].astype(str).value_counts().sort_index().items():
            rows.append({"Modality": modality, "OrderGroup": level, "Participants": int(count)})
        rows.append({"Modality": modality, "OrderGroup": "total", "Participants": int(len(people))})
    return pd.DataFrame(rows)


# Timestamp-based columns written by the eye QC (paper_analysis.teacher.eye.timestamp_tracking_metrics),
# renamed here with the seconds suffix used by the revision tables.
TIMESTAMP_COLUMNS = {"ValidTrackingDuration": "ValidTrackingDuration_s", "MappedSampleDuration": "MappedSampleDuration_s",
                     "MeanSampleInterval": "SampleInterval_s",
                     "GapDuration": "GapDuration_s", "GapCount": "GapCount",
                     "GapDuration_gt6ms": "GapDuration_gt6ms_s", "GapDuration_gt50ms": "GapDuration_gt50ms_s",
                     "GapDuration_gt100ms": "GapDuration_gt100ms_s", "RepeatedTimestamps": "RepeatedTimestamps"}
TIMESTAMP_BASIS = ("measured from per-sample timestamps: valid samples x mean regular interval; "
                   "mapped time = all exported samples x the same interval; "
                   "gaps = intervals > 12 ms (rows absent from the export), reported separately")


def valid_tracking_duration(qc: pd.DataFrame) -> pd.DataFrame:
    """Valid tracking time and gap time in seconds, copied from the eye QC.

    The eye QC measures both from the per-sample timestamps of each trial, so every trial
    with usable timestamps has a value and no acceptance threshold is applied. A QC
    written before these columns existed has none: the values stay NA with that reason
    rather than being approximated from the recording span, which gaps would inflate.
    """
    keys = ["Participant", "GlobalTrialOrder"]
    frame = qc.drop_duplicates(keys)
    out = frame[keys].copy()
    if "ValidTrackingDuration" not in frame:
        for column in TIMESTAMP_COLUMNS.values():
            out[column] = np.nan
        out["ValidTrackingDuration_status"] = ("not available: the eye QC predates timestamp-based durations; "
                                               "rerun the eye stage")
        return out
    for source, target in TIMESTAMP_COLUMNS.items():
        out[target] = pd.to_numeric(frame[source], errors="coerce").to_numpy() if source in frame else np.nan
    stated = frame["TimestampStatus"].astype(str) if "TimestampStatus" in frame else pd.Series("measured", index=frame.index)
    out["ValidTrackingDuration_status"] = np.where(
        out["ValidTrackingDuration_s"].notna(), TIMESTAMP_BASIS, stated.to_numpy())
    return out


def trial_table(seconds: pd.DataFrame, status: pd.DataFrame, qc: pd.DataFrame, trial_level: pd.DataFrame,
                trial_aoi: pd.DataFrame) -> pd.DataFrame:
    """R01f: one row per primary trial with design, QC, seconds, shares and visit flags.

    Every value is copied from a sealed table; nothing is re-estimated, except valid
    tracking duration, derived as documented in ``valid_tracking_duration``.
    """
    keys = ["Participant", "GlobalTrialOrder"]
    design = [c for c in ("PositionWithinBlock", "OrderGroup", "EyeStatus") if c in status]
    frame = seconds.merge(status[keys + design], on=keys, how="left", validate="one_to_one")
    qc_columns = [c for c in qc.columns if c in ("ValidTrackingRatio", "SoftwareTrackingRatio", "TotalSamples",
                                                  "ValidSamples", "ConservationPass")
                  or str(c).startswith("TrackingPass")]
    frame = frame.merge(qc[keys + qc_columns].drop_duplicates(keys), on=keys, how="left", validate="one_to_one")
    level = [c for c in ("AOIImageID", "ExperienceGroup", "Gender", *CORE_OUTCOMES) if c in trial_level]
    frame = frame.merge(trial_level[keys + level].drop_duplicates(keys), on=keys, how="left", validate="one_to_one")
    if "Visited" in trial_aoi:
        visits = trial_aoi.loc[trial_aoi["AOICategory"].isin(["Table", "Window", "Equipment"])].pivot_table(
            index=keys, columns="AOICategory", values="Visited", aggfunc="first")
        visits.columns = [f"{c}_Visited" for c in visits.columns]
        frame = frame.merge(visits.reset_index(), on=keys, how="left", validate="one_to_one")
        if "Equipment_Visited" in frame:
            frame.loc[frame["Complexity"].eq("C0"), "Equipment_Visited"] = np.nan
    frame = frame.merge(valid_tracking_duration(qc), on=keys, how="left", validate="one_to_one")
    # AOI time per second of mapped gaze samples (A01, for Command 01 section 3). Not per second of
    # valid tracking: a fixation counts in full when any of its samples passes the validity rule,
    # so fixation time and valid-sample time cover different samples and their ratio can exceed 1.
    # Fixations are detected on the exported samples, so their time is the matching denominator.
    for measure, name in (("Table_s", "Table"), ("Window_s", "Window"), ("ValidSceneFixation_s", "ValidSceneFixation")):
        if measure in frame:
            frame[f"{name}_per_MappedTime"] = frame[measure] / frame["MappedSampleDuration_s"].where(
                frame["MappedSampleDuration_s"].gt(0))
    frame["DataSource"] = ("05_trial_AOI_level_data (seconds); 02_trial_quality_control (QC); "
                           "06_trial_level_eye_tracking_data (shares, outcomes)")
    return frame


def participant_condition(trials: pd.DataFrame, measures: list[str]) -> pd.DataFrame:
    """R01g: participant x condition means (the unit of every condition statistic)."""
    present = [m for m in measures if m in trials]
    grouped = trials.groupby(["Participant", "WWR", "Complexity"])
    out = grouped[present].mean().reset_index()
    counts = grouped.size().rename("Trials").reset_index()
    return out.merge(counts, on=["Participant", "WWR", "Complexity"], validate="one_to_one")


def _bootstrap_weights(participants: int, iterations: int = BOOTSTRAP_ITERATIONS,
                       seed: int = BOOTSTRAP_SEED) -> np.ndarray:
    """Multiplicity of each participant in each resample; all records of a participant move together."""
    rng = np.random.default_rng(seed)
    return rng.multinomial(participants, np.full(participants, 1.0 / participants), size=iterations)


def _weighted_means(weights: np.ndarray, values: np.ndarray) -> np.ndarray:
    present = np.isfinite(values)
    numerator = weights @ np.where(present, values, 0.0)
    denominator = weights @ present.astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(denominator > 0, numerator / denominator, np.nan)


def _percentile_ci(draws: np.ndarray) -> tuple[float, float, int]:
    finite = draws[np.isfinite(draws)]
    if not len(finite):
        return np.nan, np.nan, 0
    low, high = np.percentile(finite, [2.5, 97.5])
    return float(low), float(high), int(len(finite))


def _t_summary(values: pd.Series) -> dict[str, float]:
    values = pd.to_numeric(values, errors="coerce").dropna()
    n = len(values)
    mean = values.mean() if n else np.nan
    sd = values.std(ddof=1) if n > 1 else np.nan
    se = sd / np.sqrt(n) if n > 1 else np.nan
    margin = se * _t975(n - 1) if n > 1 else np.nan
    return {"N": n, "Mean": mean, "SD": sd, "SE": se, "CI95Low": mean - margin, "CI95High": mean + margin,
            "Median": values.median() if n else np.nan, "Q1": values.quantile(0.25) if n else np.nan,
            "Q3": values.quantile(0.75) if n else np.nan}


def seconds_descriptives(trials: pd.DataFrame, measures: list[str], *, iterations: int = BOOTSTRAP_ITERATIONS,
                         seed: int = BOOTSTRAP_SEED) -> dict[str, pd.DataFrame]:
    """R01h-R01j: condition descriptives and WWR differences, participants as the sampling unit.

    Condition values are means of participant x condition means (the Fig. 7 convention).
    The bootstrap resamples participants with all their records; one set of resamples is
    shared by every statistic so that differences are computed within the same resample.
    Differences are descriptive and are not adjusted model contrasts.
    """
    per = participant_condition(trials, measures)
    present = [m for m in measures if m in per]
    people = sorted(per["Participant"].unique())
    conditions = [(c, w) for c in ("C0", "C1") for w in ("WWR15", "WWR45", "WWR75")]
    weights = _bootstrap_weights(len(people), iterations, seed)
    trial_counts = trials.groupby(["WWR", "Complexity"]).size()
    method = f"percentile; participant cluster bootstrap, {iterations} resamples, seed {seed}"
    rows, differences, paired = [], [], []
    for measure in present:
        wide = per.pivot_table(index="Participant", columns=["Complexity", "WWR"], values=measure,
                               aggfunc="first").reindex(index=people)
        matrix = {cw: wide[cw].to_numpy(float) if cw in wide.columns else np.full(len(people), np.nan)
                  for cw in conditions}
        draws = {cw: _weighted_means(weights, matrix[cw]) for cw in conditions}
        for complexity, wwr in conditions:
            values = pd.Series(matrix[(complexity, wwr)])
            low, high, valid = _percentile_ci(draws[(complexity, wwr)])
            stats = _t_summary(values)
            rows.append({"WWR": wwr, "Complexity": complexity, "Measure": measure,
                         "NParticipants": stats["N"],
                         "NTrials": int(pd.to_numeric(trials.loc[trials["WWR"].eq(wwr)
                                                                 & trials["Complexity"].eq(complexity), measure],
                                                      errors="coerce").notna().sum()),
                         "TrialsInCondition": int(trial_counts.get((wwr, complexity), 0)),
                         **{k: stats[k] for k in ("Mean", "SD", "SE", "Median", "Q1", "Q3", "CI95Low", "CI95High")},
                         "CI95Method": "t distribution over participant means",
                         "BootCI95Low": low, "BootCI95High": high, "BootValid": valid,
                         "BootIterations": iterations, "BootMethod": method})
        for complexity in ("C0", "C1"):
            for first, second in WWR_STEPS:
                a, b = matrix[(complexity, first)], matrix[(complexity, second)]
                label = f"{second} - {first}"
                low, high, valid = _percentile_ci(draws[(complexity, second)] - draws[(complexity, first)])
                differences.append({
                    "Complexity": complexity, "Measure": measure, "Contrast": label,
                    "Type": "difference of condition means",
                    "NParticipantsFirst": int(np.isfinite(a).sum()), "NParticipantsSecond": int(np.isfinite(b).sum()),
                    "NPairs": np.nan, "Estimate": np.nanmean(b) - np.nanmean(a) if np.isfinite(a).any()
                    and np.isfinite(b).any() else np.nan, "SD": np.nan, "CI95Low": np.nan, "CI95High": np.nan,
                    "BootCI95Low": low, "BootCI95High": high, "BootValid": valid, "BootMethod": method,
                    "Note": "descriptive; not an adjusted model contrast"})
                diff = b - a
                both = np.isfinite(diff)
                stats = _t_summary(pd.Series(diff[both]))
                low, high, valid = _percentile_ci(_weighted_means(weights, np.where(both, diff, np.nan)))
                differences.append({
                    "Complexity": complexity, "Measure": measure, "Contrast": label,
                    "Type": "paired difference (same participant)",
                    "NParticipantsFirst": int(np.isfinite(a).sum()), "NParticipantsSecond": int(np.isfinite(b).sum()),
                    "NPairs": stats["N"], "Estimate": stats["Mean"], "SD": stats["SD"],
                    "CI95Low": stats["CI95Low"], "CI95High": stats["CI95High"],
                    "BootCI95Low": low, "BootCI95High": high, "BootValid": valid, "BootMethod": method,
                    "Note": "descriptive; participants with both conditions only"})
                for person, x, y in zip(people, a, b):
                    if np.isfinite(x) and np.isfinite(y):
                        paired.append({"Participant": person, "Complexity": complexity, "Measure": measure,
                                       "Contrast": label, "First": x, "Second": y, "Difference": y - x})
    return {"participant_condition": per, "descriptives": pd.DataFrame(rows),
            "differences": pd.DataFrame(differences), "paired": pd.DataFrame(paired)}


def fixation_event_audit(events: pd.DataFrame | None, conflicts: pd.DataFrame | None,
                         exclusions: pd.DataFrame) -> pd.DataFrame:
    """R01k: what the sealed de-duplication did (one row per check)."""
    rule = ("eye.deduplicate_fixations: rows sharing a Fixation Index within a trial form one event; "
            "coordinates = median, duration = maximum; a coordinate range above the tolerance is a conflict "
            "and excludes the trial")
    rows = [{"Check": "De-duplication rule", "Value": np.nan, "Status": "documented", "Detail": rule}]
    reasons = exclusions["Reason"].astype(str) if "Reason" in exclusions else pd.Series(dtype=str)
    for check, pattern in (("Trials excluded for fixation coordinate conflict", "fixation_coordinate_conflict"),
                           ("Trials excluded for share conservation failure", "attention_share_conservation_failed"),
                           ("Trials with missing eye CSV", "missing_eye_csv")):
        rows.append({"Check": check, "Value": int(reasons.str.contains(pattern).sum()), "Status": "counted",
                     "Detail": "03_exclusion_log"})
    if conflicts is None:
        rows.append({"Check": "Coordinate conflict records", "Value": np.nan, "Status": "source not available",
                     "Detail": OPTIONAL_EYE_FILES["conflicts"]})
    else:
        rows.append({"Check": "Coordinate conflict records", "Value": len(conflicts), "Status": "counted",
                     "Detail": OPTIONAL_EYE_FILES["conflicts"]})
    if events is None:
        rows.append({"Check": "Event-level checks", "Value": np.nan, "Status": "source not available",
                     "Detail": OPTIONAL_EYE_FILES["events"]})
        return pd.DataFrame(rows)
    keys = [c for c in ("Participant", "GlobalTrialOrder", "FixationIndex") if c in events]
    x = pd.to_numeric(events.get("FixationX"), errors="coerce")
    y = pd.to_numeric(events.get("FixationY"), errors="coerce")
    duration = pd.to_numeric(events.get("FixationDuration"), errors="coerce")
    rows += [
        {"Check": "Events after de-duplication", "Value": len(events), "Status": "counted", "Detail": ""},
        {"Check": "Duplicate event keys after de-duplication", "Value": int(events.duplicated(keys).sum())
         if len(keys) == 3 else np.nan, "Status": "counted" if len(keys) == 3 else "key columns missing",
         "Detail": "Participant, GlobalTrialOrder, FixationIndex"},
        {"Check": "Events with missing coordinates", "Value": int((x.isna() | y.isna()).sum()), "Status": "counted",
         "Detail": "FixationX/FixationY"},
        {"Check": "Events with negative coordinates", "Value": int((x.lt(0) | y.lt(0)).sum()), "Status": "counted",
         "Detail": "outside the mapped image"},
        {"Check": "Events with non-positive duration", "Value": int(duration.le(0).sum()), "Status": "counted",
         "Detail": "FixationDuration"},
        {"Check": "Events flagged as coordinate conflict", "Value": int(events.get(
            "FixationCoordinateConflict", pd.Series(dtype=bool)).map(is_truthy).sum()), "Status": "counted",
         "Detail": "FixationCoordinateConflict"},
    ]
    if "AOICategory" in events:
        for category, count in events["AOICategory"].astype(str).value_counts().sort_index().items():
            rows.append({"Check": f"Events classified {category}", "Value": int(count), "Status": "counted",
                         "Detail": "OffStimulus = outside the valid scene"})
    return pd.DataFrame(rows)


def enrich_status(trials: pd.DataFrame, qc: pd.DataFrame, trial_level: pd.DataFrame) -> pd.DataFrame:
    """Add the sealed QC fields and participant attributes to every registered trial (R06d)."""
    keys = ["Participant", "GlobalTrialOrder"]
    qc_columns = [c for c in qc.columns if c in ("SoftwareTrackingRatio", "TotalSamples", "ValidSamples",
                                                  "RecordingDuration") or str(c).startswith("TrackingPass")]
    out = trials.merge(qc[keys + qc_columns].drop_duplicates(keys), on=keys, how="left", validate="one_to_one")
    recorded = out[keys].merge(qc[keys].drop_duplicates(), on=keys, how="left", indicator=True)["_merge"]
    reasons = out["EyeStatus"].astype(str)
    out["RawFileStatus"] = np.where(reasons.str.contains("missing_eye_csv"), "missing",
                                    np.where(recorded.eq("both").to_numpy(), "present (processed by eye QC)",
                                             "not in eye QC (no file found or not an eye candidate)"))
    out["Ratio_ge_0.60"] = out["ValidTrackingRatio"].ge(0.60).where(out["ValidTrackingRatio"].notna())
    people = out.groupby("Participant")["Included"].transform("any")
    out["ParticipantHasRetainedTrial"] = people
    out["ExclusionLevel"] = np.where(out["Included"], "retained",
                                     np.where(~people, "participant without any retained trial",
                                              "single trial excluded"))
    attributes = [c for c in ("ExperienceGroup", "Gender") if c in trial_level]
    if attributes:
        lookup = trial_level.drop_duplicates("Participant").set_index("Participant")[attributes]
        for column in attributes:
            out[column] = out["Participant"].map(lookup[column])
        out["AttributeSource"] = np.where(out["Participant"].isin(lookup.index), "06_trial_level_eye_tracking_data",
                                          "not available in the eye tables")
    return out


def retention_margins(trials: pd.DataFrame, reasons: pd.DataFrame) -> pd.DataFrame:
    """R06r: retention by condition, round, condition x round, participant and overall,
    against the registered denominator and against the eye-sample participants only."""
    frame = trials.assign(Block=trials["Block"].astype(str))
    eye_people = set(frame.loc[frame["Included"], "Participant"])
    margins = {"overall": [], "condition": ["WWR", "Complexity"], "round": ["Block"],
               "condition_round": ["WWR", "Complexity", "Block"], "participant": ["Participant"]}
    logged = frame["EyeStatus"].where(~frame["Included"]).fillna("")
    frame = frame.assign(HasLoggedReason=logged.ne("") & ~logged.isin(["not_eye_candidate_or_no_file",
                                                                         "excluded_unspecified"]),
                         ReasonMentions=logged.map(lambda v: len([r for r in v.split(";") if r]) if v else 0))
    rows = []
    for denominator, sub in (("all_registered", frame), ("eye_sample_participants",
                                                         frame.loc[frame["Participant"].isin(eye_people)])):
        for margin, by in margins.items():
            groups = [((), sub)] if not by else sub.groupby(by, sort=True)
            for key, part in groups:
                key = key if isinstance(key, tuple) else (key,)
                included = int(part["Included"].sum())
                rows.append({"Margin": margin, "Denominator": denominator, **dict(zip(by, key)),
                             "RegisteredParticipants": part["Participant"].nunique(),
                             "RegisteredTrials": len(part), "IncludedTrials": included,
                             "ExcludedTrials": len(part) - included,
                             "RetentionPercent": 100 * included / len(part) if len(part) else np.nan,
                             "ExcludedWithLoggedReason": int(part["HasLoggedReason"].sum()),
                             "ReasonMentions": int(part["ReasonMentions"].sum())})
    out = pd.DataFrame(rows)
    out["CountsConsistent"] = (out["IncludedTrials"] + out["ExcludedTrials"]).eq(out["RegisteredTrials"]) \
        & out["ReasonMentions"].ge(out["ExcludedWithLoggedReason"])
    return out


def _write(frame: pd.DataFrame, path: Path) -> Path:
    frame.to_csv(path, index=False, encoding="utf-8-sig")
    return path


def _verify_refit(outdir: Path, family_a: pd.DataFrame, tolerance: float) -> pd.DataFrame:
    refit = pd.read_csv(outdir / "R02a_refit_fixed_effects.csv")
    refit = refit.loc[refit["model"].eq("teacher_eye_ordered_beta_mixed")]
    sealed = family_a.loc[family_a["outcome"].isin(["TableShare", "WindowShare"])]
    return compare_coefficients(refit, sealed, tolerance, "ordered beta", ("TableShare", "WindowShare"))


def keys_from_outputs(results: dict[str, pd.DataFrame]) -> dict[str, float]:
    keys: dict[str, float] = {}
    overall = results["retention_overall"].iloc[0]
    keys["Eye|Sample|participants"] = float(overall["IncludedParticipants"])
    keys["Eye|Sample|trials"] = float(overall["IncludedTrials"])
    keys["Eye|Registered|participants"] = float(overall["RegisteredParticipants"])
    keys["Eye|Registered|trials"] = float(overall["RegisteredTrials"])
    for row in results["share_summary"].itertuples():
        keys[f"Eye|{row.Complexity}|{row.WWR}|{row.Measure}|pct"] = 100 * float(row.Mean)
    for row in results["seconds"].itertuples():
        keys[f"Eye|{row.Complexity}|{row.WWR}|{row.Measure}|mean"] = float(row.Mean)
    theta = results.get("theta")
    if theta is not None:
        for row in theta.itertuples():
            stem = f"EEG|trim{int(row.onset_trim_s)}|{row.family}|O_theta|Complexity|"
            keys[stem + "estimate"] = float(row.estimate_C1_minus_C0)
            keys[stem + "ci_low"] = float(row.CI_low)
            keys[stem + "ci_high"] = float(row.CI_high)
            if pd.notna(row.joint_q):
                keys[stem + "joint_q"] = float(row.joint_q)
    common = results.get("eeg_common")
    if common is not None:
        keys["EEG|common|participants"] = float(common["Participant"].nunique())
        keys["EEG|common|trials"] = float(len(common.drop_duplicates(["Participant", "GlobalTrialOrder"])))
    return keys


def _report(outdir: Path, summary: dict[str, Any], reconciliation: pd.DataFrame | None) -> None:
    lines = ["# Reviewer 1 evidence (revision batch 1)", "", f"- 状态：{summary['status']}"]
    for key in ("eye_participants", "eye_trials", "refit_status", "total_power_status"):
        if key in summary:
            lines.append(f"- {key}: {summary[key]}")
    if reconciliation is not None and len(reconciliation):
        lines.append(f"- 与论文核对：{reconciliation['Status'].value_counts().to_dict()}")
        bad = reconciliation.loc[reconciliation["Status"].ne("match")]
        if len(bad):
            lines += ["", "| Key | 论文 | 计算 | 状态 |", "|---|---|---|---|"]
            for row in bad.itertuples():
                value = "" if row.Computed is None or pd.isna(row.Computed) else f"{row.Computed:.6g}"
                lines.append(f"| {row.Key} | {row.ManuscriptValue} | {value} | {row.Status} |")
    lines += ["", "R05 中总功率行不属于已注册的 FDR 检验族，只作为解释相对功率变化的伴随结果。",
              "所有结果均为事后分析证据，不替代主模型结论。"]
    (outdir / "R00_reviewer_r1_evidence_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(config: dict[str, Any], outdir: str | Path, repo_root: str | Path, *, r_required: bool = True) -> dict[str, Any]:
    outdir, repo_root = Path(outdir), Path(repo_root)
    if outdir.exists() and any(outdir.iterdir()):
        raise StageBlockedError(f"Output directory {outdir} is not empty; existing results are protected")
    outdir.mkdir(parents=True, exist_ok=True)
    settings = config.get("r1_evidence", {})
    eye, eeg = _eye_files(config), _eeg_files(config)
    inputs = [config["trial_order_mapping"], *eye.values(), *eeg.values()]
    if config.get("questionnaire_sample_decision"):
        inputs.append(config["questionnaire_sample_decision"])
    optional = {name: Path(config["eye_stage2_dir"]) / filename for name, filename in OPTIONAL_EYE_FILES.items()}
    inputs += [str(path) for path in optional.values() if path.is_file()]
    write_input_hashes(outdir, inputs)

    qc = _canonical(read_table(eye["qc"]))
    trial_level = _canonical(read_table(eye["trial_level"]))
    trial_aoi = _canonical(read_table(eye["trial_aoi"]))
    exclusions = _canonical(read_table(eye["exclusions"])) if eye["exclusions"].is_file() else pd.DataFrame(
        columns=["Participant", "GlobalTrialOrder", "Reason"])
    model_input = _canonical(pd.read_csv(eye["model_input"], encoding="utf-8-sig"))
    mapping = _canonical(read_table(config["trial_order_mapping"]))
    results: dict[str, Any] = {}
    summary: dict[str, Any] = {"status": "running"}

    seconds = fixation_seconds(trial_aoi, qc, trial_level)
    _write(seconds["summary"], outdir / "R01a_fixation_seconds_by_condition.csv")
    _write(seconds["trials"], outdir / "R01b_fixation_seconds_trial_level.csv")
    _write(seconds["qa"], outdir / "R01c_fixation_seconds_QA.csv")
    results["seconds"] = seconds["summary"]
    events = _canonical(read_table(optional["events"])) if optional["events"].is_file() else None
    conflicts = read_table(optional["conflicts"]) if optional["conflicts"].is_file() else None
    _write(fixation_event_audit(events, conflicts, exclusions), outdir / "R01k_fixation_deduplication_audit.csv")
    primary = trial_level.loc[trial_level["IncludedPrimary"].map(is_truthy)]
    share = _condition_mean_table(primary, ["TableShare", "WindowShare", "RawCompetition"])
    _write(share, outdir / "R01d_share_by_condition_participant_means.csv")
    results["share_summary"] = share

    zero = zero_window_and_n(model_input)
    _write(zero["zero"], outdir / "R03a_zero_window_fixation_by_condition_round.csv")
    _write(zero["model_n"], outdir / "R03b_model_sample_sizes.csv")

    kept = retention(mapping, qc, trial_level, exclusions)
    kept["trials"] = enrich_status(kept["trials"], qc, trial_level)
    full = trial_table(seconds["trials"], kept["trials"], qc, trial_level, trial_aoi)
    _write(full, outdir / "R01f_trial_table_primary.csv")
    described = seconds_descriptives(full, TFD_MEASURES,
                                     iterations=int(settings.get("bootstrap_iterations", BOOTSTRAP_ITERATIONS)),
                                     seed=int(settings.get("bootstrap_seed", BOOTSTRAP_SEED)))
    _write(described["participant_condition"], outdir / "R01g_participant_condition_means.csv")
    _write(described["descriptives"], outdir / "R01h_seconds_descriptives_bootstrap.csv")
    _write(described["differences"], outdir / "R01i_WWR_differences_condition_and_paired.csv")
    _write(described["paired"], outdir / "R01j_paired_differences_participant_level.csv")
    _write(retention_margins(kept["trials"], kept["reasons"]), outdir / "R06r_retention_margins.csv")
    _write(kept["by_condition"], outdir / "R06a_eye_retention_by_condition_round.csv")
    _write(kept["reasons"], outdir / "R06b_eye_exclusion_reasons_by_condition_round.csv")
    _write(kept["overall"], outdir / "R06c_eye_retention_overall.csv")
    _write(kept["trials"], outdir / "R06d_eye_trial_status.csv")
    _write(tracking_quality(kept["trials"], seconds["trials"]), outdir / "R06t_tracking_quality_by_condition_round.csv")
    results["retention_overall"] = kept["overall"]
    summary["eye_participants"] = int(kept["overall"]["IncludedParticipants"].iloc[0])
    summary["eye_trials"] = int(kept["overall"]["IncludedTrials"].iloc[0])

    frames = {t: _canonical(pd.read_csv(eeg[f"trim_{t}"], encoding="utf-8-sig")) for t in TRIMS}
    total_frames, total_qa = total_power_inputs(frames)
    _write(total_qa, outdir / "R04_total_power_derivation_QA.csv")
    summary["total_power_status"] = "derived; bands consistent"
    summary["eeg_model_dir"] = str(Path(eeg["family_factors"]).parent)
    summary["eeg_analysis_contract"] = str(eeg["contract"])
    results["eeg_common"] = shared_eeg_sample(frames)
    eeg_common = results["eeg_common"]
    summary["eeg_trim_inputs_share_keys"] = True
    summary["eeg_participants"] = int(eeg_common["Participant"].nunique())
    summary["eeg_trials"] = len(eeg_common)
    family_factors = pd.read_csv(eeg["family_factors"])
    total_tests = None
    if r_required:
        from paper_analysis.teacher.r_runner import invoke_r
        invoke_r(config["rscript"], repo_root / EYE_R_SCRIPT, [str(eye["model_input"]), str(outdir)])
        refit = _verify_refit(outdir, pd.read_csv(eye["family_a"]), float(settings.get("refit_tolerance", 1e-6)))
        _write(refit, outdir / "R02e_refit_reproduction_check.csv")
        require_reproduction(refit, outdir, ["R02b_share_WWR_contrasts.csv", "R02c_share_WWR_contrasts_CR2.csv",
                                             "R02d_share_marginal_means.csv"])
        summary["refit_status"] = "reproduced"
        total_tests = run_eeg_total_models(config, total_frames, eeg["contract"], outdir, repo_root)
        _write(total_tests, outdir / "R05a_total_power_factor_tests.csv")
    theta = occipital_theta_table(family_factors, total_tests)
    _write(theta, outdir / "R05b_occipital_theta_relative_absolute_total.csv")
    expected_rows = 12 if r_required else 8
    if (len(theta) != expected_rows or theta.duplicated(["family", "onset_trim_s"]).any()
            or not theta.groupby("family")["onset_trim_s"].apply(lambda x: set(x) == set(TRIMS)).all()
            or not np.isfinite(theta[["estimate_C1_minus_C0", "CI_low", "CI_high", "p"]]).all().all()):
        raise StageBlockedError("Missing or invalid occipital theta contrasts in R05b")
    results["theta"] = theta

    questionnaire = None
    if config.get("questionnaire_sample_decision"):
        decision = pd.read_csv(config["questionnaire_sample_decision"], encoding="utf-8-sig")
        decision = decision.loc[decision["IncludeQuestionnaireManuscript"].map(is_truthy)]
        questionnaire = mapping.loc[mapping["Participant"].isin(decision["participant_id"].astype(str))]
    order_lookup = mapping.drop_duplicates("Participant").set_index("Participant")["OrderGroup"] \
        if "OrderGroup" in mapping else pd.Series(dtype=str)
    eye_people = primary.assign(OrderGroup=primary["Participant"].map(order_lookup)) \
        if "OrderGroup" not in primary else primary
    _write(sequence_counts(eye_people, eeg_common, questionnaire, mapping), outdir / "R07_sequence_group_counts.csv")
    sequence = (mapping.groupby(["OrderGroup", "Block", "PositionWithinBlock", "WWR", "Complexity"])
                ["Participant"].nunique().rename("Participants").reset_index())
    sequence["UniqueConditionAtPosition"] = ~sequence.duplicated(
        ["OrderGroup", "Block", "PositionWithinBlock"], keep=False)
    _write(sequence, outdir / "R07b_presentation_order_by_round.csv")
    summary["sequence_consistent"] = bool(sequence["UniqueConditionAtPosition"].all())

    reconciliation = None
    manuscript = settings.get("manuscript", {})
    if manuscript:
        computed = keys_from_outputs(results)
        reconciliation = reconcile(targets_from_config(manuscript), computed)
        if not r_required:
            skipped = reconciliation["Status"].eq("missing_computed_value") & reconciliation["Key"].str.contains("revision_companion")
            reconciliation.loc[skipped, "Status"] = "not_run_r_skipped"
        summary["reconciliation"] = reconciliation["Status"].value_counts().to_dict()
        _write(reconciliation, outdir / "R09_manuscript_reconciliation.csv")
        pd.DataFrame(sorted(computed.items()), columns=["key", "value"]).to_csv(
            outdir / "R_key_results_all.csv", index=False, encoding="utf-8-sig")
    summary["status"] = "complete" if r_required else "python_complete_r_skipped"
    _report(outdir, summary, reconciliation)
    write_run_manifest(outdir, stage=STAGE, fingerprint=stage_fingerprint(STAGE, settings, inputs),
                       config_path=config["_config_path"], arguments={"r_required": r_required},
                       repo_root=repo_root, extra={"status": summary["status"],
                                                   "eye_r_script_sha256": file_sha256(repo_root / EYE_R_SCRIPT)})
    return summary
