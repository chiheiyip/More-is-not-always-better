"""Manuscript-aligned questionnaire analysis (reviewer revision, batch 0).

The submitted manuscript reports S1-S5 for 53 participants / 636 trials after
response-validity screening. The earlier teacher workflow analysed the
42-person EEG-valid cohort, which is not the manuscript sample. This stage:

Q01  response-validity indicators for every prepared participant
Q02  reconstruction of the unrecorded exclusion from reported statistics
Q03  explicit, configured sample decision (never inferred silently)
Q04  descriptive tables (Table 1, Table A.1, sex/group/sequence counts,
     position and global-trial profiles for Figs. B.1/B.2)
Q05-Q08  locked R inference (analysis/r/questionnaire_manuscript_analysis.R)
Q09  reconciliation of computed values against the manuscript's numbers
Q10  registry EEG-valid flag check against the current No-HF EEG cohort

Phase ``screen`` writes Q01/Q02 only and needs no sample decision.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from more_is_not_always_better.discovery import (
    _canonical_questionnaire_subject_id,
    _first_matching_column,
    _read_xlsx_first_sheet,
    _standardize_gender,
    load_questionnaire_long_from_wjx,
)
from paper_analysis.teacher.contracts import (
    normalize_complexity,
    normalize_order_group,
    normalize_participant_information,
    normalize_wwr,
)
from paper_analysis.teacher.state import (
    StageBlockedError,
    file_sha256,
    stage_fingerprint,
    write_input_hashes,
    write_run_manifest,
)
from paper_analysis.utils.io import is_truthy, read_table

from .experience import add_experience_level
from .holm_diagnostic import DEFAULT_WWR_FAMILY, run_diagnostic as holm_family_diagnostic
from .response_validity import screen_responses
from .sample_reconstruction import IPQ_ITEMS, ROUND_ITEMS, SCENE_ITEMS, reconstruct_exclusions
from .targets import reconcile, targets_from_config

STAGE = "questionnaire-manuscript"
R_SCRIPT = "analysis/r/questionnaire_manuscript_analysis.R"
PATH_KEYS = {"questionnaire_file", "participant_information", "trial_order_mapping",
             "outputs_root", "rscript", "revision_r_library"}
REVISION_RLIB_ENV = "PAPER_ANALYSIS_REVISION_RLIB"
EXCLUSION_MODES = {"explicit", "reconstructed_unique", "none"}


def load_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path).resolve()
    config = json.loads(config_path.read_text(encoding="utf-8-sig"))
    for key in PATH_KEYS:
        value = config.get(key)
        if isinstance(value, str) and value.strip() and key != "rscript":
            candidate = Path(value)
            config[key] = str(candidate if candidate.is_absolute() else (config_path.parent / candidate).resolve())
        elif key == "rscript" and isinstance(value, str) and value.strip():
            candidate = Path(value)
            if not candidate.is_absolute() and (config_path.parent / candidate).exists():
                config[key] = str((config_path.parent / candidate).resolve())
    config["_config_path"] = str(config_path)
    return config


def _settings(config: dict[str, Any]) -> dict[str, Any]:
    return config.get("questionnaire_manuscript", {})


def wwr_family(settings: dict[str, Any]) -> str:
    family = settings.get("holm_family", {}).get("wwr", DEFAULT_WWR_FAMILY)
    if family not in ("within_outcome", "same_contrast_across_outcomes", "all15"):
        raise StageBlockedError(f"Unknown questionnaire WWR Holm family: {family}")
    return family


def preflight(config: dict[str, Any]) -> dict[str, Any]:
    settings = _settings(config)
    checks = {"wwr_holm_family": wwr_family(settings)}
    for key in ("questionnaire_file", "participant_information", "trial_order_mapping"):
        value = config.get(key, "")
        checks[key] = {"path": value, "exists": bool(value) and Path(value).is_file()}
    mode = settings.get("exclusion", {}).get("mode", "explicit")
    checks["exclusion_mode"] = mode
    if mode not in EXCLUSION_MODES:
        raise StageBlockedError(f"Unknown exclusion mode {mode!r}; use one of {sorted(EXCLUSION_MODES)}")
    missing = [key for key, value in checks.items() if isinstance(value, dict) and not value["exists"]]
    if missing:
        raise StageBlockedError("Missing questionnaire-manuscript inputs: " + ", ".join(missing))
    checks["manuscript_targets"] = {
        "sample": bool(settings.get("manuscript", {}).get("sample")),
        "descriptives": len(settings.get("manuscript", {}).get("descriptives", {})),
        "results": len(settings.get("manuscript", {}).get("results", [])),
    }
    return checks


def _gender(value: object) -> str:
    return _standardize_gender(value)


def prepare_inputs(config: dict[str, Any]) -> dict[str, Any]:
    """Prepared 12-scene table for every questionnaire respondent."""
    settings = _settings(config)
    workbook = Path(config["questionnaire_file"])
    long = load_questionnaire_long_from_wjx(workbook)
    if long.empty:
        raise StageBlockedError("The questionnaire workbook produced no scene rows")
    long["participant_id"] = long["participant_id"].astype(str)
    expected = settings.get("expected_prepared", {})
    participants_prepared = long["participant_id"].nunique()
    if expected.get("participants") is not None and participants_prepared != int(expected["participants"]):
        raise StageBlockedError(
            f"Prepared questionnaire has {participants_prepared} participants; "
            f"configured expectation is {expected['participants']}")
    if expected.get("trials") is not None and len(long) != int(expected["trials"]):
        raise StageBlockedError(
            f"Prepared questionnaire has {len(long)} scene rows; configured expectation is {expected['trials']}")

    registry = normalize_participant_information(read_table(config["participant_information"]))
    registry["Participant"] = registry["Participant"].astype(str)
    registry["Gender"] = registry["Gender"].map(_gender)
    participants = pd.DataFrame({"participant_id": sorted(long["participant_id"].unique())})
    participants = participants.merge(
        registry[["Participant", "Gender", "ExperienceRaw", "ExperienceGroup", "OrderGroup",
                  "IncludeEEGValid"]].rename(columns={"Participant": "participant_id"}),
        on="participant_id", how="left", validate="one_to_one")
    unregistered = participants.loc[participants["ExperienceGroup"].isna(), "participant_id"].tolist()
    if unregistered:
        raise StageBlockedError("Questionnaire respondents missing from the participant registry: "
                                + ", ".join(unregistered[:10]))
    # ExperienceGroup is the Q1.4 2/2 split (the manuscript's "exercise-frequency group"); recover the
    # four Q1.4 answers for Table A.1 and check they collapse to the registered group.
    participants = add_experience_level(participants)
    disagree = participants.loc[~participants["ExperienceLevelAgreesWithGroup"], "participant_id"].tolist()
    if disagree:
        raise StageBlockedError("Registered ExperienceGroup disagrees with the Q1.4 answer for: "
                                + ", ".join(disagree[:10]))

    trials = read_table(config["trial_order_mapping"])
    trials = trials.rename(columns={"participant_id": "Participant", "scene_id": "GlobalTrialOrder"})
    needed = ["Participant", "GlobalTrialOrder", "WWR", "Complexity", "Block", "PositionWithinBlock"]
    missing_columns = [column for column in needed if column not in trials]
    if missing_columns:
        raise StageBlockedError("Trial order mapping lacks columns: " + ", ".join(missing_columns))
    mapping = trials[needed + (["OrderGroup"] if "OrderGroup" in trials else [])].copy()
    mapping["Participant"] = mapping["Participant"].astype(str)
    mapping["GlobalTrialOrder"] = pd.to_numeric(mapping["GlobalTrialOrder"]).astype(int)
    if mapping.duplicated(["Participant", "GlobalTrialOrder"]).any():
        raise StageBlockedError("Duplicate participant/trial keys in trial_order_mapping")
    mapping = mapping.rename(columns={"Participant": "participant_id", "GlobalTrialOrder": "scene_id",
                                      "OrderGroup": "TrialOrderGroup"})
    long["scene_id"] = pd.to_numeric(long["scene_id"]).astype(int)
    prepared = long.merge(mapping, on=["participant_id", "scene_id"], how="left", validate="one_to_one")
    prepared = prepared.merge(participants, on="participant_id", how="left", validate="many_to_one")
    if "TrialOrderGroup" in prepared:
        prepared["OrderGroup"] = prepared["OrderGroup"].where(
            prepared["OrderGroup"].notna() & prepared["OrderGroup"].astype(str).str.strip().ne(""),
            prepared["TrialOrderGroup"])
        prepared = prepared.drop(columns="TrialOrderGroup")
    prepared["WWR"] = prepared["WWR"].map(lambda v: normalize_wwr(v) if pd.notna(v) else "")
    prepared["Complexity"] = prepared["Complexity"].map(normalize_complexity)
    prepared["OrderGroup"] = prepared["OrderGroup"].map(normalize_order_group)
    wide = _read_xlsx_first_sheet(workbook)
    participant_column = _first_matching_column(wide.columns, [r"^Q1\.0_.*姓名", r"^姓名$", r"name"])
    return {"prepared": prepared, "participants": participants, "wide": wide,
            "participant_column": participant_column, "registry": registry}


def _sample_decision(settings: dict[str, Any], participants: pd.DataFrame,
                     candidates: pd.DataFrame, reconstruction: dict[str, Any]) -> pd.DataFrame:
    exclusion = settings.get("exclusion", {})
    mode = exclusion.get("mode", "explicit")
    decision = participants[["participant_id"]].copy()
    decision["IncludeQuestionnaireManuscript"] = True
    decision["ExclusionReason"] = ""
    decision["DecisionSource"] = mode
    if mode == "none":
        return decision
    if mode == "explicit":
        entries = exclusion.get("participants", [])
        if not entries:
            raise StageBlockedError(
                "exclusion.mode=explicit needs exclusion.participants; run --phase screen first, "
                "or use mode reconstructed_unique after reviewing Q02")
        excluded = {str(e["participant_id"] if isinstance(e, dict) else e):
                    (e.get("reason", "") if isinstance(e, dict) else "") for e in entries}
    else:
        if reconstruction.get("status") != "unique_candidate":
            raise StageBlockedError(
                "exclusion.mode=reconstructed_unique requires exactly one reconstructed candidate; "
                f"Q02 status is {reconstruction.get('status')}")
        names = str(candidates.iloc[0]["ExcludedParticipants"]).split("; ") if len(candidates) else []
        excluded = {name: "reconstructed from manuscript-reported statistics; author confirmation pending"
                    for name in names if name}
    unknown = sorted(set(excluded) - set(decision["participant_id"]))
    if unknown:
        raise StageBlockedError("Configured exclusions are not questionnaire respondents: " + ", ".join(unknown))
    mask = decision["participant_id"].isin(excluded)
    decision.loc[mask, "IncludeQuestionnaireManuscript"] = False
    decision.loc[mask, "ExclusionReason"] = decision.loc[mask, "participant_id"].map(excluded)
    return decision


def _describe(series: pd.Series) -> dict[str, float]:
    values = pd.to_numeric(series, errors="coerce").dropna()
    return {"n": int(len(values)), "mean": float(values.mean()) if len(values) else np.nan,
            "sd": float(values.std(ddof=1)) if len(values) > 1 else np.nan,
            "median": float(values.median()) if len(values) else np.nan,
            "min": float(values.min()) if len(values) else np.nan,
            "max": float(values.max()) if len(values) else np.nan}


def build_descriptives(formal: pd.DataFrame, participants: pd.DataFrame) -> dict[str, pd.DataFrame]:
    rows = []
    for item in SCENE_ITEMS:
        if item in formal:
            rows.append({"Measure": item, "Level": "Scene-level", **_describe(formal[item])})
    for item in ROUND_ITEMS:
        if item in formal:
            rows.append({"Measure": item, "Level": "Viewing-round level", **_describe(formal[item])})
    ipq = [item for item in IPQ_ITEMS if item in formal]
    if ipq:
        per_participant = formal.drop_duplicates("participant_id")[ipq].apply(pd.to_numeric, errors="coerce")
        rows.append({"Measure": "IPQ_mean", "Level": "Participant-level",
                     **_describe(per_participant.mean(axis=1, skipna=True))})
    table1 = pd.DataFrame(rows)

    people = participants.loc[participants["participant_id"].isin(formal["participant_id"])]
    experience = (people.groupby(["ExperienceLevel", "ExperienceRaw", "ExperienceGroup"], dropna=False).size()
                  .rename("Participants").reset_index())
    counts = []
    for column in ("Gender", "ExperienceGroup", "OrderGroup"):
        source = people if column != "OrderGroup" else formal.drop_duplicates("participant_id")
        for level, value in source[column].fillna("Unknown").astype(str).value_counts().sort_index().items():
            counts.append({"Variable": column, "Level": level, "Participants": int(value)})
    crosstab = pd.crosstab(people["Gender"], people["ExperienceGroup"]).reset_index()

    profiles = []
    for column, label in (("PositionWithinBlock", "within-round position (both rounds)"),
                          ("scene_id", "global trial position")):
        for item in SCENE_ITEMS:
            if item not in formal:
                continue
            grouped = formal.groupby(column)[item].agg(["count", "mean", "std"]).reset_index()
            grouped = grouped.rename(columns={column: "Position", "count": "n", "std": "sd"})
            grouped["se"] = grouped["sd"] / np.sqrt(grouped["n"])
            grouped.insert(0, "Outcome", item)
            grouped.insert(0, "Profile", label)
            profiles.append(grouped)
    cells = []
    for item in SCENE_ITEMS:
        if item in formal:
            grouped = formal.groupby(["WWR", "Complexity"])[item].agg(["count", "mean", "std"]).reset_index()
            grouped.insert(0, "Outcome", item)
            cells.append(grouped.rename(columns={"count": "n", "std": "sd"}))
    return {"table1": table1, "experience": experience, "counts": pd.DataFrame(counts),
            "gender_by_group": crosstab, "profiles": pd.concat(profiles, ignore_index=True) if profiles else pd.DataFrame(),
            "cells": pd.concat(cells, ignore_index=True) if cells else pd.DataFrame()}


def descriptive_keys(formal: pd.DataFrame, tables: dict[str, pd.DataFrame]) -> dict[str, float]:
    keys: dict[str, float] = {
        "Sample|participants": float(formal["participant_id"].nunique()),
        "Sample|trials": float(len(formal)),
    }
    for _, row in tables["table1"].iterrows():
        for stat in ("n", "mean", "sd", "median", "min", "max"):
            keys[f"Desc|{row['Measure']}|{stat}"] = float(row[stat])
    for _, row in tables["counts"].iterrows():
        keys[f"Sample|{row['Variable']}|{row['Level']}"] = float(row["Participants"])
    crosstab = tables["gender_by_group"].set_index("Gender")
    for gender in crosstab.index:
        for group in crosstab.columns:
            keys[f"Sample|GenderxExperienceGroup|{gender}|{group}"] = float(crosstab.at[gender, group])
    for _, row in tables["experience"].iterrows():
        keys[f"Sample|ExperienceRaw|{row['ExperienceRaw']}"] = float(row["Participants"])
    for level, count in tables["experience"].groupby("ExperienceLevel")["Participants"].sum().items():
        keys[f"Sample|ExperienceLevel|{level}"] = float(count)
    return keys


def _write(frame: pd.DataFrame, path: Path) -> Path:
    frame.to_csv(path, index=False, encoding="utf-8-sig")
    return path


def _run_r(config: dict[str, Any], model_input: Path, outdir: Path, repo_root: Path) -> None:
    from paper_analysis.teacher.r_runner import invoke_r

    settings = _settings(config)
    rscript = config.get("rscript")
    if not rscript:
        raise StageBlockedError("Locked R launcher must be specified in rscript")
    library = config.get("revision_r_library")
    if library and not Path(library).is_dir():
        raise StageBlockedError(f"revision_r_library {library} does not exist; run "
                                "scripts/install_revision_r_packages.R first")
    previous = os.environ.get(REVISION_RLIB_ENV)
    if library:
        os.environ[REVISION_RLIB_ENV] = str(Path(library).resolve())
    else:
        os.environ.pop(REVISION_RLIB_ENV, None)
    try:
        invoke_r(rscript, repo_root / R_SCRIPT, [
            str(model_input), str(outdir),
            str(int(settings.get("bootstrap_iterations", 5000))),
            str(int(settings.get("bootstrap_seed", 20261212))),
            "1" if settings.get("reml", True) else "0",
            str(settings.get("emmeans_df_method", "kenward-roger")), wwr_family(settings),
        ])
    finally:
        if previous is None:
            os.environ.pop(REVISION_RLIB_ENV, None)
        else:
            os.environ[REVISION_RLIB_ENV] = previous


def _clmm_status(outdir: Path, config: dict[str, Any]) -> dict[str, Any]:
    path = outdir / "Q06d_clmm_ordinal_models.csv"
    if not path.is_file():
        return {"status": "not_run"}
    frame = pd.read_csv(path, encoding="utf-8-sig")
    version = frame["ordinal_version"].dropna().astype(str).unique().tolist() if "ordinal_version" in frame else []
    statuses = frame["status"].dropna().astype(str).value_counts().to_dict() if "status" in frame else {}
    status = ("blocked_missing_package" if "blocked_missing_package" in statuses else
              "complete" if statuses and set(statuses) == {"fit"} else "partial_fit_failures")
    return {"status": status, "ordinal_version": version[0] if version else None,
            "row_status_counts": statuses, "revision_r_library": config.get("revision_r_library")}


def _r_keys(outdir: Path) -> dict[str, float]:
    path = outdir / "Q_key_results_R.csv"
    if not path.is_file():
        return {}
    frame = pd.read_csv(path, encoding="utf-8-sig")
    return {str(row.key): float(row.value) if pd.notna(row.value) else np.nan for row in frame.itertuples()}


def _report(outdir: Path, summary: dict[str, Any], reconciliation: pd.DataFrame | None,
            decision: pd.DataFrame | None, reconstruction: dict[str, Any]) -> Path:
    lines = ["# 问卷分析对齐论文（Reviewer revision, batch 0）", ""]
    lines.append(f"- 阶段状态：{summary['status']}")
    lines.append(f"- 准备样本：{summary.get('prepared_participants')} 人 / {summary.get('prepared_trials')} 场景行")
    lines.append(f"- Q02 反推状态：{reconstruction.get('status')}；候选数：{reconstruction.get('candidates', 0)}；"
                 f"穷举组合数：{reconstruction.get('combinations_enumerated', 0)}")
    if decision is not None:
        kept = int(decision["IncludeQuestionnaireManuscript"].sum())
        lines.append(f"- Q03 分析样本：{kept} 人；剔除来源：{decision['DecisionSource'].iloc[0]}")
        if (decision["DecisionSource"] == "reconstructed_unique").any():
            lines.append("- 注意：剔除名单由论文报告的统计量反推，尚需作者确认后才能作为最终依据。")
    if reconciliation is not None and len(reconciliation):
        counts = reconciliation["Status"].value_counts().to_dict()
        lines.append(f"- Q09 与论文核对：{counts}")
        mismatches = reconciliation.loc[reconciliation["Status"].ne("match")]
        if len(mismatches):
            lines += ["", "## 未吻合项", "", "| Key | 论文 | 计算 | 状态 |", "|---|---|---|---|"]
            for row in mismatches.itertuples():
                computed = "" if row.Computed is None or pd.isna(row.Computed) else f"{row.Computed:.6g}"
                lines.append(f"| {row.Key} | {row.ManuscriptValue} | {computed} | {row.Status} |")
    clmm = summary.get("clmm_ordinal")
    if clmm:
        lines.append(f"- Q06d 有序混合模型（ordinal::clmm）：{clmm['status']}"
                     + (f"；ordinal {clmm['ordinal_version']}" if clmm.get("ordinal_version") else
                        "；请运行 scripts/install_revision_r_packages.R 并设置 revision_r_library"))
    holm = summary.get("holm_family_diagnostic", {})
    if holm.get("status") == "complete":
        lines += ["", "## Q09b Holm 校正族诊断", "",
                  f"- 配置的校正族（{summary['wwr_holm_family']}）：{holm['registered_matched']}/{holm['total']} 吻合",
                  f"- 吻合最多的方案：{holm['best_variant']}（{holm['best_matched']}/{holm['total']}）",
                  "- 全部吻合的方案：" + ("、".join(holm["fully_matching_variants"]) or "无"),
                  f"- Q09 使用配置指定的 WWR 校正范围 {summary['wwr_holm_family']}。诊断结果不会更改配置。",
                  "- Satterthwaite df 需将 emmeans_df_method 设为 satterthwaite 后单独重跑 R。"]
    lines += ["", "核对只确认仓库结果是否与论文为同一分析；没有为了吻合而调整任何分析设定。"]
    path = outdir / "Q00_questionnaire_manuscript_report.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def run(config: dict[str, Any], outdir: str | Path, repo_root: str | Path, *,
        phase: str = "all", r_required: bool = True) -> dict[str, Any]:
    outdir = Path(outdir)
    repo_root = Path(repo_root)
    if outdir.exists() and any(outdir.iterdir()):
        raise StageBlockedError(f"Output directory {outdir} is not empty; existing results are protected")
    outdir.mkdir(parents=True, exist_ok=True)
    settings = _settings(config)
    manuscript = settings.get("manuscript", {})
    inputs = [config["questionnaire_file"], config["participant_information"], config["trial_order_mapping"]]
    write_input_hashes(outdir, inputs)

    prepared_inputs = prepare_inputs(config)
    prepared = prepared_inputs["prepared"]
    participants = prepared_inputs["participants"]
    summary: dict[str, Any] = {
        "status": "running", "phase": phase,
        "prepared_participants": int(prepared["participant_id"].nunique()),
        "prepared_trials": int(len(prepared)),
    }
    _write(prepared, outdir / "Q00_prepared_questionnaire_all_respondents.csv")

    screen = screen_responses(prepared_inputs["wide"], prepared_inputs["participant_column"],
                              _canonical_questionnaire_subject_id, prepared,
                              settings.get("validity_screen", {}))
    _write(screen, outdir / "Q01_response_validity_indicators.csv")

    candidates, reconstruction = reconstruct_exclusions(
        prepared, participants, manuscript, sd_ddof=int(settings.get("sd_ddof", 1)))
    _write(candidates if len(candidates) else pd.DataFrame(columns=["CandidateID", "ExcludedParticipants"]),
           outdir / "Q02_reconstructed_exclusion_candidates.csv")
    if len(candidates):
        excluded = set("; ".join(candidates["ExcludedParticipants"]).split("; "))
        _write(screen.loc[screen["participant_id"].isin(excluded)],
               outdir / "Q02b_candidate_validity_indicators.csv")
    (outdir / "Q02_reconstruction_summary.json").write_text(
        json.dumps(reconstruction, ensure_ascii=False, indent=2), encoding="utf-8")

    decision = reconciliation = None
    if phase == "all":
        decision = _sample_decision(settings, participants, candidates, reconstruction)
        _write(decision, outdir / "Q03_sample_decision.csv")
        keep = set(decision.loc[decision["IncludeQuestionnaireManuscript"], "participant_id"])
        formal = prepared.loc[prepared["participant_id"].isin(keep)].copy()
        incomplete = formal.loc[formal[["WWR", "Complexity", "Block", "PositionWithinBlock"]].isna().any(axis=1)
                                | formal["WWR"].eq("") | formal["Complexity"].eq("")]
        if len(incomplete):
            raise StageBlockedError(
                "Formal questionnaire rows lack trial design fields for: "
                + ", ".join(sorted(incomplete["participant_id"].unique())[:10]))
        summary.update(participants=int(formal["participant_id"].nunique()), trials=len(formal),
                       sample_source=decision["DecisionSource"].iloc[0], wwr_holm_family=wwr_family(settings))
        tables = build_descriptives(formal, participants)
        _write(tables["table1"], outdir / "Q04a_table1_descriptives.csv")
        _write(tables["experience"], outdir / "Q04b_tableA1_experience_distribution.csv")
        _write(tables["counts"], outdir / "Q04c_sample_counts_gender_group_sequence.csv")
        _write(tables["gender_by_group"], outdir / "Q04d_gender_by_experience_group.csv")
        _write(tables["profiles"], outdir / "Q04e_position_profiles_figB1_B2.csv")
        _write(tables["cells"], outdir / "Q04f_condition_cell_descriptives.csv")
        model_input = formal.rename(columns={"participant_id": "Participant", "scene_id": "GlobalTrialOrder"})
        model_input = model_input[["Participant", "GlobalTrialOrder", "WWR", "Complexity", "ExperienceGroup",
                                   "Gender", "Block", "PositionWithinBlock", "OrderGroup",
                                   *[item for item in SCENE_ITEMS if item in model_input]]]
        model_input_path = _write(model_input, outdir / "Q05_model_input.csv")

        eeg_valid = int(participants["IncludeEEGValid"].map(is_truthy).sum())
        expected_eeg = settings.get("expected_eeg_valid_participants")
        _write(pd.DataFrame([{
            "RegistryIncludeEEGValid": eeg_valid,
            "ExpectedCurrentEEGCohort": expected_eeg,
            "Status": ("not_configured" if expected_eeg is None else
                       "consistent" if eeg_valid == int(expected_eeg) else "registry_flag_outdated"),
            "Note": "Questionnaire inference no longer depends on IncludeEEGValid; this flag only "
                    "governs EEG-common sensitivity analyses.",
        }]), outdir / "Q10_registry_eeg_valid_check.csv")

        computed = descriptive_keys(formal, tables)
        if r_required:
            summary["bootstrap_iterations"] = int(settings.get("bootstrap_iterations", 5000))
            _run_r(config, model_input_path, outdir, repo_root)
            computed.update(_r_keys(outdir))
            summary["clmm_ordinal"] = _clmm_status(outdir, config)
            if summary["bootstrap_iterations"] > 0:
                boot = pd.read_csv(outdir / "Q06b_cluster_bootstrap_contrasts.csv")
                if (len(boot) != len(SCENE_ITEMS) * 4 or boot["successful_draws"].le(0).any()
                        or not (boot["successful_draws"] + boot["failed_draws"]).eq(summary["bootstrap_iterations"]).all()):
                    raise StageBlockedError("Incomplete questionnaire bootstrap contrasts")
                summary["bootstrap_failed_draws"] = int(boot["failed_draws"].max())
        targets = targets_from_config(manuscript)
        reconciliation = reconcile(targets, computed)
        if not r_required:
            r_only = reconciliation["Status"].eq("missing_computed_value") & ~reconciliation["Key"].str.startswith(("Sample|", "Desc|"))
            reconciliation.loc[r_only, "Status"] = "not_run_r_skipped"
        summary["reconciliation"] = reconciliation["Status"].value_counts().to_dict()
        _write(reconciliation, outdir / "Q09_manuscript_reconciliation.csv")
        summary["holm_family_diagnostic"] = (holm_family_diagnostic(outdir, targets, wwr_family(settings)) if r_required
                                             else {"status": "not_run_r_skipped"})
        pd.DataFrame(sorted(computed.items()), columns=["key", "value"]).to_csv(
            outdir / "Q_key_results_all.csv", index=False, encoding="utf-8-sig")
    summary["status"] = "complete" if phase == "all" and r_required else (
        "python_complete_r_skipped" if phase == "all" else "screen_complete")
    _report(outdir, summary, reconciliation, decision, reconstruction)
    write_run_manifest(
        outdir, stage=STAGE,
        fingerprint=stage_fingerprint(STAGE, {k: v for k, v in settings.items()}, inputs),
        config_path=config["_config_path"], arguments={"phase": phase, "r_required": r_required},
        repo_root=repo_root,
        extra={"status": summary["status"], "r_script_sha256": file_sha256(repo_root / R_SCRIPT),
               "clmm_ordinal": summary.get("clmm_ordinal"),
               "holm_family_diagnostic": summary.get("holm_family_diagnostic")},
    )
    return summary
