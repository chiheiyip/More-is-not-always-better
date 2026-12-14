"""Export a completed revision run as the teacher's Stage 1 package (BAE_Revision).

The package is built only from verified stage outputs of one revision run
(questionnaire_manuscript, reviewer_r1_evidence, reviewer_r1_models); nothing is
recomputed from raw data and no statistic is re-derived by hand. Each step gets
one workbook (data, statistics, one FigXX_Data sheet per figure, a field
dictionary and an audit log), a bilingual report, figures in SVG/PDF/600 dpi PNG
drawn by standalone scripts that read only the workbook, README.md and STATUS.md.

Scope follows the agreed triage: Stage 1 steps 01-05 hold descriptive and audit
material; model-based results that answer a reviewer point directly go to
``Beyond_Stage1`` (category 2: additional work, registered in ``Additional_Work.xlsx``). Missing sources are reported as
Blocked; empty tables never stand in for results.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from paper_analysis.teacher.state import StageBlockedError, file_sha256

from .teacher_figures import script_text

REPO_ROOT = Path(__file__).resolve().parents[3]

STAGE_DIRS = {"questionnaire": "questionnaire_manuscript", "evidence": "reviewer_r1_evidence",
              "models": "reviewer_r1_models"}
CONDITIONS = [(c, w) for c in ("C0", "C1") for w in ("WWR15", "WWR45", "WWR75")]
CONDITION_ORDER = {f"{c}-{w}": i for i, (c, w) in enumerate(CONDITIONS)}
TRACKING_THRESHOLD = 0.60

COLUMN_DOCS = {
    "Participant": "De-identified participant code (stable across all tables)",
    "GlobalTrialOrder": "Trial position in the participant's 12-scene session (1-12)",
    "WWR": "Window-to-wall ratio level (WWR15/WWR45/WWR75)",
    "Complexity": "Equipment condition: C0 without, C1 with ancillary equipment",
    "Condition": "Equipment-WWR condition label",
    "ConditionOrder": "Display order of the six conditions",
    "Block": "Viewing round (1 or 2); 'both' pools the two rounds",
    "PositionWithinBlock": "Scene position within the round (1-6)",
    "OrderGroup": "Presentation sequence group",
    "ExperienceGroup": "Q1.4 table-tennis participation frequency split (High/Low); the manuscript's "
                       "'exercise frequency' group. Q1.5 is not used",
    "Table_s": "Fixation time on the table AOI (s)",
    "Window_s": "Fixation time on the window AOI (s)",
    "Equipment_s": "Fixation time on the equipment AOI (s); structurally absent (blank) in C0",
    "Background_s": "Fixation time on the valid scene outside table/window/equipment (s)",
    "SceneRemainder_s": "Equipment_s + Background_s: valid scene fixation outside table and window (s)",
    "OffStimulus_s": "Fixation time outside the valid scene (s); not part of any share denominator",
    "ValidSceneFixation_s": "Total fixation time inside the valid scene (s); the denominator of every share",
    "RecordingDuration_s": "Recorded trial duration (s)",
    "NonFixation_s": "RecordingDuration_s minus all fixation time (s): saccades, blinks and tracking loss",
    "ValidTrackingRatio": "Valid tracking ratio from the original QC (the 60% retention criterion)",
    "ValidTrackingDuration_s": "Valid samples x mean regular sample interval, from per-sample timestamps (s)",
    "MappedSampleDuration_s": "All exported samples x mean regular sample interval (s): time gaze was on the "
                              "scene image, valid or not; the samples fixations are detected on",
    "Table_per_MappedTime": "Table_s / MappedSampleDuration_s (A01)",
    "Window_per_MappedTime": "Window_s / MappedSampleDuration_s (A01)",
    "ValidSceneFixation_per_MappedTime": "ValidSceneFixation_s / MappedSampleDuration_s (A01)",
    "SampleInterval_s": "Mean of the trial's sample intervals at or below 12 ms (s)",
    "GapDuration_s": "Time missing from the export: intervals > 12 ms minus one regular interval (s); in the "
                     "aSee mapped CSV, time gaze could not be mapped onto the scene image",
    "GapCount": "Number of intervals > 12 ms (compared in integer milliseconds)",
    "GapDuration_gt6ms_s": "GapDuration_s with a 6 ms cut-off (sensitivity)",
    "GapDuration_gt50ms_s": "GapDuration_s with a 50 ms cut-off (sensitivity)",
    "GapDuration_gt100ms_s": "GapDuration_s with a 100 ms cut-off (sensitivity)",
    "RepeatedTimestamps": "Consecutive samples with the same timestamp",
    "Mean":"Mean of participant x condition means (Fig. 7 convention)",
    "SD": "Standard deviation of participant x condition means",
    "CI95Low": "Lower 95% CI (t distribution, participants as units)",
    "CI95High": "Upper 95% CI (t distribution, participants as units)",
    "NParticipants": "Participants contributing a value",
    "Trials": "Trials in the cell (denominator)",
    "Estimate": "Model estimate on the scale given in Scale",
    "CI_low": "Lower 95% confidence limit", "CI_high": "Upper 95% confidence limit",
    "p": "Unadjusted p value", "Status": "Computation status; anything other than estimated/ok is not a result",
}


# --------------------------------------------------------------------------- sources
class Source:
    """Read stage outputs of one run and remember every file used, for the audit log."""

    def __init__(self, run_root: Path):
        self.run_root = Path(run_root)
        self.used: dict[str, dict[str, Any]] = {}
        self.corrections: dict[str, Any] | None = None   # package_records.data_corrections summary

    def path(self, stage: str, name: str) -> Path:
        return self.run_root / STAGE_DIRS[stage] / name

    def csv(self, stage: str, name: str) -> pd.DataFrame | None:
        path = self.path(stage, name)
        if not path.is_file():
            self.used.setdefault(f"{STAGE_DIRS[stage]}/{name}", {"exists": False})
            return None
        frame = pd.read_csv(path, encoding="utf-8-sig")
        self.used[f"{STAGE_DIRS[stage]}/{name}"] = {"exists": True, "sha256": file_sha256(path), "rows": len(frame)}
        return frame

    def json(self, stage: str, name: str) -> Any:
        path = self.path(stage, name)
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


@dataclass
class Sheet:
    name: str
    frame: pd.DataFrame | None
    source: str
    note: str = ""

    def __post_init__(self):
        if len(self.name) > 31:
            raise ValueError(f"Excel sheet name too long: {self.name}")


@dataclass
class Figure:
    fid: str
    kind: str
    caption_en: str
    caption_zh: str


@dataclass
class Step:
    folder: str
    workbook: str
    title_en: str
    title_zh: str
    reviewer: str
    method_en: str
    method_zh: str
    supports_en: str
    supports_zh: str
    limits_en: str
    limits_zh: str
    sheets: list[Sheet] = field(default_factory=list)
    figures: list[Figure] = field(default_factory=list)
    results: list[tuple[str, str]] = field(default_factory=list)
    result_table: pd.DataFrame | None = None
    unresolved: list[str] = field(default_factory=list)
    assets: dict[str, Path] = field(default_factory=dict)
    sample: list[tuple[str, str]] = field(default_factory=list)
    code: list[str] = field(default_factory=list)


def _condition(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["Condition"] = out["Complexity"].astype(str) + "-" + out["WWR"].astype(str)
    out["ConditionOrder"] = out["Condition"].map(CONDITION_ORDER)
    return out


def _blocked(source: str, reason: str | None = None) -> pd.DataFrame:
    return pd.DataFrame([{"Status": f"Blocked: {reason or f'source {source} missing from this run'}"}])


def _sheet(name: str, frame: pd.DataFrame | None, source: str, note: str = "") -> Sheet:
    return Sheet(name, frame if frame is not None else _blocked(source), source, note)


def _is_blocked(frame: pd.DataFrame | None) -> bool:
    return frame is None or (list(frame.columns) == ["Status"] and frame["Status"].astype(str)
                             .str.startswith("Blocked").all())


# --------------------------------------------------------------------------- step builders
def _missing_status(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Add <column>_Status next to every value column with missing cells: observed / missing /
    structurally absent (equipment in C0). Missing stays an empty cell; true zeros stay 0."""
    out = frame.copy()
    c0 = out["Complexity"].astype(str).eq("C0") if "Complexity" in out else pd.Series(False, index=out.index)
    for column in columns:
        if column not in out or not out[column].isna().any() or f"{column}_Status" in out:
            continue
        status = np.where(out[column].isna(), "missing", "observed").astype(object)
        if column.startswith("Equipment"):
            status = np.where(out[column].isna() & c0, "structurally absent (no equipment in C0)", status)
        out[f"{column}_Status"] = status
    return out


def _value_columns(frame: pd.DataFrame) -> list[str]:
    skip = {"Participant", "GlobalTrialOrder", "WWR", "Complexity", "Block", "Condition", "ConditionOrder"}
    return [c for c in frame.columns if c not in skip and not str(c).endswith("_Status")]


FIG7_KEY = re.compile(r"^Eye\|C[01]\|WWR(15|45|75)\|(TableShare|WindowShare)\|pct$")


def step01(src: Source) -> Step:
    full = src.csv("evidence", "R01f_trial_table_primary.csv")
    per = src.csv("evidence", "R01g_participant_condition_means.csv")
    stats = src.csv("evidence", "R01h_seconds_descriptives_bootstrap.csv")
    differences = src.csv("evidence", "R01i_WWR_differences_condition_and_paired.csv")
    paired = src.csv("evidence", "R01j_paired_differences_participant_level.csv")
    shares = src.csv("evidence", "R01d_share_by_condition_participant_means.csv")
    qa = src.csv("evidence", "R01c_fixation_seconds_QA.csv")
    dedup = src.csv("evidence", "R01k_fixation_deduplication_audit.csv")
    tracking = src.csv("evidence", "R06t_tracking_quality_by_condition_round.csv")
    reconciliation = src.csv("evidence", "R09_manuscript_reconciliation.csv")
    sample = (f"{full['Participant'].nunique()} participants, {len(full)} trials" if full is not None
              else "primary eye sample")
    step = Step(
        "Step01_Absolute_TFD", "01_Absolute_TFD.xlsx", "Absolute fixation duration", "绝对注视时长", "R1-1",
        f"Fixation seconds per AOI are taken from the sealed trial x AOI table of the final eye-tracking run "
        f"({sample}; 60% valid-tracking criterion). Shares re-derived from these seconds "
        "reproduce the sealed shares for every trial (stage check, tolerance 1e-9). Condition values are "
        "means of participant x condition means with t-based 95% CIs, the convention of Fig. 7; a participant "
        "cluster bootstrap (5000 resamples, seed 20261212, all records of a participant resampled together, "
        "percentile CI) is given alongside. Remainder = Total - Table - Window = equipment + background "
        "(Other) fixation inside the valid scene; Total = valid scene fixation time; off-stimulus fixation "
        "belongs to no share denominator. WWR differences within C0/C1 are given as differences of condition "
        "means and as paired differences of the same participants; both are descriptive.",
        f"各兴趣区注视秒数取自最终眼动分析的试次×AOI表（{sample}；60%有效追踪阈值）。由秒数重新计算的份额与封存份额"
        "逐试次一致（阶段内核查，容差1e-9）。条件值为“参与者×条件均值”的均值，95% CI 基于 t 分布，与原稿 Fig. 7 口径相同；"
        "同时给出以参与者为单位的 bootstrap（5000 次，种子 20261212，同一被试全部记录共同重抽样，百分位 CI）。"
        "Remainder = Total − Table − Window = 有效场景内设备 + 背景（Other）注视；Total = 有效场景注视总时长；"
        "场景外注视不属于任何份额分母。C0/C1 内的 WWR 差异分别以条件均值差和同一参与者的配对差给出，均为描述性结果。",
        "Larger windows came with more window fixation time; the tables show whether table and remainder "
        "fixation time in seconds changed with it, and how total valid fixation time differs between conditions.",
        "窗户增大时窗户注视时长增加；表中可见球台与其余区域的绝对注视秒数是否随之变化，以及各条件有效注视总时长的差异。",
        "Descriptive only. Seconds equal tracked time x share: if tracking loss differs by condition, seconds "
        "move without any redistribution of gaze, so seconds must be read with total valid fixation time, and "
        "inference stays with the share models. This cannot show an attention-shift mechanism, nor that table "
        "time is unchanged; differences are not adjusted model contrasts.",
        "仅为描述性结果。秒数 = 有效追踪时长 × 份额；若追踪丢失随条件不同，秒数会在视线并未重新分配的情况下变化，"
        "因此秒数必须与有效注视总时长一起解读，推断仍以份额模型为准。不能据此证明注意转移机制，也不能证明球台时长不变；"
        "差异不是校正后的模型对比。",
    )
    step.code = ["src/paper_analysis/revision/r1_evidence.py"]
    step.sample.append((f"Primary eye sample: {sample}.", f"眼动主样本：{sample}。"))
    trial_data = _missing_status(full, _value_columns(full)) if full is not None else None
    if reconciliation is not None:
        from .package_records import mismatch_reasons

        reconciliation = reconciliation.assign(Fig7Target=reconciliation["Key"].astype(str).str.match(FIG7_KEY),
                                               MismatchReason=mismatch_reasons(reconciliation, src.corrections))
        fig7 = reconciliation.loc[reconciliation["Fig7Target"]]
        matched = int(fig7["Status"].eq("match").sum())
        step.results.append((f"Fig. 7 reproduction: {matched} of {len(fig7)} configured Fig. 7 values match at the "
                             f"manuscript's precision (12 expected).",
                             f"Fig. 7 复现：已配置的 {len(fig7)} 个 Fig. 7 数值中 {matched} 个按原稿精度一致（应为 12 个）。"))
    step.sheets += [
        _sheet("Trial_Data", trial_data, "R01f", "All primary trials: design, QC, seconds, shares, visits; "
               "<column>_Status marks missing and structurally absent cells"),
        _sheet("Participant_Condition", per, "R01g", "Participant x condition means (the unit of every condition "
               "statistic)"),
        _sheet("TFD_Statistics", stats, "R01h", "Mean/SD/SE/Median/Q1/Q3 of participant means; t and bootstrap CI"),
        _sheet("Share_Statistics", shares, "R01d"),
        _sheet("Condition_Differences", differences, "R01i", "Descriptive WWR differences within C0/C1: condition-"
               "mean difference and paired difference; not model contrasts"),
        _sheet("Paired_Data", paired, "R01j", "Participant-level pairs behind the paired differences"),
        _sheet("Tracking_Quality", tracking, "R06t"),
        _sheet("Reproduction_Audit", reconciliation, "R09", "Fig7Target marks the 12 Fig. 7 shares; the eye sample "
               "size keys are also here; MismatchReason explains each mismatch from the data-correction record"),
        _sheet("Share_Reproduction_QA", qa, "R01c"),
        _sheet("Deduplication_Audit", dedup, "R01k", "Fixation de-duplication rule and counts of the sealed run"),
    ]
    if full is not None:
        common = full.loc[full[["Table_s", "Window_s", "SceneRemainder_s"]].notna().all(axis=1)
                          & full["ValidSceneFixation_s"].gt(0)].copy()
        for part, column in (("Table", "Table_s"), ("Window", "Window_s"), ("Remainder", "SceneRemainder_s")):
            common[f"{part}_share"] = common[column] / common["ValidSceneFixation_s"]
        rows = []
        for panel, suffix in (("share_100pct", "_share"), ("absolute_seconds", "_s")):
            columns = {"Table": "Table" + suffix, "Window": "Window" + suffix,
                       "Remainder": "Remainder_share" if suffix == "_share" else "SceneRemainder_s"}
            per_common = common.groupby(["Participant", "WWR", "Complexity"])[list(columns.values())].mean().reset_index()
            means = per_common.groupby(["WWR", "Complexity"])[list(columns.values())].mean()
            counts = per_common.groupby(["WWR", "Complexity"])["Participant"].nunique()
            trial_counts = common.groupby(["WWR", "Complexity"]).size()
            for order, (part, column) in enumerate(columns.items()):
                for (wwr, complexity), value in means[column].items():
                    rows.append({"Panel": panel, "WWR": wwr, "Complexity": complexity, "Component": part,
                                 "ComponentOrder": order, "Unit": "proportion" if suffix == "_share" else "s",
                                 "Mean": value, "NParticipants": int(counts[(wwr, complexity)]),
                                 "NTrials": int(trial_counts[(wwr, complexity)]),
                                 "Basis": "participant x condition means on trials with all three components"})
        step.sheets.append(Sheet("Fig01_Data", _condition(pd.DataFrame(rows)), "R01f", "Components add to 1 "
                                 "(share) and to valid scene fixation time (s) because all use the same trials"))
    else:
        step.sheets.append(_sheet("Fig01_Data", None, "R01f"))
    labels = {"Table_s": "Table (s)", "Window_s": "Window (s)", "SceneRemainder_s": "Remainder (s)",
              "ValidSceneFixation_s": "Total valid scene fixation (s)", "ValidTrackingRatio": "Valid tracking ratio",
              "ValidTrackingDuration_s": "Valid tracking duration (s, from timestamps)"}
    duration_note = "valid tracking duration not in the trial table"
    if full is not None and "ValidTrackingDuration_status" in full:
        duration_note = "; ".join(sorted(full["ValidTrackingDuration_status"].dropna().astype(str).unique()))
    if stats is not None:
        fig2 = stats.loc[stats["Measure"].isin(["Table_s", "Window_s", "SceneRemainder_s"])].copy()
        fig2["MeasureOrder"] = fig2["Measure"].map({"Table_s": 0, "Window_s": 1, "SceneRemainder_s": 2})
        fig2["MeasureLabel"] = fig2["Measure"].map(labels)
        step.sheets.append(Sheet("Fig02_Data", _condition(fig2).assign(Unit="s"), "R01h",
                                 "Error bars = CI95Low/CI95High (t); bootstrap limits in BootCI95Low/High"))
        order = {"ValidSceneFixation_s": 0, "ValidTrackingDuration_s": 1, "ValidTrackingRatio": 2}
        if not (duration_ok := pd.to_numeric(stats.loc[stats["Measure"].eq("ValidTrackingDuration_s"), "Mean"],
                                             errors="coerce").notna().any()):
            order.pop("ValidTrackingDuration_s")
        fig3 = stats.loc[stats["Measure"].isin(list(order))].copy()
        fig3["MeasureOrder"] = fig3["Measure"].map(order)
        fig3["MeasureLabel"] = fig3["Measure"].map(labels)
        step.sheets.append(Sheet("Fig03_Data", _condition(fig3), "R01h",
                                 duration_note if duration_ok else "Valid tracking duration not shown: " + duration_note))
        table = stats.loc[stats["Measure"].isin(["Table_s", "Window_s", "SceneRemainder_s", "ValidSceneFixation_s"])]
        step.result_table = (_condition(table).pivot_table(index="Condition", columns="Measure", values="Mean")
                             .reindex(list(CONDITION_ORDER)).round(2).reset_index())
        step.results.append(("Table below: condition means of fixation time (s); CIs and the bootstrap are in "
                             "TFD_Statistics.", "下表：各条件注视时长均值（秒）；CI 与 bootstrap 见 TFD_Statistics。"))
    else:
        step.sheets += [_sheet("Fig02_Data", None, "R01h"), _sheet("Fig03_Data", None, "R01h")]
    if differences is not None:
        table = differences.loc[differences["Measure"].eq("Table_s") & differences["Type"].str.startswith("paired")]
        for row in table.itertuples():
            step.results.append((
                f"Table time, {row.Complexity}, {row.Contrast}: paired mean difference {row.Estimate:.2f} s "
                f"(t 95% CI {row.CI95Low:.2f} to {row.CI95High:.2f}; bootstrap {row.BootCI95Low:.2f} to "
                f"{row.BootCI95High:.2f}; {int(row.NPairs)} pairs).",
                f"球台注视时长，{row.Complexity}，{row.Contrast}：配对均值差 {row.Estimate:.2f} 秒（t 95% CI "
                f"{row.CI95Low:.2f} 至 {row.CI95High:.2f}；bootstrap {row.BootCI95Low:.2f} 至 {row.BootCI95High:.2f}；"
                f"{int(row.NPairs)} 对）。"))
    step.figures += [
        Figure("Fig01", "stacked_share_seconds", "Share (100%) and absolute fixation time (s) of table, window and "
               "remainder by condition", "各条件球台、窗户与其余区域的注视份额（100%）及绝对注视时长（秒）"),
        Figure("Fig02", "condition_means_ci", "Table, window and remainder fixation time: means and 95% CI at the "
               "three discrete WWR levels", "球台、窗户和其余区域注视时长：三个离散 WWR 水平的均值及 95% CI"),
        Figure("Fig03", "condition_means_ci", "Total valid scene fixation time, valid tracking duration (where it "
               "can be derived) and valid tracking ratio by condition",
               "各条件有效场景注视总时长、有效追踪时长（可推导时）与有效追踪比例"),
    ]
    if qa is not None:
        step.results.append(("Shares reproduced from seconds; maximum absolute differences: "
                             + ", ".join(f"{c} = {qa[c].iloc[0]:.2g}" for c in qa.columns if c.startswith("MaxAbs")),
                             "由秒数复现份额；最大绝对差见左，阶段内已强制 ≤ 1e-9。"))
    step.unresolved += [f"Valid tracking duration: {duration_note}. It uses the sealed sample counts and recording "
                        "span; the authors should confirm that the eye tracker sampled at a fixed rate.",
                        "A further LMM + CR2 on seconds is not recommended, because seconds are confounded with "
                        "tracking loss (see limits); the decision is the supervisor's."]
    return step


def step02(src: Source, scenes: dict[str, Any] | None) -> Step:
    geometry = src.csv("models", "R11_R12_AOI_area_and_azimuth_by_image.csv")
    pixels = src.csv("models", "R11c_AOI_pixel_and_overlap_audit.csv")
    vertices = src.csv("models", "R11d_AOI_polygon_vertices.csv")
    zero_window = src.csv("evidence", "R03a_zero_window_fixation_by_condition_round.csv")
    model_n = src.csv("evidence", "R03b_model_sample_sizes.csv")
    full = src.csv("evidence", "R01f_trial_table_primary.csv")
    basis_qa = src.csv("models", "R13_area_basis_QA.csv")
    posthoc = src.csv("models", "R13b_enrichment_WWR_posthoc_by_area_basis.csv")
    head_scan = src.csv("models", "R14a_raw_head_orientation_column_scan.csv")
    image_map = src.csv("models", "R13_input_enrichment_by_area_basis.csv")
    step = Step(
        "Step02_AOI_Audit", "02_AOI_Audit.xlsx", "AOI area and enrichment audit", "AOI 面积与 Enrichment 审计", "R1-3",
        "AOI pixel areas are recomputed from the original AOI polygons and valid-scene masks of each scene image and "
        "shown next to the area share the sealed enrichment actually used. Polygons are drawn one at a time to "
        "measure overlaps within and between categories; vertices are listed in canvas pixels. Enrichment = "
        "ln(AOI share / AOI area share), undefined (trial omitted) when the share is zero; no epsilon or "
        "pseudoconstant. Zero-fixation counts and model sample sizes come from the primary eye sample. No "
        "spherical correction, head-pose reconstruction or window-visibility time is computed in this step.",
        "按各场景原始 AOI 多边形和有效场景掩膜重新计算像素面积，并与封存 Enrichment 实际使用的面积占比并列。"
        "逐个多边形绘制以测量类内和类间重叠，顶点以画布像素列出。Enrichment = ln（AOI 注视份额 / AOI 面积占比），"
        "份额为零时无定义并剔除该试次，不加 epsilon 或伪常数。零注视计数与模型样本量来自眼动主样本。"
        "本步不做球面校正、头部姿态重建或窗户可见时长计算。",
        "The tables name the area basis the sealed enrichment actually used (Enrichment_Formula); they give each AOI's area share per scene, "
        "overlap and boundary checks, zero-fixation counts by condition and the exact N of each model.",
        "表中注明封存 Enrichment 实际使用的面积基准（Enrichment_Formula），并给出各场景 AOI 面积占比、重叠与边界核查、各条件零注视计数及每个模型的确切样本量。",
        "Image-area share is not the solid angle subtended at the observer nor the time a region was in view; these "
        "three can differ in a 360-degree scene. The projection and head-pose questions await technical confirmation.",
        "图像面积占比不等于观察者所张立体角，也不等于区域处于视野内的时长；在 360° 场景中三者可能不同。"
        "投影方式与头部姿态问题待技术确认。",
    )
    step.code = ["src/paper_analysis/revision/r1_models.py", "src/paper_analysis/revision/r1_evidence.py",
                 "analysis/r/revision_r1_models.R"]
    labels = {}
    if image_map is not None and {"AOIImageID", "WWR", "Complexity"}.issubset(image_map.columns):
        pairs = image_map.drop_duplicates("AOIImageID")[["AOIImageID", "WWR", "Complexity"]]
        labels = {str(r.AOIImageID): f"{r.Complexity}-{r.WWR}" for r in pairs.itertuples()}
    if pixels is not None and geometry is not None:
        keep = ["AOIImageID", "AOICategory", "PixelArea", "PixelAreaShare", "SealedAOIAreaShare", "SealedAreaBasis",
                "GeometryStatus"]
        area = pixels.merge(geometry[[c for c in keep if c in geometry]], on=["AOIImageID", "AOICategory"],
                            how="left", validate="one_to_one")
        area.insert(1, "Condition", area["AOIImageID"].astype(str).map(labels))
        area_columns = ["AOIImageID", "Condition", "AOICategory", "Width_px", "Height_px", "TotalPixels",
                        "ValidScenePixels", "ValidSceneReliable", "Polygons", "Vertices", "MaskPixels_used",
                        "PixelArea", "PixelAreaShare", "SealedAOIAreaShare", "SealedAreaBasis", "Status"]
        step.sheets.append(Sheet("AOI_Pixel_Area", area[[c for c in area_columns if c in area]], "R11c + R11_R12",
                                 "PixelAreaShare = independent count; SealedAOIAreaShare = what the sealed enrichment "
                                 "used; listed side by side, neither replaces the other"))
        overlap_columns = ["AOIImageID", "Condition", "AOICategory", "Polygons", "UnionPixels_polygons",
                           "SumOfPolygonPixels", "WithinCategoryOverlapPixels", "BetweenCategoryOverlapPixels_original",
                           "BetweenCategoryOverlapPixels_after_resolution", "OverlapResolution",
                           "MaskPixelsOutsideValidScene", "VerticesOutOfBounds", "BaseImageSize",
                           "BaseImageMatchesCanvas"]
        step.sheets.append(Sheet("AOI_Overlap_Check", area[[c for c in overlap_columns if c in area]], "R11c",
                                 "Between-category overlap is per image (same value on each row of the image)"))
    else:
        step.sheets += [_sheet("AOI_Pixel_Area", None, "R11c + R11_R12"), _sheet("AOI_Overlap_Check", None, "R11c")]
    if geometry is not None:
        geometry = geometry.assign(Condition=geometry["AOIImageID"].astype(str).map(labels))
        fig1 = geometry.loc[geometry["AOICategory"].isin(["Table", "Window", "Equipment"]),
                            ["AOIImageID", "AOICategory", "PixelAreaShare", "SealedAOIAreaShare", "GeometryStatus",
                             "Condition"]].copy()
        fig1["Label"] = fig1["Condition"].fillna(fig1["AOIImageID"])
        fig1["ImageOrder"] = fig1["Condition"].map(CONDITION_ORDER).fillna(99)
        fig1["Note"] = np.where(fig1["GeometryStatus"].eq("empty_mask"), "structurally absent (C0 equipment)", "")
        step.sheets.append(Sheet("Fig01_Data", fig1, "R11_R12"))
        step.result_table = (fig1.pivot_table(index="Label", columns="AOICategory", values="PixelAreaShare")
                             .mul(100).round(2).reset_index())
        step.results.append(("Table below: AOI pixel area as % of valid scene pixels.",
                             "下表：AOI 像素面积占有效场景像素的百分比。"))
    else:
        step.sheets.append(_sheet("Fig01_Data", None, "R11_R12"))
    if full is not None:
        trials = full[["Participant", "GlobalTrialOrder", "WWR", "Complexity", "Block", "Table_s", "Window_s",
                       "Equipment_s", "ValidSceneFixation_s"]].copy()
        rows = []
        for aoi, column in (("Table", "Table_s"), ("Window", "Window_s"), ("Equipment", "Equipment_s"),
                            ("TotalTFD", "ValidSceneFixation_s")):
            values = pd.to_numeric(trials[column], errors="coerce")
            trials[f"{aoi}Zero"] = values.eq(0).where(values.notna())
            for (wwr, complexity), index in trials.groupby(["WWR", "Complexity"]).groups.items():
                sub = values.loc[index]
                structural = aoi == "Equipment" and complexity == "C0"
                decidable = int(sub.notna().sum())
                rows.append({"AOI": aoi, "WWR": wwr, "Complexity": complexity, "Trials": len(sub),
                             "DecidableTrials": np.nan if structural else decidable,
                             "UndecidableTrials": np.nan if structural else len(sub) - decidable,
                             "ZeroTrials": np.nan if structural else int(sub.eq(0).sum()),
                             "ZeroPercent": np.nan if structural or not decidable else 100 * sub.eq(0).sum() / decidable,
                             "Note": "structurally absent (no equipment in C0)" if structural
                             else "denominator = decidable trials (value present)"})
        zero = _condition(pd.DataFrame(rows))
        trials = _missing_status(trials, ["Table_s", "Window_s", "Equipment_s", "ValidSceneFixation_s",
                                          "TableZero", "WindowZero", "EquipmentZero", "TotalTFDZero"])
        step.sheets += [Sheet("Zero_Fixation_Trials", _condition(trials), "R01f", "True zero = 0 s; missing = empty "
                              "with _Status; C0 equipment structurally absent"),
                        Sheet("Zero_Fixation_Summary", zero, "R01f", "Denominator: trials whose value is decidable"),
                        Sheet("Fig02_Data", zero.loc[zero["AOI"].isin(["Table", "Window"])], "R01f")]
    else:
        step.sheets += [_sheet("Zero_Fixation_Trials", None, "R01f"), _sheet("Zero_Fixation_Summary", None, "R01f"),
                        _sheet("Fig02_Data", None, "R01f")]
    step.sheets += [_sheet("Zero_Window_by_Cond_Round", zero_window, "R03a"),
                    _sheet("Model_Sample_Size", model_n, "R03b", "Rows actually entering each of the six core models; "
                           "the companion LMMs use the same rows")]
    sealed_basis = (str(basis_qa["SealedBasis"].dropna().iloc[0]) if basis_qa is not None and "SealedBasis" in basis_qa
                    and basis_qa["SealedBasis"].notna().any() else "unidentified")
    denominator = AREA_BASIS_TEXT.get(sealed_basis, "not identified: R13_area_basis_QA missing")
    formula = pd.DataFrame([
        {"Outcome": "LogTableEnrichment", "Formula": "ln(TableShare / TableAreaShare)", "LogBase": "e",
         "AreaDenominator": denominator, "Epsilon": "none",
         "ZeroShare": "undefined; trial omitted from this model", "Source": "paper_analysis.teacher.eye.six_core_outcomes"},
        {"Outcome": "LogWindowEnrichment", "Formula": "ln(WindowShare / WindowAreaShare)", "LogBase": "e",
         "AreaDenominator": denominator, "Epsilon": "none",
         "ZeroShare": "undefined; trial omitted from this model", "Source": "paper_analysis.teacher.eye.six_core_outcomes"},
        {"Outcome": "AdjustedCompetition", "Formula": "LogTableEnrichment - LogWindowEnrichment", "LogBase": "e",
         "AreaDenominator": "as above", "Epsilon": "none", "ZeroShare": "undefined if either share is zero",
         "Source": "paper_analysis.teacher.eye.six_core_outcomes"},
    ])
    step.sheets.append(Sheet("Enrichment_Formula", formula, "code + R13_area_basis_QA",
                             "Formula read from the analysis code; the area denominator is the basis whose shares "
                             "reproduce the sealed AOIAreaShare exactly (R13_area_basis_QA)"))
    if sealed_basis == "spherical":
        step.unresolved.append(
            "The sealed enrichment used cos(latitude)-weighted (spherical) area shares, because the scene mapping "
            "declares the images equirectangular; it is not 'AOI pixels / valid scene pixels' as Command 02 assumes. "
            "Check which one the manuscript Methods describe, and tell the supervisor before writing the R1-3 reply.")
        step.results.append((
            "Area basis actually used by the sealed enrichment: cos(latitude)-weighted spherical share (it reproduces "
            "the sealed area shares exactly; the pixel share does not). Pixel shares are listed alongside.",
            "封存 Enrichment 实际使用的面积基准：按 cos(纬度) 加权的球面面积占比（与封存面积占比完全一致，像素占比不一致）。"
            "像素占比并列给出。"))
    if posthoc is not None and basis_qa is not None:
        sealed = basis_qa.get("SealedBasis", pd.Series(dtype=object)).dropna()
        basis = str(sealed.iloc[0]) if len(sealed) else None
        contrasts = posthoc.loc[posthoc["area_basis"].eq(basis)] if basis else posthoc
        step.sheets.append(Sheet("Enrichment_Contrasts", contrasts, "R13b",
                                 "Sealed area basis. p.value = Holm over three pairs (as the sealed post hoc); "
                                 "p.value.unadjusted = raw p; the CI columns of emmeans are Bonferroni-adjusted, the "
                                 "*.unadjusted CI are not"))
    else:
        step.sheets.append(_sheet("Enrichment_Contrasts", posthoc, "R13b"))
    step.sheets.append(_sheet("Area_Basis_QA", basis_qa, "R13_area_basis_QA"))
    step.sheets.append(_sheet("AOI_Polygon_Coordinates", vertices, "R11d", "One row per vertex; origin top-left of "
                              "the AOI canvas, unit pixel; polygon and vertex order as in the AOI file"))
    pending = pd.DataFrame([{"Item": item, "Status": "Pending technical confirmation", "KnownFacts": ""} for item in (
        "Mathematical projection of the aSee Studio panorama mapping", "Area distortion and any official correction",
        "Pixel to solid-angle conversion", "Independent HMD pose: coordinate and time definition",
        "Pose recorded during tracking loss", "Feasibility of AOI visible-time computation")])
    for item in ("aSee Studio version", "Original panoramas and the automatically mapped base images",
                 "Operation screenshots and project file", "Whirligig / SteamVR settings",
                 "Initial orientation: whether identical for all scenes, and the evidence",
                 "Documentation of exported fields and coordinate system"):
        pending.loc[len(pending)] = {"Item": item, "Status": "Author input needed",
                                     "KnownFacts": "not in the analysis data; record the source when supplied"}
    pending.loc[len(pending)] = {"Item": "Gaze Direction / Gaze Origin XYZ", "Status": "Known",
                                 "KnownFacts": "eye-in-head gaze vectors, not head pose"}
    if head_scan is not None:
        pending.loc[len(pending)] = {"Item": "Raw export columns matching head/pose patterns (R14a)",
                                     "Status": "Scanned", "KnownFacts": "; ".join(
                                         head_scan.get("Column", pd.Series(dtype=str)).dropna().astype(str))[:500]
                                     or "none found"}
    step.sheets.append(Sheet("Projection_Audit", pending, "R14a + pending list",
                             "Three different quantities: 2-D image area, spherical solid angle, actual exposure"))
    if scenes:
        rows = []
        for image_id, entry in scenes.items():
            scene = entry["scene"]
            label = labels.get(str(image_id), image_id)
            folder = Path("Assets") / re.sub(r"[^A-Za-z0-9_.-]", "_", str(image_id))
            base = None
            if scene.base_image is not None:
                base = folder / f"base{scene.base_image.suffix.lower()}"
                step.assets[base.as_posix()] = scene.base_image
            layers = {"ValidScene": scene.valid_scene, **scene.masks}
            colors = {"ValidScene": "#FFFFFF", "Table": "#4C72B0", "Window": "#DD8452", "Equipment": "#55A868"}
            for name, mask in layers.items():
                if not mask.any():
                    continue
                mask_path = folder / f"mask_{name}.png"
                step.assets[mask_path.as_posix()] = mask
                rows.append({"AOIImageID": image_id, "Label": label, "ImageOrder": CONDITION_ORDER.get(label, 99),
                             "Layer": name, "MaskFile": mask_path.as_posix(),
                             "BaseImage": base.as_posix() if base else None, "Color": colors.get(name, "#000000"),
                             "Width_px": scene.width, "Height_px": scene.height,
                             "ForwardX_px": scene.width / 2,
                             "VertexTable": "AOI_Polygon_Coordinates (filter AOIImageID, AOICategory = Layer)",
                             "ForwardRule": "panorama centre = forward direction at onset (to be confirmed)",
                             "BoundaryRule": "mask contour at 0.5; masks derived from the original AOI polygons"})
        step.sheets.append(Sheet("Fig03_Data", pd.DataFrame(rows), "scene_aoi_mapping"))
        if not any(entry["scene"].base_image is not None for entry in scenes.values()):
            step.unresolved.append("No base images are listed in the scene mapping (BaseImageFile); Fig03 shows "
                                   "outlines and masks only.")
    else:
        step.sheets.append(Sheet("Fig03_Data", _blocked("scene masks", "scene masks not loaded; pass "
                                                        "--models-config"), "scene_aoi_mapping"))
    step.figures += [
        Figure("Fig01", "bar_by_image", "AOI pixel area share per scene image", "各场景图像 AOI 像素面积占比"),
        Figure("Fig02", "zero_share_by_condition", "Trials with zero table or window fixation by condition",
               "各条件球台或窗户零注视试次比例"),
        Figure("Fig03", "aoi_overlay", "Scene images with original AOI outlines and the valid-scene mask; dashed "
               "line = panorama centre", "各场景底图叠加原始 AOI 轮廓与有效场景掩膜；虚线为全景中心"),
    ]
    step.unresolved += ["Projection, solid angle, head pose and visible time: pending technical confirmation.",
                        "Projection facts (software version, settings, initial orientation): author input needed.",
                        "Wording of the window-enrichment result: see Author_Writing_Notes item 4, and check it "
                        "against Enrichment_Contrasts of this run."]
    return step


QC_RULE = pd.DataFrame([
    {"Item": "Metric", "Rule": "ValidTrackingRatio = valid samples / all samples of the trial recording"},
    {"Item": "Valid sample", "Rule": "both eyes flagged valid (Validity Left and Right accepted) and gaze "
                                     "coordinates present and non-negative"},
    {"Item": "Threshold", "Rule": "trial retained when ValidTrackingRatio >= 0.60 (boundary included)"},
    {"Item": "Additional rules", "Rule": "trial also excluded when share conservation fails or a fixation has "
                                         "conflicting coordinates; missing CSV = not recorded"},
    {"Item": "Not used", "Rule": "the software Tracking Ratio[%] is recorded (SoftwareTrackingRatio) but not used for "
                                 "retention"},
    {"Item": "Sensitivity flags", "Rule": "TrackingPass_0.50 / TrackingPass_0.70 when present in the sealed QC table"},
    {"Item": "Source", "Rule": "paper_analysis.teacher.eye.recompute_tracking_quality and run_eye_stage2"},
])


PRIMARY_REASON_ORDER = ("missing_eye_csv", "ValidTrackingRatio_below_60_percent", "fixation_coordinate_conflict",
                        "attention_share_conservation_failed")
PRIMARY_REASON_RULE = ("proposed hierarchy, data availability before derived checks: missing file > valid tracking "
                       "< 60% > fixation coordinate conflict > attention-share conservation; the original QC "
                       "applies all criteria jointly and defines no precedence")


def _primary_reason(logged: str) -> str:
    reasons = [r.strip() for r in logged.split(";") if r.strip() and r.strip() != "nan"]
    if len(reasons) == 1:
        return reasons[0]
    known = [r for r in PRIMARY_REASON_ORDER if r in reasons]
    if known and set(reasons) <= set(PRIMARY_REASON_ORDER):
        return known[0]
    return "Unknown (logged reasons outside the hierarchy)"


def step03(src: Source) -> Step:
    status = src.csv("evidence", "R06d_eye_trial_status.csv")
    margins = src.csv("evidence", "R06r_retention_margins.csv")
    reasons = src.csv("evidence", "R06b_eye_exclusion_reasons_by_condition_round.csv")
    tracking = src.csv("evidence", "R06t_tracking_quality_by_condition_round.csv")
    order = src.csv("evidence", "R07b_presentation_order_by_round.csv")
    groups = src.csv("evidence", "R07_sequence_group_counts.csv")
    registered = (f"{status['Participant'].nunique()} participants, {len(status)} trials" if status is not None
                  else "all registered trials")
    step = Step(
        "Step03_EyeTracking_QC", "03_EyeTracking_QC.xlsx", "Retention, exclusion and sequence",
        "数据保留、排除与呈现顺序", "R1-6",
        f"Every registered trial ({registered}) is listed with its eye-tracking status from the "
        "original QC, the analysis and the software tracking ratio, the 50/70% flags where the sealed QC has them, "
        "the raw-file status and the exclusion level. Retention is reported by condition, round, condition x round "
        "and participant, against the registered denominator and against the eye-sample participants. Reasons are "
        "the original QC log entries; trials with several logged reasons keep all of them. Tracking quality is also "
        "described inside retained trials, because loss while looking at a window would bias the share without "
        "changing retention. Presentation order is read from the trial mapping.",
        f"逐条列出全部登记试次（{registered}）的原始 QC 眼动状态、分析用与软件追踪比例、封存 QC 中已有的 50/70% 标记、"
        "原始文件状态及排除层级。保留率按条件、轮次、条件×轮次和参与者报告，分母分别为全部登记试次和眼动样本参与者。"
        "排除原因取自原始 QC 记录，多个原因的试次全部保留。由于看窗户时的追踪丢失不会改变保留率却会使份额产生偏差，"
        "因此同时描述保留试次内部的追踪质量。呈现顺序取自试次映射表。",
        "The distribution of data loss over conditions and rounds, the logged reasons, and the order of scenes and "
        "participants in each sequence.",
        "数据丢失在条件与轮次上的分布、记录的排除原因，以及各序列的场景顺序与人数。",
        "Descriptive. It cannot show that data are missing at random or rule out loss related to head turning. "
        "The original QC applies its criteria jointly and defines no precedence; the primary reason of a trial "
        "with several logged reasons follows a proposed hierarchy (PrimaryReasonRule) and all logged reasons are "
        "kept (LoggedReasons).",
        "仅为描述。不能证明随机缺失，也不能排除与头部转向相关的丢失。原 QC 同时应用各项标准、未定义优先级；"
        "有多个记录原因的试次按建议层级确定主要原因（PrimaryReasonRule），全部原始原因保留在 LoggedReasons。",
    )
    step.code = ["src/paper_analysis/revision/r1_evidence.py", "src/paper_analysis/teacher/eye.py"]
    step.sample.append((f"Registered: {registered}.", f"登记：{registered}。"))
    if status is not None:
        status = status.copy()
        status["Included"] = status["Included"].astype(str).str.lower().isin(["true", "1"])
        status["LoggedReasons"] = status["EyeStatus"].where(~status["Included"])
        status["ReasonCount"] = status["LoggedReasons"].fillna("").map(lambda v: len([r for r in v.split(";") if r]))
        status["PrimaryReason"] = [("retained" if included else _primary_reason(str(reasons)))
                                   for included, reasons in zip(status["Included"], status["LoggedReasons"])]
        status["PrimaryReasonRule"] = np.where(status["ReasonCount"].gt(1), PRIMARY_REASON_RULE, "")
        name = f"All_{len(status)}_Trials"
        step.sheets.append(Sheet(name, _missing_status(status, ["ValidTrackingRatio", "SoftwareTrackingRatio",
                                                                "RecordingDuration"]), "R06d",
                                 "Planned = trial mapping; recorded = processed by eye QC (RawFileStatus)"))
        participant = (status.groupby("Participant").agg(RegisteredTrials=("Included", "size"),
                                                         RetainedTrials=("Included", "sum")).reset_index())
        none = participant.loc[participant["RetainedTrials"].eq(0)]
        some = participant.loc[participant["RetainedTrials"].gt(0)]
        flow = pd.DataFrame([
            {"Order": 0, "Node": "Registered", "Participants": len(participant), "Trials": len(status)},
            {"Order": 1, "Node": "Participants without any retained trial", "Participants": len(none),
             "Trials": int(none["RegisteredTrials"].sum())},
            {"Order": 2, "Node": "Single trials excluded (participants kept)", "Participants": len(some),
             "Trials": int((some["RegisteredTrials"] - some["RetainedTrials"]).sum())},
            {"Order": 3, "Node": "Primary eye sample", "Participants": len(some), "Trials": int(status["Included"].sum())},
        ])
        step.sheets.append(Sheet("Fig01_Data", flow, "R06d", "Counts only; no exclusion hierarchy is invented"))
        fig4 = status[["Participant", "GlobalTrialOrder", "WWR", "Complexity", "Block", "ValidTrackingRatio"]].assign(
            Retained=status["Included"], Threshold=TRACKING_THRESHOLD,
            Sample="all registered trials with a computable ratio")
        step.sheets.append(Sheet("Fig04_Data", fig4.loc[fig4["ValidTrackingRatio"].notna()], "R06d",
                                 f"{int(fig4['ValidTrackingRatio'].isna().sum())} registered trials have no ratio"))
        overall = int(status["Included"].sum())
        step.results.append((f"Retained {overall} of {len(status)} trials ({100 * overall / len(status):.2f}%) from "
                             f"{len(some)} of {len(participant)} participants.",
                             f"保留 {len(participant)} 人中的 {len(some)} 人、{len(status)} 个试次中的 {overall} 个"
                             f"（{100 * overall / len(status):.2f}%）。"))
    else:
        step.sheets += [_sheet("All_Registered_Trials", None, "R06d"), _sheet("Fig01_Data", None, "R06d"),
                        _sheet("Fig04_Data", None, "R06d")]
    if margins is not None:
        for sheet, margin, note in (("Participant_Retention", "participant", ""),
                                    ("Retention_by_Condition", "condition", ""),
                                    ("Retention_by_Round", "round", ""),
                                    ("Condition_Round", "condition_round", "RegisteredParticipants shows whether "
                                     "every cell has all participants"),
                                    ("Retention_Overall", "overall", "")):
            part = margins.loc[margins["Margin"].eq(margin)].dropna(axis=1, how="all")
            if "WWR" in part:
                part = _condition(part)
            step.sheets.append(Sheet(sheet, part, "R06r", ("Two denominators: all_registered and "
                                                            "eye_sample_participants. " + note).strip()))
        cells = margins.loc[margins["Margin"].eq("condition_round") & margins["Denominator"].eq("all_registered")]
        fig2 = _condition(cells.assign(Block=cells["Block"].astype(str)))
        step.sheets.append(Sheet("Fig02_Data", fig2, "R06r"))
        step.result_table = fig2.pivot_table(index="Condition", columns="Block", values="RetentionPercent") \
            .reindex(list(CONDITION_ORDER)).round(1).reset_index()
        if not margins["CountsConsistent"].astype(str).str.lower().eq("true").all():
            step.unresolved.append("Retention counts do not add up in some cells (CountsConsistent = False).")
    else:
        step.sheets += [_sheet(n, None, "R06r") for n in ("Participant_Retention", "Retention_by_Condition",
                                                         "Retention_by_Round", "Condition_Round", "Retention_Overall",
                                                         "Fig02_Data")]
    step.sheets += [_sheet("Exclusion_Reasons", reasons, "R06b", "A trial with several logged reasons counts once "
                           "per reason"),
                    _sheet("Tracking_Ratio_Statistics", tracking, "R06t", "Retained and non-retained trials; "
                           "Trials - TrialsWithValue = missing"),
                    _sheet("Sequence_Order", order, "R07b", "Actual order from the trial mapping; the planned order "
                           "of the experiment program is not in the data (author input)"),
                    _sheet("Sequence_Participants", groups, "R07", "registered_all, eye_primary, eeg_common_qc and "
                           "questionnaire_manuscript when the questionnaire stage ran"),
                    Sheet("QC_Rule", QC_RULE, "code", "The 60% rule as implemented")]
    step.sheets.append(Sheet("Fig03_Data", _condition(reasons), "R06b",
                             "A trial with several logged reasons counts once per reason")
                       if reasons is not None else _sheet("Fig03_Data", None, "R06b"))
    step.figures += [
        Figure("Fig01", "flow", "Sample flow from registered trials to the primary eye sample", "从登记试次到眼动主样本的样本流程"),
        Figure("Fig02", "retention_heatmap", "Retention by condition and round (retained/registered)",
               "各条件×轮次保留率（保留数/登记数）"),
        Figure("Fig03", "reasons_stacked", "Logged exclusion reasons by condition", "各条件记录的排除原因"),
        Figure("Fig04", "tracking_distribution", "Valid tracking ratio of all trials with a computable ratio; dashed "
               "line = 60% criterion", "所有可计算追踪比例试次的分布；虚线为 60% 阈值"),
    ]
    step.unresolved += ["Primary-reason hierarchy: needs the original QC definition from the authors; trials with "
                        "several reasons are marked Unknown.",
                        "Planned scene order of the experiment program: author input (actual order is reported).",
                        "Head-turn related loss: pending technical confirmation of pose recording during tracking loss."]
    if status is not None and not any(c.startswith("TrackingPass") for c in status.columns):
        step.unresolved.append("The sealed QC table has no 50%/70% flags in this run.")
    return step


def step04(src: Source) -> Step:
    effects = src.csv("models", "R10h_table2_effects_full_vs_first_round.csv")
    trials = src.csv("models", "R10_input_first_round_trials.csv")
    fixed = src.csv("models", "R10b_first_round_vs_full_fixed_effects.csv")
    cr2 = src.csv("models", "R10g_first_round_vs_full_CR2.csv")
    diagnostics = src.csv("models", "R10c_first_round_vs_full_diagnostics.csv")
    contrasts = src.csv("models", "R10a_first_round_vs_full_contrasts.csv")
    check = src.csv("models", "R10d_R13e_refit_reproduction_check.csv")
    beta_fixed = src.csv("models", "R10i_ordered_beta_full_vs_first_round.csv")
    beta_diagnostics = src.csv("models", "R10j_ordered_beta_diagnostics.csv")
    beta_check = src.csv("models", "R10k_ordered_beta_refit_check.csv")
    step = Step(
        "Step04_First_Round", "04_First_Round.xlsx", "First-round-only sensitivity", "仅第一轮敏感性分析", "R1-6",
        "The first-round analysis that was conducted (registered LMM on round 1, Block term dropped) is refitted "
        "and checked against the sealed Sensitivity_Block1 coefficients before any estimate is reported. Each "
        "Table 2 effect is given for the full sample and round 1 with model-based and CR2 confidence intervals "
        "(CR2: robust SE with Satterthwaite df). Adjusted p values are copied from the sealed tables where they "
        "exist, never recomputed. Ordered-beta estimates are listed on their own logit scale. The full-sample "
        "ordered-beta values are the sealed primary (Family A) estimates. The first-round ordered-beta values "
        "come from a supplementary refit made in this revision with the same model (Block dropped because it "
        "is constant); it is used only because its full-sample fit reproduces the sealed Family A coefficients "
        "(Ordered_Beta_Refit_Check). It is not an original result.",
        "对已开展的第一轮分析（第一轮数据上的登记 LMM，去掉 Block 项）重新拟合，并在报告任何估计前与封存的 Sensitivity_Block1 "
        "系数核对。Table 2 每个效应分别给出完整样本与第一轮的模型 CI 和 CR2 CI（CR2：稳健 SE 与 Satterthwaite 自由度）。"
        "校正后 p 值仅从封存表中复制，不重新计算。Ordered-beta 估计按其 logit 尺度单列。完整样本 ordered-beta 为封存的主模型"
        "（Family A）估计；第一轮 ordered-beta 为本轮修改中用同一模型补充拟合（Block 为常数故去掉），仅因其完整样本拟合复现了"
        "封存 Family A 系数（见 Ordered_Beta_Refit_Check）才使用；它不是原有结果。",
        "Whether the size and direction of each principal effect in round 1 is comparable with the full analysis.",
        "第一轮中各主要效应的大小和方向是否与完整分析相当。",
        "Round 1 is a subset of the full data, not an independent sample; overlapping CIs or equal signs do not "
        "show equivalence. Round 1 still contains six scenes with S3 asked after each, so it cannot remove all "
        "possible influence of the repeated question.",
        "第一轮是完整数据的子集而非独立样本；CI 重叠或方向一致不等于等效。第一轮仍有六个场景且每个场景后都问 S3，"
        "不能排除重复提问的全部影响。",
    )
    step.code = ["src/paper_analysis/revision/r1_models.py", "analysis/r/revision_r1_models.R",
                 "src/paper_analysis/revision/validation.py"]
    if trials is not None:
        step.sample.append((f"Round 1: {trials['Participant'].nunique()} participants, {len(trials)} trials; model N "
                            "per outcome in Model_Sample_Size.",
                            f"第一轮：{trials['Participant'].nunique()} 人、{len(trials)} 个试次；各结局模型样本量见 "
                            "Model_Sample_Size。"))
    step.sheets += [_sheet("First_Round_Trial_Data", trials, "R10_input"),
                    _sheet("Effect_Comparison", effects, "R10h", "One row per effect x layer x sample; SealedAdjustedP "
                           "copied from the sealed table named in SealedAdjustedPSource"),
                    _sheet("Full_Model_Results", fixed.loc[fixed["model"].astype(str).str.endswith("_full")]
                           if fixed is not None else None, "R10b"),
                    _sheet("Round1_Model_Results", fixed.loc[fixed["model"].astype(str).str.endswith("_first_round")]
                           if fixed is not None else None, "R10b"),
                    _sheet("CR2_Results", cr2, "R10g"), _sheet("Model_Sample_Size", diagnostics, "R10c"),
                    _sheet("WWR_Complexity_Contrasts", contrasts, "R10a"),
                    _sheet("Refit_Reproduction_Check", check, "R10d_R13e"),
                    _sheet("Ordered_Beta_Refit", beta_fixed, "R10i", "Supplementary refit of the primary ordered-"
                           "beta model (revision); full-sample rows exist only to verify it"),
                    _sheet("Ordered_Beta_Diagnostics", beta_diagnostics, "R10j"),
                    _sheet("Ordered_Beta_Refit_Check", beta_check, "R10k", "Full-sample refit vs sealed Family A")]
    if effects is not None:
        step.sheets.append(Sheet("Round1_Ordered_Beta", effects.loc[effects["Layer"].eq("ordered-beta")
                                                                    & effects["Sample"].eq("first_round")], "R10h",
                                 "Round-1 ordered-beta rows of Effect_Comparison; Status says whether the "
                                 "supplementary refit was used"))
    if effects is not None:
        for fid, rows in (("Fig01", effects["Layer"].eq("ordered-beta")),
                          ("Fig02", effects["Inference"].eq("CR2, Satterthwaite df"))):
            layer = effects.loc[rows]
            if layer["Status"].astype(str).str.startswith("estimated").any():
                note = ("Full sample: sealed Family A; round 1: supplementary refit (see Status). Rows not "
                        "estimated state why and are not drawn" if fid == "Fig01"
                        else "Non-estimated rows state why; they are not drawn")
                step.sheets.append(Sheet(f"{fid}_Data", layer, "R10h", note))
            else:
                reasons = "; ".join(sorted(layer["Status"].astype(str).unique())) or "no rows"
                step.sheets.append(Sheet(f"{fid}_Data", _blocked("R10h", f"no estimated effect in this layer "
                                                                 f"({reasons})"), "R10h"))
        counts = "; ".join(f"{k}: {v}" for k, v in effects["Status"].value_counts().items())
        step.results.append((f"Effect rows by status - {counts}.", f"各状态效应行数 - {counts}。"))
        show = effects.loc[effects["Inference"].eq("CR2, Satterthwaite df") & effects["Status"].eq("estimated")]
        if len(show):
            show = show.assign(Value=show.apply(lambda r: f"{r['Estimate']:.3f} [{r['CI_low']:.3f}, "
                                                          f"{r['CI_high']:.3f}]", axis=1))
            step.result_table = (show.pivot_table(index=["Outcome", "Effect"], columns="Sample", values="Value",
                                                  aggfunc="first").reset_index())
            step.results.append(("Table below: LMM estimate [CR2 95% CI] on the outcome scale.",
                                 "下表：LMM 估计值 [CR2 95% CI]，结局原尺度。"))
    else:
        step.sheets += [_sheet("Fig01_Data", None, "R10h"), _sheet("Fig02_Data", None, "R10h")]
    step.figures += [
        Figure("Fig01", "forest", "Ordered-beta (logit scale): full sample (sealed) vs round 1 (supplementary "
               "refit), one panel per outcome", "Ordered-beta（logit 尺度）：完整样本（封存）与第一轮（补充拟合），每个结局单独分面"),
        Figure("Fig02", "forest", "LMM with CR2 95% CI, full sample vs round 1, one panel and scale per outcome",
               "LMM + CR2 95% CI：完整样本与第一轮，每个结局单独分面与尺度"),
    ]
    step.unresolved += ["Verify the 14-effect list against the submitted Table 2 (it follows the supervisor's "
                        "Command 04).", "The repeated-S3 question is also addressed by the Block and position "
                        "terms of the primary models (Beyond_Stage1/S3_repetition_drift)."]
    return step


def step05(src: Source) -> Step:
    matched = src.csv("models", "R08m_matched_trials_all_fields.csv")
    unmatched = src.csv("models", "R08f_S3_eye_unmatched_records.csv")
    distribution = src.csv("models", "R08g_S3_distribution.csv")
    people = src.csv("models", "R08h_S3_participant_variability.csv")
    overlap = src.csv("models", "R15d_cross_modality_overlap.csv")
    questionnaire = src.csv("questionnaire", "Q05_model_input.csv")
    decision = src.csv("questionnaire", "Q03_sample_decision.csv")
    eye = src.csv("evidence", "R01f_trial_table_primary.csv")
    step = Step(
        "Step05_Subjective_Gaze_Matching", "05_Subjective_Gaze_Matching.xlsx", "Subjective-gaze matching (data "
        "preparation)", "主客观匹配（仅数据准备）", "R1-2",
        "Questionnaire trials (manuscript sample) and primary eye trials are matched one to one by participant and "
        "global trial order, never by row position; matched trials must agree on WWR and equipment (the stage stops "
        "otherwise), and round, position and sequence are cross-checked against the eye table. Unmatched records of "
        "both sides are listed with the reason. S3 is described per participant.",
        "问卷试次（论文样本）与眼动主样本试次按参与者和全局试次序号一对一匹配，不按行号；匹配试次的 WWR 与设备条件必须一致"
        "（否则阶段停止），轮次、位置与序列另与眼动表交叉核对。两端未匹配记录及原因逐条列出。按参与者描述 S3。",
        "The size of the matched sample, the availability of every indicator, and how much S3 varies within a "
        "person, which determines whether a within-person analysis is feasible.",
        "匹配样本规模、各指标的可用性及 S3 的个体内变异，决定个体内分析是否可行。",
        "Data preparation only: no correlation or model is part of this step, and no conclusion on agreement or "
        "divergence between self-report and gaze follows from it.",
        "仅为数据准备：本步不计算相关、不拟合模型，不能据此得出主客观一致或分异的结论。",
    )
    step.code = ["src/paper_analysis/revision/r1_models.py", "src/paper_analysis/revision/questionnaire_manuscript.py"]
    if matched is not None:
        values = [c for c in matched.columns if c not in ("Participant", "GlobalTrialOrder", "WWR", "Complexity",
                                                          "Block", "PositionWithinBlock", "OrderGroup",
                                                          "ExperienceGroup", "Gender", "AOIImageID")]
        step.sheets.append(Sheet("Matched_Trial_Data", _missing_status(matched, values), "R08m",
                                 "One row per matched trial; no centring is applied in this step"))
        cond = _condition(matched.groupby(["WWR", "Complexity", "Block"]).agg(
            Trials=("Participant", "size"), Participants=("Participant", "nunique")).reset_index())
        step.sheets.append(Sheet("Condition_Summary", cond, "R08m"))
        rows = []
        for column in values:
            present = pd.to_numeric(matched[column], errors="coerce").notna() if column != "ValidTrackingDuration_s" \
                else matched[column].notna()
            rows.append({"Indicator": column, "TrialsNonMissing": int(present.sum()),
                         "ParticipantsNonMissing": int(matched.loc[present, "Participant"].nunique()),
                         "TrialsMissing": int((~present).sum())})
        both = pd.to_numeric(matched["S3"], errors="coerce").notna() & pd.to_numeric(
            matched["TableShare"], errors="coerce").notna()
        rows.append({"Indicator": "S3 and TableShare both present", "TrialsNonMissing": int(both.sum()),
                     "ParticipantsNonMissing": int(matched.loc[both, "Participant"].nunique()),
                     "TrialsMissing": int((~both).sum())})
        step.sheets.append(Sheet("Indicator_Availability", pd.DataFrame(rows), "R08m"))
        if eye is not None:
            keys = ["Participant", "GlobalTrialOrder"]
            check_columns = [c for c in ("Block", "PositionWithinBlock", "OrderGroup") if c in matched and c in eye]
            cross = matched[keys + check_columns].merge(eye[keys + check_columns], on=keys, how="left",
                                                        suffixes=("_questionnaire", "_eye"), validate="one_to_one")
            summary = [{"Field": c, "Compared": int(cross[f"{c}_eye"].notna().sum()),
                        "Disagreements": int((cross[f"{c}_eye"].notna() & cross[f"{c}_questionnaire"].astype(str).ne(
                            cross[f"{c}_eye"].astype(str))).sum())} for c in check_columns]
            step.sheets.append(Sheet("Match_Consistency", pd.DataFrame(summary), "R08m vs R01f",
                                     "WWR and equipment are enforced by the stage; these fields are cross-checked"))
            if any(s["Disagreements"] for s in summary):
                step.unresolved.append("Some matched trials disagree on round, position or sequence "
                                       "(Match_Consistency).")
        step.sample.append((f"Matched: {matched['Participant'].nunique()} participants, {len(matched)} trials.",
                            f"匹配：{matched['Participant'].nunique()} 人、{len(matched)} 个试次。"))
    else:
        step.sheets += [_sheet(n, None, "R08m") for n in ("Matched_Trial_Data", "Condition_Summary",
                                                         "Indicator_Availability")]
    step.sheets += [_sheet("Questionnaire_Source", questionnaire, "Q05", "Questionnaire trials of the manuscript "
                           "sample as used by the models"),
                    _sheet("EyeTracking_Source", eye, "R01f", "Primary eye trials"),
                    _sheet("Unmatched_Records", unmatched, "R08f"), _sheet("Participant_Summary", people, "R08h"),
                    _sheet("S3_Distribution", distribution, "R08g"), _sheet("Questionnaire_Sample", decision, "Q03")]
    if matched is not None and overlap is not None:
        nodes = {"questionnaire": "Questionnaire sample", "eye_primary": "Primary eye sample",
                 "eye_primary + questionnaire": "Matched (S3 and eye)"}
        flow = overlap.loc[overlap["Samples"].isin(nodes)].copy()
        flow["Order"] = flow["Samples"].map(list(nodes).index)
        flow = flow.assign(Node=flow["Samples"].map(nodes), Participants=flow["ParticipantsWithMatchedTrials"],
                           Trials=flow["MatchedTrials"]).sort_values("Order")
        step.sheets.append(Sheet("Fig01_Data", flow[["Order", "Node", "Participants", "Trials"]], "R15d",
                                 "Counts of the samples as read by the models stage"))
        step.results.append((f"Matched {len(matched)} trials from {matched['Participant'].nunique()} participants.",
                             f"匹配 {matched['Participant'].nunique()} 人、{len(matched)} 个试次。"))
    else:
        step.sheets.append(_sheet("Fig01_Data", None, "R15d; R08m"))
    if people is not None:
        flat = int(people["NoWithinPersonVariation"].astype(str).str.lower().eq("true").sum())
        single = int(people["SingleMatchedTrial"].astype(str).str.lower().eq("true").sum()) \
            if "SingleMatchedTrial" in people else 0
        step.results.append((f"{flat} participant(s) gave the same S3 on every matched trial; {single} have a single "
                             "matched trial. None is excluded here.",
                             f"{flat} 名参与者在所有匹配试次中 S3 评分相同；{single} 名只有一个匹配试次。本步不排除任何人。"))
    step.sheets.append(_sheet("Fig02_Data", distribution, "R08g"))
    if decision is not None and "DecisionSource" in decision and decision["DecisionSource"].eq("reconstructed_unique").any():
        step.unresolved.append("The questionnaire exclusion list was reconstructed from reported statistics (unique "
                               "solution) and awaits the authors' confirmation.")
    step.unresolved.append("S3 wording and direction (1-7, higher = easier to keep attention on the table area) must "
                           "be checked against the questionnaire form by the authors.")
    step.figures += [Figure("Fig01", "flow", "Questionnaire, eye and matched samples", "问卷、眼动与匹配样本"),
                     Figure("Fig02", "s3_distribution", "S3 distribution: all questionnaire trials vs matched trials",
                            "S3 分布：全部问卷试次与匹配试次")]
    return step


def beyond_stage1(src: Source) -> Step:
    """Model-based results that answer a reviewer point directly; for the supervisor's decision."""
    sheets = []
    for name, stage, file, note in (
        ("TableShare_WWR_contrasts", "evidence", "R02b_share_WWR_contrasts.csv",
         "R1-1: table-share WWR contrasts with 95% CI (ordered-beta, Holm within three)"),
        ("TableShare_WWR_contrasts_CR2", "evidence", "R02c_share_WWR_contrasts_CR2.csv", "R1-1: LMM companion, CR2"),
        ("EEG_theta_rel_abs_total", "evidence", "R05b_occipital_theta_relative_absolute_total.csv",
         "R1-5: post hoc; occipital theta C1-C0 on relative, absolute and total power"),
        ("EEG_total_power_QA", "evidence", "R04_total_power_derivation_QA.csv", "R1-5: total power derivation"),
        ("ExperienceGroup_terms", "models", "R15a_ExperienceGroup_Q1_4_terms_across_modalities.csv",
         "R2: every ExperienceGroup (Q1.4) term across modalities"),
        ("ExperienceGroup_balance", "models", "R15b_ExperienceGroup_Q1_4_balance_by_sample.csv",
         "R2: group by sequence and sex, per sample"),
    ):
        sheets.append(_sheet(name, src.csv(stage, file), file.split("_")[0], note))
    s3 = src.csv("models", "R08b_S3_gaze_within_between_CR2.csv")
    if s3 is not None:
        primary = s3["model"].astype(str).str.endswith("_random_intercept")
        s3 = s3.assign(Role=np.where(primary, "primary", "sensitivity")).sort_values("Role", kind="stable")
    sheets.append(_sheet("S3_within_person_CR2", s3, "R08b", "R1-2: the random-intercept within/between model with "
                         "CR2 is the primary model (designated in docs/REVIEWER_R1_REVISION.md before the real-data "
                         "run); random-slope and within-condition variants are sensitivity rows"))
    sheets.append(_sheet("S3_within_person_ordinal", src.csv("models", "R08e_S3_ordinal_sensitivity.csv"), "R08e",
                         "R1-2: ordinal sensitivity, as for the questionnaire outcomes"))
    cr2 = src.csv("models", "R10g_first_round_vs_full_CR2.csv")
    drift = None
    if cr2 is not None:
        drift = cr2.loc[cr2["model"].eq("eye_full") & cr2["outcome"].isin(["TableShare", "WindowShare"])
                        & cr2["term"].isin(["Block", "PositionWithinBlockCentered"])]
    sheets.append(_sheet("S3_repetition_drift", drift, "R10g", "R1-6: if asking S3 after each scene steered later "
                         "gaze to the table, table share would rise over rounds and positions; these are the round and "
                         "position terms of the registered full-sample models"))
    tests = src.csv("models", "R06e_tracking_failure_tests.csv")
    if tests is not None:
        tests = tests.loc[tests["term"].eq("WWR (main + interaction)")]
    sheets.append(_sheet("Retention_WWR_test", tests, "R06e", "R1-6: the one prespecified test of WWR on retention "
                         "and on the valid-tracking ratio (likelihood ratio, WWR main + interaction)"))
    step = Step(
        "Beyond_Stage1", "Beyond_Stage1.xlsx", "Additional work beyond the Stage 1 commands",
        "超出第一阶段命令的额外工作", "R1-1, R1-2, R1-5, R1-6, R2",
        "Each sheet answers a reviewer request that needs a model. All come from refits verified against the sealed "
        "coefficients. Variants not prespecified are deliberately left out.",
        "每个工作表回答一项需要模型的审稿要求，均来自已与封存系数核对的重拟合。未预先设定的变体有意不纳入。",
        "See the note of each sheet.", "见各工作表说明。",
        "Not asked for by the Stage 1 commands. Additional_Work.xlsx gives, for each sheet, the reviewer point, "
        "why it advances the paper, which command scope it goes beyond, the basis and the risk.",
        "不在第一阶段命令范围内。Additional_Work.xlsx 逐项说明对应审稿意见、对论文的作用、超出哪条命令范围、依据和风险。",
        sheets=sheets)
    step.result_table = pd.DataFrame([{"Sheet": s.name, "Note": s.note, "Available": not _is_blocked(s.frame)}
                                      for s in sheets])
    return step


# --------------------------------------------------------------------------- writers
def _dictionary(sheets: list[Sheet]) -> pd.DataFrame:
    rows = []
    for sheet in sheets:
        for column in sheet.frame.columns:
            values = sheet.frame[column]
            rows.append({"Sheet": sheet.name, "Column": column,
                         "Description": COLUMN_DOCS.get(column, f"Column of source {sheet.source}"),
                         "Type": str(values.dtype), "Missing": int(values.isna().sum()), "Source": sheet.source,
                         "SheetNote": sheet.note})
    return pd.DataFrame(rows)


def write_workbook(path: Path, sheets: list[Sheet], audit: pd.DataFrame) -> None:
    names = [s.name for s in sheets] + ["Data_Dictionary", "Audit_Log"]
    if len(set(names)) != len(names):
        raise ValueError(f"Duplicate sheet names in {path.name}")
    all_sheets = sheets + [Sheet("Data_Dictionary", _dictionary(sheets), "generated"),
                           Sheet("Audit_Log", audit, "generated")]
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        for sheet in all_sheets:
            sheet.frame.to_excel(writer, sheet_name=sheet.name, index=False)
            ws = writer.sheets[sheet.name]
            ws.freeze_panes = "A2"
            if ws.max_row >= 1 and ws.max_column >= 1:
                ws.auto_filter.ref = ws.dimensions
            for column in ws.columns:
                width = max(len(str(c.value)) if c.value is not None else 0 for c in list(column)[:200])
                ws.column_dimensions[column[0].column_letter].width = min(max(10, width + 2), 60)


def _write_assets(step_dir: Path, assets: dict[str, Any]) -> list[str]:
    from PIL import Image

    written = []
    for relative, value in assets.items():
        target = step_dir / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(value, Path):
            shutil.copy2(value, target)
        else:
            Image.fromarray(np.asarray(value, dtype=np.uint8) * 255).save(target)
        written.append(relative)
    return written


def _report(path: Path, step: Step, status: list[dict]) -> None:
    from docx import Document

    doc = Document()
    doc.add_heading(f"{step.title_en} / {step.title_zh}", level=1)
    sections = [
        ("Reviewer point / 对应审稿意见", step.reviewer, step.reviewer),
        ("Data and method / 数据来源及方法", step.method_en, step.method_zh),
    ]
    for heading, en, zh in sections:
        doc.add_heading(heading, level=2)
        doc.add_paragraph(en)
        if zh != en:
            doc.add_paragraph(zh)
    doc.add_heading("Sample / 样本", level=2)
    for en, zh in step.sample or [("See the sheets of the workbook for the N of every table.",
                                   "各表样本量见工作簿。")]:
        doc.add_paragraph(en)
        doc.add_paragraph(zh)
    doc.add_heading("Results / 真实结果", level=2)
    for en, zh in step.results:
        doc.add_paragraph(en)
        doc.add_paragraph(zh)
    if step.result_table is not None and len(step.result_table):
        table = step.result_table.astype(object).where(step.result_table.notna(), "")
        grid = doc.add_table(rows=1, cols=len(table.columns))
        grid.style = "Table Grid"
        for cell, name in zip(grid.rows[0].cells, table.columns):
            cell.text = str(name)
        for row in table.itertuples(index=False):
            for cell, value in zip(grid.add_row().cells, row):
                cell.text = str(value)
        doc.add_paragraph(f"Full values: {step.workbook}. 完整数值见 {step.workbook}。")
    doc.add_heading("Figures / 图表索引", level=2)
    for figure in step.figures:
        doc.add_paragraph(f"{figure.fid}: {figure.caption_en}")
        doc.add_paragraph(f"{figure.fid}：{figure.caption_zh}")
    doc.add_heading("Conclusions supported / 能支持的结论", level=2)
    doc.add_paragraph(step.supports_en)
    doc.add_paragraph(step.supports_zh)
    doc.add_heading("Conclusions not supported / 不能支持的结论", level=2)
    doc.add_paragraph(step.limits_en)
    doc.add_paragraph(step.limits_zh)
    doc.add_heading("Unresolved / 未解决事项", level=2)
    blocked = [item for item in status if item["Status"] != "Completed"]
    for item in step.unresolved:
        doc.add_paragraph(item, style="List Bullet")
    for item in blocked:
        doc.add_paragraph(f"{item['Item']}: {item['Status']} ({item['Check']})", style="List Bullet")
    if not step.unresolved and not blocked:
        doc.add_paragraph("None. / 无。")
    doc.save(path)


def _run_script(python: str, script: Path) -> tuple[bool, str]:
    result = subprocess.run([python, "-I", str(script)], capture_output=True, text=True, cwd=script.parent)
    return result.returncode == 0, (result.stderr or result.stdout)[-400:]


def write_step(out: Path, step: Step, *, audit_base: pd.DataFrame, python: str,
               provenance: dict[str, Any] | None = None) -> list[dict]:
    step_dir = out / step.folder
    step_dir.mkdir(parents=True)
    (step_dir / "Figures").mkdir()
    (step_dir / "Scripts").mkdir()
    written_assets = _write_assets(step_dir, step.assets)
    _write_provenance(step_dir / "Scripts", step, provenance)
    # Data sheets in the order built, then one FigXX_Data sheet per figure in figure order.
    step.sheets = ([s for s in step.sheets if not re.fullmatch(r"Fig\d+_Data", s.name)]
                   + sorted((s for s in step.sheets if re.fullmatch(r"Fig\d+_Data", s.name)), key=lambda s: s.name))
    audit = audit_base.assign(Step=step.folder)
    write_workbook(step_dir / step.workbook, step.sheets, audit)
    status = []
    for sheet in step.sheets:
        status.append({"Item": f"sheet {sheet.name}", "Status": "Blocked" if _is_blocked(sheet.frame) else "Completed",
                       "Path": step.workbook, "Check": f"{len(sheet.frame)} rows; source {sheet.source}"})
    sheets = {s.name: s for s in step.sheets}
    for figure in step.figures:
        data = sheets.get(f"{figure.fid}_Data")
        if data is None or _is_blocked(data.frame) or data.frame.empty:
            status.append({"Item": f"figure {figure.fid}", "Status": "Blocked", "Path": "",
                           "Check": "plot data unavailable"})
            continue
        script = step_dir / "Scripts" / f"{figure.fid}.py"
        script.write_text(script_text(figure.kind, fig=figure.fid, xlsx=step.workbook, sheet=f"{figure.fid}_Data"),
                          encoding="utf-8")
        ok, log = _run_script(python, script)
        files = [step_dir / "Figures" / f"{figure.fid}.{ext}" for ext in ("svg", "pdf", "png")]
        ok = ok and all(f.is_file() and f.stat().st_size > 0 for f in files)
        status.append({"Item": f"figure {figure.fid}", "Status": "Completed" if ok else "Blocked",
                       "Path": f"Figures/{figure.fid}.svg/.pdf/.png; Scripts/{figure.fid}.py",
                       "Check": "redrawn from the workbook by its standalone script" if ok else f"redraw failed: {log}"})
    # Round trip: what the figures read is what was written.
    for name in [s.name for s in step.sheets if s.name.startswith("Fig") and not _is_blocked(s.frame)]:
        back = pd.read_excel(step_dir / step.workbook, sheet_name=name)
        if len(back) != len(sheets[name].frame):
            raise StageBlockedError(f"{step.folder}/{name}: workbook round trip changed the row count")
    if written_assets:
        status.append({"Item": "assets", "Status": "Completed", "Path": "Assets/",
                       "Check": f"{len(written_assets)} files (copied originals or masks derived from AOI polygons)"})
    _report(step_dir / step.workbook.replace(".xlsx", "_Report.docx"), step, status)
    status.append({"Item": "report", "Status": "Completed", "Path": step.workbook.replace(".xlsx", "_Report.docx"),
                   "Check": "bilingual sections, English first"})
    _status_md(step_dir / "STATUS.md", step, status)
    _readme(step_dir / "README.md", step)
    return status


def _write_provenance(scripts: Path, step: Step, provenance: dict[str, Any] | None) -> None:
    """Copy the analysis code that produced this step's sources and record how it was run."""
    provenance = provenance or {}
    repo = Path(provenance.get("repo_root") or REPO_ROOT)
    analysis = scripts / "analysis"
    copied = []
    for relative in step.code:
        source = repo / relative
        if source.is_file():
            analysis.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, analysis / source.name)
            copied.append(relative)
    for name, session in provenance.get("r_sessions", {}).items():
        analysis.mkdir(parents=True, exist_ok=True)
        shutil.copy2(session, analysis / f"R_session_info_{name}.txt")
    lines = ["# How the statistics of this step were produced", "",
             "The statistics were computed by the revision pipeline of the analysis repository and verified there "
             "(refits against the sealed coefficients, manuscript reconciliation). This folder holds a copy of the "
             "code for reading; run it from the repository.", "",
             "```", "python scripts/run_reviewer_revision.py all --config <local config> --run-id <run-id>",
             "python scripts/run_reviewer_revision.py teacher-package --run <outputs>/revision_runs/<run-id> "
             "--models-config <local r1-models config>", "```", "",
             f"- Revision run: `{provenance.get('run_id', 'unknown')}`",
             f"- Repository commit at export: `{provenance.get('repo_commit') or 'unknown'}`"]
    for stage, manifest in provenance.get("manifests", {}).items():
        packages = ", ".join(f"{k} {v}" for k, v in (manifest.get("python_packages") or {}).items())
        lines += [f"- Stage `{stage}`: commit `{manifest.get('git_commit')}`, created "
                  f"{manifest.get('created_at_utc')}, status {manifest.get('status') or manifest.get('extra', {}).get('status')}",
                  f"  - Python {str(manifest.get('python', '')).split(' ')[0]}; {packages}",
                  f"  - Analysis lock sha256 `{manifest.get('analysis_environment_lock_sha256')}`"]
    lines += ["- R: see `analysis/R_session_info_*.txt` (sessionInfo written by the R scripts)" if
              provenance.get("r_sessions") else "- R: no R session record in this run",
              "- Random seeds: participant bootstrap of Step01 uses seed 20261212 (5000 resamples); the mixed models "
              "involve no random numbers.", "", "Code copied into `analysis/`: " + (", ".join(
                  f"`{c}`" for c in copied) or "none"), "",
              "Figures: each `FigXX.py` here reads only its `FigXX_Data` sheet of the workbook; run it from the "
              "step folder (`python Scripts/FigXX.py`)."]
    scripts.mkdir(parents=True, exist_ok=True)
    (scripts / "RUN.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _status_md(path: Path, step: Step, status: list[dict]) -> None:
    lines = [f"# STATUS - {step.folder}", "", "| Item | Status | Path | Check |", "|---|---|---|---|"]
    lines += [f"| {s['Item']} | {s['Status']} | {s['Path']} | {str(s['Check']).replace('|', '/')} |" for s in status]
    blocked = [s for s in status if s["Status"] != "Completed"]
    lines += ["", f"Overall: {'Partial' if blocked else 'Completed'}", "",
              "Resume point: rerun the revision stage that writes the blocked source, then re-export into a new "
              "folder (the export never overwrites).", ""]
    if step.unresolved:
        lines += ["## Unresolved", ""] + [f"- {u}" for u in step.unresolved]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _readme(path: Path, step: Step) -> None:
    lines = [f"# {step.folder}", "", f"{step.title_en} / {step.title_zh} ({step.reviewer})", "",
             "## Reproduce", "",
             "Statistics: run the revision pipeline (`python scripts/run_reviewer_revision.py all --config ...`), "
             "then `python scripts/run_reviewer_revision.py teacher-package --run <run root>`.",
             "", "Figures only (no statistics rerun): from this folder run",
             "", "```", *[f"python Scripts/{f.fid}.py" for f in step.figures], "```", "",
             "Each script reads only its `FigXX_Data` sheet of the workbook and writes SVG, PDF and 600 dpi PNG "
             "to `Figures/`. Requirements: Python 3 with pandas, openpyxl, matplotlib (and Pillow for overlays).", "",
             "## Sheets", ""]
    lines += [f"- `{s.name}`: source {s.source}" + (f" - {s.note}" if s.note else "") for s in step.sheets]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _relative_paths(records: list[dict]) -> list[dict]:
    """Drop the machine-specific prefix shared by all input paths."""
    import os

    paths = [str(r["path"]) for r in records if r.get("path")]
    if len(paths) < 2:
        return [{**r, "path": Path(r["path"]).name} if r.get("path") else r for r in records]
    try:
        common = Path(os.path.commonpath(paths))
    except ValueError:
        return records
    return [{**r, "path": Path(r["path"]).relative_to(common).as_posix()} if r.get("path") else r for r in records]


def input_inventory(src: Source) -> pd.DataFrame:
    rows = []
    for key, stage in STAGE_DIRS.items():
        records = src.json(key, "input_hashes.json") or []
        manifest = src.json(key, "run_manifest.json") or {}
        for record in _relative_paths([dict(r) for r in records]):
            rows.append({"Stage": stage, "Category": Path(record["path"]).suffix.lstrip(".") or "file",
                         "RelativePath": record["path"], "SHA256": record.get("sha256"),
                         "Exists": record.get("exists"),
                         "VersionBasis": "content hash recorded when the stage ran; sealed outputs are verified "
                                         "by coefficient refits and manuscript reconciliation",
                         "StageStatus": manifest.get("status") or manifest.get("extra", {}).get("status")})
        if not records:
            rows.append({"Stage": stage, "Category": "", "RelativePath": "", "SHA256": None, "Exists": False,
                         "VersionBasis": "", "StageStatus": "Blocked: stage output missing"})
    return pd.DataFrame(rows)


ID_SOURCES = (("evidence", "R06d_eye_trial_status.csv"), ("questionnaire", "Q05_model_input.csv"),
              ("models", "R08m_matched_trials_all_fields.csv"), ("evidence", "R01f_trial_table_primary.csv"))


def participant_codes(src: Source) -> dict[str, str]:
    """Original participant code -> P01, P02, ... in order of first appearance (registered list first)."""
    seen: list[str] = []
    for key, name in ID_SOURCES:
        frame = src.csv(key, name)
        if frame is not None and "Participant" in frame:
            for value in frame["Participant"].dropna().astype(str).map(_numeric_form):
                if value not in seen:
                    seen.append(value)
    width = max(2, len(str(len(seen))))
    return {original: f"P{index:0{width}d}" for index, original in enumerate(seen, start=1)}


def _replace_ids(value: Any, codes: dict[str, str], embedded: list[str]) -> Any:
    if not isinstance(value, str):
        return value
    if value in codes:
        return codes[value]
    for original in embedded:              # codes inside composite strings (keys, lists)
        if original in value:
            value = value.replace(original, codes[original])
    return value


def pseudonymize_steps(steps: list[Step], codes: dict[str, str]) -> None:
    """Replace participant codes in every sheet and in the run-dependent report text, in place.

    Exact cell matches are always replaced. Inside longer strings only codes of two or more
    characters that contain a letter or CJK character are replaced, so numeric codes cannot
    corrupt numbers.
    """
    embedded = sorted((c for c in codes if len(c) >= 2 and re.search(r"[A-Za-z一-鿿]", c)), key=len, reverse=True)
    for step in steps:
        for sheet in step.sheets:
            frame = sheet.frame.copy()
            for column in frame.columns:
                if ID_COLUMN.match(str(column)):    # numeric codes are read as numbers: compare as text
                    frame[column] = frame[column].map(
                        lambda v: codes.get(_numeric_form(str(v)), v) if pd.notna(v) else v).astype(object)
                elif frame[column].dtype == object or isinstance(frame[column].dtype, pd.StringDtype):
                    frame[column] = frame[column].map(lambda v: _replace_ids(v, codes, embedded)).astype(object)
            sheet.frame = frame
        if step.result_table is not None:
            step.result_table = step.result_table.map(lambda v: _replace_ids(v, codes, embedded))
        step.results = [(_replace_ids(en, codes, embedded), _replace_ids(zh, codes, embedded))
                        for en, zh in step.results]
        step.sample = [(_replace_ids(en, codes, embedded), _replace_ids(zh, codes, embedded))
                       for en, zh in step.sample]
        step.unresolved = [_replace_ids(text, codes, embedded) for text in step.unresolved]


ID_COLUMN = re.compile(r"(?i)^(participant|participant_?id|participantcode|subject|subject_?id|pid)$")
NAME_COLUMN = re.compile(r"(?i)(^|_)(full_?)?name$|姓名|名字")
TEXT_SUFFIXES = (".md", ".py", ".R", ".csv", ".json", ".txt", ".svg")


def _docx_text(path: Path) -> str:
    import docx

    document = docx.Document(str(path))
    parts = [paragraph.text for paragraph in document.paragraphs]
    for table in document.tables:
        parts += [cell.text for row in table.rows for cell in row.cells]
    return "\n".join(parts)


def _numeric_form(value: str) -> str:
    text = value.strip()
    return text[:-2] if re.fullmatch(r"-?\d+\.0", text) else text


def leak_check(out: Path, codes: dict[str, str]) -> list[str]:
    """Search the written package for original participant codes and name-like columns.

    Covered: every workbook cell; the text of every Word report (paragraphs and tables); every
    Markdown, Python, R, CSV, JSON, text and SVG file (figures keep their text in SVG; the PDF and
    PNG twins are drawn from the same workbook sheets). Codes of two or more characters that
    contain a letter or CJK character are searched everywhere, also inside longer strings. Numeric
    codes are searched only in participant-ID columns, where an original code must not survive;
    elsewhere they would match ordinary numbers. Not covered: a name typed into free text that is
    not a registered participant code.
    """
    originals = [c for c in codes if len(c) >= 2 and re.search(r"[A-Za-z一-鿿]", c)]
    exact = set(originals)
    numeric = {_numeric_form(c) for c in codes if c not in exact}
    found = []
    for path in sorted(out.rglob("*.xlsx")):
        for name, frame in pd.read_excel(path, sheet_name=None, dtype=str).items():
            where = f"{path.relative_to(out)}/{name}"
            cells = frame.stack().dropna().astype(object).map(str)
            hits = cells.isin(exact) | cells.map(lambda v: any(o in v for o in originals))
            if hits.any():
                found.append(f"{where}: {int(hits.sum())} cell(s) with an original code")
            for column in frame.columns:
                header = str(column)
                if NAME_COLUMN.search(header):
                    found.append(f"{where}: column '{header}' looks like a name column")
                if ID_COLUMN.match(header) and numeric:
                    values = frame[column].dropna().astype(str).map(_numeric_form)
                    if values.isin(numeric).any():
                        found.append(f"{where}: column '{header}' holds {int(values.isin(numeric).sum())} "
                                     "original numeric code(s)")
    texts = [(path, path.read_text(encoding="utf-8", errors="replace"))
             for path in sorted(out.rglob("*")) if path.is_file() and path.suffix in TEXT_SUFFIXES]
    texts += [(path, _docx_text(path)) for path in sorted(out.rglob("*.docx"))]
    for path, text in texts:
        if any(o in text for o in originals):
            found.append(f"{path.relative_to(out)}: contains an original code")
    return found


def _id_check(src: Source) -> list[str]:
    warnings = []
    for key, name in (("evidence", "R06d_eye_trial_status.csv"), ("questionnaire", "Q05_model_input.csv")):
        frame = src.csv(key, name)
        if frame is not None and frame["Participant"].astype(str).str.contains(r"[一-鿿]").any():
            warnings.append(f"{name}: participant codes contain CJK characters - check they are not names "
                            "before submission")
    return warnings


AREA_BASIS_TEXT = {
    "pixel": "AOI pixels / valid scene pixels",
    "spherical": "cos(latitude)-weighted AOI pixels / cos(latitude)-weighted valid scene pixels (equirectangular)",
}


AUTHOR_NOTES = """# Writing notes for the authors / 给作者的写作建议

These are suggestions, not decisions. Each states the basis and the risk.
以下为建议而非决定，每条说明依据与风险。

1. **R1-1 conclusion / 结论表述.** Table share did not decrease and the table-window difference shrinks
   mechanically when window share rises. Suggested claim: larger windows attracted additional gaze without a
   measurable loss of table gaze (bound it with the CI of the table-share contrast, Beyond_Stage1). The
   appraisal-attention divergence then means the two responses moved differently with WWR, not that windows
   drew attention away from the tables.
   球台份额未下降，窗户份额上升时差值必然缩小。建议表述：大窗吸引了额外注视，但未测到球台注视的减少（以球台份额
   对比的 CI 给出上限）。“评价与注意的分异”应解释为两类反应随 WWR 的变化方向不同，而非窗户把注意从球台拉走。
   Risk if unchanged: the reviewer's point (1) stands and recurs. 不改的风险：审稿意见（1）仍成立并会再次被提出。

2. **Equipment factor name / 设备因素命名.** By the manuscript's own Feature Congestion values, equipment changed
   congestion by more than an order of magnitude less than WWR15 to 75 did, yet lowered all five ratings. Calling the factor "visual
   complexity" attributes the effect to something the metric barely changed. Suggested: "ancillary equipment
   (arrangement tested)". The core finding is unaffected.
   按论文自身的 Feature Congestion 数值，设备带来的变化比 WWR 15→75 小一个数量级以上，评分却全面下降。称其为
   “视觉复杂度”会把效应归于该指标几乎未变的属性。建议改称“辅助设备（所测试的布置）”，核心发现不受影响。
   Risk if unchanged: R1-4 and Reviewer 2 (how the complexity level was chosen) will press the same point.

3. **"Exercise frequency" / 运动频率.** The grouping variable is Q1.4, table-tennis participation frequency, split
   2/2 (Table A.1). Name it so in Methods; Reviewer 2's question may stem from the vaguer label. By design it is a
   between-person factor crossed with the within-person WWR and equipment conditions (balance: Beyond_Stage1).
   分组变量为 Q1.4 乒乓球参与频率（2/2 划分，Table A.1），方法部分应如实命名。它是与个体内 WWR、设备条件交叉的个体间因素。

4. **Window enrichment / 窗户 Enrichment.** {enrichment_note}

5. **Occipital theta / 枕叶 θ.** State in the abstract that it comes from the post hoc factor-level analysis, and
   that the four onset trims reuse overlapping data from the same participants and trials (robustness to
   onset trimming, not replication).
   摘要中注明来自事后因素层面分析；四种起始剔除使用同一批参与者与试次的重叠数据，只说明对起始剔除稳健，不是重复验证。

6. **Head orientation / 头部朝向.** Unless technical confirmation shows independent head-pose data, state that
   visible time could not be separated from gaze selection. A gaze-centred proxy is not offered: centring the
   field of view on each fixation makes "in view" follow "looked at", so it cannot answer the reviewer's question.
   除非技术确认存在独立头部姿态数据，应如实说明无法区分可见时长与视线选择。不提供以注视点为中心的近似指标：那样“在视野内”
   由“是否注视”决定，回答不了审稿人的问题。
"""


def _provenance(run_root: Path, repo_commit: str | None, repo_root: Path) -> dict[str, Any]:
    manifests, sessions = {}, {}
    for key, stage in STAGE_DIRS.items():
        path = run_root / stage / "run_manifest.json"
        if path.is_file():
            manifest = json.loads(path.read_text(encoding="utf-8"))
            manifest.pop("config_path", None)          # machine-specific; not needed to reproduce
            manifests[stage] = manifest
        session = run_root / stage / "R_session_info.txt"
        if session.is_file():
            sessions[stage] = session
    return {"run_id": run_root.name, "repo_commit": repo_commit, "repo_root": repo_root, "manifests": manifests,
            "r_sessions": sessions}


def _enrichment_note(src: Source) -> str:
    """Item 4 of the writing notes, from this run's sealed-basis WWR post hoc (Holm over three pairs)."""
    qa = src.csv("models", "R13_area_basis_QA.csv")
    posthoc = src.csv("models", "R13b_enrichment_WWR_posthoc_by_area_basis.csv")
    if qa is None or posthoc is None or "SealedBasis" not in qa:
        return ("Not written: the area-basis QA or the enrichment post hoc is missing from this run.\n"
                "   未生成：本次运行缺少面积基准核查或 Enrichment 事后比较。")
    basis = str(qa["SealedBasis"].iloc[0])
    rows = posthoc.loc[posthoc["area_basis"].eq(basis) & posthoc["outcome"].eq("LogWindowEnrichment")]
    hits = rows.loc[pd.to_numeric(rows["p.value"], errors="coerce").lt(0.05), "contrast"].astype(str).tolist()
    listed = ", ".join(hits) if hits else "none"
    stepwise = len(hits) == len(rows) == 3
    return (f"In this run (Step02 Enrichment_Contrasts, sealed {basis} area basis) the window-enrichment WWR "
            f"contrasts with Holm p < .05 are: {listed}. "
            + ("All three pairs differ." if stepwise else "Describe exactly these pairs; a stepwise increase with "
               "WWR (the pattern of the unadjusted window share) would need all three.")
            + f"\n   本次运行（Step02 Enrichment_Contrasts，封存的 {basis} 面积基准）窗户 Enrichment 的 WWR 两两比较中 Holm p < .05 的为："
            f"{listed}。" + ("三对均有差异。" if stepwise else "按这几对如实描述；写成随 WWR 逐级增加（未校正窗户份额的模式）需要三对都有差异。"))


def _pending_files(src: Source) -> pd.DataFrame:
    rows = [{"Item": name, "Status": "missing from this run",
             "Needed for": "the sheet(s) listed as Blocked in the step STATUS"}
            for name, info in sorted(src.used.items()) if not info.get("exists")]
    rows += [{"Item": item, "Status": "author input", "Needed for": need} for item, need in (
        ("Projection facts (aSee version, settings, initial orientation)", "Step02 Projection_Audit"),
        ("Confirmation of the proposed primary-reason hierarchy", "Step03 PrimaryReasonRule"),
        ("Planned scene order of the experiment program", "Step03 Sequence_Order"),
        ("Questionnaire form (S3 wording and direction)", "Step05"),
        ("Confirmation of the reconstructed questionnaire exclusion list", "Step05 Questionnaire_Sample"))]
    return pd.DataFrame(rows)


# Category 2 of the delivery: work the Stage 1 commands did not ask for, kept because it advances the revision.
# Each entry names the reviewer point, what it does for the paper, which command scope it goes beyond (by
# section, not quoted), the basis for doing it anyway, and the risk. "Where" lists the package sheets or files.
ADDITIONAL_WORK = (
    dict(ID="A01", Item="Fixation seconds per second of mapped gaze samples", Reviewer="R1-1",
         Where=("Step01_Absolute_TFD", "Trial_Data", "Table_per_MappedTime"),
         Scope="Command 01 asks for absolute seconds; this is added alongside, not instead",
         Advances="Separates gaze allocation from tracking quality when absolute seconds are compared.",
         Advances_zh="把注视分配与追踪质量分开，便于解释绝对秒数的差异。",
         Basis="Retained trials have 60-100% valid tracking, so absolute seconds scale partly with tracking "
               "quality rather than attention.",
         Basis_zh="保留试次的有效追踪率在 60%–100% 之间，绝对秒数部分随追踪质量而非注意变化。",
         Risk="A ratio, not a duration: report it as supplementary to the absolute seconds. The denominator is "
              "mapped sample time (all exported samples x mean regular interval, from per-sample timestamps), "
              "not valid tracking duration: a fixation counts in full when any of its samples is valid, so TFD "
              "exceeds valid-sample time in many trials and that ratio is not a proportion. Gaps in the export "
              "are reported separately as GapDuration_s.",
         Risk_zh="这是比率而非时长，应作为绝对秒数的补充报告。分母为映射样本时间（导出的全部样本数 × 平均正常间隔，"
                 "由逐样本时间戳计算），而非有效追踪时长：注视只要含一个有效样本即按全长计入 TFD，"
                 "许多试次的 TFD 超过有效样本时间，该比值不是比例。导出文件中的断档另列为 GapDuration_s。"),
    dict(ID="A02", Item="Table-share WWR contrasts with 95% CI", Reviewer="R1-1",
         Where=("Beyond_Stage1", "TableShare_WWR_contrasts", "TableShare_WWR_contrasts_CR2"),
         Scope="Usage note section 06 defers inferential tests of TFD; these are share contrasts",
         Advances="Gives the upper bound needed to claim no measurable loss of table gaze (writing note 1).",
         Advances_zh="为“未测到球台注视减少”提供 CI 上限（写作建议第 1 条依赖它）。",
         Basis="Post hoc contrasts of the sealed Table 2 primary and companion models; no new model.",
         Basis_zh="来自已封存的 Table 2 主模型和伴随模型的事后对比，未新建模型。",
         Risk="Low. An absence claim must rest on the CI, not on p > .05.",
         Risk_zh="低。“未减少”的结论应以 CI 为依据，而不是 p > .05。"),
    dict(ID="A03", Item="S3 within/between-person models", Reviewer="R1-2",
         Where=("Beyond_Stage1", "S3_within_person_CR2", "S3_within_person_ordinal"),
         Scope="Command 05 and usage note section 06 defer the formal within-person model",
         Advances="Answers the reviewer's central question on the subjective-attention link.",
         Advances_zh="回答审稿人关于主观注意与眼动关联的核心问题。",
         Basis="Primary model (random intercept, CR2) designated in the repository documentation before the "
               "real-data run; it controls WWR x equipment, group, gender, round, position and sequence, the "
               "direction the supervisor named for the later analysis.",
         Basis_zh="主模型（随机截距 + CR2）在跑真实数据前已写入仓库文档；控制 WWR×设备、组别、性别、轮次、位置和序列，"
                  "与老师提出的后续控制方向一致。",
         Risk="If the supervisor specifies a different model, that specification is primary and this one becomes "
              "a sensitivity analysis. Fix the specification before reading these results, so that the model is "
              "not chosen from them.",
         Risk_zh="若老师另定模型，以老师的设定为主，此处降为敏感性分析。建议先确定设定再看这些结果，避免依结果选模型。"),
    dict(ID="A04", Item="Repetition drift of gaze (round and position terms)", Reviewer="R1-6",
         Where=("Beyond_Stage1", "S3_repetition_drift"),
         Scope="Outside the five commands; existing coefficients only",
         Advances="Tests whether asking S3 after each scene steered later gaze towards the table.",
         Advances_zh="检验每个场景后询问 S3 是否让后续注视偏向球台。",
         Basis="Round and position terms of the registered full-sample models; nothing refitted.",
         Basis_zh="取自已登记完整样本模型的轮次和位置系数，未重新拟合。",
         Risk="Low.", Risk_zh="低。"),
    dict(ID="A05", Item="WWR test on retention and valid tracking", Reviewer="R1-6",
         Where=("Beyond_Stage1", "Retention_WWR_test"),
         Scope="Command 03 excludes a retained GLMM; usage note section 06 defers missingness models",
         Advances="Answers whether exclusions depend on condition, which descriptive tables cannot test.",
         Advances_zh="回答排除是否与条件有关；描述性表格无法检验这一点。",
         Basis="One prespecified likelihood-ratio test; the descriptive retention tables remain the main evidence.",
         Basis_zh="只做一项预设的似然比检验；描述性保留率表仍是主要证据。",
         Risk="Limited power: a non-significant test is not evidence that data are missing at random.",
         Risk_zh="检验功效有限：不显著不等于数据完全随机缺失。"),
    dict(ID="A06", Item="Occipital theta on relative, absolute and total power", Reviewer="R1-5",
         Where=("Beyond_Stage1", "EEG_theta_rel_abs_total", "EEG_total_power_QA"),
         Scope="Command 00 and usage note section 06 leave EEG out of Stage 1",
         Advances="Shows whether the relative-power effect reflects a change in total power.",
         Advances_zh="说明相对功率效应是否来自总功率变化。",
         Basis="Post hoc, on the sealed EEG common sample; it does not touch the eye-tracking results.",
         Basis_zh="事后分析，使用已封存的 EEG 共同样本，不影响眼动结果。",
         Risk="The supervisor may schedule EEG separately; keep the post hoc label.",
         Risk_zh="老师可能另排 EEG 阶段；必须保留“post hoc”标注。"),
    dict(ID="A07", Item="Experience group (Q1.4) terms and balance", Reviewer="R2",
         Where=("Beyond_Stage1", "ExperienceGroup_terms", "ExperienceGroup_balance"),
         Scope="Reviewer 2 is outside the Stage 1 commands (R1 only)",
         Advances="Answers Reviewer 2 on the grouping variable with numbers already computed.",
         Advances_zh="用已有结果回答审稿人 2 关于分组变量的问题。",
         Basis="Collected existing terms and a balance table; no new model.",
         Basis_zh="汇总已有系数和平衡表，未新建模型。",
         Risk="Low.", Risk_zh="低。"),
    dict(ID="A08", Item="Writing notes for the authors", Reviewer="R1-1 to R1-6, R2",
         Where=("Author_Writing_Notes.md",),
         Scope="Not requested; suggestions, not analyses",
         Advances="Turns the results into wording that answers each point.",
         Advances_zh="把结果转成回应各条意见的措辞。",
         Basis="Each note states its basis and the risk of leaving the text unchanged.",
         Basis_zh="每条写明依据以及不改的风险。",
         Risk="Suggestions only; the authors decide.", Risk_zh="仅为建议，由作者决定。"),
)

# Category 2b: points where we question the commands or the manuscript, with the basis and the risk.
COMMAND_QUESTIONS = (
    dict(ID="Q01", Topic="Primary exclusion reason", Command="03",
         Point="The command asks for one primary reason per excluded trial but gives no rule; the original QC "
               "applies all criteria jointly. We applied the proposed hierarchy in Step03 (PrimaryReasonRule).",
         Point_zh="命令要求每个被排除试次给出一个主要原因，但没有给规则；原 QC 是所有标准同时判定。Step03 按我们提出的层级给出（PrimaryReasonRule）。",
         Risk="Counts by primary reason depend on the order; please confirm or replace it.",
         Risk_zh="按主要原因的计数取决于层级顺序，请老师确认或另定。"),
    dict(ID="Q02", Topic="Absolute seconds and tracking quality", Command="01",
         Point="Absolute seconds of retained trials depend on valid tracking (60-100%). Valid tracking duration "
               "is measured for every trial from its per-sample timestamps; time missing from the export (gaps "
               "> 12 ms) is reported as GapDuration_s, with 6, 50 and 100 ms cut-offs as sensitivity columns.",
         Point_zh="保留试次的绝对秒数受有效追踪率（60%–100%）影响。有效追踪时长按逐样本时间戳对每个试次直接计算；"
                  "导出中缺失的时间（间隔 > 12 ms）另列为 GapDuration_s，并给出 6、50、100 ms 的敏感性列。",
         Risk="Comparing absolute seconds across conditions without A01 can mix attention with tracking quality.",
         Risk_zh="不参考 A01 就比较各条件的绝对秒数，可能把注意与追踪质量混在一起。"),
    dict(ID="Q03", Topic="R1-2 needs a model", Command="05",
         Point="The command stops at matched data, but the reviewer asks for the association itself. The matched "
               "data are ready (Step05) and a model designated before the real-data run exists (A03).",
         Point_zh="命令只做到数据匹配，但审稿人要的是关联本身。匹配数据已就绪（Step05），且有跑数据前就设定的模型（A03）。",
         Risk="Delaying the model delays the answer to the reviewer's central point; fix the specification first.",
         Risk_zh="推迟建模会推迟对核心意见的回应；建议先确定模型设定。"),
    dict(ID="Q04", Topic="Retention needs a test", Command="03",
         Point="The command excludes a retention model, but descriptive rates cannot show whether exclusions "
               "depend on condition. One prespecified test is provided (A05).",
         Point_zh="命令不拟合保留模型，但描述性保留率无法说明排除是否与条件有关。我们提供了一项预设检验（A05）。",
         Risk="Without a test, the reviewer's question on selective exclusion remains open.",
         Risk_zh="没有检验，审稿人关于选择性排除的问题仍悬而未决。"),
    dict(ID="Q05", Topic="Questionnaire Holm family not stated", Command="manuscript 2.7.3",
         Point="The Methods say only that Holm was applied within prespecified questionnaire families. "
               "WWR family used in this run: {family}. Every other questionnaire contrast is adjusted across S1-S5.",
         Point_zh="方法部分只写了在预设的问卷检验族内做 Holm 校正。本次运行的 WWR 校正族：{family}。其余问卷对比均在 S1–S5 之间校正。",
         Risk="Unstated families invite a request to recompute; add one sentence naming the family.",
         Risk_zh="不写明校正族，容易被要求重算；建议补一句写明。"),
)


def _register_status(entry: dict, out: Path, steps: dict[str, "Step"]) -> str:
    where = entry["Where"]
    if len(where) == 1:
        return "Included" if (out / where[0]).is_file() else "Not available: file not written"
    step = steps.get(where[0])
    if step is None:
        return "Not available: step not built"
    if where[0] == "Step01_Absolute_TFD":
        sheet = next((s for s in step.sheets if s.name == where[1]), None)
        if sheet is None or _is_blocked(sheet.frame) or where[2] not in sheet.frame.columns:
            return "Not available: column absent from the source run"
        values = pd.to_numeric(sheet.frame[where[2]], errors="coerce")
        if values.notna().any():
            return "Included" if values.notna().all() else f"Partial: {int(values.isna().sum())} trial(s) NA"
        reason = "the valid tracking duration it divides by is NA"
        if "ValidTrackingDuration_status" in sheet.frame:
            stated = sheet.frame["ValidTrackingDuration_status"].dropna().astype(str).unique()
            reason += f" ({'; '.join(sorted(stated))})" if len(stated) else ""
        return f"Not available: every value is NA; {reason}"
    sheets = {s.name: s for s in step.sheets}
    blocked = [name for name in where[1:] if name not in sheets or _is_blocked(sheets[name].frame)
               or not len(sheets[name].frame)]
    if not blocked:
        return "Included"
    if len(blocked) < len(where) - 1:
        return "Partial: not available - " + ", ".join(blocked)
    return "Not available: source files missing from the run (see the sheet's reason)"


def _questionnaire_wwr_family(src: Source) -> str:
    contrasts = src.csv("questionnaire", "Q05e_contrasts_holm.csv")
    if contrasts is None or not {"family", "holm_family"}.issubset(contrasts.columns):
        return "not recorded in this run (questionnaire stage output absent)"
    values = contrasts.loc[contrasts["family"].eq("WWR_pairwise"), "holm_family"].dropna().astype(str).unique()
    return ", ".join(sorted(values)) or "not recorded in this run"


def additional_work(out: Path, steps: dict[str, "Step"], family: str = "not recorded in this run"
                    ) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for entry in ADDITIONAL_WORK:
        where = entry["Where"]
        location = where[0] if len(where) == 1 else f"{where[0]}: " + ", ".join(where[1:])
        rows.append({"ID": entry["ID"], "Item": entry["Item"], "Reviewer point": entry["Reviewer"],
                     "Where": location, "Beyond which command scope": entry["Scope"],
                     "Status": _register_status(entry, out, steps),
                     "Why it advances the paper": entry["Advances"], "作用": entry["Advances_zh"],
                     "Basis": entry["Basis"], "依据": entry["Basis_zh"],
                     "Risk": entry["Risk"], "风险": entry["Risk_zh"]})
    questions = pd.DataFrame([{"ID": q["ID"], "Topic": q["Topic"], "Command or text": q["Command"],
                               "Point": q["Point"].replace("{family}", family),
                               "说明": q["Point_zh"].replace("{family}", family), "Risk": q["Risk"], "风险": q["Risk_zh"]}
                              for q in COMMAND_QUESTIONS])
    return pd.DataFrame(rows), questions


def export(run_root: str | Path, outdir: str | Path, *, scenes: dict[str, Any] | None = None,
           rules: str | Path | None = None, python: str | None = None, repo_commit: str | None = None,
           repo_root: str | Path | None = None, pseudonymize: bool = True,
           package_config: dict[str, Any] | None = None) -> dict:
    from . import package_records as records
    from .teacher_requirements import Context, evaluate

    package_config = package_config or {}

    run_root, out = Path(run_root).resolve(), Path(outdir).resolve()
    archive = out.with_name(out.name + ".zip")
    if not run_root.is_dir():
        raise StageBlockedError(f"Revision run {run_root} does not exist")
    if out.exists() and any(out.iterdir()):
        raise StageBlockedError(f"Output directory {out} is not empty; existing packages are protected")
    if archive.exists():
        raise StageBlockedError(f"{archive} exists; existing packages are protected")
    out.mkdir(parents=True, exist_ok=True)
    python = python or sys.executable
    src = Source(run_root)
    src.corrections = records.data_corrections(package_config.get("data_corrections"))
    steps = [step01(src), step02(src, scenes), step03(src), step04(src), step05(src), beyond_stage1(src)]
    codes = participant_codes(src) if pseudonymize else {}
    if codes:
        pseudonymize_steps(steps, codes)
        # The map stays beside the package (never inside it, never in the ZIP) for the authors' own checks.
        pd.DataFrame({"OriginalCode": list(codes), "PackageCode": list(codes.values())}).to_csv(
            out.with_name(out.name + "_PARTICIPANT_CODE_MAP_LOCAL_ONLY.csv"), index=False, encoding="utf-8-sig")
    generated = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    provenance = _provenance(run_root, repo_commit, Path(repo_root or REPO_ROOT))
    audit = pd.DataFrame([{"SourceFile": name, "Exists": info.get("exists"), "SHA256": info.get("sha256"),
                           "Rows": info.get("rows"), "RunRoot": run_root.name, "GeneratedUTC": generated,
                           "RepositoryCommit": repo_commit} for name, info in sorted(src.used.items())])
    overview, statuses = [], {}
    for step in steps:
        status = write_step(out, step, audit_base=audit, python=python, provenance=provenance)
        statuses[step.folder] = status
        blocked = [s["Item"] for s in status if s["Status"] != "Completed"]
        overview.append({"Step": step.folder, "Status": "Partial" if blocked else "Completed",
                         "Blocked": "; ".join(blocked)})
    inventory = input_inventory(src)
    write_workbook(out / "Input_Inventory.xlsx", [Sheet("Inputs", inventory, "input_hashes.json"),
                                                  Sheet("Pending_Files", _pending_files(src), "generated"),
                                                  Sheet("Data_Corrections", records.corrections_sheet(src.corrections),
                                                        "package config", "Aggregate counts only; the per-file "
                                                        "plan stays with the authors")], audit)
    rules_copied = bool(rules and Path(rules).is_file())
    if rules_copied:
        shutil.copy2(rules, out / "REVISION_RULES.md")
    else:
        (out / "REVISION_RULES.md").write_text(
            "# REVISION_RULES\n\nPlace the supervisor's Command 00 text here (pass --rules to copy it).\n",
            encoding="utf-8")
    (out / "Author_Writing_Notes.md").write_text(AUTHOR_NOTES.replace("{enrichment_note}", _enrichment_note(src)),
                                                 encoding="utf-8")
    register, questions = additional_work(out, {s.folder: s for s in steps}, _questionnaire_wwr_family(src))
    design = None
    status_table = src.csv("evidence", "R06d_eye_trial_status.csv")
    if codes and status_table is not None:
        design = status_table[["Participant", "GlobalTrialOrder", "WWR", "Complexity", "Block"]].assign(
            Participant=status_table["Participant"].astype(str).map(_numeric_form).map(codes))
    attached, attached_files = records.attach_external(out, package_config, set(codes.values()), design)
    external = records.external_register(package_config, attached)
    write_workbook(out / "Additional_Work.xlsx", [Sheet("Additional_Work", register, "generated"),
                                                  Sheet("External_Work", external, "package config",
                                                        "Done outside the revision pipeline (analysis/"
                                                        "supplementary_1213); attached only within the boundary"),
                                                  Sheet("External_Files", attached_files, "package config",
                                                        "Attached tables: codes and trial design checked"),
                                                  Sheet("Questions_on_Commands", questions, "generated")], audit)
    if codes:
        warnings = [f"original participant code left in {hit}" for hit in leak_check(out, codes)]
    else:
        warnings = _id_check(src)
    reconciliation = src.csv("evidence", "R09_manuscript_reconciliation.csv")
    if reconciliation is not None:          # the same reasons as Step01 Reproduction_Audit
        reconciliation = reconciliation.assign(
            MismatchReason=records.mismatch_reasons(reconciliation, src.corrections))
    context = Context(out=out, steps={s.folder: s for s in steps}, status=statuses, rules_copied=rules_copied,
                      privacy_warnings=warnings, reconciliation=reconciliation,
                      confirmations=package_config.get("author_confirmations", {}))
    compliance = evaluate(context)
    counts = compliance["Status"].value_counts()
    summary_frame = pd.DataFrame({"Status": counts.index, "Requirements": counts.to_numpy()})
    write_workbook(out / "Command_Compliance.xlsx", [Sheet("Requirements", compliance, "teacher_requirements"),
                                                     Sheet("Summary", summary_frame, "generated")], audit)
    folders = {"01": "Step01_Absolute_TFD", "02": "Step02_AOI_Audit", "03": "Step03_EyeTracking_QC",
               "04": "Step04_First_Round", "05": "Step05_Subjective_Gaze_Matching"}
    for command, folder in folders.items():
        rows = compliance.loc[compliance["Command"].eq(command)]
        lines = ["", f"## Supervisor Command {command}: requirement by requirement", "",
                 "| ID | Requirement | Status | Evidence or reason |", "|---|---|---|---|"]
        lines += [f"| {r['ID']} | {r['Requirement']} | {r['Status']} | {str(r['Evidence or reason']).replace('|', '/')} |"
                  for _, r in rows.iterrows()]
        with (out / folder / "STATUS.md").open("a", encoding="utf-8") as handle:
            handle.write("\n".join(lines) + "\n")
    lines = ["# BAE_Revision - acceptance checklist", "", f"Revision run: `{run_root.name}`; generated {generated}; "
             f"repository commit {repo_commit or 'unknown'}.", "",
             "The delivery has two parts: (1) what the supervisor's commands asked for, with the reason for "
             "anything not completed; (2) work we added because it advances the revision, each with its basis "
             "and risk, followed by the points where we question the commands or the manuscript.", "",
             *records.corrections_lines(src.corrections),
             "## Part 1 - Supervisor requirements", "",
             "Every requirement of Commands 00-05 is listed in `Command_Compliance.xlsx` with its status, the "
             "evidence or the reason, and the risk. Status counts: "
             + ", ".join(f"{k} {v}" for k, v in counts.items()) + ".", "",
             "Requirements not completed:", "", "| ID | Requirement | Status | Reason |", "|---|---|---|---|"]
    open_items = compliance.loc[compliance["Status"].ne("Completed")]
    lines += [f"| {r['ID']} | {r['Requirement']} | {r['Status']} | {str(r['Evidence or reason']).replace('|', '/')} |"
              for _, r in open_items.iterrows()] or ["| - | none | - | - |"]
    lines += ["", "## Steps", "", "| Step | Status | Blocked items |", "|---|---|---|"]
    lines += [f"| {o['Step']} | {o['Status']} | {o['Blocked'] or '-'} |" for o in overview]
    lines += ["", "Checks performed: every figure redrawn from its workbook by its standalone script; workbook "
              "round trip of every FigXX_Data sheet; every workbook and report reopened; sheet names <= 31 "
              "characters, header frozen, filters on, no merged cells; the ZIP is read back after writing.", ""]
    if warnings:
        lines += ["## Privacy warnings", ""] + [f"- {w}" for w in warnings] + [""]
    lines += ["## Part 2 - Additional work", "",
              "Not asked for by the Stage 1 commands; kept because each item advances the revision. "
              "`Additional_Work.xlsx` gives the full basis and risk, in English and Chinese.", "",
              "| ID | Item | Reviewer | Where | Beyond which command scope | Status | Risk |",
              "|---|---|---|---|---|---|---|"]
    lines += [f"| {r['ID']} | {r['Item']} | {r['Reviewer point']} | {r['Where']} | {r['Beyond which command scope']} "
              f"| {r['Status']} | {r['Risk']} |" for _, r in register.iterrows()]
    if len(external):
        lines += ["", "Work done outside the revision pipeline, rerun from `analysis/supplementary_1213` (listed in "
                  "`Additional_Work.xlsx`, sheet `External_Work`; attached tables are in `External_Work/` and "
                  "were checked for package codes and trial design, sheet `External_Files`):", "",
                  "| ID | Item | Reviewer | Boundary | In this package | Risk |", "|---|---|---|---|---|---|"]
        lines += [f"| {r['ID']} | {r['Item']} | {r['Reviewer point']} | {r['Boundary']} | {r['In this package']} "
                  f"| {r['Risk']} |" for _, r in external.iterrows()]
    lines += ["", "Not exported (outside the commands, judged not to advance the revision): round-interaction and "
              "zero-window logit models (R10e, R03c), the seconds LMM (R01e) and the gaze-centred visibility "
              "proxy (R14), which makes 'in view' follow 'looked at'.", "",
              "## Part 3 - Questions on the commands and the manuscript", "",
              "| ID | Topic | Command or text | Point | Risk |", "|---|---|---|---|---|"]
    lines += [f"| {q['ID']} | {q['Topic']} | {q['Command or text']} | {q['Point']} | {q['Risk']} |"
              for _, q in questions.iterrows()]
    deviated = compliance.loc[compliance["Status"].isin(["Deviated", "Needs author input"])]
    if len(deviated):
        lines += ["", "Requirements we deviated from or that need author input (reasons in Part 1): "
                  + ", ".join(deviated["ID"].astype(str)) + "."]
    lines += [""]
    (out / "ACCEPTANCE_CHECKLIST.md").write_text("\n".join(lines), encoding="utf-8")
    import zipfile

    shutil.make_archive(str(out), "zip", root_dir=out.parent, base_dir=out.name)
    with zipfile.ZipFile(archive) as handle:
        if handle.testzip() is not None or f"{out.name}/ACCEPTANCE_CHECKLIST.md" not in handle.namelist():
            raise StageBlockedError(f"{archive} failed its integrity check")
    return {"status": "complete" if all(o["Status"] == "Completed" for o in overview) else "partial",
            "outdir": str(out), "archive": str(archive), "steps": overview, "privacy_warnings": warnings,
            "participant_codes": "pseudonymized (map beside the package)" if codes else "original",
            "requirements": counts.to_dict()}
