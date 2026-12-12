"""Export a completed revision run as the teacher's Stage 1 package (BAE_Revision).

The package is built only from verified stage outputs of one revision run
(questionnaire_manuscript, reviewer_r1_evidence, reviewer_r1_models); nothing is
recomputed from raw data and no statistic is re-derived by hand. Each step gets
one workbook (data, statistics, one FigXX_Data sheet per figure, a field
dictionary and an audit log), a bilingual report, figures in SVG/PDF/600 dpi PNG
drawn by standalone scripts that read only the workbook, README.md and STATUS.md.

Scope follows the agreed triage: Stage 1 steps 01-05 hold descriptive and audit
material; model-based results that answer a reviewer point directly go to
``Beyond_Stage1`` for the supervisor to decide on. Missing sources are reported as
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
from typing import Any, Callable

import numpy as np
import pandas as pd

from paper_analysis.teacher.state import StageBlockedError, file_sha256

from .r1_evidence import _condition_mean_table
from .teacher_figures import script_text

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
    "Mean": "Mean of participant x condition means (Fig. 7 convention)",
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
def step01(src: Source) -> Step:
    trials = src.csv("evidence", "R01b_fixation_seconds_trial_level.csv")
    stats = src.csv("evidence", "R01a_fixation_seconds_by_condition.csv")
    shares = src.csv("evidence", "R01d_share_by_condition_participant_means.csv")
    qa = src.csv("evidence", "R01c_fixation_seconds_QA.csv")
    status = src.csv("evidence", "R06d_eye_trial_status.csv")
    tracking = src.csv("evidence", "R06t_tracking_quality_by_condition_round.csv")
    reconciliation = src.csv("evidence", "R09_manuscript_reconciliation.csv")
    sample = (f"{trials['Participant'].nunique()} participants, {len(trials)} trials" if trials is not None
              else "primary eye sample")
    step = Step(
        "Step01_Absolute_TFD", "01_Absolute_TFD.xlsx", "Absolute fixation duration", "绝对注视时长", "R1-1",
        f"Fixation seconds per AOI are taken from the sealed trial x AOI table of the final eye-tracking run "
        f"({sample}; 60% valid-tracking criterion). Shares re-derived from these seconds "
        "reproduce the sealed shares for every trial (stage check, tolerance 1e-9). Condition values are "
        "means of participant x condition means with t-based 95% CIs, the convention of Fig. 7. Remainder "
        "= equipment + background fixation inside the valid scene; off-stimulus fixation belongs to no "
        "share denominator.",
        f"各兴趣区注视秒数取自最终眼动分析的试次×AOI表（{sample}；60%有效追踪阈值）。由秒数重新计算的份额与封存份额"
        "逐试次一致（阶段内核查，容差1e-9）。条件值为“参与者×条件均值”的均值，95% CI 基于 t 分布，与原稿 Fig. 7 口径相同。"
        "其余区域 = 有效场景内设备 + 背景注视；场景外注视不属于任何份额分母。",
        "Whether the larger window share is accompanied by a change in table or remainder fixation time in "
        "seconds, and how total valid fixation time differs between conditions.",
        "窗户份额增加时，球台和其余区域的绝对注视秒数是否随之变化，以及各条件的有效注视总时长差异。",
        "Descriptive only. Seconds equal tracked time x share: if tracking loss differs by condition, seconds "
        "move without any redistribution of gaze, so seconds must be read with total valid fixation time, and "
        "inference stays with the share models. This cannot show an attention-shift mechanism, nor that table "
        "time is unchanged.",
        "仅为描述性结果。秒数 = 有效追踪时长 × 份额；若追踪丢失随条件不同，秒数会在视线并未重新分配的情况下变化，"
        "因此秒数必须与有效注视总时长一起解读，推断仍以份额模型为准。不能据此证明注意转移机制，也不能证明球台时长不变。",
    )
    step.sheets += [_sheet("Trial_Data", trials, "R01b"), _sheet("TFD_Statistics", stats, "R01a"),
                    _sheet("Share_Statistics", shares, "R01d"), _sheet("Tracking_Quality", tracking, "R06t"),
                    _sheet("Share_Reproduction_QA", qa, "R01c"),
                    _sheet("Reproduction_Audit", reconciliation, "R09",
                           "All batch-1 manuscript targets, including the Fig. 7 shares and the eye sample size")]
    if trials is not None:
        common = trials.loc[trials[["Table_s", "Window_s", "SceneRemainder_s"]].notna().all(axis=1)
                            & trials["ValidSceneFixation_s"].gt(0)].copy()
        for part, column in (("Table", "Table_s"), ("Window", "Window_s"), ("Remainder", "SceneRemainder_s")):
            common[f"{part}_share"] = common[column] / common["ValidSceneFixation_s"]
        rows = []
        for panel, suffix in (("share_100pct", "_share"), ("absolute_seconds", "_s")):
            columns = {"Table": "Table" + suffix, "Window": "Window" + suffix,
                       "Remainder": "Remainder_share" if suffix == "_share" else "SceneRemainder_s"}
            per = common.groupby(["Participant", "WWR", "Complexity"])[list(columns.values())].mean().reset_index()
            means = per.groupby(["WWR", "Complexity"])[list(columns.values())].mean()
            counts = per.groupby(["WWR", "Complexity"])["Participant"].nunique()
            trial_counts = common.groupby(["WWR", "Complexity"]).size()
            for order, (part, column) in enumerate(columns.items()):
                for (wwr, complexity), value in means[column].items():
                    rows.append({"Panel": panel, "WWR": wwr, "Complexity": complexity, "Component": part,
                                 "ComponentOrder": order, "Unit": "proportion" if suffix == "_share" else "s",
                                 "Mean": value, "NParticipants": int(counts[(wwr, complexity)]),
                                 "NTrials": int(trial_counts[(wwr, complexity)]),
                                 "Basis": "participant x condition means on trials with all three components"})
        fig1 = _condition(pd.DataFrame(rows))
        step.sheets.append(Sheet("Fig01_Data", fig1, "R01b", "Components add to 1 (share) and to valid scene "
                                 "fixation time (s) because all use the same trials"))
    else:
        step.sheets.append(_sheet("Fig01_Data", None, "R01b"))
    labels = {"Table_s": "Table (s)", "Window_s": "Window (s)", "SceneRemainder_s": "Remainder (s)",
              "ValidSceneFixation_s": "Valid scene fixation, total (s)", "ValidTrackingRatio": "Valid tracking ratio"}
    if stats is not None:
        fig2 = stats.loc[stats["Measure"].isin(["Table_s", "Window_s", "SceneRemainder_s"])].copy()
        fig2["MeasureOrder"] = fig2["Measure"].map({"Table_s": 0, "Window_s": 1, "SceneRemainder_s": 2})
        fig2["MeasureLabel"] = fig2["Measure"].map(labels)
        step.sheets.append(Sheet("Fig02_Data", _condition(fig2).assign(Unit="s"), "R01a"))
        fig3 = stats.loc[stats["Measure"].eq("ValidSceneFixation_s")].copy()
        if status is not None:
            retained = status.loc[status["Included"].astype(str).str.lower().isin(["true", "1"])]
            ratio = _condition_mean_table(retained, ["ValidTrackingRatio"])
            fig3 = pd.concat([fig3, ratio], ignore_index=True)
        fig3["MeasureOrder"] = fig3["Measure"].map({"ValidSceneFixation_s": 0, "ValidTrackingRatio": 1})
        fig3["MeasureLabel"] = fig3["Measure"].map(labels)
        step.sheets.append(Sheet("Fig03_Data", _condition(fig3), "R01a; R06d",
                                 "Valid tracking duration in seconds is not reconstructed: multiplying the ratio "
                                 "by 60 s has no documented basis"))
        table = stats.loc[stats["Measure"].isin(["Table_s", "Window_s", "SceneRemainder_s", "ValidSceneFixation_s"])]
        step.result_table = (_condition(table).pivot_table(index="Condition", columns="Measure", values="Mean")
                             .reindex(list(CONDITION_ORDER)).round(2).reset_index())
    else:
        step.sheets += [_sheet("Fig02_Data", None, "R01a"), _sheet("Fig03_Data", None, "R01a")]
    step.figures += [
        Figure("Fig01", "stacked_share_seconds", "Share (100%) and absolute fixation time (s) of table, window and "
               "remainder by condition", "各条件球台、窗户与其余区域的注视份额（100%）及绝对注视时长（秒）"),
        Figure("Fig02", "condition_means_ci", "Table, window and remainder fixation time: means and 95% CI at the "
               "three discrete WWR levels", "球台、窗户和其余区域注视时长：三个离散 WWR 水平的均值及 95% CI"),
        Figure("Fig03", "condition_means_ci", "Total valid scene fixation time and valid tracking ratio by condition",
               "各条件有效场景注视总时长与有效追踪比例"),
    ]
    if qa is not None:
        step.results.append(("Shares reproduced from seconds; maximum absolute differences: "
                             + ", ".join(f"{c} = {qa[c].iloc[0]:.2g}" for c in qa.columns if c.startswith("MaxAbs")),
                             "由秒数复现份额；最大绝对差见左，阶段内已强制 ≤ 1e-9。"))
    step.unresolved += ["Valid tracking duration in seconds is not reconstructed (no documented definition).",
                        "Whether a further LMM + CR2 on seconds is needed is left to the supervisor; it is not "
                        "recommended, because seconds are confounded with tracking loss (see limits)."]
    return step


def step02(src: Source, scenes: dict[str, Any] | None) -> Step:
    geometry = src.csv("models", "R11_R12_AOI_area_and_azimuth_by_image.csv")
    zero_window = src.csv("evidence", "R03a_zero_window_fixation_by_condition_round.csv")
    model_n = src.csv("evidence", "R03b_model_sample_sizes.csv")
    trials = src.csv("evidence", "R01b_fixation_seconds_trial_level.csv")
    basis_qa = src.csv("models", "R13_area_basis_QA.csv")
    posthoc = src.csv("models", "R13b_enrichment_WWR_posthoc_by_area_basis.csv")
    head_scan = src.csv("models", "R14a_raw_head_orientation_column_scan.csv")
    image_map = src.csv("models", "R13_input_enrichment_by_area_basis.csv")
    step = Step(
        "Step02_AOI_Audit", "02_AOI_Audit.xlsx", "AOI area and enrichment audit", "AOI 面积与 Enrichment 审计", "R1-3",
        "AOI pixel areas are recomputed from the original AOI polygons and valid-scene masks of each scene image and "
        "shown next to the area share the sealed enrichment actually used. Enrichment = ln(AOI share / AOI area "
        "share), undefined (trial omitted) when the share is zero; no epsilon or pseudoconstant. Zero-fixation "
        "counts and model sample sizes come from the primary eye sample. No spherical correction, head-pose "
        "reconstruction or window-visibility time is computed in this step.",
        "按各场景原始 AOI 多边形和有效场景掩膜重新计算像素面积，并与封存 Enrichment 实际使用的面积占比并列。"
        "Enrichment = ln（AOI 注视份额 / AOI 面积占比），份额为零时无定义并剔除该试次，不加 epsilon 或伪常数。"
        "零注视计数与模型样本量来自眼动主样本。本步不做球面校正、头部姿态重建或窗户可见时长计算。",
        "The original method is projected image-area normalisation; the table gives each AOI's area share per scene, "
        "the zero-fixation counts by condition and the exact N of each model.",
        "原方法为投影图像面积归一化；表中给出各场景 AOI 面积占比、各条件零注视计数及每个模型的确切样本量。",
        "Image-area share is not the solid angle subtended at the observer nor the time a region was in view; these "
        "three can differ in a 360-degree scene. The projection and head-pose questions await technical confirmation.",
        "图像面积占比不等于观察者所张立体角，也不等于区域处于视野内的时长；在 360° 场景中三者可能不同。"
        "投影方式与头部姿态问题待技术确认。",
    )
    labels = {}
    if image_map is not None and {"AOIImageID", "WWR", "Complexity"}.issubset(image_map.columns):
        pairs = image_map.drop_duplicates("AOIImageID")[["AOIImageID", "WWR", "Complexity"]]
        labels = {r.AOIImageID: f"{r.Complexity}-{r.WWR}" for r in pairs.itertuples()}
    if geometry is not None:
        geometry = geometry.assign(Condition=geometry["AOIImageID"].map(labels))
        step.sheets.append(Sheet("AOI_Pixel_Area", geometry, "R11_R12",
                                 "SphericalWeightedAreaShare is blank unless the projection is confirmed"))
        fig1 = geometry.loc[geometry["AOICategory"].isin(["Table", "Window", "Equipment"]),
                            ["AOIImageID", "AOICategory", "PixelAreaShare", "SealedAOIAreaShare", "GeometryStatus",
                             "Condition"]].copy()
        fig1["Label"] = fig1["Condition"].fillna(fig1["AOIImageID"])
        fig1["ImageOrder"] = fig1["Condition"].map(CONDITION_ORDER).fillna(99)
        fig1["Note"] = np.where(fig1["GeometryStatus"].eq("empty_mask"), "structurally absent (C0 equipment)", "")
        step.sheets.append(Sheet("Fig01_Data", fig1, "R11_R12"))
        step.result_table = (fig1.pivot_table(index="Label", columns="AOICategory", values="PixelAreaShare")
                             .mul(100).round(2).reset_index())
    else:
        step.sheets += [_sheet("AOI_Pixel_Area", None, "R11_R12"), _sheet("Fig01_Data", None, "R11_R12")]
    step.sheets += [_sheet("Zero_Window_by_Cond_Round", zero_window, "R03a"),
                    _sheet("Model_Sample_Size", model_n, "R03b")]
    if trials is not None:
        rows = []
        for aoi, column in (("Table", "Table_s"), ("Window", "Window_s")):
            values = pd.to_numeric(trials[column], errors="coerce")
            frame = trials.assign(Zero=values.eq(0), Decidable=values.notna())
            for (wwr, complexity), sub in frame.groupby(["WWR", "Complexity"]):
                decidable = int(sub["Decidable"].sum())
                rows.append({"AOI": aoi, "WWR": wwr, "Complexity": complexity, "Trials": len(sub),
                             "DecidableTrials": decidable, "UndecidableTrials": len(sub) - decidable,
                             "ZeroTrials": int(sub["Zero"].sum()),
                             "ZeroPercent": 100 * sub["Zero"].sum() / decidable if decidable else np.nan,
                             "TotalTFDZeroTrials": int(sub["ValidSceneFixation_s"].eq(0).sum())})
        zero = _condition(pd.DataFrame(rows))
        step.sheets += [Sheet("Zero_Fixation_Summary", zero, "R01b", "Denominator: trials whose value is "
                              "decidable; true zeros are 0, missing values blank"), Sheet("Fig02_Data", zero, "R01b")]
    else:
        step.sheets += [_sheet("Zero_Fixation_Summary", None, "R01b"), _sheet("Fig02_Data", None, "R01b")]
    formula = pd.DataFrame([
        {"Outcome": "LogTableEnrichment", "Formula": "ln(TableShare / TableAreaShare)", "LogBase": "e",
         "AreaDenominator": "AOI pixels / valid scene pixels", "Epsilon": "none",
         "ZeroShare": "undefined; trial omitted from this model", "Source": "paper_analysis.teacher.eye.six_core_outcomes"},
        {"Outcome": "LogWindowEnrichment", "Formula": "ln(WindowShare / WindowAreaShare)", "LogBase": "e",
         "AreaDenominator": "AOI pixels / valid scene pixels", "Epsilon": "none",
         "ZeroShare": "undefined; trial omitted from this model", "Source": "paper_analysis.teacher.eye.six_core_outcomes"},
        {"Outcome": "AdjustedCompetition", "Formula": "LogTableEnrichment - LogWindowEnrichment", "LogBase": "e",
         "AreaDenominator": "as above", "Epsilon": "none", "ZeroShare": "undefined if either share is zero",
         "Source": "paper_analysis.teacher.eye.six_core_outcomes"},
    ])
    step.sheets.append(Sheet("Enrichment_Formula", formula, "code", "Read from the analysis code, not inferred"))
    if posthoc is not None and basis_qa is not None:
        sealed = basis_qa.get("SealedBasis", pd.Series(dtype=object)).dropna()
        basis = str(sealed.iloc[0]) if len(sealed) else None
        contrasts = posthoc.loc[posthoc["area_basis"].eq(basis)] if basis else posthoc
        step.sheets.append(Sheet("Enrichment_Contrasts", contrasts, "R13b",
                                 "Sealed area basis; same post hoc as the sealed 11_WWR_posthoc_Holm (Holm over three)"))
    else:
        step.sheets.append(_sheet("Enrichment_Contrasts", posthoc, "R13b"))
    step.sheets.append(_sheet("Area_Basis_QA", basis_qa, "R13_area_basis_QA"))
    pending = pd.DataFrame([{"Item": item, "Status": "Pending technical confirmation", "KnownFacts": ""} for item in (
        "Mathematical projection of the aSee Studio panorama mapping", "Area distortion and any official correction",
        "Pixel to solid-angle conversion", "Independent HMD pose: coordinate and time definition",
        "Pose recorded during tracking loss", "Feasibility of AOI visible-time computation")])
    if head_scan is not None:
        pending.loc[len(pending)] = {"Item": "Raw export columns matching head/pose patterns (R14a)",
                                     "Status": "Scanned", "KnownFacts": "; ".join(
                                         head_scan.get("Column", pd.Series(dtype=str)).dropna().astype(str))[:500]
                                     or "none found"}
    step.sheets.append(Sheet("Projection_Audit", pending, "R14a + pending list",
                             "Gaze Direction / Origin XYZ is not head pose"))
    if scenes:
        rows = []
        for image_id, entry in scenes.items():
            scene = entry["scene"]
            label = labels.get(image_id, image_id)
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
                             "ForwardRule": "panorama centre = forward direction at onset (to be confirmed)",
                             "BoundaryRule": "mask contour at 0.5; masks derived from the original AOI polygons"})
        step.sheets.append(Sheet("Fig03_Data", pd.DataFrame(rows), "scene_aoi_mapping"))
    else:
        step.sheets.append(Sheet("Fig03_Data", _blocked("scene masks", "scene masks not loaded; pass --models-config"), "scene_aoi_mapping"))
    step.figures += [
        Figure("Fig01", "bar_by_image", "AOI pixel area share per scene image", "各场景图像 AOI 像素面积占比"),
        Figure("Fig02", "zero_share_by_condition", "Trials with zero table or window fixation by condition",
               "各条件球台或窗户零注视试次比例"),
        Figure("Fig03", "aoi_overlay", "Scene images with original AOI outlines and the valid-scene mask; dashed "
               "line = panorama centre", "各场景底图叠加原始 AOI 轮廓与有效场景掩膜；虚线为全景中心"),
    ]
    step.unresolved += ["Projection, solid angle, head pose and visible time: pending technical confirmation.",
                        "Wording of the window-enrichment result: see Author_Writing_Notes item 4, and check it "
                        "against Enrichment_Contrasts of this run."]
    return step


def step03(src: Source) -> Step:
    status = src.csv("evidence", "R06d_eye_trial_status.csv")
    by_condition = src.csv("evidence", "R06a_eye_retention_by_condition_round.csv")
    reasons = src.csv("evidence", "R06b_eye_exclusion_reasons_by_condition_round.csv")
    overall = src.csv("evidence", "R06c_eye_retention_overall.csv")
    tracking = src.csv("evidence", "R06t_tracking_quality_by_condition_round.csv")
    order = src.csv("evidence", "R07b_presentation_order_by_round.csv")
    groups = src.csv("evidence", "R07_sequence_group_counts.csv")
    registered = (f"{status['Participant'].nunique()} participants, {len(status)} trials" if status is not None
                  else "all registered trials")
    step = Step(
        "Step03_EyeTracking_QC", "03_EyeTracking_QC.xlsx", "Retention, exclusion and sequence",
        "数据保留、排除与呈现顺序", "R1-6",
        f"Every registered trial ({registered}) is listed with its eye-tracking status from the "
        "original QC. Retention is reported by condition, round and condition x round against the full registered "
        "denominator. Reasons are the original QC log entries; trials with several logged reasons keep all of "
        "them. Tracking quality is also described inside retained trials, because loss while looking at a window "
        "would bias the share without changing retention. Presentation order is read from the trial mapping.",
        f"逐条列出全部登记试次（{registered}）及其原始 QC 眼动状态。保留率按条件、轮次及条件×轮次报告，分母为全部登记试次。"
        "排除原因取自原始 QC 记录，多个原因的试次全部保留。由于看窗户时的追踪丢失不会改变保留率却会使份额产生偏差，"
        "因此同时描述保留试次内部的追踪质量。呈现顺序取自试次映射表。",
        "The distribution of data loss over conditions and rounds, the logged reasons, and the order of scenes and "
        "participants in each sequence.",
        "数据丢失在条件与轮次上的分布、记录的排除原因，以及各序列的场景顺序与人数。",
        "Descriptive. It cannot show that data are missing at random or rule out loss related to head turning; "
        "a primary-reason hierarchy is not imposed because the QC log does not define one.",
        "仅为描述。不能证明随机缺失，也不能排除与头部转向相关的丢失；QC 记录未定义主要原因层级，因此不强行设定。",
    )
    step.sheets += [_sheet("All_Registered_Trials", status, "R06d"),
                    _sheet("Retention_by_Cond_Round", by_condition, "R06a"), _sheet("Retention_Overall", overall, "R06c"),
                    _sheet("Exclusion_Reasons", reasons, "R06b"), _sheet("Tracking_Ratio_Statistics", tracking, "R06t"),
                    _sheet("Sequence_Order", order, "R07b"), _sheet("Sequence_Participants", groups, "R07")]
    if status is not None:
        status = status.copy()
        status["Included"] = status["Included"].astype(str).str.lower().isin(["true", "1"])
        status["LoggedReasons"] = status["EyeStatus"].where(~status["Included"])
        status["ReasonCount"] = status["LoggedReasons"].fillna("").map(lambda v: len([r for r in v.split(";") if r]))
        status["PrimaryReason"] = np.where(status["Included"], "retained",
                                           np.where(status["ReasonCount"].eq(1), status["LoggedReasons"],
                                                    "multiple logged reasons (hierarchy not defined)"))
        participant = (status.groupby("Participant").agg(RegisteredTrials=("Included", "size"),
                                                         RetainedTrials=("Included", "sum")).reset_index())
        participant["RetentionPercent"] = 100 * participant["RetainedTrials"] / participant["RegisteredTrials"]
        participant["NoRetainedTrial"] = participant["RetainedTrials"].eq(0)
        step.sheets += [Sheet("Participant_Retention", participant, "R06d"),
                        Sheet("Primary_Reason", status[["Participant", "GlobalTrialOrder", "WWR", "Complexity", "Block",
                                                        "LoggedReasons", "ReasonCount", "PrimaryReason"]], "R06d")]
        none = participant.loc[participant["NoRetainedTrial"]]
        some = participant.loc[~participant["NoRetainedTrial"]]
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
        step.sheets.append(Sheet("Fig04_Data", fig4.loc[fig4["ValidTrackingRatio"].notna()], "R06d"))
        total = overall.iloc[0] if overall is not None and len(overall) else None
        if total is not None:
            step.results.append((
                f"Retained {int(total['IncludedTrials'])} of {int(total['RegisteredTrials'])} trials "
                f"({total['RetentionPercent']:.2f}%) from {int(total['IncludedParticipants'])} of "
                f"{int(total['RegisteredParticipants'])} participants.",
                f"保留 {int(total['RegisteredParticipants'])} 人中的 {int(total['IncludedParticipants'])} 人、"
                f"{int(total['RegisteredTrials'])} 个试次中的 {int(total['IncludedTrials'])} 个"
                f"（{total['RetentionPercent']:.2f}%）。"))
    else:
        step.sheets += [_sheet("Fig01_Data", None, "R06d"), _sheet("Fig04_Data", None, "R06d")]
    if by_condition is not None:
        fig2 = _condition(by_condition.assign(Block=by_condition["Block"].astype(str)))
        step.sheets.append(Sheet("Fig02_Data", fig2, "R06a"))
        step.result_table = fig2.pivot_table(index="Condition", columns="Block", values="RetentionPercent") \
            .reindex(list(CONDITION_ORDER)).round(1).reset_index()
    else:
        step.sheets.append(_sheet("Fig02_Data", None, "R06a"))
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
    step.unresolved += ["Primary-reason hierarchy: needs the original QC definition from the authors.",
                        "50%/70% threshold status: the original 50%/70% sensitivity sample flags are not part of this "
                        "run's tables; the 60% criterion is the registered one.",
                        "Head-turn related loss: pending technical confirmation of pose recording during tracking loss."]
    return step


def step04(src: Source) -> Step:
    effects = src.csv("models", "R10h_table2_effects_full_vs_first_round.csv")
    fixed = src.csv("models", "R10b_first_round_vs_full_fixed_effects.csv")
    cr2 = src.csv("models", "R10g_first_round_vs_full_CR2.csv")
    diagnostics = src.csv("models", "R10c_first_round_vs_full_diagnostics.csv")
    contrasts = src.csv("models", "R10a_first_round_vs_full_contrasts.csv")
    check = src.csv("models", "R10d_R13e_refit_reproduction_check.csv")
    step = Step(
        "Step04_First_Round", "04_First_Round.xlsx", "First-round-only sensitivity", "仅第一轮敏感性分析", "R1-6",
        "The first-round analysis that was conducted (registered LMM on round 1, Block term dropped) is refitted "
        "and checked against the sealed Sensitivity_Block1 coefficients before any estimate is reported. Each "
        "Table 2 effect is given for the full sample and round 1 with model-based and CR2 confidence intervals. "
        "Full-sample ordered-beta estimates are listed on their own logit scale; no first-round ordered-beta model "
        "was part of the conducted analysis and none is added.",
        "对已开展的第一轮分析（第一轮数据上的登记 LMM，去掉 Block 项）重新拟合，并在报告任何估计前与封存的 Sensitivity_Block1 "
        "系数核对。Table 2 每个效应分别给出完整样本与第一轮的模型 CI 和 CR2 CI。完整样本 ordered-beta 估计按其 logit 尺度单列；"
        "原第一轮分析不含 ordered-beta，本步也不新增。",
        "Whether the size and direction of each principal effect in round 1 is comparable with the full analysis.",
        "第一轮中各主要效应的大小和方向是否与完整分析相当。",
        "Round 1 is a subset of the full data, not an independent sample; overlapping CIs or equal signs do not "
        "show equivalence. Round 1 still contains six scenes with S3 asked after each, so it cannot remove all "
        "possible influence of the repeated question.",
        "第一轮是完整数据的子集而非独立样本；CI 重叠或方向一致不等于等效。第一轮仍有六个场景且每个场景后都问 S3，"
        "不能排除重复提问的全部影响。",
    )
    step.sheets += [_sheet("Effect_Comparison", effects, "R10h"),
                    _sheet("Full_Model_Results", fixed.loc[fixed["model"].astype(str).str.endswith("_full")]
                           if fixed is not None else None, "R10b"),
                    _sheet("Round1_Model_Results", fixed.loc[fixed["model"].astype(str).str.endswith("_first_round")]
                           if fixed is not None else None, "R10b"),
                    _sheet("CR2_Results", cr2, "R10g"), _sheet("Model_Sample_Size", diagnostics, "R10c"),
                    _sheet("WWR_Complexity_Contrasts", contrasts, "R10a"),
                    _sheet("Refit_Reproduction_Check", check, "R10d_R13e")]
    if effects is not None:
        for fid, rows in (("Fig01", effects["Layer"].eq("ordered-beta")),
                          ("Fig02", effects["Inference"].eq("CR2, Satterthwaite df"))):
            layer = effects.loc[rows]
            if layer["Status"].eq("estimated").any():
                note = ("Only the full-sample layer exists; the first-round rows record why" if fid == "Fig01"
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
        Figure("Fig01", "forest", "Ordered-beta (logit scale), full sample; first-round ordered-beta not fitted",
               "Ordered-beta（logit 尺度）完整样本；第一轮未拟合 ordered-beta"),
        Figure("Fig02", "forest", "LMM with CR2 95% CI, full sample vs round 1, one panel and scale per outcome",
               "LMM + CR2 95% CI：完整样本与第一轮，每个结局单独分面与尺度"),
    ]
    step.unresolved += ["Verify the 14-effect list against the submitted Table 2 (it follows the supervisor's "
                        "Command 04).", "The repeated-S3 question is also addressed by the Block and position "
                        "terms of the primary models (Beyond_Stage1/S3_repetition_drift)."]
    return step


def step05(src: Source) -> Step:
    matched = src.csv("models", "R08_input_S3_eye_trials.csv")
    unmatched = src.csv("models", "R08f_S3_eye_unmatched_records.csv")
    distribution = src.csv("models", "R08g_S3_distribution.csv")
    people = src.csv("models", "R08h_S3_participant_variability.csv")
    decision = src.csv("questionnaire", "Q03_sample_decision.csv")
    overlap = src.csv("models", "R15d_cross_modality_overlap.csv")
    step = Step(
        "Step05_Subjective_Gaze_Matching", "05_Subjective_Gaze_Matching.xlsx", "Subjective-gaze matching (data "
        "preparation)", "主客观匹配（仅数据准备）", "R1-2",
        "Questionnaire trials (manuscript sample) and primary eye trials are matched one to one by participant and "
        "global trial order, never by row position; matched trials must agree on WWR and equipment (the stage stops "
        "otherwise). Unmatched records of both sides are listed with the reason. S3 (1-7; higher = easier to keep "
        "attention on the table area) is described per participant.",
        "问卷试次（论文样本）与眼动主样本试次按参与者和全局试次序号一对一匹配，不按行号；匹配试次的 WWR 与设备条件必须一致"
        "（否则阶段停止）。两端未匹配记录及原因逐条列出。按参与者描述 S3（1–7，分高 = 更易维持对球台区域的注意）。",
        "The size of the matched sample and how much S3 varies within a person, which determines whether a "
        "within-person analysis is feasible.",
        "匹配样本规模及 S3 的个体内变异，决定个体内分析是否可行。",
        "Data preparation only: no correlation or model is part of this step, and no conclusion on agreement or "
        "divergence between self-report and gaze follows from it.",
        "仅为数据准备：本步不计算相关、不拟合模型，不能据此得出主客观一致或分异的结论。",
    )
    if matched is not None:
        keep = [c for c in matched.columns if not re.search(r"_(within|between|withincond)10$", c)]
        step.sheets.append(Sheet("Matched_Trial_Data", matched[keep], "R08_input",
                                 "Centred predictors removed: no centring choice is made in this step"))
        cond = _condition(matched.groupby(["WWR", "Complexity", "Block"]).agg(
            Trials=("Participant", "size"), Participants=("Participant", "nunique")).reset_index())
        step.sheets.append(Sheet("Condition_Summary", cond, "R08_input"))
    else:
        step.sheets += [_sheet("Matched_Trial_Data", None, "R08_input"), _sheet("Condition_Summary", None, "R08_input")]
    step.sheets += [_sheet("Unmatched_Records", unmatched, "R08f"), _sheet("Participant_Summary", people, "R08h"),
                    _sheet("S3_Distribution", distribution, "R08g"), _sheet("Questionnaire_Sample", decision, "Q03")]
    if matched is not None and overlap is not None:
        # All three counts come from the models stage, which read both samples itself.
        nodes = {"questionnaire": "Questionnaire sample", "eye_primary": "Primary eye sample",
                 "eye_primary + questionnaire": "Matched (S3 and eye)"}
        flow = overlap.loc[overlap["Samples"].isin(nodes)].copy()
        flow["Order"] = flow["Samples"].map(list(nodes).index)
        flow = flow.assign(Node=flow["Samples"].map(nodes), Participants=flow["ParticipantsWithMatchedTrials"],
                           Trials=flow["MatchedTrials"]).sort_values("Order")
        if len(flow) != 3 or int(flow["Trials"].iloc[2]) != len(matched):
            raise StageBlockedError("R15d sample counts do not agree with R08_input; re-run r1-models")
        step.sheets.append(Sheet("Fig01_Data", flow[["Order", "Node", "Participants", "Trials"]], "R15d",
                                 "Counts of the samples as read by the models stage"))
        step.results.append((f"Matched {len(matched)} trials from {matched['Participant'].nunique()} participants.",
                             f"匹配 {matched['Participant'].nunique()} 人、{len(matched)} 个试次。"))
    else:
        step.sheets.append(_sheet("Fig01_Data", None, "R15d; R08_input"))
    if people is not None:
        flat = int(people["NoWithinPersonVariation"].astype(str).str.lower().eq("true").sum())
        step.results.append((f"{flat} participant(s) gave the same S3 on every matched trial.",
                             f"{flat} 名参与者在所有匹配试次中 S3 评分相同。"))
    step.sheets.append(_sheet("Fig02_Data", distribution, "R08g"))
    if decision is not None and "DecisionSource" in decision and decision["DecisionSource"].eq("reconstructed_unique").any():
        step.unresolved.append("The questionnaire exclusion list was reconstructed from reported statistics (unique "
                               "solution) and awaits the authors' confirmation.")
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
        "Beyond_Stage1", "Beyond_Stage1.xlsx", "Results beyond Stage 1 (for the supervisor's decision)",
        "超出第一阶段的结果（供老师决定是否纳入）", "R1-1, R1-2, R1-5, R1-6, R2",
        "Each sheet answers a reviewer request that needs a model. All come from refits verified against the sealed "
        "coefficients. Variants not prespecified are deliberately left out.",
        "每个工作表回答一项需要模型的审稿要求，均来自已与封存系数核对的重拟合。未预先设定的变体有意不纳入。",
        "See the note of each sheet.", "见各工作表说明。",
        "Not part of the supervisor's Stage 1; included so the decision can be made with the results at hand.",
        "不属于老师第一阶段范围；附上以便在掌握结果的情况下决定。",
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
        ("What it answers / 能回答的问题", step.supports_en, step.supports_zh),
    ]
    for heading, en, zh in sections:
        doc.add_heading(heading, level=2)
        doc.add_paragraph(en)
        if zh != en:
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
    doc.add_heading("Limits / 不能支持的结论", level=2)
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


def write_step(out: Path, step: Step, *, audit_base: pd.DataFrame, python: str) -> list[dict]:
    step_dir = out / step.folder
    step_dir.mkdir(parents=True)
    (step_dir / "Figures").mkdir()
    (step_dir / "Scripts").mkdir()
    written_assets = _write_assets(step_dir, step.assets)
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
                       "Path": f"Figures/{figure.fid}.svg|pdf|png; Scripts/{figure.fid}.py",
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


def _id_check(src: Source) -> list[str]:
    warnings = []
    for key, name in (("evidence", "R06d_eye_trial_status.csv"), ("questionnaire", "Q05_model_input.csv")):
        frame = src.csv(key, name)
        if frame is not None and frame["Participant"].astype(str).str.contains(r"[一-鿿]").any():
            warnings.append(f"{name}: participant codes contain CJK characters - check they are not names "
                            "before submission")
    return warnings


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

4. **Window enrichment / 窗户 Enrichment.** In the sealed results (Step02 Enrichment_Contrasts, spherical
   basis) the significant pairwise contrast is WWR75 vs WWR45; do not describe
   it as a stepwise increase, which is the pattern of the unadjusted window share.
   封存结果中（Step02 Enrichment_Contrasts，球面面积基准）显著的两两比较为 WWR75 vs WWR45，不应写成逐级增加（那是未校正窗户份额的模式）。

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


def export(run_root: str | Path, outdir: str | Path, *, scenes: dict[str, Any] | None = None,
           rules: str | Path | None = None, python: str | None = None, repo_commit: str | None = None) -> dict:
    run_root, out = Path(run_root), Path(outdir)
    if not run_root.is_dir():
        raise StageBlockedError(f"Revision run {run_root} does not exist")
    if out.exists() and any(out.iterdir()):
        raise StageBlockedError(f"Output directory {out} is not empty; existing packages are protected")
    out.mkdir(parents=True, exist_ok=True)
    python = python or sys.executable
    src = Source(run_root)
    steps = [step01(src), step02(src, scenes), step03(src), step04(src), step05(src), beyond_stage1(src)]
    generated = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    audit = pd.DataFrame([{"SourceFile": name, "Exists": info.get("exists"), "SHA256": info.get("sha256"),
                           "Rows": info.get("rows"), "RunRoot": run_root.name, "GeneratedUTC": generated,
                           "RepositoryCommit": repo_commit} for name, info in sorted(src.used.items())])
    overview = []
    for step in steps:
        status = write_step(out, step, audit_base=audit, python=python)
        blocked = [s["Item"] for s in status if s["Status"] != "Completed"]
        overview.append({"Step": step.folder, "Status": "Partial" if blocked else "Completed",
                         "Blocked": "; ".join(blocked)})
    inventory = input_inventory(src)
    write_workbook(out / "Input_Inventory.xlsx", [Sheet("Inputs", inventory, "input_hashes.json")], audit)
    if rules and Path(rules).is_file():
        shutil.copy2(rules, out / "REVISION_RULES.md")
    else:
        (out / "REVISION_RULES.md").write_text(
            "# REVISION_RULES\n\nPlace the supervisor's Command 00 text here (pass --rules to copy it).\n",
            encoding="utf-8")
    (out / "Author_Writing_Notes.md").write_text(AUTHOR_NOTES, encoding="utf-8")
    warnings = _id_check(src)
    lines = ["# BAE_Revision - acceptance checklist", "", f"Revision run: `{run_root.name}`; generated {generated}; "
             f"repository commit {repo_commit or 'unknown'}.", "", "| Step | Status | Blocked items |", "|---|---|---|"]
    lines += [f"| {o['Step']} | {o['Status']} | {o['Blocked'] or '-'} |" for o in overview]
    lines += ["", "Checks performed: every figure redrawn from its workbook by its standalone script; workbook "
              "round trip of every FigXX_Data sheet; sheet names <= 31 characters, header frozen, filters on.", ""]
    if warnings:
        lines += ["## Privacy warnings", ""] + [f"- {w}" for w in warnings] + [""]
    lines += ["Not included by design (see Author_Writing_Notes and the triage): bootstrap and paired descriptive "
              "differences duplicating the model contrasts, equipment zero counts, AOI vertex tables, a new "
              "first-round ordered-beta fit, the gaze-centred visibility proxy, round-interaction and zero-window "
              "logit models, and the seconds LMM.", ""]
    (out / "ACCEPTANCE_CHECKLIST.md").write_text("\n".join(lines), encoding="utf-8")
    return {"status": "complete" if all(o["Status"] == "Completed" for o in overview) else "partial",
            "outdir": str(out), "steps": overview, "privacy_warnings": warnings}
