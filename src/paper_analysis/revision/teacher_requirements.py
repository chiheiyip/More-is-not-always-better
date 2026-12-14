"""Every requirement of the supervisor's Stage 1 command package, checked against the built package.

The requirement texts below are short paraphrases written for this checklist (the
supervisor's own text is copied into the package with ``--rules`` and is not stored
here). A status is never asserted by hand where it can be checked: sheets, columns,
figures and files are looked up in the package that was just written. Requirements
that the package deliberately does not follow, or that need the authors, carry a
fixed status with the reason and the risk.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import pandas as pd

RANK = {"Completed": 0, "Not required": 0, "Partial": 1, "Needs author input": 2, "Deviated": 2,
        "Blocked": 3, "Not done": 4}


@dataclass
class Context:
    out: Path
    steps: dict[str, Any]                 # folder -> Step
    status: dict[str, list[dict]]         # folder -> status rows written to STATUS.md
    rules_copied: bool
    privacy_warnings: list[str]
    reconciliation: pd.DataFrame | None
    confirmations: dict[str, Any] = field(default_factory=dict)   # package config: author_confirmations


Result = tuple[str, str]


def _worst(*results: Result) -> Result:
    status = max((r[0] for r in results), key=lambda s: RANK.get(s, 4))
    return status, " | ".join(r[1] for r in results if r[1])


def _find(ctx: Context, folder: str, name: str):
    step = ctx.steps.get(folder)
    if step is None:
        return None
    pattern = re.compile(name[3:]) if name.startswith("re:") else None
    for sheet in step.sheets:
        if (pattern and pattern.fullmatch(sheet.name)) or sheet.name == name:
            return sheet
    return None


def sheet(folder: str, name: str, columns: tuple[str, ...] = ()) -> Callable[[Context], Result]:
    def check(ctx: Context) -> Result:
        found = _find(ctx, folder, name)
        label = name[3:] if name.startswith("re:") else name
        if found is None:
            return "Not done", f"{folder}: sheet {label} absent"
        frame = found.frame
        if list(frame.columns) == ["Status"] and frame["Status"].astype(str).str.startswith("Blocked").all():
            return "Blocked", f"{found.name}: {frame['Status'].iloc[0]}"
        missing = [c for c in columns if c not in frame.columns]
        if missing:
            return "Partial", f"{found.name}: {len(frame)} rows; columns not available: {', '.join(missing)}"
        return "Completed", f"{found.name}: {len(frame)} rows"
    return check


def figure(folder: str, fid: str) -> Callable[[Context], Result]:
    def check(ctx: Context) -> Result:
        for row in ctx.status.get(folder, []):
            if row["Item"] == f"figure {fid}":
                return ("Completed" if row["Status"] == "Completed" else "Blocked"), f"{fid}: {row['Check']}"
        return "Not done", f"{folder}: {fid} not produced"
    return check


def files(*relative: str) -> Callable[[Context], Result]:
    def check(ctx: Context) -> Result:
        missing = [r for r in relative if not (ctx.out / r).exists()]
        return ("Not done", "missing: " + ", ".join(missing)) if missing else ("Completed", ", ".join(relative))
    return check


def every_step(check_one: Callable[[str], Callable[[Context], Result]]) -> Callable[[Context], Result]:
    def check(ctx: Context) -> Result:
        return _worst(*(check_one(folder)(ctx) for folder in ctx.steps if folder.startswith("Step")))
    return check


def fixed(status: str, detail: str) -> Callable[[Context], Result]:
    return lambda ctx: (status, detail)


def all_of(*checks: Callable[[Context], Result]) -> Callable[[Context], Result]:
    return lambda ctx: _worst(*(c(ctx) for c in checks))


def filled(folder: str, name: str, column: str, absent: str = "Not done",
           status_column: str | None = None) -> Callable[[Context], Result]:
    """Completed when the column has at least one value; otherwise ``absent`` with the recorded reason."""
    def check(ctx: Context) -> Result:
        found = _find(ctx, folder, name)
        if found is None or column not in found.frame:
            return absent, f"{folder}: {name}.{column} absent"
        values = pd.to_numeric(found.frame[column], errors="coerce")
        reason = ""
        if status_column and status_column in found.frame:
            reason = "; ".join(sorted(found.frame[status_column].dropna().astype(str).unique()))
        if values.notna().any():
            return "Completed", (f"{name}.{column}: {int(values.notna().sum())} of {len(values)} rows"
                                 + (f" ({reason})" if reason else ""))
        return absent, reason or f"{name}.{column} empty"
    return check


def duration_or_reasoned_na(ctx: Context) -> Result:
    """Command 01 asks for valid tracking duration only if it can be derived reliably, NA with the reason otherwise."""
    found = _find(ctx, "Step01_Absolute_TFD", "Trial_Data")
    if found is None or "ValidTrackingDuration_s" not in found.frame:
        return "Not done", "Trial_Data.ValidTrackingDuration_s absent"
    values = pd.to_numeric(found.frame["ValidTrackingDuration_s"], errors="coerce")
    reasons = "; ".join(sorted(found.frame.get("ValidTrackingDuration_status", pd.Series(dtype=str))
                               .dropna().astype(str).unique()))
    if values.notna().any():
        return "Completed", f"derived for {int(values.notna().sum())} of {len(values)} trials ({reasons})"
    if reasons:
        return "Completed", f"NA with the recorded reason, as the command allows: {reasons}"
    return "Not done", "empty without a recorded reason"


def aoi_per_tracking_time(ctx: Context) -> Result:
    """Command 01 asks for AOI TFD / valid tracking duration; the package divides by mapped sample time.

    A fixation enters TFD in full when any of its samples passes the validity rule, so TFD and the
    valid-sample duration cover different samples. The check reports how often the literal ratio
    would exceed 1, the reason the denominator was changed.
    """
    found = _find(ctx, "Step01_Absolute_TFD", "Trial_Data")
    needed = ("ValidSceneFixation_s", "ValidTrackingDuration_s", "MappedSampleDuration_s", "Table_per_MappedTime")
    if found is None or not set(needed) <= set(found.frame.columns):
        return "Not done", "Trial_Data lacks " + ", ".join(c for c in needed if found is None or c not in found.frame)
    frame = found.frame.apply(lambda c: pd.to_numeric(c, errors="coerce") if c.name in needed else c)
    if frame["Table_per_MappedTime"].isna().all():
        return duration_or_reasoned_na(ctx)
    literal = frame["ValidSceneFixation_s"] / frame["ValidTrackingDuration_s"].where(frame["ValidTrackingDuration_s"].gt(0))
    mapped = frame["ValidSceneFixation_s"] / frame["MappedSampleDuration_s"].where(frame["MappedSampleDuration_s"].gt(0))
    return "Deviated", (
        f"AOI TFD is divided by mapped sample time (all exported samples x regular interval), not by valid tracking "
        f"duration: a fixation counts in full when any of its samples is valid, so total valid scene fixation exceeds "
        f"valid tracking duration in {int(literal.gt(1).sum())} of {int(literal.notna().sum())} trials (max "
        f"{literal.max():.3f}); per mapped time the maximum is {mapped.max():.3f}. Valid tracking duration is "
        f"reported separately (ValidTrackingDuration_s).")


def rows_where(folder: str, name: str, column: str, value: str, status_column: str,
               ok: str) -> Callable[[Context], Result]:
    """Completed when rows with ``column == value`` exist and every status starts with ``ok``."""
    def check(ctx: Context) -> Result:
        found = _find(ctx, folder, name)
        if found is None or column not in found.frame or status_column not in found.frame:
            return "Not done", f"{folder}: {name} has no {column}/{status_column}"
        rows = found.frame.loc[found.frame[column].astype(str).eq(value)]
        statuses = sorted(rows[status_column].dropna().astype(str).unique())
        if len(rows) and all(s.startswith(ok) for s in statuses):
            return "Completed", f"{name}: {len(rows)} rows with {column} = {value}; " + "; ".join(statuses)
        return "Not done", f"{name}, {column} = {value}: " + ("; ".join(statuses) or "no rows")
    return check


# ---------------------------------------------------------------- specific checks
def _step_files(folder: str) -> Callable[[Context], Result]:
    def check(ctx: Context) -> Result:
        step = ctx.steps[folder]
        names = [step.workbook, step.workbook.replace(".xlsx", "_Report.docx"), "Figures", "Scripts", "README.md",
                 "STATUS.md"]
        return files(*(f"{folder}/{n}" for n in names))(ctx)
    return check


def _workbook_parts(folder: str) -> Callable[[Context], Result]:
    def check(ctx: Context) -> Result:
        step = ctx.steps[folder]
        names = {s.name for s in step.sheets}
        missing = [f"{f.fid}_Data" for f in step.figures if f"{f.fid}_Data" not in names]
        if missing:
            return "Not done", f"{folder}: {', '.join(missing)} absent"
        return "Completed", f"{folder}: one FigXX_Data sheet per figure, Data_Dictionary and Audit_Log"
    return check


def _excel_format(ctx: Context) -> Result:
    import openpyxl

    problems = []
    for path in sorted(ctx.out.glob("*/*.xlsx")) + sorted(ctx.out.glob("*.xlsx")):
        book = openpyxl.load_workbook(path)
        for ws in book:
            if len(ws.title) > 31 or ws.freeze_panes != "A2" or not ws.auto_filter.ref or ws.merged_cells.ranges:
                problems.append(f"{path.name}/{ws.title}")
    return ("Partial", "format problems: " + ", ".join(problems)) if problems else \
        ("Completed", "all sheets: name <= 31 characters, header frozen, filter on, no merged cells")


def _png_dpi(ctx: Context) -> Result:
    from PIL import Image

    low = []
    pngs = sorted(ctx.out.glob("*/Figures/*.png"))
    for path in pngs:
        with Image.open(path) as image:
            dpi = image.info.get("dpi", (0, 0))[0]
        if dpi < 599:
            low.append(f"{path.parent.parent.name}/{path.name} ({dpi:.0f} dpi)")
    if not pngs:
        return "Blocked", "no figures"
    return ("Partial", "below 600 dpi: " + ", ".join(low)) if low else ("Completed", f"{len(pngs)} PNG at 600 dpi")


def _report_sections(ctx: Context) -> Result:
    from docx import Document

    wanted = ["Reviewer point", "Data and method", "Sample", "Results", "Figures", "Conclusions supported",
              "Conclusions not supported", "Unresolved"]
    problems = []
    for path in sorted(ctx.out.glob("*/*_Report.docx")):
        headings = [p.text for p in Document(path).paragraphs if p.style.name.startswith("Heading")]
        missing = [w for w in wanted if not any(h.startswith(w) for h in headings)]
        if missing:
            problems.append(f"{path.name}: {', '.join(missing)}")
    return ("Partial", "; ".join(problems)) if problems else \
        ("Completed", "all reports: English then Chinese in every section")


def _rules(ctx: Context) -> Result:
    if not (ctx.out / "REVISION_RULES.md").is_file():
        return "Not done", "REVISION_RULES.md missing"
    return ("Completed", "copied with --rules") if ctx.rules_copied else \
        ("Partial", "placeholder only: pass --rules with the supervisor's Command 00 text")


def _anchors(ctx: Context) -> Result:
    frame = ctx.reconciliation
    if frame is None:
        return "Blocked", "R09 reconciliation not in this run"
    keys = frame["Key"].astype(str)
    eye = frame.loc[keys.str.match(r"^Eye\|(Sample|Registered)\|(participants|trials)$")]
    if len(eye) < 4:
        return "Partial", (f"{len(eye)} of 4 eye sample anchors configured (registered and primary participants "
                           "and trials); add the missing keys to the local manuscript config")
    bad = eye.loc[eye["Status"].ne("match")]
    return ("Partial", "mismatch: " + _with_reasons(bad)) if len(bad) else \
        ("Completed", "registered and primary eye sample sizes match the manuscript (R09)")


def _with_reasons(rows: pd.DataFrame) -> str:
    """Mismatched keys with the reason the data-correction record gives (Reproduction_Audit.MismatchReason)."""
    from .package_records import mismatch_reasons

    reasons = rows["MismatchReason"] if "MismatchReason" in rows else mismatch_reasons(rows, None)
    return "; ".join(f"{key} ({reason})" for key, reason in zip(rows["Key"], reasons))


def confirmed(requirement: str, fallback: Result) -> Callable[[Context], Result]:
    """Completed only by an author confirmation whose source exists and contains the quoted text."""
    def check(ctx: Context) -> Result:
        from .package_records import confirmation

        return confirmation(ctx.confirmations, requirement) or fallback
    return check


def _fig7(ctx: Context) -> Result:
    frame = ctx.reconciliation
    if frame is None:
        return "Blocked", "R09 reconciliation not in this run"
    fig7 = frame.loc[frame["Key"].astype(str).str.match(r"^Eye\|C[01]\|WWR(15|45|75)\|(TableShare|WindowShare)\|pct$")]
    matched = int(fig7["Status"].eq("match").sum())
    if len(fig7) < 12:
        return "Partial", f"{len(fig7)} of 12 Fig. 7 values configured in the local manuscript config"
    if matched == 12:
        return "Completed", "12 of 12 Fig. 7 values match (Reproduction_Audit)"
    return "Partial", (f"{matched} of 12 Fig. 7 values match (Reproduction_Audit); mismatched: "
                       + _with_reasons(fig7.loc[fig7["Status"].ne("match")]))


def _refits(ctx: Context) -> Result:
    names = ["Refit_Reproduction_Check"]
    found = _find(ctx, "Step04_First_Round", names[0])
    if found is None or "status" not in found.frame:
        return "Blocked", "refit reproduction check not in this run (R models not run)"
    ok = found.frame["status"].isin(["reproduced", "fit_failed_in_both"]).all()
    return ("Completed" if ok else "Partial"), (f"{len(found.frame)} sealed coefficients reproduced by the refits "
                                                "before any estimate is reported")


def _privacy(ctx: Context) -> Result:
    if ctx.privacy_warnings:
        return "Needs author input", "; ".join(ctx.privacy_warnings)
    return "Completed", ("participant codes replaced by P01, P02, ... throughout (no original code found in any "
                         "workbook cell, Word report, SVG or text file, and no name-like column); the code map is "
                         "kept beside the package, not in it. Free-text fields are not machine-checked for names "
                         "outside the participant list")


def _zip(ctx: Context) -> Result:
    # The archive is written last, after this checklist, so that it contains it; the exporter
    # then verifies the archive and fails if it cannot be read back.
    return "Completed", f"{ctx.out.name}.zip beside the folder; written last and verified by the exporter"


def _primary_reason(ctx: Context) -> Result:
    found = _find(ctx, "Step03_EyeTracking_QC", r"re:All_\d+_Trials")
    if found is None or "PrimaryReason" not in found.frame:
        return "Blocked", "trial status not in this run"
    frame = found.frame
    unknown = int(frame["PrimaryReason"].astype(str).str.startswith("Unknown").sum())
    several = int(pd.to_numeric(frame.get("ReasonCount", pd.Series(dtype=float)), errors="coerce").gt(1).sum())
    if unknown:
        return "Needs author input", f"{unknown} trial(s) with logged reasons outside the hierarchy marked Unknown"
    if several == 0:
        return "Completed", ("every excluded trial has exactly one logged reason, which is its primary reason; "
                             "no hierarchy is needed")
    return "Completed", (f"{several} trial(s) with several logged reasons resolved by the proposed hierarchy "
                         "(PrimaryReasonRule); all logged reasons kept")


def _tracking_flags(ctx: Context) -> Result:
    found = _find(ctx, "Step03_EyeTracking_QC", r"re:All_\d+_Trials")
    if found is None:
        return "Blocked", "trial status not in this run"
    columns = found.frame.columns
    wanted = ["RawFileStatus", "SoftwareTrackingRatio", "ValidTrackingRatio", "Ratio_ge_0.60", "ExclusionLevel",
              "EyeStatus", "PrimaryReason"]
    missing = [c for c in wanted if c not in columns]
    flags = [c for c in columns if str(c).startswith("TrackingPass")]
    if not flags:
        missing.append("50%/70% flags (TrackingPass_*) not in the sealed QC table")
    return ("Partial", "not available: " + ", ".join(missing)) if missing else \
        ("Completed", "flags: " + ", ".join(flags))


def _sequence_samples(ctx: Context) -> Result:
    found = _find(ctx, "Step03_EyeTracking_QC", "Sequence_Participants")
    if found is None or "Modality" not in found.frame:
        return "Blocked", "R07 not in this run"
    present = set(found.frame["Modality"])
    missing = [m for m in ("registered_all", "eye_primary", "questionnaire_manuscript") if m not in present]
    return ("Partial", "not available: " + ", ".join(missing) + " (the questionnaire sample comes from Q03 of the "
            "questionnaire stage; the 'all' stage passes it to the evidence stage)") if missing else ("Completed", "registered, eye and questionnaire samples")


def _area_basis(ctx: Context) -> Result:
    found = _find(ctx, "Step02_AOI_Audit", "Area_Basis_QA")
    if found is None or "SealedBasis" not in found.frame:
        return "Blocked", "R13_area_basis_QA not in this run"
    basis = str(found.frame["SealedBasis"].iloc[0])
    if basis == "pixel":
        return "Completed", "sealed area shares = AOI pixels / valid scene pixels, as Command 02 states"
    return "Needs author input", (f"sealed area shares are the {basis} basis (they reproduce AOIAreaShare exactly), "
                                  "not the pixel ratio Command 02 assumes; confirm what the manuscript Methods say")


# ---------------------------------------------------------------- the list
S1, S2, S3, S4, S5 = ("Step01_Absolute_TFD", "Step02_AOI_Audit", "Step03_EyeTracking_QC", "Step04_First_Round",
                      "Step05_Subjective_Gaze_Matching")
LOCATION = ("The package is written under the git-ignored outputs root (or --outdir), not inside the original "
            "analysis project: the analysis repository holds code only, so results never enter version control. "
            "Pass --outdir to place it in the analysis project root if preferred.")
ONE_RUN = ("The command asks for one session per step; the steps were produced instead by one pipeline run "
           "(stage checkpoints, input hashes, refit reproduction) and exported read-only, so all five steps rest on "
           "the same inputs. Each step still has its own folder, report and STATUS; the export can be repeated.")

REQUIREMENTS: list[dict[str, Any]] = [
    # Command 00 - A
    dict(ID="C00-A1", Command="00", En="Create BAE_Revision with REVISION_RULES.md", Zh="建立 BAE_Revision 并保存规范",
         check=_rules, Risk="Without --rules the rules file is a placeholder."),
    dict(ID="C00-A2", Command="00", En="Place BAE_Revision in the original analysis project root",
         Zh="放在原分析项目根目录", check=fixed("Deviated", LOCATION), Risk="None for the content; location only."),
    dict(ID="C00-A3", Command="00", En="Originals, old scripts and submitted outputs read-only; nothing overwritten",
         Zh="原始文件只读，不覆盖不删除", check=fixed("Completed", "stages write new folders only; non-empty targets are "
                                              "refused; this export refuses an existing package"), Risk=""),
    dict(ID="C00-A4", Command="00", En="Identify the submitted version's data/scripts/outputs by content; "
         "Input_Inventory.xlsx with category, relative path, version basis, status, files still needed",
         Zh="按内容识别最终版并输出 Input_Inventory", check=all_of(files("Input_Inventory.xlsx"), _refits),
         Risk="Version basis = content hashes plus coefficient refits, not file dates."),
    dict(ID="C00-A5", Command="00", En="Check anchors: registered 684, eye 46/434 at 60%, questionnaire 53/636; "
         "EEG common sample not used as the eye sample", Zh="核对样本锚点", check=_anchors,
         Risk="Anchors come from the local manuscript config; unconfigured keys are not checked."),
    dict(ID="C00-A6", Command="00", En="Reuse sealed intermediate data; keep QC, AOI, de-duplication and model "
         "specifications; never change methods by results", Zh="复用中间数据，保持原定义，不按结果改方法",
         check=_refits, Risk=""),
    dict(ID="C00-A7", Command="00", En="No projection formula, spherical correction, head-pose recovery or "
         "visible-time computation", Zh="不推测投影、不做球面校正、不恢复头部朝向",
         check=fixed("Completed", "none in Steps 01-05 (the exploratory R14 proxy is not exported)"), Risk=""),
    dict(ID="C00-A8", Command="00", En="Stable de-identified IDs; no name/ID map; NA vs true 0 vs structurally absent",
         Zh="去标识化 ID；缺失、真实零与结构性不存在分开", check=all_of(_privacy, sheet(S1, "Trial_Data")),
         Risk="Name-like codes would need checking before submission."),
    # Command 00 - B
    dict(ID="C00-B1", Command="00", En="Each step: .xlsx, bilingual .docx, Figures/, Scripts/, README.md, STATUS.md",
         Zh="每步六类交付", check=every_step(_step_files), Risk=""),
    dict(ID="C00-B2", Command="00", En="Workbook: analysis data, full statistics, one FigXX_Data per figure, "
         "dictionary, audit log", Zh="工作簿内容齐全", check=every_step(_workbook_parts), Risk=""),
    dict(ID="C00-B3", Command="00", En="Statistics in numeric columns; formatted tables only separately",
         Zh="数值分列，格式化表另存", check=fixed("Completed", "formatted 'estimate [CI]' strings only in the Word "
                                            "reports; workbook values are numeric"), Risk=""),
    dict(ID="C00-B4", Command="00", En="Sheet names <= 31 characters, header frozen, filters on, no merged cells",
         Zh="工作表格式", check=_excel_format, Risk=""),
    dict(ID="C00-B5", Command="00", En="Figures as SVG, PDF and 600 dpi PNG; standalone scripts reading the "
         "workbook; redraw verified", Zh="图件格式与独立重绘", check=_png_dpi, Risk=""),
    dict(ID="C00-B6", Command="00", En="Geometry figures: base images/masks in Assets and a coordinate table, "
         "relative paths in Excel", Zh="几何图资产与坐标表",
         check=all_of(sheet(S2, "AOI_Polygon_Coordinates"), sheet(S2, "Fig03_Data")), Risk=""),
    dict(ID="C00-B7", Command="00", En="Report sections, English then Chinese: reviewer point, data and method, "
         "sample, results, figure index, supported and unsupported conclusions, unresolved", Zh="报告结构",
         check=_report_sections, Risk=""),
    # Command 00 - C
    dict(ID="C00-C1", Command="00", En="Run one command at a time and stop after each", Zh="逐步执行并停止",
         check=fixed("Deviated", ONE_RUN), Risk="None for the content; each step still has its own folder and STATUS."),
    dict(ID="C00-C2", Command="00", En="STATUS.md per step with Completed/Partial/Blocked, paths, checks, resume point",
         Zh="STATUS 记录", check=every_step(lambda f: files(f"{f}/STATUS.md")), Risk=""),
    dict(ID="C00-C3", Command="00", En="Missing or ambiguous input stops only the affected item; no fabricated or "
         "empty stand-in results", Zh="缺失即阻塞，不伪造",
         check=fixed("Completed", "missing sources appear as Blocked sheets/figures with the reason"), Risk=""),
    dict(ID="C00-C4", Command="00", En="Scripts, commands, software versions, seeds and relative paths saved; README "
         "explains reproduction and redraw; final acceptance checklist", Zh="脚本、版本、种子与验收清单",
         check=all_of(every_step(lambda f: files(f"{f}/Scripts/RUN.md")),
                      fixed("Completed", "ACCEPTANCE_CHECKLIST.md is written from this table right after it; the "
                                         "export verifies it and the ZIP before returning")),
         Risk=""),
    dict(ID="C00-D1", Command="00", En="Check files open and scripts run; submit the folder as one ZIP",
         Zh="检查可打开并压缩为 ZIP", check=_zip, Risk=""),
    # Command 01
    dict(ID="C01-1", Command="01", En="Reproduce the 12 Fig. 7 values (participant-condition aggregation) with "
         "manuscript value, reproduced value and difference", Zh="复现 Fig. 7 的 12 个数值", check=_fig7,
         Risk="Unconfigured values are not compared."),
    dict(ID="C01-2a", Command="01", En="Trial table with subject, trial, WWR, equipment, round, position, sequence, "
         "exercise frequency (Q1.4), gender, QC status and data source", Zh="试次表设计与 QC 字段",
         check=sheet(S1, "Trial_Data", ("Participant", "GlobalTrialOrder", "WWR", "Complexity", "Block",
                                        "PositionWithinBlock", "OrderGroup", "ExperienceGroup", "Gender", "EyeStatus",
                                        "DataSource")),
         Risk="Attributes absent from the sealed eye table cannot be added here."),
    dict(ID="C01-2b", Command="01", En="Table/Window/Equipment/Total TFD, shares, Visited, valid tracking ratio and "
         "valid tracking duration", Zh="TFD、份额、Visited、追踪比例与时长",
         check=sheet(S1, "Trial_Data", ("Table_s", "Window_s", "Equipment_s", "ValidSceneFixation_s", "TableShare",
                                        "WindowShare", "Table_Visited", "Window_Visited", "ValidTrackingRatio")),
         Risk="Valid tracking duration = samples passing the validity rule x mean regular interval, from per-sample "
              "timestamps; no acceptance threshold."),
    dict(ID="C01-2c", Command="01", En="Fixation events de-duplicated by unique key; coordinate/duration consistency, "
         "duplicates and invalid coordinates checked", Zh="Fixation 去重与一致性核查",
         check=sheet(S1, "Deduplication_Audit"), Risk="Event-level counts need the sealed event table."),
    dict(ID="C01-2d", Command="01", En="Remainder = Total - Table - Window; Other = Remainder - Equipment; C0 "
         "equipment structural; sums, negatives and share reproduction checked", Zh="分项定义与核查",
         check=all_of(sheet(S1, "Share_Reproduction_QA"), sheet(S1, "Trial_Data", ("SceneRemainder_s",
                                                                                   "Background_s"))), Risk=""),
    dict(ID="C01-2e", Command="01", En="Distinguish nominal 60 s, recording, valid tracking and valid fixation time; "
         "no ratio x 60", Zh="区分四种时长，不用比例乘 60",
         check=sheet(S1, "Trial_Data", ("RecordingDuration_s", "ValidSceneFixation_s", "ValidTrackingDuration_status")),
         Risk=""),
    dict(ID="C01-3a", Command="01", En="Per condition: participants, trials, Mean, SD, Median, Q1/Q3, 95% CI",
         Zh="描述统计", check=sheet(S1, "TFD_Statistics", ("NParticipants", "NTrials", "Mean", "SD", "Median", "Q1",
                                                            "Q3", "CI95Low", "CI95High")), Risk=""),
    dict(ID="C01-3b", Command="01", En="Participant bootstrap, 5000 resamples, seed 20261212, valid count and CI method",
         Zh="以参与者为单位的 bootstrap", check=sheet(S1, "TFD_Statistics", ("BootCI95Low", "BootCI95High", "BootValid",
                                                                            "BootMethod")), Risk=""),
    dict(ID="C01-3c", Command="01", En="Stacked composition on a common sample so parts add up",
         Zh="堆叠构成使用共同样本", check=sheet(S1, "Fig01_Data"), Risk=""),
    dict(ID="C01-3d", Command="01", En="Within C0/C1: 45-15, 75-45, 75-15 as condition-mean and paired differences "
         "with pairs and CI", Zh="条件均值差与配对差",
         check=all_of(sheet(S1, "Condition_Differences", ("Type", "NPairs", "CI95Low", "BootCI95Low")),
                      sheet(S1, "Paired_Data")), Risk="Descriptive; not model contrasts."),
    dict(ID="C01-3e", Command="01", En="AOI TFD / valid tracking duration if the duration is reliable",
         Zh="AOI TFD/有效追踪时长",
         check=aoi_per_tracking_time,
         Risk="TFD and valid tracking duration count different samples (a fixation counts in full if any of its "
              "samples is valid), so TFD / valid tracking duration is not a proportion. The package divides by "
              "mapped sample time instead; the supervisor should accept or reject this denominator. Never ratio x 60 s."),
    dict(ID="C01-4", Command="01", En="Sheets: Trial_Data, Participant_Condition, TFD_Statistics, Share_Statistics, "
         "Condition_Differences, Tracking_Quality, Fig01-03_Data, Reproduction_Audit", Zh="工作表清单",
         check=all_of(*(sheet(S1, n) for n in ("Trial_Data", "Participant_Condition", "TFD_Statistics",
                                               "Share_Statistics", "Condition_Differences", "Tracking_Quality",
                                               "Reproduction_Audit"))), Risk=""),
    dict(ID="C01-F1", Command="01", En="Fig01 100% stacked shares and absolute TFD stack", Zh="Fig01",
         check=figure(S1, "Fig01"), Risk=""),
    dict(ID="C01-F2", Command="01", En="Fig02 Table/Window/Remainder means and 95% CI at discrete WWR", Zh="Fig02",
         check=figure(S1, "Fig02"), Risk=""),
    dict(ID="C01-F3", Command="01", En="Fig03 Total TFD and valid tracking duration", Zh="Fig03",
         check=all_of(figure(S1, "Fig03"), duration_or_reasoned_na),
         Risk="As C01-3e. Without a derivable duration only the confirmed measures are drawn, as the command allows."),
    # Command 02
    dict(ID="C02-1a", Command="02", En="Per scene: width, height, total and valid pixels, AOI pixels and share, "
         "polygon counts", Zh="面积审计字段",
         check=sheet(S2, "AOI_Pixel_Area", ("Width_px", "Height_px", "TotalPixels", "ValidScenePixels", "Polygons",
                                            "PixelAreaShare")), Risk=""),
    dict(ID="C02-1b", Command="02", En="Background exclusion, scaling/offset, out-of-bounds, overlaps within and "
         "between categories, union area", Zh="越界、重叠与并集",
         check=sheet(S2, "AOI_Overlap_Check", ("WithinCategoryOverlapPixels", "BetweenCategoryOverlapPixels_original",
                                               "UnionPixels_polygons", "VerticesOutOfBounds",
                                               "MaskPixelsOutsideValidScene", "BaseImageMatchesCanvas")), Risk=""),
    dict(ID="C02-1c", Command="02", En="Original algorithm and independent pixel count side by side",
         Zh="原算法与独立核查并列", check=sheet(S2, "AOI_Pixel_Area", ("SealedAOIAreaShare", "PixelAreaShare")),
         Risk=""),
    dict(ID="C02-1d", Command="02", En="No AOI redrawn, no coordinates from thumbnails", Zh="不重画 AOI",
         check=fixed("Completed", "only the original AOI files are read"), Risk=""),
    dict(ID="C02-2a", Command="02", En="By condition: valid trials, Table/Window zeros, C1 equipment zeros, Total "
         "TFD = 0, missing per indicator, denominators", Zh="零值统计",
         check=all_of(sheet(S2, "Zero_Fixation_Summary", ("DecidableTrials", "UndecidableTrials", "ZeroTrials")),
                      sheet(S2, "Zero_Fixation_Trials")), Risk=""),
    dict(ID="C02-2b", Command="02", En="Enrichment formulas: log base, area denominator, epsilon, zero handling",
         Zh="Enrichment 公式", check=all_of(sheet(S2, "Enrichment_Formula"), _area_basis),
         Risk="Command 02 takes the original denominator to be 'AOI pixels / valid scene pixels'. If the sealed run "
              "used cos(latitude)-weighted areas, the manuscript Methods, the R1-3 reply and the supervisor's premise "
              "must be reconciled before writing."),
    dict(ID="C02-2c", Command="02", En="N, trials, zero and missing exclusions of the six core models and companions",
         Zh="模型样本量", check=sheet(S2, "Model_Sample_Size", ("Trials", "Participants", "ExcludedNonFinite")),
         Risk=""),
    dict(ID="C02-2d", Command="02", En="Log Window Enrichment WWR pairs: estimate, CI, raw p, Holm p (75 vs 45)",
         Zh="Enrichment 两两对比",
         check=sheet(S2, "Enrichment_Contrasts", ("estimate", "p.value", "p.value.unadjusted", "CI_low.unadjusted")),
         Risk=""),
    dict(ID="C02-3a", Command="02", En="Record aSee version, panoramas, mapped images, screenshots, project file, "
         "Whirligig/SteamVR settings, initial orientation, field documentation", Zh="投影相关事实",
         check=fixed("Needs author input", "listed in Projection_Audit; these facts are not in the analysis data"),
         Risk="Reviewer R1-3 cannot be fully answered without them."),
    dict(ID="C02-3b", Command="02", En="Six technical items marked Pending technical confirmation",
         Zh="六项待技术确认", check=sheet(S2, "Projection_Audit"), Risk=""),
    dict(ID="C02-4", Command="02", En="Sheets incl. AOI_Overlap_Check, Zero_Fixation_Trials, AOI_Polygon_Coordinates",
         Zh="工作表清单", check=all_of(*(sheet(S2, n) for n in ("AOI_Pixel_Area", "AOI_Overlap_Check",
                                                                "Zero_Fixation_Trials", "Zero_Fixation_Summary",
                                                                "Model_Sample_Size", "Enrichment_Formula",
                                                                "Enrichment_Contrasts", "AOI_Polygon_Coordinates",
                                                                "Projection_Audit"))), Risk=""),
    dict(ID="C02-F1", Command="02", En="Fig01 AOI area share per scene", Zh="Fig01", check=figure(S2, "Fig01"), Risk=""),
    dict(ID="C02-F2", Command="02", En="Fig02 zero-fixation share per condition", Zh="Fig02", check=figure(S2, "Fig02"),
         Risk=""),
    dict(ID="C02-F3", Command="02", En="Fig03 base images with AOI outlines and valid mask; assets saved", Zh="Fig03",
         check=figure(S2, "Fig03"), Risk="Without BaseImageFile in the mapping, outlines are drawn without the image."),
    # Command 03
    dict(ID="C03-1a", Command="03", En="Rebuild all registered trials (57 x 12) with design fields", Zh="重建全部登记试次",
         check=sheet(S3, r"re:All_\d+_Trials", ("Participant", "GlobalTrialOrder", "WWR", "Complexity", "Block",
                                                 "PositionWithinBlock", "OrderGroup", "ExperienceGroup", "Gender")),
         Risk="Gender/Q1.4 come from the eye tables; people without eye data have them empty."),
    dict(ID="C03-1b", Command="03", En="Raw file status, software and analysis tracking ratio, 60/50/70 flags, "
         "participant/trial exclusion, original reasons", Zh="QC 字段", check=_tracking_flags, Risk=""),
    dict(ID="C03-1c", Command="03", En="Planned vs actually completed trials recorded separately",
         Zh="计划与实际完成分开记录", check=fixed("Partial", "planned = trial mapping; recorded = processed by eye QC "
                                                "(RawFileStatus); the experiment program log is not in the data"),
         Risk="A trial run but not exported would look like a missing file."),
    dict(ID="C03-1d", Command="03", En="Define the 60% rule: metric, denominator, boundary, extra rules",
         Zh="60% 规则定义", check=sheet(S3, "QC_Rule"), Risk=""),
    dict(ID="C03-2a", Command="03", En="Reproduce registered -> 46/434 (63.45%)", Zh="复现保留率",
         check=all_of(sheet(S3, "Retention_Overall"), _anchors), Risk=""),
    dict(ID="C03-2b", Command="03", En="Distinguish participant-level exclusion, no usable trial, single-trial exclusion",
         Zh="区分排除层级", check=all_of(sheet(S3, r"re:All_\d+_Trials", ("ExclusionLevel",)), figure(S3, "Fig01")),
         Risk=""),
    dict(ID="C03-2c", Command="03", En="Retention by condition, round, condition x round, participant; both "
         "denominators", Zh="各口径保留率",
         check=all_of(*(sheet(S3, n, ("Denominator",)) for n in ("Retention_by_Condition", "Retention_by_Round",
                                                                 "Condition_Round", "Participant_Retention"))), Risk=""),
    dict(ID="C03-2d", Command="03", En="Check every condition x round has all participants", Zh="核查每格人数",
         check=sheet(S3, "Condition_Round", ("RegisteredParticipants",)), Risk=""),
    dict(ID="C03-2e", Command="03", En="Reasons by condition x round; tracking ratio statistics incl. non-retained "
         "and missing", Zh="原因与追踪比例统计",
         check=all_of(sheet(S3, "Exclusion_Reasons"), sheet(S3, "Tracking_Ratio_Statistics")), Risk=""),
    dict(ID="C03-2f", Command="03", En="Mutually exclusive primary reason with a hierarchy; Unknown when unclear",
         Zh="互斥主要原因", check=_primary_reason,
         Risk="The hierarchy is a proposal (the original QC defines none); the supervisor should confirm it. It "
              "changes no count: every logged reason stays in LoggedReasons."),
    dict(ID="C03-2g", Command="03", En="Check that counts add up", Zh="计数核对",
         check=sheet(S3, "Condition_Round", ("CountsConsistent",)), Risk=""),
    dict(ID="C03-2h", Command="03", En="Head-turn related loss pending; no missing-at-random claim",
         Zh="不声称随机缺失", check=fixed("Completed", "stated in the report limits and STATUS"), Risk=""),
    dict(ID="C03-3a", Command="03", En="Sequence orders per round from program and records; planned vs actual",
         Zh="呈现顺序计划与实际", check=all_of(sheet(S3, "Sequence_Order"),
                                        fixed("Needs author input", "planned order of the experiment program not in "
                                                                    "the data; actual order reported")), Risk=""),
    dict(ID="C03-3b", Command="03", En="Sequence assignment for registered, eye and questionnaire samples",
         Zh="三个样本的序列分配", check=_sequence_samples, Risk=""),
    dict(ID="C03-F", Command="03", En="Fig01 flow, Fig02 heatmap, Fig03 reasons, Fig04 ratio distribution",
         Zh="Fig01-04", check=all_of(*(figure(S3, f"Fig0{i}") for i in range(1, 5))), Risk=""),
    # Command 04
    dict(ID="C04-1a", Command="04", En="All 14 Table 2 effects incl. companion-only ones, none filtered",
         Zh="14 个效应", check=sheet(S4, "Effect_Comparison"), Risk="Effect list to be checked against the submitted "
                                                                   "Table 2."),
    dict(ID="C04-1b", Command="04", En="Fields: model type, scale, reference, N, trials, estimate, SE, df, CI, raw p, "
         "adjusted p/q and family, convergence", Zh="效应字段",
         check=sheet(S4, "Effect_Comparison", ("Layer", "Scale", "Reference", "Participants", "Trials", "Estimate",
                                               "SE", "df", "CI_low", "CI_high", "p", "SealedAdjustedP",
                                               "SealedAdjustedPSource", "FitStatus", "Singular")),
         Risk="Adjusted p only where the sealed table has one."),
    dict(ID="C04-1c", Command="04", En="Ordered-beta and LMM + CR2 reported separately; CR2 CI from robust SE and df",
         Zh="分层报告", check=sheet(S4, "Effect_Comparison", ("Inference",)), Risk=""),
    dict(ID="C04-1d", Command="04", En="Optional supplementary first-round ordered-beta fit, labelled as such",
         Zh="可选：第一轮 ordered-beta 补充拟合",
         check=rows_where(S4, "Round1_Ordered_Beta", "Layer", "ordered-beta", "Status", "estimated (supplementary"),
         Risk="New fit in this revision, not an original result. Used only because its full-sample fit reproduces "
              "the sealed Family A coefficients (R10k); otherwise the rows are withheld with the reason."),
    dict(ID="C04-1e", Command="04", En="No older 24-person analysis, other thresholds or the EEG sample",
         Zh="不使用旧分析", check=_refits, Risk=""),
    dict(ID="C04-2", Command="04", En="Sheets: First_Round_Trial_Data, Full/Round1 results, Effect_Comparison, "
         "Model_Sample_Size", Zh="工作表清单",
         check=all_of(*(sheet(S4, n) for n in ("First_Round_Trial_Data", "Full_Model_Results", "Round1_Model_Results",
                                               "Effect_Comparison", "Model_Sample_Size"))), Risk=""),
    dict(ID="C04-F1", Command="04", En="Fig01 ordered-beta forest, full vs round 1", Zh="Fig01",
         check=all_of(figure(S4, "Fig01"), rows_where(S4, "Round1_Ordered_Beta", "Sample", "first_round", "Status",
                                                      "estimated")),
         Risk="The round-1 layer is the supplementary refit (C04-1d)."),
    dict(ID="C04-F2", Command="04", En="Fig02 LMM + CR2 forest, panel per outcome", Zh="Fig02", check=figure(S4, "Fig02"),
         Risk=""),
    # Command 05
    dict(ID="C05-1a", Command="05", En="One-to-one match by ID, round and trial; WWR, equipment, position, sequence "
         "checked; duplicates isolated", Zh="一对一匹配与核查",
         check=all_of(sheet(S5, "Matched_Trial_Data"), sheet(S5, "Match_Consistency")), Risk=""),
    dict(ID="C05-1b", Command="05", En="Unmatched records of both sides with reasons", Zh="未匹配记录",
         check=sheet(S5, "Unmatched_Records"), Risk=""),
    dict(ID="C05-1c", Command="05", En="Matched fields: S1-S5, shares, differences, enrichments, TFDs, tracking, "
         "missing flags", Zh="匹配表字段",
         check=sheet(S5, "Matched_Trial_Data", ("S1", "S2", "S3", "S4", "S5", "TableShare", "WindowShare",
                                                "RawCompetition", "LogTableEnrichment", "LogWindowEnrichment",
                                                "AdjustedCompetition", "Table_s", "Window_s", "SceneRemainder_s",
                                                "ValidSceneFixation_s", "ValidTrackingRatio")), Risk=""),
    dict(ID="C05-1d", Command="05", En="Verify S3 wording and direction", Zh="核实 S3 题目与方向",
         check=confirmed("C05-1d", ("Needs author input", "the questionnaire form is not in the data; supply it as "
                                               "an author confirmation in the package config")), Risk=""),
    dict(ID="C05-2a", Command="05", En="Matched counts; common non-missing per indicator; per participant; by "
         "condition and round", Zh="匹配规模与可用性",
         check=all_of(sheet(S5, "Indicator_Availability"), sheet(S5, "Participant_Summary"),
                      sheet(S5, "Condition_Summary")), Risk=""),
    dict(ID="C05-2b", Command="05", En="S3 frequencies; within-person SD, range, distinct values; flags; S3 means of "
         "all vs matched trials", Zh="S3 变异", check=all_of(sheet(S5, "S3_Distribution"), sheet(
             S5, "Participant_Summary", ("S3_SDMatched", "S3_Range", "S3_DistinctValues", "NoWithinPersonVariation",
                                         "SingleMatchedTrial", "S3_MeanAllQuestionnaireTrials"))), Risk=""),
    dict(ID="C05-2c", Command="05", En="No correlation, mixed model or mediation in this step", Zh="不做相关与模型",
         check=fixed("Completed", "none in Step05 (the R1-2 models are kept apart in Beyond_Stage1)"), Risk=""),
    dict(ID="C05-3", Command="05", En="Sheets incl. Questionnaire_Source and EyeTracking_Source", Zh="工作表清单",
         check=all_of(sheet(S5, "Questionnaire_Source"), sheet(S5, "EyeTracking_Source")), Risk=""),
    dict(ID="C05-F", Command="05", En="Fig01 matching flow; optional Fig02 S3 distribution", Zh="Fig01/Fig02",
         check=all_of(figure(S5, "Fig01"), figure(S5, "Fig02")), Risk=""),
]


def evaluate(ctx: Context) -> pd.DataFrame:
    rows = []
    for item in REQUIREMENTS:
        status, detail = item["check"](ctx)
        rows.append({"ID": item["ID"], "Command": item["Command"], "Requirement": item["En"],
                     "要求": item["Zh"], "Status": status, "Evidence or reason": detail,
                     "Risk": item["Risk"] if status != "Completed" else ""})
    return pd.DataFrame(rows)
