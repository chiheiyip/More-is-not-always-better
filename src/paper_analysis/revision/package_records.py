"""Author-supplied records for the teacher package: data corrections, confirmations, external work.

The package is otherwise built only from one revision run. Three things are not in a
run and are supplied in a small JSON file (``teacher-package --package-config``):

``data_corrections``
    Folder of the verification record of a correction to the raw eye files
    (``verification.json`` and ``CSV_SHA256_plan.csv``). Only aggregate counts go
    into the package: how many files were checked, replaced and left unchanged, and
    in which scene conditions. The per-file plan, which lists participant codes, does not.
``author_confirmations``
    Requirement ID -> {"source", "quote", "evidence"}. A requirement that only the
    authors can settle becomes Completed when the source file exists and contains the
    quote; otherwise it stays open with the reason. The source file is hashed, not copied.
``external_work``
    Analyses done outside the revision pipeline (``analysis/supplementary_1213``). They
    are registered with their location, reviewer point and whether they stay within the
    supervisor's boundary. Entries within the boundary may name tables to attach
    (``attach``: {"dir": folder, "files": [...]}); each is copied into
    ``External_Work/<ID>/`` only if every participant code in it is a package code and
    every trial row agrees with the package's own design (order, equipment, WWR).
    Entries beyond the boundary are never attached.
"""
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Any

import pandas as pd

from paper_analysis.teacher.state import StageBlockedError, file_sha256

CELL = re.compile(r"(C[01])W(\d+)")
EXTERNAL_FIELDS = ("ID", "Item", "Reviewer", "Location", "Boundary", "Advances", "Advances_zh", "Basis",
                   "Basis_zh", "Risk", "Risk_zh")
BOUNDARIES = ("within Stage 1 scope", "beyond Stage 1: provisional", "beyond the supervisor's boundary: internal "
              "exploration, numbers not attached")


def load_package_config(path: str | Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    path = Path(path)
    if not path.is_file():
        raise StageBlockedError(f"Package config {path} does not exist")
    config = json.loads(path.read_text(encoding="utf-8"))
    unknown = set(config) - {"data_corrections", "author_confirmations", "external_work"}
    if unknown:
        raise StageBlockedError(f"Package config has unknown keys: {', '.join(sorted(unknown))}")
    for entry in config.get("external_work", []):
        missing = [f for f in EXTERNAL_FIELDS if not entry.get(f)]
        if missing:
            raise StageBlockedError(f"external_work entry {entry.get('ID', '?')} lacks {', '.join(missing)}")
        if entry["Boundary"] not in BOUNDARIES:
            raise StageBlockedError(f"external_work {entry['ID']}: Boundary must be one of {BOUNDARIES}")
        if entry.get("attach") and entry["Boundary"] == BOUNDARIES[2]:
            raise StageBlockedError(f"external_work {entry['ID']} is beyond the supervisor's boundary; "
                                    "its numbers are not attached")
    return config


def _truthy(value: Any) -> bool:
    return str(value).strip().lower() in {"true", "1", "yes"}


def data_corrections(folder: str | Path | None) -> dict[str, Any] | None:
    """Aggregate summary of a verified raw-file correction, or None when no record is supplied."""
    if folder is None:
        return None
    folder = Path(folder)
    verification, plan_path = folder / "verification.json", folder / "CSV_SHA256_plan.csv"
    if not verification.is_file() or not plan_path.is_file():
        raise StageBlockedError(f"{folder} needs verification.json and CSV_SHA256_plan.csv")
    record = json.loads(verification.read_text(encoding="utf-8"))
    plan = pd.read_csv(plan_path, encoding="utf-8-sig")
    replaced = plan.loc[plan["replace"].map(_truthy)]
    if (replaced["old"] == replaced["new"]).any() or (plan.loc[~plan.index.isin(replaced.index), "old"]
                                                      != plan.loc[~plan.index.isin(replaced.index), "new"]).any():
        raise StageBlockedError(f"{plan_path}: replace flags disagree with the old/new hashes")
    by_scene = replaced["scene"].astype(str).value_counts().sort_index()
    kept = plan.loc[~plan.index.isin(replaced.index), ["code", "scene", "old"]]
    twins = replaced.merge(kept.rename(columns={"scene": "twin"}), on=["code", "old"], how="left")
    duplicates = {f"{s} = {t}": int(n) for (s, t), n in twins.dropna(subset=["twin"])
                  .groupby(["scene", "twin"]).size().items()}
    cells = sorted({(m.group(1), f"WWR{m.group(2)}") for s in by_scene.index if (m := CELL.search(s))})
    checks = {k: record[k] for k in ("csv_count", "unchanged_csv", "distinct_csv_sha256", "duplicate_groups",
                                     "files_with_unexpected_changes", "backup_verified") if k in record}
    return {"files_checked": int(len(plan)), "files_replaced": int(len(replaced)),
            "participants_affected": int(replaced["code"].nunique()),
            "replaced_by_scene": {str(k): int(v) for k, v in by_scene.items()}, "cells": cells, "checks": checks,
            "old_identical_to": duplicates,
            "record": verification.name, "record_sha256": file_sha256(verification),
            "plan_sha256": file_sha256(plan_path)}


def corrections_sheet(summary: dict[str, Any] | None) -> pd.DataFrame:
    if summary is None:
        return pd.DataFrame([{"Item": "status", "Value": "no data-correction record supplied for this package"}])
    rows = [{"Item": "files checked", "Value": summary["files_checked"]},
            {"Item": "files replaced", "Value": summary["files_replaced"]},
            {"Item": "participants with a replaced file", "Value": summary["participants_affected"]}]
    rows += [{"Item": f"replaced in scene {scene}", "Value": count}
             for scene, count in summary["replaced_by_scene"].items()]
    rows += [{"Item": f"old file byte-identical to the same participant's {pair.split(' = ')[1]} "
                      f"({pair.split(' = ')[0]})", "Value": n} for pair, n in summary["old_identical_to"].items()]
    rows += [{"Item": f"verification: {k}", "Value": v} for k, v in summary["checks"].items()]
    rows += [{"Item": "verification record SHA256", "Value": summary["record_sha256"]},
             {"Item": "replacement plan SHA256", "Value": summary["plan_sha256"]}]
    return pd.DataFrame(rows)


def corrections_lines(summary: dict[str, Any] | None) -> list[str]:
    if summary is None:
        return ["## Data corrections", "", "No data-correction record was supplied (`--package-config`, key "
                "`data_corrections`); none is claimed.", ""]
    scenes = ", ".join(f"{s} ({n})" for s, n in summary["replaced_by_scene"].items())
    checks = "; ".join(f"{k} {v}" for k, v in summary["checks"].items())
    twins = summary["old_identical_to"]
    why = ("Each replaced file was byte-identical to the same participant's file of another scene ("
           + ", ".join(f"{p}: {n}" for p, n in twins.items()) + ")." if twins else
           "The record does not show why the old files were replaced.")
    why_zh = ("被替换的旧文件与同一被试另一场景的文件逐字节相同（" + "，".join(f"{p}：{n}" for p, n in twins.items())
              + "）。" if twins else "记录未说明旧文件被替换的原因。")
    return ["## Data corrections before this run / 本次运行前的数据更正", "",
            f"{summary['files_replaced']} of {summary['files_checked']} raw eye CSV files were replaced by a new "
            f"export before this run ({summary['participants_affected']} participants; scenes: {scenes}). " + why
            + " Verification: " + checks + ". Manuscript values computed "
            "before the correction can therefore differ; Step01 `Reproduction_Audit.MismatchReason` says which. "
            "Counts and hashes: `Input_Inventory.xlsx`, sheet `Data_Corrections`.", "",
            f"本次运行前，{summary['files_checked']} 个原始眼动 CSV 中有 {summary['files_replaced']} 个被重新导出的文件替换"
            f"（{summary['participants_affected']} 名被试；场景：{scenes}）。" + why_zh + "原稿中更正前算出的"
            "数值因此可能不同，Step01 `Reproduction_Audit.MismatchReason` 逐项说明。", ""]


def mismatch_reasons(reconciliation: pd.DataFrame, summary: dict[str, Any] | None) -> pd.Series:
    """Why a manuscript value differs from the run, where the correction record can say so."""
    keys, status = reconciliation["Key"].astype(str), reconciliation["Status"].astype(str)
    reason = pd.Series("", index=reconciliation.index, dtype=object)
    open_ = status.ne("match")
    if summary is None:
        reason[open_] = "not explained: no data-correction record supplied"
        return reason
    in_cell = pd.Series(False, index=reconciliation.index)
    for complexity, wwr in summary["cells"]:
        in_cell |= keys.str.contains(rf"(?:^|\|){complexity}\|{wwr}(?:\||$)")
    sample = keys.str.match(r"^Eye\|Sample\|")
    reason[open_ & in_cell] = ("expected: the replaced files are in this condition; the manuscript value "
                               "predates the correction")
    reason[open_ & ~in_cell & sample] = ("expected: replaced files enter the 60% retention rule, so the primary "
                                         "eye sample can change; the manuscript value predates the correction")
    reason[open_ & ~in_cell & ~sample] = "not explained by the data correction: check"
    return reason


def _source_text(path: Path) -> str:
    if path.suffix.lower() == ".docx":
        from .teacher_package import _docx_text

        return _docx_text(path)
    return path.read_text(encoding="utf-8", errors="replace")


def confirmation(confirmations: dict[str, Any], requirement: str) -> tuple[str, str] | None:
    """(status, evidence) for an author confirmation, or None when none is configured."""
    entry = confirmations.get(requirement)
    if not entry:
        return None
    source = Path(entry.get("source", ""))
    if not source.is_file():
        return "Needs author input", f"confirmation source {source.name or '(none)'} not found"
    quote = str(entry.get("quote") or "")
    compact = lambda text: re.sub(r"\s+", "", text)  # noqa: E731 - Word splits runs and spaces freely
    # The quote is the proof: a source file alone shows nothing, and an empty quote is found in any file.
    if not compact(quote):
        return "Needs author input", f"no quoted text from {source.name} given for the confirmation"
    if not str(entry.get("evidence") or "").strip():
        return "Needs author input", "the confirmation states no evidence"
    if compact(quote) not in compact(_source_text(source)):
        return "Needs author input", f"quoted text not found in {source.name}"
    return "Completed", (f"author confirmation: {entry.get('evidence', '').strip()} Source {source.name} "
                         f"(SHA256 {file_sha256(source)[:12]}), quoted: \"{quote}\"")


CODE_COLUMNS = ("code", "Participant")


def _design_check(frame: pd.DataFrame, design: pd.DataFrame) -> int:
    """Rows checked against the package design; raises on any disagreement."""
    code = next(c for c in CODE_COLUMNS if c in frame)
    if "GlobalTrialOrder" not in frame:
        return 0
    rows = frame.rename(columns={code: "Participant"})
    if "WWR" not in rows and "ww" in rows:
        rows = rows.assign(WWR="WWR" + rows["ww"].astype(str))
    columns = [c for c in ("WWR", "Complexity", "Block") if c in rows]
    if not columns:
        return 0
    rows = rows[["Participant", "GlobalTrialOrder", *columns]].drop_duplicates()
    if "WWR" in rows:
        rows["WWR"] = rows["WWR"].astype(str).map(lambda v: v if v.startswith("WWR") else f"WWR{v}")
    text = lambda s: s.astype(str).str.replace(r"\.0$", "", regex=True)  # noqa: E731 - 1 and 1.0 alike
    rows["GlobalTrialOrder"] = pd.to_numeric(rows["GlobalTrialOrder"]).astype(int)
    design = design.assign(GlobalTrialOrder=pd.to_numeric(design["GlobalTrialOrder"]).astype(int))
    merged = rows.merge(design, on=["Participant", "GlobalTrialOrder"], how="left", suffixes=("", "_package"),
                        indicator=True)
    if merged["_merge"].ne("both").any():
        raise StageBlockedError("attached table has trials that are not in the package design")
    for column in columns:
        if (text(merged[column]) != text(merged[f"{column}_package"])).any():
            raise StageBlockedError(f"attached table disagrees with the package design on {column}")
    return int(len(rows))


def attach_external(out: Path, config: dict[str, Any], package_codes: set[str],
                    design: pd.DataFrame | None) -> tuple[dict[str, str], pd.DataFrame]:
    """Copy the tables named by ``attach`` after the code and design checks; returns status and manifest."""
    status, manifest = {}, []
    for entry in config.get("external_work", []):
        attach = entry.get("attach")
        if not attach:
            continue
        if not package_codes or design is None:
            raise StageBlockedError("external tables are attached only to a pseudonymized package with its design")
        folder, target = Path(attach["dir"]), out / "External_Work" / entry["ID"]
        target.mkdir(parents=True, exist_ok=False)
        for name in attach["files"]:
            source = folder / name
            if source.suffix.lower() != ".csv" or not source.is_file():
                raise StageBlockedError(f"external_work {entry['ID']}: {source} is not a CSV file")
            frame = pd.read_csv(source, encoding="utf-8-sig", low_memory=False)
            code = next((c for c in CODE_COLUMNS if c in frame), None)
            checked = 0
            if code is not None:
                unknown = set(frame[code].dropna().astype(str)) - package_codes
                if unknown:
                    raise StageBlockedError(f"external_work {entry['ID']}: {name} has {len(unknown)} participant "
                                            "code(s) that are not package codes")
                checked = _design_check(frame, design)
            shutil.copy2(source, target / name)
            manifest.append({"ID": entry["ID"], "File": f"External_Work/{entry['ID']}/{name}", "Rows": len(frame),
                             "SHA256": file_sha256(source), "ParticipantColumn": code or "none",
                             "TrialRowsCheckedAgainstDesign": checked})
        status[entry["ID"]] = f"yes: External_Work/{entry['ID']} ({len(attach['files'])} tables)"
    columns = ["ID", "File", "Rows", "SHA256", "ParticipantColumn", "TrialRowsCheckedAgainstDesign"]
    return status, pd.DataFrame(manifest, columns=columns)


def external_register(config: dict[str, Any], attached: dict[str, str] | None = None) -> pd.DataFrame:
    attached = attached or {}
    rows = [{"ID": e["ID"], "Item": e["Item"], "Reviewer point": e["Reviewer"], "Location": e["Location"],
             "Boundary": e["Boundary"], "In this package": attached.get(e["ID"], "no: listed only"),
             "Why it advances the paper": e["Advances"], "作用": e["Advances_zh"], "Basis": e["Basis"],
             "依据": e["Basis_zh"], "Risk": e["Risk"], "风险": e["Risk_zh"]}
            for e in config.get("external_work", [])]
    return pd.DataFrame(rows, columns=["ID", "Item", "Reviewer point", "Location", "Boundary", "In this package",
                                       "Why it advances the paper", "作用", "Basis", "依据", "Risk", "风险"])
