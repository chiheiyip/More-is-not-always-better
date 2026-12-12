"""Descriptive response-validity indicators for every prepared participant.

No indicator excludes anyone by itself. Thresholds are applied only when the
local configuration names them, and every flag records the rule that set it.
"""
from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd

DEFAULT_DURATION_PATTERNS = [r"所用时间", r"答题时长", r"作答时长", r"duration"]
DEFAULT_SUBMIT_PATTERNS = [r"提交答卷时间", r"提交时间", r"submit"]
LIKERT7_ITEMS = ["S1", "S2", "S3", "S4"]


def parse_duration_seconds(value: object) -> float:
    """Parse Wenjuanxing durations such as '350秒', '5分30秒' or '1:05:30'."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.nan
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)
    text = str(value).strip()
    if not text:
        return np.nan
    units = {"时": 3600, "小时": 3600, "分": 60, "分钟": 60, "秒": 1}
    parts = re.findall(r"(\d+(?:\.\d+)?)\s*(小时|时|分钟|分|秒)", text)
    if parts:
        return float(sum(float(number) * units[unit] for number, unit in parts))
    if re.fullmatch(r"\d+(?::\d+){1,2}", text):
        seconds = 0.0
        for piece in text.split(":"):
            seconds = seconds * 60 + float(piece)
        return seconds
    try:
        return float(text)
    except ValueError:
        return np.nan


def _first_column(columns: list[str], patterns: list[str]) -> str | None:
    for pattern in patterns:
        regex = re.compile(pattern, re.IGNORECASE)
        for column in columns:
            if regex.search(str(column)):
                return str(column)
    return None


def _longest_run(values: list[float]) -> int:
    best = current = 0
    previous = None
    for value in values:
        if value is not None and not np.isnan(value) and value == previous:
            current += 1
        else:
            current = 1 if value is not None and not np.isnan(value) else 0
        previous = value
        best = max(best, current)
    return best


def screen_responses(
    wide: pd.DataFrame,
    participant_column: str,
    canonical_id: Any,
    long: pd.DataFrame,
    settings: dict[str, Any] | None = None,
) -> pd.DataFrame:
    settings = settings or {}
    columns = [str(column) for column in wide.columns]
    duration_column = _first_column(columns, settings.get("duration_column_patterns", DEFAULT_DURATION_PATTERNS))
    submit_column = _first_column(columns, settings.get("submit_column_patterns", DEFAULT_SUBMIT_PATTERNS))
    raw = wide.copy()
    raw["participant_id"] = raw[participant_column].map(canonical_id)
    raw = raw.loc[raw["participant_id"].astype(str).str.strip().ne("")]
    raw["participant_id"] = raw["participant_id"].astype(str)
    submissions = raw.groupby("participant_id").size()

    rows = []
    for participant, frame in long.sort_values(["participant_id", "scene_id"]).groupby("participant_id"):
        participant = str(participant)
        scene_rows = frame.loc[frame[[c for c in LIKERT7_ITEMS if c in frame]].notna().any(axis=1)]
        sequence = [
            float(value) if pd.notna(value) else np.nan
            for _, row in scene_rows.iterrows() for value in row[[c for c in LIKERT7_ITEMS if c in row]]
        ]
        identical_scenes = int(sum(
            row[[c for c in LIKERT7_ITEMS if c in row]].nunique(dropna=True) == 1
            for _, row in scene_rows.iterrows()
        ))
        numeric = pd.Series(sequence, dtype=float)
        s_items = [c for c in [f"S{i}" for i in range(1, 6)] if c in frame]
        ipq_items = [c for c in [f"IPQ{i}" for i in range(1, 7)] if c in frame]
        record = {
            "participant_id": participant,
            "SubmissionRows": int(submissions.get(participant, 0)),
            "SceneRows": int(frame["scene_id"].nunique()),
            "MissingS1toS5": int(frame[s_items].isna().sum().sum()) if s_items else np.nan,
            "MissingIPQ": int(frame.iloc[0][ipq_items].isna().sum()) if ipq_items else np.nan,
            "S1toS4_SD": float(numeric.std(ddof=1)) if numeric.notna().sum() > 1 else np.nan,
            "S1toS4_ModalShare": float(numeric.value_counts(normalize=True).iloc[0]) if numeric.notna().any() else np.nan,
            "S1toS4_LongestIdenticalRun": _longest_run(sequence),
            "ScenesWithIdenticalS1toS4": identical_scenes,
        }
        source = raw.loc[raw["participant_id"].eq(participant)]
        if duration_column and len(source):
            record["DurationSeconds"] = parse_duration_seconds(source.iloc[0][duration_column])
        if submit_column and len(source):
            record["SubmittedAt"] = str(source.iloc[0][submit_column])
        for check in settings.get("attention_checks", []):
            column = _first_column(columns, [check["column_pattern"]])
            name = f"AttentionCheck_{check.get('name', check['column_pattern'])}"
            if column is None or not len(source):
                record[name] = "column_not_found"
            else:
                record[name] = "pass" if str(source.iloc[0][column]).strip() == str(check["expected"]).strip() else "fail"
        rows.append(record)
    screen = pd.DataFrame(rows)
    screen["DurationColumn"] = duration_column or ""
    if "DurationSeconds" in screen and screen["DurationSeconds"].notna().any():
        median = screen["DurationSeconds"].median()
        screen["DurationRelativeToMedian"] = screen["DurationSeconds"] / median

    flags = []
    rules = settings.get("thresholds", {})
    for _, row in screen.iterrows():
        reasons = []
        if row["SubmissionRows"] > 1:
            reasons.append("duplicate_submission")
        if rules.get("min_duration_seconds") is not None and pd.notna(row.get("DurationSeconds")) \
                and row["DurationSeconds"] < float(rules["min_duration_seconds"]):
            reasons.append(f"DurationSeconds<{rules['min_duration_seconds']}")
        if rules.get("max_identical_scenes") is not None \
                and row["ScenesWithIdenticalS1toS4"] > int(rules["max_identical_scenes"]):
            reasons.append(f"ScenesWithIdenticalS1toS4>{rules['max_identical_scenes']}")
        if rules.get("max_longest_identical_run") is not None \
                and row["S1toS4_LongestIdenticalRun"] > int(rules["max_longest_identical_run"]):
            reasons.append(f"S1toS4_LongestIdenticalRun>{rules['max_longest_identical_run']}")
        if row["MissingS1toS5"] and row["MissingS1toS5"] > 0:
            reasons.append("missing_S1toS5")
        for column in [c for c in screen.columns if c.startswith("AttentionCheck_")]:
            if row[column] == "fail":
                reasons.append(f"{column}_failed")
        flags.append("; ".join(reasons))
    screen["ConfiguredRuleFlags"] = flags
    return screen
