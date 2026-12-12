"""Manuscript target values: tolerance from reported precision, and comparison.

Targets are written as the manuscript prints them, preferably as strings so
trailing zeros survive ("3.500"). A value printed with d decimals matches any
computed value within half a unit of its last digit; values printed with a
leading "<" (for example "<0.001") match any smaller computed value. Counts are
compared exactly.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

import pandas as pd

_NUMBER = re.compile(r"^\s*(?P<op><=|<|>=|>)?\s*(?P<num>[-+−]?\d+(?:\.(?P<dec>\d+))?)\s*$")


@dataclass(frozen=True)
class Target:
    key: str
    text: str
    op: str
    value: float
    tolerance: float
    source: str = ""


def parse_target(key: str, raw: Any, *, exact: bool = False, tolerance: float | None = None,
                 source: str = "") -> Target:
    text = str(raw).strip()
    match = _NUMBER.match(text.replace("−", "-"))
    if not match:
        raise ValueError(f"Target {key!r} is not a reported number: {raw!r}")
    decimals = len(match.group("dec") or "")
    value = float(match.group("num").replace("−", "-"))
    if tolerance is None:
        tolerance = 1e-9 if exact else 0.5 * 10 ** (-decimals) + 1e-9
    return Target(key=key, text=text, op=match.group("op") or "=", value=value,
                  tolerance=float(tolerance), source=source)


def matches(target: Target, computed: float) -> bool:
    if computed is None or (isinstance(computed, float) and math.isnan(computed)):
        return False
    if target.op == "<":
        return computed < target.value
    if target.op == "<=":
        return computed <= target.value
    if target.op == ">":
        return computed > target.value
    if target.op == ">=":
        return computed >= target.value
    return abs(computed - target.value) <= target.tolerance


def targets_from_config(manuscript: dict[str, Any]) -> list[Target]:
    """Flatten the sample, descriptive and result sections into keyed targets."""
    targets: list[Target] = []
    sample = manuscript.get("sample", {})
    for name in ("participants", "trials"):
        if name in sample:
            targets.append(parse_target(f"Sample|{name}", sample[name], exact=True, source="sample"))
    for group_name, key in (("gender", "Gender"), ("experience_group", "ExperienceGroup"),
                            ("experience_raw", "ExperienceRaw"), ("experience_level", "ExperienceLevel"),
                            ("order_group", "OrderGroup")):
        for level, value in sample.get(group_name, {}).items():
            targets.append(parse_target(f"Sample|{key}|{level}", value, exact=True, source="sample"))
    for cell, value in sample.get("gender_by_experience_group", {}).items():
        targets.append(parse_target(f"Sample|GenderxExperienceGroup|{cell}", value, exact=True,
                                    source="sample"))
    for item, stats in manuscript.get("descriptives", {}).items():
        for stat, value in stats.items():
            targets.append(parse_target(f"Desc|{item}|{stat}", value, exact=(stat == "n"),
                                        source="descriptives"))
    for entry in manuscript.get("results", []):
        targets.append(parse_target(entry["key"], entry["value"],
                                    tolerance=entry.get("tolerance"),
                                    source=str(entry.get("source", ""))))
    return targets


def reconcile(targets: list[Target], computed: dict[str, float]) -> pd.DataFrame:
    rows = []
    for target in targets:
        value = computed.get(target.key)
        status = "missing_computed_value" if value is None else (
            "match" if matches(target, float(value)) else "mismatch")
        rows.append({
            "Key": target.key,
            "ManuscriptValue": target.text,
            "Computed": value,
            "Comparison": target.op,
            "Tolerance": target.tolerance if target.op == "=" else None,
            "Difference": (float(value) - target.value) if value is not None else None,
            "Status": status,
            "Source": target.source,
        })
    return pd.DataFrame(rows, columns=["Key", "ManuscriptValue", "Computed", "Comparison",
                                       "Tolerance", "Difference", "Status", "Source"])
