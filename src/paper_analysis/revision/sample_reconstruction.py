"""Reconstruct an unrecorded participant exclusion from reported statistics.

Given every prepared participant and the statistics a manuscript reports for its
analytical sample (participant count, gender/group counts, and n/mean/SD/median/
range per item), enumerate every subset of k excluded participants and keep the
subsets whose remaining sample reproduces all reported values within their
printed precision. The result is a list of candidates, never a decision: a
unique candidate is labelled "reconstructed" and still needs author confirmation.
"""
from __future__ import annotations

import itertools
import math
from typing import Any

import numpy as np
import pandas as pd

from .targets import Target, matches, parse_target

SCENE_ITEMS = [f"S{i}" for i in range(1, 6)]
ROUND_ITEMS = [f"B{i}" for i in range(1, 4)]
IPQ_ITEMS = [f"IPQ{i}" for i in range(1, 7)]
MAX_EXCLUDED = 6
CHUNK = 250_000


def participant_values(long: pd.DataFrame) -> dict[str, dict[str, np.ndarray]]:
    """Per-participant observation vectors for each reconstructable item."""
    values: dict[str, dict[str, np.ndarray]] = {}
    ordered = long.sort_values(["participant_id", "scene_id"])
    for participant, frame in ordered.groupby("participant_id", sort=True):
        record: dict[str, np.ndarray] = {}
        for item in SCENE_ITEMS + ROUND_ITEMS:
            if item in frame:
                series = pd.to_numeric(frame[item], errors="coerce")
                record[item] = series[series.notna()].to_numpy(float)
        ipq = [item for item in IPQ_ITEMS if item in frame]
        if ipq:
            first = frame.iloc[0][ipq]
            numeric = pd.to_numeric(first, errors="coerce").dropna()
            record["IPQ_mean"] = np.array([numeric.mean()]) if len(numeric) else np.array([])
        values[str(participant)] = record
    return values


def _item_sums(values: dict[str, dict[str, np.ndarray]], ids: list[str], item: str):
    n = np.array([len(values[p].get(item, ())) for p in ids], float)
    s = np.array([float(np.sum(values[p].get(item, ()))) for p in ids])
    q = np.array([float(np.sum(np.square(values[p].get(item, ())))) for p in ids])
    return n, s, q


def _combinations(count: int, k: int):
    iterator = itertools.combinations(range(count), k)
    while True:
        block = list(itertools.islice(iterator, CHUNK))
        if not block:
            return
        yield np.asarray(block, dtype=np.int32)


def reconstruct_exclusions(
    long: pd.DataFrame,
    participants: pd.DataFrame,
    manuscript: dict[str, Any],
    *,
    sd_ddof: int = 1,
    max_candidates: int = 50,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Return (candidate subsets, summary).

    ``participants`` holds one row per prepared participant with columns
    participant_id, Gender, ExperienceGroup and optionally ExperienceRaw.
    """
    sample = manuscript.get("sample", {})
    descriptives = manuscript.get("descriptives", {})
    ids = sorted(set(long["participant_id"].astype(str)))
    info = participants.drop_duplicates("participant_id").set_index("participant_id").reindex(ids)
    summary: dict[str, Any] = {"prepared_participants": len(ids)}
    if "participants" not in sample:
        summary["status"] = "no_targets"
        return pd.DataFrame(), summary
    target_n = int(parse_target("Sample|participants", sample["participants"], exact=True).value)
    k = len(ids) - target_n
    summary.update({"target_participants": target_n, "excluded_count": k})
    if k < 0:
        summary["status"] = "target_exceeds_prepared_sample"
        return pd.DataFrame(), summary
    if k > MAX_EXCLUDED:
        summary["status"] = f"too_many_exclusions_to_enumerate (>{MAX_EXCLUDED})"
        return pd.DataFrame(), summary

    values = participant_values(long)
    count_checks: list[tuple[np.ndarray, float]] = []
    for config_key, column in (("gender", "Gender"), ("experience_group", "ExperienceGroup"),
                               ("experience_raw", "ExperienceRaw"), ("experience_level", "ExperienceLevel"),
                               ("order_group", "OrderGroup")):
        for level, reported in sample.get(config_key, {}).items():
            if column not in info:
                raise ValueError(f"Participant table lacks {column} required by sample targets")
            member = info[column].astype(str).eq(str(level)).to_numpy(float)
            if not member.any():
                raise ValueError(f"Sample target level {column}={level!r} matches no prepared participant; "
                                 "use the labels present in the participant registry")
            count_checks.append((member, member.sum() - float(reported)))
    for cell, reported in sample.get("gender_by_experience_group", {}).items():
        gender, group = (part.strip() for part in str(cell).split("|", 1))
        member = (info["Gender"].astype(str).eq(gender)
                  & info["ExperienceGroup"].astype(str).eq(group)).to_numpy(float)
        if not member.any():
            raise ValueError(f"Sample target cell {cell!r} matches no prepared participant")
        count_checks.append((member, member.sum() - float(reported)))

    moment_checks = []
    for item, stats in descriptives.items():
        if not any(item in values[p] for p in ids):
            raise ValueError(f"Descriptive target {item} has no prepared data")
        n, s, q = _item_sums(values, ids, item)
        parsed = {stat: parse_target(f"Desc|{item}|{stat}", value, exact=(stat == "n"))
                  for stat, value in stats.items()}
        moment_checks.append((item, n, s, q, parsed))

    total_combinations = math.comb(len(ids), k)
    summary["combinations_enumerated"] = total_combinations
    survivors: list[np.ndarray] = []
    for combos in (_combinations(len(ids), k) if k else [np.zeros((1, 0), dtype=np.int32)]):
        keep = np.ones(len(combos), dtype=bool)
        for member, removed_needed in count_checks:
            keep &= member[combos].sum(axis=1) == removed_needed
        for item, n, s, q, parsed in moment_checks:
            if not keep.any():
                break
            nk = n.sum() - n[combos].sum(axis=1)
            sk = s.sum() - s[combos].sum(axis=1)
            qk = q.sum() - q[combos].sum(axis=1)
            with np.errstate(divide="ignore", invalid="ignore"):
                mean = sk / nk
                variance = (qk - sk * sk / nk) / (nk - sd_ddof)
                sd = np.sqrt(np.maximum(variance, 0.0))
            for stat, computed in (("n", nk), ("mean", mean), ("sd", sd)):
                if stat in parsed:
                    keep &= _vector_match(parsed[stat], computed)
        survivors.extend(combos[keep])

    rows = []
    for combo in survivors:
        excluded = [ids[i] for i in combo]
        kept = [p for p in ids if p not in set(excluded)]
        failed = []
        for item, _, _, _, parsed in moment_checks:
            pooled = np.concatenate([values[p].get(item, np.array([])) for p in kept])
            exact = {"median": float(np.median(pooled)) if len(pooled) else math.nan,
                     "min": float(np.min(pooled)) if len(pooled) else math.nan,
                     "max": float(np.max(pooled)) if len(pooled) else math.nan}
            for stat, computed in exact.items():
                if stat in parsed and not matches(parsed[stat], computed):
                    failed.append(f"{item}.{stat}")
        if failed:
            continue
        rows.append({
            "CandidateID": len(rows) + 1,
            "ExcludedParticipants": "; ".join(excluded),
            "ExcludedCount": len(excluded),
            "ExcludedGender": "; ".join(str(info.at[p, "Gender"]) for p in excluded) if "Gender" in info else "",
            "ExcludedExperienceGroup": "; ".join(str(info.at[p, "ExperienceGroup"]) for p in excluded)
            if "ExperienceGroup" in info else "",
        })
        if len(rows) >= max_candidates:
            summary["truncated_at"] = max_candidates
            break
    candidates = pd.DataFrame(rows)
    summary["candidates"] = len(candidates)
    summary["status"] = ("unique_candidate" if len(candidates) == 1 else
                         "no_candidate" if candidates.empty else "multiple_candidates")
    summary["checked_items"] = [item for item, *_ in moment_checks]
    return candidates, summary


def _vector_match(target: Target, computed: np.ndarray) -> np.ndarray:
    finite = np.isfinite(computed)
    if target.op == "=":
        return finite & (np.abs(computed - target.value) <= target.tolerance)
    comparison = {"<": np.less, "<=": np.less_equal, ">": np.greater, ">=": np.greater_equal}[target.op]
    return finite & comparison(computed, target.value)
