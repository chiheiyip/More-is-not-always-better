"""Four-level reading of the Q1.4 table-tennis participation-frequency answer.

The registered grouping (`ExperienceGroup`, rule q1_4_table_tennis_experience_2_by_2)
collapses Q1.4 to Low / High. The manuscript calls that factor the
"exercise-frequency group" and reports the four underlying answers in Table A.1
(never or rarely, occasionally, sometimes, often). This module recovers the four
levels so Table A.1 can be reconciled, and checks that they collapse to the
registered group. Q1.5 is a different item and is never read here.
"""
from __future__ import annotations

import pandas as pd

LEVELS = ("never_or_rarely", "occasionally", "sometimes", "often")
GROUP_OF_LEVEL = {"never_or_rarely": "Low", "occasionally": "Low", "sometimes": "High", "often": "High"}
# Checked in order; the monthly counts follow the Q1.4 answer labels (<1, 1-2, 3-4, >=5 per month).
PATTERNS = (
    ("never_or_rarely", ("从不", "极少", "几乎不", "很少", "never", "rare", "每月<1", "每月＜1", "每月少于1", "<1次", "＜1次")),
    ("occasionally", ("偶尔", "occasion", "1-2次", "1–2次", "1~2次")),
    ("sometimes", ("有时", "sometimes", "3-4次", "3–4次", "3~4次")),
    ("often", ("经常", "often", "≥5", ">=5", "5次及以上", "5次以上")),
)


def experience_level(value: object) -> str:
    text = str(value or "").strip()
    lowered = text.lower()
    for level, patterns in PATTERNS:
        if any(pattern.lower() in lowered for pattern in patterns):
            return level
    return "unclassified"


def add_experience_level(participants: pd.DataFrame) -> pd.DataFrame:
    """Add ExperienceLevel and ExperienceLevelAgreesWithGroup next to ExperienceGroup."""
    out = participants.copy()
    out["ExperienceLevel"] = out["ExperienceRaw"].map(experience_level)
    expected = out["ExperienceLevel"].map(GROUP_OF_LEVEL)
    out["ExperienceLevelAgreesWithGroup"] = expected.isna() | expected.eq(out["ExperienceGroup"].astype(str))
    return out
