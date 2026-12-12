"""Frames that patsy can read.

Under pandas 3, text columns read from CSV use ``StringDtype``. Patsy cannot sniff that
dtype for ``C(...)`` terms and raises ``TypeError``, so every formula model on such a
frame fails. Converting those columns to object keeps the values and the missing
positions (missing stays NaN, it is never turned into a string).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def patsy_ready(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    for column in out:
        if isinstance(out[column].dtype, pd.StringDtype):
            out[column] = out[column].astype(object).where(out[column].notna(), np.nan)
    return out
