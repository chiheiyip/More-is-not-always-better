"""pandas 3 text columns must not make formula models fail (patsy cannot read StringDtype)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

from paper_analysis.stats.patsy_frame import patsy_ready


def test_string_columns_become_object_and_keep_missing():
    frame = pd.DataFrame({"g": pd.array(["a", None, "b"], dtype="string"), "y": [1.0, 2.0, 3.0]})
    ready = patsy_ready(frame)
    assert ready["g"].dtype == object
    assert ready["g"].tolist()[0] == "a" and pd.isna(ready["g"].iloc[1])
    assert frame["g"].dtype == "string"                     # input untouched


def test_gee_with_categorical_text_column_fits():
    rng = np.random.default_rng(1)
    data = pd.DataFrame({"y": rng.normal(size=40),
                         "g": pd.array(list("ab") * 20, dtype="string"),
                         "participant_id": pd.array([str(i // 4) for i in range(40)], dtype="string")})
    fit = smf.gee("y ~ C(g)", groups="participant_id", data=patsy_ready(data),
                  family=sm.families.Gaussian()).fit()
    assert np.isfinite(fit.params).all()
