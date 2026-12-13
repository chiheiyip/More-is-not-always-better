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


def _csv_frame(tmp_path):
    """Text columns read back from CSV, as the pipelines see them under pandas 3."""
    rng = np.random.default_rng(2)
    n = 72
    frame = pd.DataFrame({
        "participant_id": [f"p{i // 6:02d}" for i in range(n)],
        "scene_id": [f"s{i % 6}" for i in range(n)],
        "WWR": [("WWR15", "WWR45", "WWR75")[i % 3] for i in range(n)],
        "Complexity": [("C0", "C1")[(i // 3) % 2] for i in range(n)],
        "ExperienceGroup": [("Low", "High")[(i // 6) % 2] for i in range(n)],
        "DateBatch": [("b1", "b2")[(i // 36)] for i in range(n)],
        "y": rng.normal(size=n),
        "flag": rng.integers(0, 2, size=n),
    })
    person = np.repeat(rng.normal(0, 1, size=n // 6), 6)  # a real participant variance component
    for item in ("S1", "q_S1"):
        frame[item] = 4 + person + rng.normal(0, 0.5, size=n)
    path = tmp_path / "frame.csv"
    frame.to_csv(path, index=False)
    read = pd.read_csv(path)
    assert isinstance(read["WWR"].dtype, pd.StringDtype) or read["WWR"].dtype == object
    return read


def test_every_formula_pipeline_fits_on_text_columns(tmp_path):
    from paper_analysis.diagnostics.pipeline import datebatch_adjusted_core_models
    from paper_analysis.questionnaire.significance import item_level_lmm
    from paper_analysis.stats import models, optimized

    data = _csv_frame(tmp_path)
    results, diagnostics, _ = item_level_lmm(data)
    assert len(results)
    if "status" in diagnostics:
        assert not diagnostics["status"].astype(str).str.startswith("fit_failed").any()
    assert not results["model_type"].astype(str).str.startswith("ols_fallback").any()

    rows, diagnostic = models.fit_model(data, "S1", ["C(WWR)", "C(Complexity)"], "continuous")
    assert rows and diagnostic["status"] == "fit", diagnostic
    rows = models._fit_formula_rows(data, "S1", "S1 ~ C(WWR)", "probe")
    assert all(not str(r.get("status", "")).startswith("fit_failed") for r in rows)

    rows, diagnostic = optimized._fit_gee(data, "y", "y ~ C(WWR) + C(Complexity)", binary=False)
    assert rows and not diagnostic["status"].startswith("fit_failed"), diagnostic
    rows, diagnostic = optimized._fit_gee(data, "flag", "flag ~ C(WWR)", binary=True)
    assert rows and not diagnostic["status"].startswith("fit_failed"), diagnostic

    table = datebatch_adjusted_core_models(data)
    assert table["model_type"].eq("ols_cluster_by_participant").any()
