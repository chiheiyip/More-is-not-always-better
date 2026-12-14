"""The 1213 supplementary analyses kept in analysis/supplementary_1213."""
import importlib.util
import json
import py_compile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parents[1] / "analysis" / "supplementary_1213"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_every_listed_step_exists_and_compiles():
    run = _load("supp_run", HERE / "run.py")
    for part, (_, steps) in run.PARTS.items():
        for step in steps:
            script = HERE / (f"gap_bounds/{step}" if part == "gap_bounds" else step)
            assert script.is_file(), script
            if script.suffix == ".py":
                py_compile.compile(str(script), doraise=True)
    # Exploratory work stays apart from the supplementary parts.
    assert all(s.startswith("exploratory/") for part in ("geometry", "p25") for s in run.PARTS[part][1])
    assert not any("exploratory" in s for part in ("gap_bounds", "transitions") for s in run.PARTS[part][1])


def test_config_must_name_every_location(tmp_path):
    run = _load("supp_run", HERE / "run.py")
    path = tmp_path / "c.json"
    path.write_text(json.dumps({"data_root": "x"}), encoding="utf-8")
    with pytest.raises(SystemExit, match="config lacks"):
        run.main(["--config", str(path), "transitions"])


def test_paired_bounds_are_participant_mean_differences(tmp_path):
    rows = []
    for code, shift in (("P01", 1.0), ("P02", 3.0), ("P03", 2.0)):
        for complexity in ("C0", "C1"):
            for wwr, window in (("WWR15", 1.0), ("WWR45", 2.0), ("WWR75", 1.0 + shift)):
                for _ in range(2):
                    rows.append({"code": code, "Complexity": complexity, "WWR": wwr, "Window_s": window,
                                 "Table_s": 10.0, "OffMapFixation_est_s": 0.5, "Gap_s": 1.0, "GapFraction": 0.02,
                                 "ValidSceneFixation_s": 40.0})
    (tmp_path / "local_only").mkdir()
    (tmp_path / "tables").mkdir()
    pd.DataFrame(rows).to_csv(tmp_path / "local_only" / "bound_model_input.csv", index=False, encoding="utf-8-sig")
    _load("supp_b02", HERE / "gap_bounds" / "03_descriptives.py").main(tmp_path)
    b02 = pd.read_csv(tmp_path / "tables" / "B02_paired_W75_minus_W15_seconds_bounds.csv", encoding="utf-8-sig")
    window = b02.loc[b02["Complexity"].eq("C0") & b02["measure"].eq("window s")].iloc[0]
    assert window["pairs"] == 3 and window["mean"] == pytest.approx(2.0)
    assert window["hi"] - window["mean"] == pytest.approx(1.96 * np.std([1, 3, 2], ddof=1) / np.sqrt(3))
    assert b02.loc[b02["measure"].eq("table s"), "mean"].eq(0).all()
    b02b = pd.read_csv(tmp_path / "tables" / "B02b_gap_by_condition_primary434.csv", encoding="utf-8-sig")
    assert b02b["trials"].eq(6).all() and b02b["participants"].eq(3).all()


def test_report_text_is_tied_to_the_tables_it_quotes(tmp_path, monkeypatch):
    guard = _load("supp_prose", HERE / "prose_guard.py")
    table, manifest = tmp_path / "T.csv", tmp_path / "report.prose_tables.json"
    table.write_text("a\n1\n", encoding="utf-8")
    monkeypatch.setenv("SUPP1213_RECORD_PROSE", "1")
    guard.prose_checked(manifest, tmp_path, ["T.csv"])
    monkeypatch.delenv("SUPP1213_RECORD_PROSE")
    guard.prose_checked(manifest, tmp_path, ["T.csv"])          # unchanged: passes
    table.write_text("a\n2\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="T.csv"):
        guard.prose_checked(manifest, tmp_path, ["T.csv"])
    for report in ("exploratory/geometry/report.py", "exploratory/p25/report25.py"):
        assert "prose_checked(" in (HERE / report).read_text(encoding="utf-8")
        assert (HERE / report).with_suffix(".prose_tables.json").is_file()
