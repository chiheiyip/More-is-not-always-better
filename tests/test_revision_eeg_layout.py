from __future__ import annotations

import json
from pathlib import Path

import pytest

from paper_analysis.revision.eeg_layout import TRIMS, resolve_eeg_layout
from paper_analysis.teacher.state import StageBlockedError


def _models(folder: Path) -> Path:
    for trim in TRIMS:
        (folder / f"trim_{trim}s").mkdir(parents=True)
        (folder / f"trim_{trim}s" / "input.csv").write_text("Participant\n", encoding="utf-8")
    (folder / "family_factors.csv").write_text("term\n", encoding="utf-8")
    return folder


def _contract(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"factor_levels": {"WWR": ["WWR15", "WWR45", "WWR75"]}}), encoding="utf-8")
    return path


def test_formal_no_hf_layout_from_run_root_or_denominator_folder(tmp_path):
    run = tmp_path / "formal_no_hf"
    _models(run / "10_eeg_denominator_sensitivity" / "main_1_45")
    contract = _contract(run / "audit_models" / "analysis_contract.json")
    for given in (run, run / "10_eeg_denominator_sensitivity", run / "10_eeg_denominator_sensitivity" / "main_1_45"):
        layout = resolve_eeg_layout(given)
        assert layout["files"]["contract"] == contract
        assert layout["layout"] == "formal_no_hf"
        assert layout["model_dir"] == run / "10_eeg_denominator_sensitivity" / "main_1_45"


def test_fresh_and_denominator_layouts(tmp_path):
    fresh = tmp_path / "fresh" / "10_eeg_denominator_sensitivity"
    _models(fresh / "main_1_45")
    fresh_contract = _contract(fresh / "analysis_contract.json")
    assert resolve_eeg_layout(fresh)["files"]["contract"] == fresh_contract
    denominator = tmp_path / "denominator"
    _models(denominator / "B")
    contract = _contract(denominator / "analysis_contract.json")
    assert resolve_eeg_layout(denominator / "B")["files"]["contract"] == contract


def test_explicit_contract_and_refusals(tmp_path):
    models = _models(tmp_path / "models")
    with pytest.raises(StageBlockedError, match="No EEG analysis_contract.json"):
        resolve_eeg_layout(models)
    explicit = _contract(tmp_path / "elsewhere" / "contract.json")
    assert resolve_eeg_layout(models, explicit)["layout"] == "explicit_contract"
    with pytest.raises(StageBlockedError, match="No EEG model folder"):
        resolve_eeg_layout(tmp_path / "elsewhere")
    (tmp_path / "bad.json").write_text("{}", encoding="utf-8")
    with pytest.raises(StageBlockedError, match="no factor_levels"):
        resolve_eeg_layout(models, tmp_path / "bad.json")
