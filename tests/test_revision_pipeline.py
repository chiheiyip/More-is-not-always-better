import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from paper_analysis.revision import pipeline
from paper_analysis.revision.questionnaire_manuscript import wwr_family
from paper_analysis.revision.r1_evidence import shared_eeg_sample
from paper_analysis.revision.validation import compare_coefficients, require_reproduction
from paper_analysis.teacher.state import StageBlockedError


@pytest.mark.parametrize("problem", [
    "missing_in_sealed", "missing_in_refit", "duplicate_term", "nonfinite",
    "missing_both", "NOT_REPRODUCED",
])
def test_bad_refits_withhold_contrasts(tmp_path, problem):
    refit = pd.DataFrame({"outcome": ["A", "A"], "term": ["x", "y"], "estimate": [0.1, 0.2]})
    sealed = refit.copy()
    if problem == "missing_in_sealed":
        sealed = sealed.iloc[:1]
    elif problem == "missing_in_refit":
        refit = refit.iloc[:1]
    elif problem == "duplicate_term":
        sealed = pd.concat([sealed, sealed.iloc[:1]])
    elif problem == "nonfinite":
        refit.loc[0, "estimate"] = np.nan
    elif problem == "NOT_REPRODUCED":
        refit.loc[0, "estimate"] += 0.01
    else:
        refit = sealed = sealed.iloc[:0]
    result = compare_coefficients(refit, sealed, 1e-6, "test", ["A"])
    assert problem in set(result.status)
    (tmp_path / "contrast.csv").write_text("estimate\n1\n", encoding="utf-8")
    with pytest.raises(StageBlockedError, match="withheld"):
        require_reproduction(result, tmp_path, ["contrast.csv"])
    assert not (tmp_path / "contrast.csv").exists()
    assert (tmp_path / "WITHHELD_contrast.csv").exists()


def _sealed_with_failure(outcome="B"):
    fitted = pd.DataFrame({"outcome": ["A", "A"], "term": ["x", "y"], "estimate": [0.1, 0.2],
                           "status": "fit"})
    failure = pd.DataFrame([{"outcome": outcome, "model": "Sensitivity_Block1", "status": "fit_failed",
                             "diagnostic": "Downdated VtV is not positive definite"}])
    return fitted, pd.concat([fitted, failure], ignore_index=True)


def test_sealed_fit_failure_reproduced_by_refit_passes():
    refit, sealed = _sealed_with_failure()
    result = compare_coefficients(refit, sealed, 1e-6, "Block1", ["A", "B"])
    row = result.loc[result["outcome"].eq("B")].iloc[0]
    assert row["status"] == "fit_failed_in_both"
    assert "positive definite" in row["sealed_diagnostic"]
    assert set(result["status"]) == {"reproduced", "fit_failed_in_both"}
    require_reproduction(result, Path("."), [])
    # A refit failure row is the same as no coefficients for that outcome.
    refit_failure = pd.DataFrame([{"outcome": "B", "status": "fit_failed", "diagnostic": "x"}])
    again = compare_coefficients(pd.concat([refit, refit_failure]), sealed, 1e-6, "Block1", ["A", "B"])
    assert set(again["status"]) == {"reproduced", "fit_failed_in_both"}


def test_sealed_fit_failure_with_successful_refit_is_named(tmp_path):
    refit, sealed = _sealed_with_failure()
    refit = pd.concat([refit, pd.DataFrame({"outcome": ["B"], "term": ["x"], "estimate": [0.3]})])
    result = compare_coefficients(refit, sealed, 1e-6, "eye first round vs sealed Block1", ["A", "B"])
    assert result.loc[result["outcome"].eq("B"), "status"].tolist() == ["sealed_fit_failed"]
    assert "missing_in_sealed" not in set(result["status"])
    with pytest.raises(StageBlockedError) as error:
        require_reproduction(result, tmp_path, [])
    message = str(error.value)
    assert "eye first round vs sealed Block1 / B: sealed_fit_failed" in message
    assert "positive definite" in message and "cannot be verified" in message


def test_failure_message_names_the_term():
    refit = pd.DataFrame({"outcome": ["A"], "term": ["WWR45"], "estimate": [0.5]})
    sealed = refit.assign(estimate=0.4)
    result = compare_coefficients(refit, sealed, 1e-6, "family B", ["A"])
    with pytest.raises(StageBlockedError, match="family B / A / WWR45: NOT_REPRODUCED"):
        require_reproduction(result, Path("."), [])


def test_wwr_family_is_explicit_and_not_selected_by_results():
    assert wwr_family({}) == "same_contrast_across_outcomes"
    for name in ("within_outcome", "same_contrast_across_outcomes", "all15"):
        assert wwr_family({"holm_family": {"wwr": name}}) == name
    with pytest.raises(StageBlockedError):
        wwr_family({"holm_family": {"wwr": "best_match"}})


@pytest.mark.parametrize("problem", ["missing", "duplicate", "changed_group", "wrong_trim"])
def test_eeg_windows_require_identical_trial_design(problem):
    frame = pd.DataFrame(dict(Participant=["a", "b"], GlobalTrialOrder=1, WWR="WWR15", Complexity="C0",
                              Block=1, OrderGroup="order1", ExperienceGroup="High"))
    trims = {t: frame.assign(onset_trim_s=t) for t in (0, 5, 10, 15)}
    trims[5] = trims[5].iloc[::-1].copy()
    assert len(shared_eeg_sample(trims)) == 2
    if problem == "missing":
        trims[5] = trims[5].iloc[:1]
    elif problem == "duplicate":
        trims[5] = pd.concat([trims[5], trims[5]])
    elif problem == "changed_group":
        trims[5].loc[0, "ExperienceGroup"] = "Low"
    else:
        trims[5]["onset_trim_s"] = 15
    with pytest.raises(StageBlockedError):
        shared_eeg_sample(trims)


def test_resume_verifies_complete_outputs_and_inputs(tmp_path):
    calls = []

    def run(config, work, repo, r_required):
        calls.append(work)
        work.mkdir()
        (work / "result.csv").write_text("original", encoding="utf-8")
        if len(calls) == 1:
            raise StageBlockedError("interrupted")
        return {"status": "done"}

    stage = SimpleNamespace(run=run, preflight=lambda config: None)
    folder = tmp_path / "stage"
    args = (stage, {}, folder, tmp_path, True)
    with pytest.raises(StageBlockedError, match="interrupted"):
        pipeline._stage(*args, "abc", False)
    assert not folder.exists() and calls[0].exists()
    assert pipeline._stage(*args, "abc", True) == pipeline._stage(*args, "abc", True)
    with pytest.raises(StageBlockedError, match="protected"):
        pipeline._stage(*args, "abc", False)
    with pytest.raises(StageBlockedError, match="changed"):
        pipeline._stage(*args, "new signature", True)
    (folder / "result.csv").write_text("changed", encoding="utf-8")
    with pytest.raises(StageBlockedError, match="changed"):
        pipeline._stage(*args, "abc", True)
    assert len(calls) == 2


def test_merged_paths_relative_to_config(tmp_path):
    path = tmp_path / "revision.json"
    values = {"questionnaire_file": "q.xlsx", "eye_stage2_dir": "eye",
              "eeg_denominator_dir": "eeg", "scene_aoi_mapping": "scene.xlsx",
              "revision_r_library": "library"}
    path.write_text(json.dumps(values), encoding="utf-8")
    config = pipeline.load_config(path)
    assert all(Path(config[k]) == tmp_path / value for k, value in values.items())


def test_index_does_not_treat_placeholder_geometry_as_head_data(tmp_path):
    root = Path(__file__).resolve().parents[1]
    stages = {"reviewer_r1_models": {"window_in_view_method": "not_computed"}}
    index = pipeline._review_index(root, tmp_path, stages)
    geometry = index.loc[index.issue.str.endswith("AREA_BASIS_GEOMETRY")].iloc[0]
    assert geometry.status == "INCOMPLETE"
    for name in geometry.evidence.split("; "):
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        path.write_text("not computed", encoding="utf-8")
    updated = pipeline._review_index(root, tmp_path, stages)
    assert updated.loc[updated.issue.eq(geometry.issue), "status"].item() == "LIMITED_GEOMETRY"


def test_combined_run_wires_dependencies_and_resumes(tmp_path, monkeypatch):
    repo = Path(__file__).resolve().parents[1]
    output = tmp_path / "run"
    cfg = tmp_path / "config.json"
    cfg.write_text('{"questionnaire_manuscript": {}}', encoding="utf-8")
    config = pipeline.load_config(cfg)
    calls = []
    monkeypatch.setattr(pipeline, "validate_analysis", lambda *args, **kwargs: {"python": "synthetic"})
    monkeypatch.setattr(pipeline, "_external_inputs", lambda config: set())

    def fake_run(name):
        def run(config, work, repo, r_required):
            calls.append(name)
            work.mkdir()
            assert not r_required
            if name == "questionnaire_manuscript":
                (work / "Q03_sample_decision.csv").touch()
                (work / "Q05_model_input.csv").touch()
                return {"sample_source": "reconstructed_unique"}
            assert Path(config["questionnaire_sample_decision"]).is_file()
            assert (Path(config["questionnaire_manuscript_dir"]) / "Q05_model_input.csv").is_file()
            if name == "reviewer_r1_evidence":
                return {"eye_trials": 1, "sequence_consistent": True}
            return {"window_in_view_method": "not_computed", "window_in_view_trials": 0}
        return run

    for name, module in pipeline.STAGES.items():
        monkeypatch.setattr(module, "preflight", lambda *args, **kwargs: {})
        monkeypatch.setattr(module, "run", fake_run(name))
    pipeline.run_all(config, output, repo, needs_r=False, dry_run=True)
    assert not output.exists()
    result = pipeline.run_all(config, output, repo, needs_r=False)
    assert "AUTHOR_CONFIRMATION_REQUIRED" in result["limitations"]
    assert "R_SKIPPED" in result["limitations"]
    assert "BOOTSTRAP_BELOW_5000" not in result["limitations"]  # no bootstrap is run without R
    assert result == pipeline.run_all(config, output, repo, needs_r=False, resume=True)
    assert calls == list(pipeline.STAGES)
    cfg.write_text("{}", encoding="utf-8")
    with pytest.raises(StageBlockedError, match="changed"):
        pipeline.run_all(config, output, repo, needs_r=False, resume=True)

def test_diagnostic_flags_remain_visible_in_summary(tmp_path):
    from paper_analysis.revision.r1_models import model_warnings

    for name in ("R06h_tracking_failure_diagnostics", "R10c_first_round_vs_full_diagnostics",
                 "R13d_enrichment_diagnostics_by_area_basis"):
        pd.DataFrame([dict(outcome="X", status="fit", singular=False)]).to_csv(tmp_path / f"{name}.csv", index=False)
    pd.DataFrame([dict(outcome="S3", model="slope", status="fit", singular=True)]).to_csv(
        tmp_path / "R08c_S3_gaze_diagnostics.csv", index=False)
    pd.DataFrame([dict(outcome="ZeroWindow", status="check_separation_or_convergence",
                       convergence="ill-conditioned")]).to_csv(tmp_path / "R10f_exploratory_diagnostics.csv", index=False)
    warnings = model_warnings(tmp_path)
    assert len(warnings) == 2
    assert warnings[0]["singular"] and warnings[0]["model"] == "slope"
    assert warnings[1]["detail"] == "ill-conditioned"
