from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from paper_analysis.revision import questionnaire_manuscript as stage
from paper_analysis.revision.response_validity import parse_duration_seconds
from paper_analysis.revision.sample_reconstruction import reconstruct_exclusions
from paper_analysis.revision.targets import matches, parse_target, reconcile, targets_from_config
from paper_analysis.teacher.state import StageBlockedError

REPO = Path(__file__).resolve().parents[1]
CONDITIONS = [("C1", 45), ("C0", 15), ("C1", 75), ("C0", 45), ("C1", 15), ("C0", 75)]
RAW_EXPERIENCE = ["几乎不", "偶尔", "有时", "经常"]


def _scene_question(scene: int) -> int:
    return scene + 1 if scene <= 6 else scene + 2


def _synthetic_sources(root: Path, participants: int = 12, seed: int = 3):
    rng = np.random.default_rng(seed)
    wide_rows, registry, trials = [], [], []
    for index in range(participants):
        name = f"被试{index:02d}"
        row = {"Q1.0_姓名：": name, "所用时间": f"{int(rng.integers(300, 900))}秒"}
        level = 0.4 * rng.normal()
        for scene in range(1, 13):
            block = 1 if scene <= 6 else 2
            position = scene - (block - 1) * 6
            complexity, wwr = CONDITIONS[(position - 1 + index) % 6]
            trials.append({"Participant": name, "GlobalTrialOrder": scene, "WWR": wwr,
                           "Complexity": complexity, "Block": block, "PositionWithinBlock": position,
                           "OrderGroup": "order1" if index % 3 else "order2"})
            q = _scene_question(scene)
            for item in range(1, 6):
                top = 9 if item == 5 else 7
                value = 5 + level - (1 if complexity == "C1" else 0) + rng.normal(0, 1.1)
                row[f"Q{q}.{item}_S{item}. 题目{item}_"] = int(np.clip(round(value), 1, top))
        for q in (8, 15):
            for item in range(1, 4):
                row[f"Q{q}.{item}_B{item}. 补充{item}_"] = int(rng.integers(2, 8))
        for item in range(1, 7):
            row[f"Q16.{item}_{item}. 临场感{item}_"] = int(rng.integers(3, 8))
        wide_rows.append(row)
        registry.append({"Participant": name, "Gender": "男" if index % 2 else "女",
                         "ExperienceRaw": RAW_EXPERIENCE[index % 4],
                         "ExperienceGroup": "Low" if index % 4 < 2 else "High",
                         "OrderGroup": "order1" if index % 3 else "order2",
                         "IncludeEEGValid": index < 9})
    workbook = root / "questionnaire.xlsx"
    pd.DataFrame(wide_rows).to_excel(workbook, index=False)
    pd.DataFrame(registry).to_csv(root / "registry.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(trials).to_csv(root / "trials.csv", index=False, encoding="utf-8-sig")
    return workbook


def _config(root: Path, manuscript: dict, mode: str = "reconstructed_unique", **extra) -> dict:
    config = {
        "questionnaire_file": str(root / "questionnaire.xlsx"),
        "participant_information": str(root / "registry.csv"),
        "trial_order_mapping": str(root / "trials.csv"),
        "questionnaire_manuscript": {
            "expected_prepared": {"participants": 12, "trials": 144},
            "exclusion": {"mode": mode, **extra},
            "manuscript": manuscript,
            "bootstrap_iterations": 0,
        },
    }
    path = root / "config.json"
    path.write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")
    return stage.load_config(path)


def _reported(kept: pd.DataFrame) -> dict:
    """What a manuscript would print for the kept participants (2-decimal mean/SD)."""
    descriptives = {}
    for item in ["S1", "S2", "S3", "S4", "S5", "B1", "B2", "B3"]:
        values = kept[item].dropna()
        descriptives[item] = {"n": str(len(values)), "mean": f"{values.mean():.2f}",
                              "sd": f"{values.std(ddof=1):.2f}", "median": f"{values.median():g}",
                              "min": f"{values.min():g}", "max": f"{values.max():g}"}
    ipq = kept.drop_duplicates("participant_id")[[f"IPQ{i}" for i in range(1, 7)]].mean(axis=1)
    descriptives["IPQ_mean"] = {"n": str(len(ipq)), "mean": f"{ipq.mean():.2f}",
                                "sd": f"{ipq.std(ddof=1):.2f}", "min": f"{ipq.min():.3f}",
                                "max": f"{ipq.max():.3f}"}
    return descriptives


def test_targets_use_printed_precision_and_inequalities():
    assert matches(parse_target("a", "5.38"), 5.3849)
    assert not matches(parse_target("a", "5.38"), 5.3851)
    assert matches(parse_target("a", "3.500"), 3.5004)
    assert not matches(parse_target("a", "3.500"), 3.5006)
    assert matches(parse_target("p", "<0.001"), 0.0002)
    assert not matches(parse_target("p", "< 0.001"), 0.002)
    assert not matches(parse_target("n", "636", exact=True), 635.6)
    assert matches(parse_target("b", "−0.294"), -0.2944)
    frame = reconcile([parse_target("x", "1.0"), parse_target("y", "2")], {"x": 1.04})
    assert frame["Status"].tolist() == ["match", "missing_computed_value"]


def test_duration_parser_handles_wenjuanxing_formats():
    assert parse_duration_seconds("350秒") == 350
    assert parse_duration_seconds("5分30秒") == 330
    assert parse_duration_seconds("1:05:30") == 3930
    assert np.isnan(parse_duration_seconds(""))


def test_reconstruction_recovers_the_true_exclusion(tmp_path):
    _synthetic_sources(tmp_path)
    config = _config(tmp_path, {})
    prepared = stage.prepare_inputs(config)
    long, participants = prepared["prepared"], prepared["participants"]
    excluded = {"被试03", "被试08"}
    kept = long.loc[~long["participant_id"].isin(excluded)]
    people = participants.loc[~participants["participant_id"].isin(excluded)]
    manuscript = {
        "sample": {"participants": "10",
                   "gender": people["Gender"].value_counts().astype(str).to_dict(),
                   "experience_group": people["ExperienceGroup"].value_counts().astype(str).to_dict()},
        "descriptives": _reported(kept),
    }
    candidates, summary = reconstruct_exclusions(long, participants, manuscript)
    assert summary["combinations_enumerated"] == 66
    found = [set(text.split("; ")) for text in candidates["ExcludedParticipants"]]
    assert excluded in found
    assert summary["status"] in {"unique_candidate", "multiple_candidates"}


def test_screen_phase_writes_indicators_without_sample_decision(tmp_path):
    _synthetic_sources(tmp_path)
    config = _config(tmp_path, {}, mode="explicit")
    summary = stage.run(config, tmp_path / "out", REPO, phase="screen", r_required=False)
    assert summary["status"] == "screen_complete"
    screen = pd.read_csv(tmp_path / "out" / "Q01_response_validity_indicators.csv", encoding="utf-8-sig")
    assert len(screen) == 12 and screen["DurationSeconds"].between(300, 900).all()
    assert not (tmp_path / "out" / "Q03_sample_decision.csv").exists()
    manifest = json.loads((tmp_path / "out" / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["stage"] == "questionnaire-manuscript"


def test_explicit_mode_requires_a_list_and_protects_existing_output(tmp_path):
    _synthetic_sources(tmp_path)
    config = _config(tmp_path, {}, mode="explicit")
    with pytest.raises(StageBlockedError, match="exclusion.participants"):
        stage.run(config, tmp_path / "out", REPO, phase="all", r_required=False)
    with pytest.raises(StageBlockedError, match="not empty"):
        stage.run(config, tmp_path / "out", REPO, phase="screen", r_required=False)


def test_full_python_phase_reconciles_descriptives(tmp_path):
    _synthetic_sources(tmp_path)
    base = stage.prepare_inputs(_config(tmp_path, {}))
    excluded = ["被试03", "被试08"]
    kept = base["prepared"].loc[~base["prepared"]["participant_id"].isin(excluded)]
    manuscript = {"sample": {"participants": "10", "trials": "120"}, "descriptives": _reported(kept),
                  "results": [{"key": "LMM|S1|C0-C1|estimate", "value": "1.05"}]}
    config = _config(tmp_path, manuscript, mode="explicit",
                     participants=[{"participant_id": p, "reason": "synthetic"} for p in excluded])
    summary = stage.run(config, tmp_path / "out", REPO, phase="all", r_required=False)
    assert summary["status"] == "python_complete_r_skipped"
    out = tmp_path / "out"
    decision = pd.read_csv(out / "Q03_sample_decision.csv", encoding="utf-8-sig")
    assert int(decision["IncludeQuestionnaireManuscript"].sum()) == 10
    reconciliation = pd.read_csv(out / "Q09_manuscript_reconciliation.csv", encoding="utf-8-sig")
    python_rows = reconciliation.loc[reconciliation["Key"].str.startswith(("Sample|", "Desc|"))]
    assert python_rows["Status"].eq("match").all(), python_rows.loc[python_rows["Status"].ne("match")]
    assert reconciliation.loc[reconciliation["Key"].eq("LMM|S1|C0-C1|estimate"), "Status"].item() == "not_run_r_skipped"
    model_input = pd.read_csv(out / "Q05_model_input.csv", encoding="utf-8-sig")
    assert len(model_input) == 120 and set(model_input["WWR"]) == {"WWR15", "WWR45", "WWR75"}
    eeg_check = pd.read_csv(out / "Q10_registry_eeg_valid_check.csv", encoding="utf-8-sig")
    assert eeg_check["RegistryIncludeEEGValid"].item() == 9
    assert "Q09" in (out / "Q00_questionnaire_manuscript_report.md").read_text(encoding="utf-8")


def _r_ready() -> bool:
    if not shutil.which("Rscript"):
        return False
    probe = subprocess.run(
        ["Rscript", "-e", "q(status=!all(sapply(c('lme4','emmeans','clubSandwich','broom.mixed','glmmTMB'),"
                          "requireNamespace,quietly=TRUE)))"], capture_output=True)
    return probe.returncode == 0


@pytest.mark.skipif(not _r_ready(), reason="R with lme4/emmeans/clubSandwich is not installed")
def test_r_inference_produces_reconcilable_keys(tmp_path, contract_r):
    _synthetic_sources(tmp_path, participants=18)
    manuscript = {"results": [{"key": "Fisher|ExperienceGroup_x_Gender|p", "value": "1.000"},
                              {"key": "LMM|S1|WWR75-WWR15|p_holm", "value": "0.500"}]}
    config = _config(tmp_path, manuscript, mode="none")
    config["questionnaire_manuscript"]["expected_prepared"] = {"participants": 18, "trials": 216}
    config["questionnaire_manuscript"]["bootstrap_iterations"] = 3
    config["rscript"] = "Rscript"
    (tmp_path / "revision-library").mkdir()
    config["revision_r_library"] = str(tmp_path / "revision-library")
    summary = stage.run(config, tmp_path / "out", REPO, phase="all", r_required=True)
    assert summary["status"] == "complete"
    assert stage.REVISION_RLIB_ENV not in os.environ
    clmm = pd.read_csv(tmp_path / "out" / "Q06d_clmm_ordinal_models.csv", encoding="utf-8-sig")
    if summary["clmm_ordinal"]["status"] == "blocked_missing_package":
        reported = {Path(p).resolve() for p in clmm["library_paths"].item().split("; ")}
        assert (tmp_path / "revision-library").resolve() in reported
    else:
        assert summary["clmm_ordinal"]["ordinal_version"]
    keys = pd.read_csv(tmp_path / "out" / "Q_key_results_all.csv", encoding="utf-8-sig")
    names = set(keys["key"])
    for outcome in ["S1", "S5"]:
        assert f"LMM|{outcome}|WWR75-WWR15|p_holm" in names
        assert f"CR2|{outcome}|C0-C1|ci_low" in names
        assert f"Boot|{outcome}|C0-C1|ci_high" in names
    contrasts = pd.read_csv(tmp_path / "out" / "Q05e_contrasts_holm.csv")
    complexity = contrasts.loc[contrasts["family"].eq("Complexity")]
    assert len(complexity) == 5 and (complexity["p.value.holm"] >= complexity["p.value"]).all()
    reconciliation = pd.read_csv(tmp_path / "out" / "Q09_manuscript_reconciliation.csv", encoding="utf-8-sig")
    assert set(reconciliation["Status"]) <= {"match", "mismatch"}
    # The Python Holm diagnostic reproduces R's registered and all-15 families exactly.
    from paper_analysis.revision.holm_diagnostic import adjust

    p = contrasts["p.value"].rename("kenward_roger_t")
    registered = adjust(contrasts, p, "wwr_same_contrast_across_outcomes")  # the default family
    has_family = contrasts["family"].isin(["WWR_pairwise", "Complexity", "ExperienceGroup", "Round"])
    assert registered[has_family].to_numpy() == pytest.approx(contrasts.loc[has_family, "p.value.holm"].to_numpy())
    wwr = contrasts["family"].eq("WWR_pairwise")
    assert adjust(contrasts, p, "wwr_all15")[wwr].to_numpy() == pytest.approx(
        contrasts.loc[wwr, "p.value.holm.wwr_all15"].to_numpy())
    assert adjust(contrasts, p, "wwr_same_contrast_across_outcomes")[wwr].to_numpy() == pytest.approx(
        contrasts.loc[wwr, "p.value.holm.wwr_across5"].to_numpy())
    assert adjust(contrasts, p, "wwr_within_outcome")[wwr].to_numpy() == pytest.approx(
        contrasts.loc[wwr, "p.value.holm.wwr_within3"].to_numpy())
    assert contrasts.loc[wwr, "p.value.holm"].to_numpy() == pytest.approx(
        contrasts.loc[wwr, "p.value.holm.wwr_across5"].to_numpy())   # default family
    assert summary["holm_family_diagnostic"]["status"] == "complete"
    diagnostic = pd.read_csv(tmp_path / "out" / "Q09b_holm_family_diagnostic.csv", encoding="utf-8-sig")
    assert diagnostic["Registered"].sum() == 1 and (diagnostic["Total"] == 1).all()


def test_missing_revision_library_blocks_before_r(tmp_path):
    config = {"rscript": "Rscript", "revision_r_library": str(tmp_path / "absent"),
              "questionnaire_manuscript": {}}
    with pytest.raises(StageBlockedError, match="install_revision_r_packages"):
        stage._run_r(config, tmp_path / "input.csv", tmp_path / "out", REPO)


def test_q1_4_answers_map_to_four_levels_and_the_registered_group():
    from paper_analysis.revision.experience import GROUP_OF_LEVEL, experience_level

    answers = {"从不或极少（每月<1次）": "never_or_rarely", "几乎不": "never_or_rarely",
               "偶尔（每月1-2次）": "occasionally", "有时（每月3-4次）": "sometimes",
               "经常（每月≥5次）": "often", "Never or rarely": "never_or_rarely", "Often": "often",
               "": "unclassified"}
    assert {answer: experience_level(answer) for answer in answers} == answers
    assert [GROUP_OF_LEVEL[level] for level in ("never_or_rarely", "occasionally", "sometimes", "often")] == \
        ["Low", "Low", "High", "High"]


def test_table_a1_levels_are_reconciled_and_constrain_reconstruction(tmp_path):
    _synthetic_sources(tmp_path)
    prepared = stage.prepare_inputs(_config(tmp_path, {}))
    long, participants = prepared["prepared"], prepared["participants"]
    assert participants["ExperienceLevel"].ne("unclassified").all()
    excluded = {"被试03", "被试08"}
    people = participants.loc[~participants["participant_id"].isin(excluded)]
    levels = people["ExperienceLevel"].value_counts().astype(str).to_dict()
    manuscript = {"sample": {"participants": "10", "experience_level": levels},
                  "descriptives": _reported(long.loc[~long["participant_id"].isin(excluded)])}
    candidates, _ = reconstruct_exclusions(long, participants, manuscript)
    found = [set(text.split("; ")) for text in candidates["ExcludedParticipants"]]
    assert excluded in found
    targets = {t.key for t in targets_from_config(manuscript)}
    assert {f"Sample|ExperienceLevel|{level}" for level in levels} <= targets


def test_registry_group_that_is_not_the_q1_4_split_blocks(tmp_path):
    _synthetic_sources(tmp_path)
    registry = pd.read_csv(tmp_path / "registry.csv", encoding="utf-8-sig")
    registry.loc[0, "ExperienceGroup"] = "High" if registry.loc[0, "ExperienceGroup"] == "Low" else "Low"
    registry.to_csv(tmp_path / "registry.csv", index=False, encoding="utf-8-sig")
    with pytest.raises(StageBlockedError, match="disagrees with the Q1.4 answer"):
        stage.prepare_inputs(_config(tmp_path, {}))
