"""Supervisor package export (BAE_Revision) from a revision run, without recomputation."""
from __future__ import annotations

import shutil
from pathlib import Path

import openpyxl
import numpy as np
import pandas as pd
import pytest

import test_reviewer_r1_evidence as evidence_fixture
import test_reviewer_r1_models as models_fixture
from paper_analysis.revision import r1_evidence, r1_models, teacher_package
from paper_analysis.revision.r1_models import table2_effects
from paper_analysis.teacher.state import StageBlockedError

REPO = Path(__file__).resolve().parents[1]


def _lmm_table2(models_dir: Path) -> None:
    """An R10h with the LMM layers only: the sealed ordered-beta table is absent."""
    rows = []
    for model, shift in (("eye_full", 0.0), ("eye_first_round", 0.01)):
        for outcome, term, estimate in (("WindowShare", "WWRWWR75", 0.12), ("TableShare", "ComplexityC1", -0.02)):
            rows.append({"outcome": outcome, "model": model, "term": term, "estimate": estimate + shift,
                         "std.error": 0.02, "conf.low": estimate + shift - 0.04, "conf.high": estimate + shift + 0.04,
                         "p.value": 0.01})
    fixed = pd.DataFrame(rows)
    cr2 = fixed.drop(columns=["conf.low", "conf.high"]).assign(df=15.0, ci_low=fixed["estimate"] - 0.05,
                                                              ci_high=fixed["estimate"] + 0.05)
    diagnostics = pd.DataFrame([{"outcome": o, "model": m, "n": n, "participants": 18}
                                for o in ("WindowShare", "TableShare")
                                for m, n in (("eye_full", 150), ("eye_first_round", 75))])
    effects = [("WindowShare", ("WWR75",)), ("TableShare", ("C1",))]
    table2_effects(fixed, cr2, diagnostics, None, effects).to_csv(
        models_dir / "R10h_table2_effects_full_vs_first_round.csv", index=False)


@pytest.fixture(scope="module")
def run_root(tmp_path_factory):
    base = tmp_path_factory.mktemp("teacher_package")
    run = base / "run"
    (base / "e").mkdir()
    (base / "m").mkdir()
    r1_evidence.run(r1_evidence.load_config(evidence_fixture._sources(base / "e")), run / "reviewer_r1_evidence",
                    REPO, r_required=False)
    config = r1_models.load_config(models_fixture._sources(base / "m"))
    r1_models.run(config, run / "reviewer_r1_models", REPO, r_required=False)
    _lmm_table2(run / "reviewer_r1_models")
    (run / "questionnaire_manuscript").mkdir()
    shutil.copy(Path(config["questionnaire_manuscript_dir"]) / "Q05_model_input.csv", run / "questionnaire_manuscript")
    geometry = pd.read_csv(run / "reviewer_r1_models" / "R11_R12_AOI_area_and_azimuth_by_image.csv",
                           encoding="utf-8-sig")
    scenes = r1_models.load_scenes(config, sorted(geometry["AOIImageID"].astype(str).unique()))
    return run, scenes


def test_package_is_built_from_run_outputs_and_names_what_is_missing(run_root, tmp_path):
    run, scenes = run_root
    out = tmp_path / "BAE_Revision"
    rules = tmp_path / "rules.md"
    rules.write_text("# Command 00\n", encoding="utf-8")
    summary = teacher_package.export(run, out, scenes=scenes, rules=rules, repo_commit="abc123")
    steps = {s["Step"]: s for s in summary["steps"]}
    assert summary["status"] == "partial"
    assert steps["Step01_Absolute_TFD"]["Status"] == "Completed"
    assert steps["Step03_EyeTracking_QC"]["Status"] == "Completed"
    # Without the R contrasts or the questionnaire stage, exactly those items are blocked.
    assert steps["Step02_AOI_Audit"]["Blocked"] == "sheet Enrichment_Contrasts"
    assert steps["Step05_Subjective_Gaze_Matching"]["Blocked"] == "sheet Questionnaire_Sample"
    assert "figure Fig01" in steps["Step04_First_Round"]["Blocked"]          # ordered-beta table absent
    assert "figure Fig02" not in steps["Step04_First_Round"]["Blocked"]      # CR2 layer present

    step1 = out / "Step01_Absolute_TFD"
    for fid in ("Fig01", "Fig02", "Fig03"):
        assert (step1 / "Scripts" / f"{fid}.py").is_file()
        for ext in ("svg", "pdf", "png"):
            assert (step1 / "Figures" / f"{fid}.{ext}").stat().st_size > 0
    assert (step1 / "01_Absolute_TFD_Report.docx").is_file()
    assert "Overall: Completed" in (step1 / "STATUS.md").read_text(encoding="utf-8")

    book = openpyxl.load_workbook(step1 / "01_Absolute_TFD.xlsx")
    assert book.sheetnames[-2:] == ["Data_Dictionary", "Audit_Log"]
    assert all(ws.freeze_panes == "A2" and ws.auto_filter.ref for ws in book)
    fig1 = pd.read_excel(step1 / "01_Absolute_TFD.xlsx", sheet_name="Fig01_Data")
    shares = fig1.loc[fig1["Panel"].eq("share_100pct")].groupby(["WWR", "Complexity"])["Mean"].sum()
    assert (shares - 1).abs().max() < 1e-9                                   # a common sample per panel
    trials = pd.read_excel(step1 / "01_Absolute_TFD.xlsx", sheet_name="Trial_Data")
    sealed = pd.read_csv(run / "reviewer_r1_evidence" / "R01b_fixation_seconds_trial_level.csv", encoding="utf-8-sig")
    assert len(trials) == len(sealed)
    audit = pd.read_excel(step1 / "01_Absolute_TFD.xlsx", sheet_name="Audit_Log")
    assert audit["SHA256"].notna().any() and audit["RepositoryCommit"].eq("abc123").all()

    effects = pd.read_excel(out / "Step04_First_Round" / "04_First_Round.xlsx", sheet_name="Fig01_Data")
    assert effects["Status"].item().startswith("Blocked: no estimated effect in this layer")
    flow = pd.read_excel(out / "Step05_Subjective_Gaze_Matching" / "05_Subjective_Gaze_Matching.xlsx",
                         sheet_name="Fig01_Data")
    matched = pd.read_csv(run / "reviewer_r1_models" / "R08_input_S3_eye_trials.csv", encoding="utf-8-sig")
    assert flow["Trials"].tolist()[-1] == len(matched)
    assert flow["Trials"].tolist()[-1] <= flow["Trials"].tolist()[1]
    assert any((out / "Step02_AOI_Audit" / "Assets").rglob("mask_Window.png"))
    assert (out / "REVISION_RULES.md").read_text(encoding="utf-8") == "# Command 00\n"
    for name in ("Author_Writing_Notes.md", "ACCEPTANCE_CHECKLIST.md", "Input_Inventory.xlsx"):
        assert (out / name).is_file()
    inventory = pd.read_excel(out / "Input_Inventory.xlsx", sheet_name="Inputs")
    assert not inventory["RelativePath"].dropna().astype(str).str.startswith("/").any()
    assert "Pending_Files" in openpyxl.load_workbook(out / "Input_Inventory.xlsx").sheetnames

    # Command 01: valid tracking duration where the sealed QC supports it; Fig03 then shows it.
    assert trials["ValidTrackingDuration_s"].notna().all()
    fig3 = pd.read_excel(step1 / "01_Absolute_TFD.xlsx", sheet_name="Fig03_Data")
    assert "ValidTrackingDuration_s" in set(fig3["Measure"])
    assert (step1 / "Scripts" / "RUN.md").is_file()
    assert (step1 / "Scripts" / "analysis" / "r1_evidence.py").is_file()

    # Every requirement of Commands 00-05 has a status computed from the package.
    compliance = pd.read_excel(out / "Command_Compliance.xlsx", sheet_name="Requirements")
    assert set(compliance["Command"].astype(str).str.zfill(2)) == {"00", "01", "02", "03", "04", "05"}
    assert compliance["ID"].is_unique and compliance["Status"].isin(
        ["Completed", "Partial", "Deviated", "Not done", "Needs author input", "Blocked", "Not required"]).all()
    assert compliance.loc[compliance["Status"].ne("Completed"), "Evidence or reason"].astype(str).str.len().gt(0).all()
    status = compliance.set_index("ID")["Status"]
    assert status["C01-3e"] == "Completed"                                   # derived duration present
    assert status["C04-F1"] in {"Blocked", "Not done"}                       # no ordered-beta layer here
    assert status["C00-A1"] == "Completed"                                   # rules copied
    # The fixture scenes are equirectangular, so the sealed areas are spherical: flagged, not hidden.
    assert status["C02-2b"] == "Needs author input"
    formula = pd.read_excel(out / "Step02_AOI_Audit" / "02_AOI_Audit.xlsx", sheet_name="Enrichment_Formula")
    assert formula["AreaDenominator"].iloc[0].startswith("cos(latitude)")
    notes = (out / "Author_Writing_Notes.md").read_text(encoding="utf-8")
    assert "{enrichment_note}" not in notes
    assert sum(summary["requirements"].values()) == len(compliance)
    assert "C04-F1" in (out / "ACCEPTANCE_CHECKLIST.md").read_text(encoding="utf-8")
    assert "C01-3e" in (step1 / "STATUS.md").read_text(encoding="utf-8")

    # Category 2: every added item carries its reviewer point, scope, basis and risk; Part 3 lists questions.
    register = pd.read_excel(out / "Additional_Work.xlsx", sheet_name="Additional_Work")
    assert register["ID"].tolist() == [f"A{i:02d}" for i in range(1, len(register) + 1)]
    for column in ("Reviewer point", "Beyond which command scope", "Basis", "依据", "Risk", "风险", "Status"):
        assert register[column].astype(str).str.len().gt(0).all(), column
    by_id = register.set_index("ID")["Status"]
    assert by_id["A01"] == "Included" and by_id["A08"] == "Included"
    assert by_id.str.match(r"^(Included|Partial|Not available)").all()
    questions = pd.read_excel(out / "Additional_Work.xlsx", sheet_name="Questions_on_Commands")
    assert len(questions) and questions["Risk"].astype(str).str.len().gt(0).all()
    holm_point = questions.set_index("ID").loc["Q05", "Point"]
    assert "WWR family used in this run:" in holm_point and "{family}" not in holm_point
    checklist = (out / "ACCEPTANCE_CHECKLIST.md").read_text(encoding="utf-8")
    for heading in ("## Part 1 - Supervisor requirements", "## Part 2 - Additional work",
                    "## Part 3 - Questions on the commands and the manuscript"):
        assert heading in checklist
    assert "only if the supervisor agrees" not in checklist

    import zipfile
    with zipfile.ZipFile(summary["archive"]) as handle:
        names = handle.namelist()
    assert "BAE_Revision/Command_Compliance.xlsx" in names
    assert "BAE_Revision/Additional_Work.xlsx" in names
    assert "BAE_Revision/Step01_Absolute_TFD/01_Absolute_TFD.xlsx" in names


def test_existing_package_is_not_overwritten(run_root, tmp_path):
    run, _ = run_root
    out = tmp_path / "pkg"
    out.mkdir()
    (out / "keep.txt").write_text("x", encoding="utf-8")
    with pytest.raises(StageBlockedError, match="protected"):
        teacher_package.export(run, out)
    assert (out / "keep.txt").read_text(encoding="utf-8") == "x"


def test_without_scenes_the_overlay_is_blocked_not_faked(run_root, tmp_path):
    run, _ = run_root
    summary = teacher_package.export(run, tmp_path / "pkg")
    step2 = next(s for s in summary["steps"] if s["Step"] == "Step02_AOI_Audit")
    assert "figure Fig03" in step2["Blocked"]
    assert not (tmp_path / "pkg" / "Step02_AOI_Audit" / "Figures" / "Fig03.png").exists()


def test_name_like_participant_codes_are_flagged(tmp_path):
    folder = tmp_path / "run" / "reviewer_r1_evidence"
    folder.mkdir(parents=True)
    pd.DataFrame({"Participant": ["张三", "P02"]}).to_csv(folder / "R06d_eye_trial_status.csv", index=False)
    warnings = teacher_package._id_check(teacher_package.Source(tmp_path / "run"))
    assert len(warnings) == 1 and "R06d" in warnings[0]


def test_participant_codes_are_replaced_everywhere(run_root, tmp_path):
    """Name-like codes (here: Chinese names) must not survive anywhere in the package or its ZIP."""
    run, _ = run_root
    named = tmp_path / "run"
    shutil.copytree(run, named)
    status = pd.read_csv(named / "reviewer_r1_evidence" / "R06d_eye_trial_status.csv", encoding="utf-8-sig")
    originals = sorted(status["Participant"].astype(str).unique())
    names = {code: f"测试{chr(0x4E00 + i)}{chr(0x4E10 + i)}" for i, code in enumerate(originals)}
    for csv in named.rglob("*.csv"):
        frame = pd.read_csv(csv, encoding="utf-8-sig")
        if "Participant" in frame:
            frame["Participant"] = frame["Participant"].astype(str).map(lambda v: names.get(v, v))
            frame.to_csv(csv, index=False, encoding="utf-8-sig")
    out = tmp_path / "pkg"
    summary = teacher_package.export(named, out)
    assert summary["privacy_warnings"] == []
    mapping = pd.read_csv(tmp_path / "pkg_PARTICIPANT_CODE_MAP_LOCAL_ONLY.csv", encoding="utf-8-sig")
    assert set(names.values()) <= set(mapping["OriginalCode"]) and mapping["PackageCode"].str.match(r"P\d+$").all()
    assert not teacher_package.leak_check(out, dict(zip(mapping["OriginalCode"], mapping["PackageCode"])))
    trials = pd.read_excel(out / "Step01_Absolute_TFD" / "01_Absolute_TFD.xlsx", sheet_name="Trial_Data")
    assert trials["Participant"].astype(str).str.match(r"P\d+$").all()
    import zipfile
    with zipfile.ZipFile(summary["archive"]) as handle:
        assert not any("CODE_MAP" in name for name in handle.namelist())
    compliance = pd.read_excel(out / "Command_Compliance.xlsx", sheet_name="Requirements").set_index("ID")
    assert compliance.loc["C00-A8", "Status"] == "Completed"


def test_numeric_participant_codes_are_replaced_and_checked(run_root, tmp_path):
    run, _ = run_root
    numbered = tmp_path / "run"
    shutil.copytree(run, numbered)
    status = pd.read_csv(numbered / "reviewer_r1_evidence" / "R06d_eye_trial_status.csv", encoding="utf-8-sig")
    numbers = {code: 101 + i for i, code in enumerate(sorted(status["Participant"].astype(str).unique()))}
    for csv in numbered.rglob("*.csv"):
        frame = pd.read_csv(csv, encoding="utf-8-sig")
        if "Participant" in frame:
            frame["Participant"] = frame["Participant"].astype(str).map(lambda v: numbers.get(v, v))
            frame.to_csv(csv, index=False, encoding="utf-8-sig")
    out = tmp_path / "pkg"
    summary = teacher_package.export(numbered, out)
    assert summary["privacy_warnings"] == []
    trials = pd.read_excel(out / "Step01_Absolute_TFD" / "01_Absolute_TFD.xlsx", sheet_name="Trial_Data")
    assert trials["Participant"].astype(str).str.match(r"P\d+$").all()


def test_leak_check_finds_numeric_codes_name_columns_and_word_reports(tmp_path):
    import docx

    out = tmp_path / "pkg"
    out.mkdir()
    pd.DataFrame({"Participant": [101, 102], "Name": ["a", "b"], "Value": [101, 7]}).to_excel(
        out / "sheet.xlsx", index=False)
    document = docx.Document()
    document.add_paragraph("Excluded: 测试甲乙")
    document.save(str(out / "report.docx"))
    (out / "figure.svg").write_text("<svg><text>测试甲乙</text></svg>", encoding="utf-8")
    found = teacher_package.leak_check(out, {"101": "P01", "102": "P02", "测试甲乙": "P03"})
    assert any("column 'Participant' holds 2 original numeric code(s)" in f for f in found)
    assert any("column 'Name' looks like a name column" in f for f in found)
    assert any(f.startswith("report.docx") for f in found) and any(f.startswith("figure.svg") for f in found)
    assert not any("column 'Value'" in f for f in found)       # ordinary numbers are not codes


def test_register_reports_values_not_just_columns(tmp_path):
    trial = pd.DataFrame({"Participant": ["P01", "P02"], "Table_per_ValidTracking": [np.nan, np.nan],
                          "ValidTrackingDuration_status": ["not available: irregular sampling (CV 0.052 > 0.05)"] * 2})
    step = teacher_package.Step("Step01_Absolute_TFD", "x.xlsx", "", "", "", "", "", "", "", "", "",
                                sheets=[teacher_package.Sheet("Trial_Data", trial, "R01f")])
    entry = next(e for e in teacher_package.ADDITIONAL_WORK if e["ID"] == "A01")
    status = teacher_package._register_status(entry, tmp_path, {"Step01_Absolute_TFD": step})
    assert status.startswith("Not available: every value is NA") and "CV 0.052" in status
    step.sheets[0].frame = trial.assign(Table_per_ValidTracking=[0.3, np.nan])
    assert teacher_package._register_status(entry, tmp_path, {"Step01_Absolute_TFD": step}).startswith("Partial")


def test_primary_reason_follows_the_proposed_hierarchy():
    assert teacher_package._primary_reason("attention_share_conservation_failed") == \
        "attention_share_conservation_failed"
    assert teacher_package._primary_reason(
        "attention_share_conservation_failed;ValidTrackingRatio_below_60_percent") == \
        "ValidTrackingRatio_below_60_percent"
    assert teacher_package._primary_reason("fixation_coordinate_conflict; attention_share_conservation_failed") == \
        "fixation_coordinate_conflict"
    assert teacher_package._primary_reason("ValidTrackingRatio_below_60_percent;other").startswith("Unknown")
