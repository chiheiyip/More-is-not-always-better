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
    assert status["C01-3e"] == "Deviated"                                    # divided by mapped time, stated
    reason = compliance.set_index("ID").loc["C01-3e", "Evidence or reason"]
    assert "mapped sample time" in reason and "valid tracking duration" in reason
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
    trial = pd.DataFrame({"Participant": ["P01", "P02"], "Table_per_MappedTime": [np.nan, np.nan],
                          "ValidTrackingDuration_status": ["not available: the eye QC predates timestamp-based durations"] * 2})
    step = teacher_package.Step("Step01_Absolute_TFD", "x.xlsx", "", "", "", "", "", "", "", "", "",
                                sheets=[teacher_package.Sheet("Trial_Data", trial, "R01f")])
    entry = next(e for e in teacher_package.ADDITIONAL_WORK if e["ID"] == "A01")
    status = teacher_package._register_status(entry, tmp_path, {"Step01_Absolute_TFD": step})
    assert status.startswith("Not available: every value is NA") and "predates" in status
    step.sheets[0].frame = trial.assign(Table_per_MappedTime=[0.3, np.nan])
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


def _correction_record(folder: Path) -> Path:
    """A verified correction: two C1W75 files that were byte-copies of the same participant's C0W75 file."""
    folder.mkdir()
    plan = pd.DataFrame({"code": ["A", "A", "B", "B", "C"],
                         "trial": [1, 2, 1, 2, 1],
                         "scene": ["1-C0W75", "1-C1W75", "1-C0W75", "1-C1W75", "1-C0W15"],
                         "old": ["h1", "h1", "h2", "h2", "h3"], "new": ["h1", "n1", "h2", "n2", "h3"],
                         "replace": [False, True, False, True, False]})
    plan.to_csv(folder / "CSV_SHA256_plan.csv", index=False, encoding="utf-8-sig")
    (folder / "verification.json").write_text('{"csv_count": 5, "unchanged_csv": 3, "duplicate_groups": 0}',
                                              encoding="utf-8")
    return folder


def test_mismatch_reasons_follow_the_correction_record(tmp_path):
    from paper_analysis.revision import package_records as records

    summary = records.data_corrections(_correction_record(tmp_path / "fix"))
    assert summary["files_replaced"] == 2 and summary["cells"] == [("C1", "WWR75")]
    assert summary["old_identical_to"] == {"1-C1W75 = 1-C0W75": 2}
    frame = pd.DataFrame({"Key": ["Eye|C1|WWR75|TableShare|pct", "Eye|Sample|participants",
                                  "Eye|C0|WWR15|TableShare|pct", "Eye|C0|WWR75|TableShare|pct"],
                          "Status": ["mismatch", "mismatch", "mismatch", "match"]})
    reasons = records.mismatch_reasons(frame, summary)
    assert reasons[0].startswith("expected: the replaced files are in this condition")
    assert "60% retention" in reasons[1] and reasons[2].startswith("not explained") and reasons[3] == ""
    assert records.mismatch_reasons(frame, None)[0].startswith("not explained: no data-correction record")


def test_package_config_discloses_corrections_and_settles_confirmed_items(run_root, tmp_path):
    from paper_analysis.revision import package_records as records

    run, scenes = run_root
    run = Path(shutil.copytree(run, tmp_path / "run"))       # a sample-size mismatch, as after the correction
    r09 = run / "reviewer_r1_evidence" / "R09_manuscript_reconciliation.csv"
    pd.concat([pd.read_csv(r09, encoding="utf-8-sig"),
               pd.DataFrame([{"Key": "Eye|Sample|participants", "ManuscriptValue": 46, "Computed": 47,
                              "Status": "mismatch"},
                             {"Key": "Eye|Sample|trials", "Status": "match"},
                             {"Key": "Eye|Registered|participants", "Status": "match"}])]
              ).to_csv(r09, index=False, encoding="utf-8-sig")
    form = tmp_path / "form.txt"
    form.write_text("Q2.3. S3. 看这个空间的时候，我能把注意力 主要放在球桌区域。（1-7）", encoding="utf-8")
    external = {"ID": "X01", "Item": "Off-map gap bounds", "Reviewer": "R1-6", "Location": "external folder",
                "Boundary": "beyond Stage 1: provisional", "Advances": "a", "Advances_zh": "a", "Basis": "b",
                "Basis_zh": "b", "Risk": "r", "Risk_zh": "r"}
    config = {"data_corrections": str(_correction_record(tmp_path / "fix")),
              "author_confirmations": {"C05-1d": {"source": str(form), "quote": "我能把注意力主要放在球桌区域",
                                                  "evidence": "S3 is positively worded; no reverse coding."}},
              "external_work": [external]}
    path = tmp_path / "package.json"
    path.write_text(__import__("json").dumps(config, ensure_ascii=False), encoding="utf-8")
    out = tmp_path / "pkg"
    teacher_package.export(run, out, scenes=scenes, package_config=records.load_package_config(path))
    checklist = (out / "ACCEPTANCE_CHECKLIST.md").read_text(encoding="utf-8")
    assert "2 of 5 raw eye CSV files were replaced" in checklist and "byte-identical" in checklist
    assert checklist.index("Data corrections") < checklist.index("Part 1")
    assert "X01" in checklist
    corrections = pd.read_excel(out / "Input_Inventory.xlsx", sheet_name="Data_Corrections")
    assert corrections.loc[corrections["Item"].eq("files replaced"), "Value"].astype(int).item() == 2
    assert not corrections["Item"].astype(str).str.contains(r"\bA\b|\bB\b").any()   # no per-file codes
    audit = pd.read_excel(out / "Step01_Absolute_TFD" / "01_Absolute_TFD.xlsx", sheet_name="Reproduction_Audit")
    assert "MismatchReason" in audit
    compliance = pd.read_excel(out / "Command_Compliance.xlsx", sheet_name="Requirements").set_index("ID")
    assert "60% retention" in compliance.loc["C00-A5", "Evidence or reason"]
    assert "no data-correction record" not in " ".join(compliance["Evidence or reason"].astype(str))
    assert compliance.loc["C05-1d", "Status"] == "Completed"
    assert "author confirmation" in compliance.loc["C05-1d", "Evidence or reason"]
    assert "would add no verification" not in compliance.loc["C00-C1", "Evidence or reason"]
    register = pd.read_excel(out / "Additional_Work.xlsx", sheet_name="External_Work")
    assert register["ID"].tolist() == ["X01"] and register["In this package"].eq("no: listed only").all()


def test_confirmation_needs_the_quoted_text(tmp_path):
    from paper_analysis.revision import package_records as records

    form = tmp_path / "form.txt"
    form.write_text("unrelated", encoding="utf-8")
    entry = {"C05-1d": {"source": str(form), "quote": "球桌区域", "evidence": "x"}}
    assert records.confirmation(entry, "C05-1d")[0] == "Needs author input"
    assert records.confirmation({}, "C05-1d") is None
    # An existing file is not proof by itself: an empty or missing quote, or no evidence, is not a confirmation.
    for incomplete in ({"source": str(form)}, {"source": str(form), "quote": " ", "evidence": "x"},
                       {"source": str(form), "quote": "unrelated", "evidence": ""}):
        assert records.confirmation({"C05-1d": incomplete}, "C05-1d")[0] == "Needs author input"
    assert records.confirmation({"C05-1d": {"source": str(form), "quote": "unrelated", "evidence": "x"}},
                                "C05-1d")[0] == "Completed"
    bad = tmp_path / "bad.json"
    bad.write_text('{"external_work": [{"ID": "X"}]}', encoding="utf-8")
    with pytest.raises(StageBlockedError):
        records.load_package_config(bad)


def _external_table(run: Path, folder: Path, shuffle_wwr: bool = False) -> Path:
    """A supplementary table keyed by package codes, as analysis/supplementary_1213 writes it."""
    src = teacher_package.Source(run)
    codes = teacher_package.participant_codes(src)
    status = pd.read_csv(run / "reviewer_r1_evidence" / "R06d_eye_trial_status.csv", encoding="utf-8-sig")
    table = pd.DataFrame({"code": status["Participant"].astype(str).map(teacher_package._numeric_form).map(codes),
                          "GlobalTrialOrder": status["GlobalTrialOrder"], "Complexity": status["Complexity"],
                          "ww": status["WWR"].str[3:].astype(int), "Gap_s": 1.0})
    if shuffle_wwr:
        table["ww"] = table["ww"].map({15: 45, 45: 75, 75: 15})
    folder.mkdir()
    table.to_csv(folder / "B01_gap_by_trial_all684.csv", index=False, encoding="utf-8-sig")
    return folder


def _attach_config(tmp_path: Path, folder: Path, boundary: str = "beyond Stage 1: provisional") -> dict:
    entry = {"ID": "X03", "Item": "Gap bounds", "Reviewer": "R1-6", "Location": "gap_bounds",
             "Boundary": boundary, "Advances": "a", "Advances_zh": "a", "Basis": "b", "Basis_zh": "b",
             "Risk": "r", "Risk_zh": "r", "attach": {"dir": str(folder), "files": ["B01_gap_by_trial_all684.csv"]}}
    path = tmp_path / f"attach_{folder.name}.json"
    path.write_text(__import__("json").dumps({"external_work": [entry]}), encoding="utf-8")
    return path


def test_external_tables_are_attached_only_with_package_codes_and_matching_design(run_root, tmp_path):
    from paper_analysis.revision import package_records as records

    run, scenes = run_root
    good = _external_table(run, tmp_path / "good")
    out = tmp_path / "pkg"
    teacher_package.export(run, out, scenes=scenes,
                           package_config=records.load_package_config(_attach_config(tmp_path, good)))
    assert (out / "External_Work" / "X03" / "B01_gap_by_trial_all684.csv").is_file()
    files = pd.read_excel(out / "Additional_Work.xlsx", sheet_name="External_Files")
    assert files["TrialRowsCheckedAgainstDesign"].item() == 18 * 12
    register = pd.read_excel(out / "Additional_Work.xlsx", sheet_name="External_Work")
    assert register["In this package"].item().startswith("yes: External_Work/X03")
    bad = _external_table(run, tmp_path / "bad", shuffle_wwr=True)
    with pytest.raises(StageBlockedError, match="disagrees with the package design on WWR"):
        teacher_package.export(run, tmp_path / "pkg_bad", scenes=scenes,
                               package_config=records.load_package_config(_attach_config(tmp_path, bad)))
    with pytest.raises(StageBlockedError, match="beyond the supervisor's boundary"):
        records.load_package_config(_attach_config(tmp_path, good, "beyond the supervisor's boundary: internal "
                                                   "exploration, numbers not attached"))
