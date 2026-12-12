from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from paper_analysis.revision import r1_models as stage
from paper_analysis.teacher.eye import classify_fixations, load_scene_masks, scene_area_rows
from paper_analysis.teacher.state import StageBlockedError

REPO = Path(__file__).resolve().parents[1]
CONDITIONS = [("C1", "WWR45"), ("C0", "WWR15"), ("C1", "WWR75"), ("C0", "WWR45"), ("C1", "WWR15"), ("C0", "WWR75")]
ORDERS = ["order1", "order2", "new order2"]
WINDOW_WIDTH = {"WWR15": 10, "WWR45": 30, "WWR75": 50}


def _box(x0, y0, x1, y1):
    return {"points": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]}


def _aoi_files(root: Path, projection: str = "equirectangular") -> pd.DataFrame:
    rows = []
    for complexity, wwr in CONDITIONS:
        width = WINDOW_WIDTH[wwr]
        classes = {"Table": [_box(160, 95, 200, 125)],                      # az -20..20, el -5..-35
                   "Window": [_box(270 - width, 50, 270, 90), _box(90, 50, 90 + width, 90)]}
        if complexity == "C1":
            classes["Equipment"] = [_box(120, 100, 140, 130)]
        document = {"image": {"width": 360, "height": 180}, "aoi_classes": classes}
        path = root / "aoi" / f"{complexity}_{wwr}.json"
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(document), encoding="utf-8")
        rows.append({"AOIImageID": f"{complexity}_{wwr}", "SceneID": f"{complexity}_{wwr}", "WWR": wwr,
                     "Complexity": complexity, "AOIFile": str(path), "ProjectionType": projection,
                     "MappingRole": "formal"})
    return pd.DataFrame(rows)


def _sources(root: Path, participants: int = 18, seed: int = 11, projection: str = "equirectangular",
             settings: dict | None = None) -> Path:
    rng = np.random.default_rng(seed)
    mapping = _aoi_files(root, projection)
    mapping.to_csv(root / "scene_aoi_mapping.csv", index=False)
    scenes = {row["AOIImageID"]: load_scene_masks(row, root) for _, row in mapping.iterrows()}
    areas = {i: {row["AOICategory"]: row for row in scene_area_rows(s)} for i, s in scenes.items()}
    trials, events, aoi_rows, levels, qc, questionnaire = [], [], [], [], [], []
    for index in range(participants):
        person = f"P{index:02d}"
        attention = rng.normal(0, 0.05)
        for scene_number in range(1, 13):
            block = 1 if scene_number <= 6 else 2
            position = scene_number - (block - 1) * 6
            complexity, wwr = CONDITIONS[(position - 1 + index) % 6]
            image = f"{complexity}_{wwr}"
            design = {"Participant": person, "GlobalTrialOrder": scene_number, "WWR": wwr, "Complexity": complexity,
                      "Block": block, "PositionWithinBlock": position, "OrderGroup": ORDERS[index % 3],
                      "Gender": "Male" if (index // 3) % 2 else "Female",
                      "ExperienceGroup": "Low" if index % 2 else "High", "AOIImageID": image}
            trials.append({k: v for k, v in design.items() if k != "AOIImageID"})
            n = 40
            p_table = float(np.clip(0.3 + attention + rng.normal(0, 0.05), 0.05, 0.8))
            p_window = {"WWR15": 0.02, "WWR45": 0.08, "WWR75": 0.14}[wwr]
            kind = rng.choice(["table", "window", "other"], size=n, p=[p_table, p_window, 1 - p_table - p_window])
            x = np.where(kind == "table", rng.uniform(162, 198, n),
                         np.where(kind == "window", 270 - rng.uniform(1, WINDOW_WIDTH[wwr] - 1, n), rng.uniform(0, 359, n)))
            y = np.where(kind == "table", rng.uniform(97, 123, n),
                         np.where(kind == "window", rng.uniform(52, 88, n), rng.uniform(140, 175, n)))
            fixations = pd.DataFrame({"Participant": person, "GlobalTrialOrder": scene_number,
                                      "FixationIndex": np.arange(n), "FixationX": x, "FixationY": y,
                                      "FixationDuration": rng.uniform(150, 450, n)})
            classified = classify_fixations(fixations, scenes[image], complexity=complexity)
            classified["AOIImageID"] = image
            events.append(classified)
            valid_total = classified.loc[classified["ValidSceneHit"], "FixationDuration"].sum()
            tfd = classified.groupby("AOICategory")["FixationDuration"].sum()
            shares = {}
            for category in ("Table", "Window", "Equipment", "Background", "OffStimulus"):
                if category == "Equipment" and complexity == "C0":
                    continue
                value = float(tfd.get(category, 0.0))
                shares[category] = value / valid_total
                aoi_rows.append({"Participant": person, "GlobalTrialOrder": scene_number, "AOICategory": category,
                                 "TFD": value, "AttentionShare": shares[category],
                                 "AOIAreaShare": areas[image].get(category, {}).get("AOIAreaShare", np.nan)})
            ratio = float(rng.uniform(0.45, 1.0))
            table_area = areas[image]["Table"]["AOIAreaShare"]
            window_area = areas[image]["Window"]["AOIAreaShare"]
            log_table = np.log(shares["Table"] / table_area) if shares["Table"] > 0 else np.nan
            log_window = np.log(shares["Window"] / window_area) if shares["Window"] > 0 else np.nan
            levels.append({**design, "IncludedPrimary": ratio >= 0.6, "ValidTrackingRatio": ratio,
                           "EligibleNonTracking": True, "TableShare": shares["Table"],
                           "WindowShare": shares["Window"], "RawCompetition": shares["Table"] - shares["Window"],
                           "LogTableEnrichment": log_table, "LogWindowEnrichment": log_window,
                           "AdjustedCompetition": log_table - log_window,
                           "PositionWithinBlockCentered": position - 3.5})
            qc.append({"Participant": person, "GlobalTrialOrder": scene_number, "ValidTrackingRatio": ratio,
                       "RecordingDuration": 60.0})
            s3 = int(np.clip(round(4 + 8 * (shares["Table"] - 0.3) + rng.normal(0, 0.8)), 1, 7))
            questionnaire.append({**{k: v for k, v in design.items() if k != "AOIImageID"},
                                  **{f"S{i}": int(rng.integers(1, 8)) for i in (1, 2, 4, 5)}, "S3": s3})
    pd.DataFrame(trials).to_csv(root / "trials.csv", index=False)
    eye = root / "teacher" / "02_eye_stage2"
    eye.mkdir(parents=True)
    pd.concat(events).to_excel(eye / "01_fixation_event_level_data.xlsx", index=False)
    pd.DataFrame(qc).to_excel(eye / "02_trial_quality_control.xlsx", index=False)
    pd.DataFrame(aoi_rows).to_excel(eye / "05_trial_AOI_level_data.xlsx", index=False)
    level = pd.DataFrame(levels)
    level.to_excel(eye / "06_trial_level_eye_tracking_data.xlsx", index=False)
    level.to_csv(eye / "eye_stage2_model_input.csv", index=False)
    placeholder = pd.DataFrame([
        {"outcome": "TableShare", "model": "teacher_eye_lmm_CR2_companion", "term": "(Intercept)", "estimate": 0.0,
         "std.error": 0.1, "df": 20.0, "p.value": 0.5, "p.value.BH": 0.6},
        {"outcome": "TableShare", "model": "teacher_eye_lmm_CR2_companion", "term": "ExperienceGroupLow",
         "estimate": 0.01, "std.error": 0.02, "df": 15.0, "p.value": 0.6, "p.value.BH": 0.7}])
    placeholder.to_csv(eye / "12_CR2_robust_results.csv", index=False)
    placeholder.assign(model="Sensitivity_Block1").to_csv(eye / "14_block1_sensitivity_models.csv", index=False)
    placeholder.assign(model="teacher_eye_lmm", outcome="LogTableEnrichment").to_csv(
        eye / "10_familyB_primary_models.csv", index=False)
    qdir = root / "revision" / "questionnaire_manuscript"
    qdir.mkdir(parents=True)
    pd.DataFrame(questionnaire).to_csv(qdir / "Q05_model_input.csv", index=False, encoding="utf-8-sig")
    config = {"trial_order_mapping": str(root / "trials.csv"), "scene_aoi_mapping": str(root / "scene_aoi_mapping.csv"),
              "eye_stage2_dir": str(eye), "questionnaire_manuscript_dir": str(qdir), "rscript": "Rscript",
              "r1_models": {"emmeans_df_method": "asymptotic", **(settings or {})}}
    path = root / "r1_models.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    return path


def test_geometry_matches_construction(tmp_path):
    config = stage.load_config(_sources(tmp_path))
    scenes = stage.load_scenes(config)
    tables = stage.geometry_tables(scenes, stage._settings(config))
    geometry = tables["geometry"].set_index(["AOIImageID", "AOICategory"])
    table = geometry.loc[("C0_WWR15", "Table")]
    assert table["CentroidAzimuth_deg"] == pytest.approx(0.5, abs=1e-6)   # polygon fill includes both edges
    assert table["AzimuthExtent_deg"] == pytest.approx(40)
    assert table["ShareInForwardFieldAtOnset"] == pytest.approx(1.0)
    window = geometry.loc[("C0_WWR75", "Window")]
    # Two side windows at +/-(40..90) deg: symmetric, so the extent covers the rear arc.
    assert window["ShareInForwardFieldAtOnset"] == pytest.approx(15 / 51, abs=0.03)
    assert window["NearestAngleFromForward_deg"] == pytest.approx(40.5, abs=1.5)
    assert window["SphericalWeightedAreaShare"] > window["PixelAreaShare"]   # windows sit near the equator
    assert tables["table_check"]["Status"].item() == "start_orientation_consistent"


def test_visibility_lookup(tmp_path):
    config = stage.load_config(_sources(tmp_path, participants=3))
    scene = stage.load_scenes(config)["C0_WWR15"]["scene"]
    lookup = stage.visibility_lookup(scene, "Window", 110, 90)
    visible, fraction = stage._lookup(lookup, np.array([0.0, 60.0, -60.0, 90.0]), np.array([0.0, 0.0, 0.0, 20.0]))
    # Windows span |az| ~80..90: not in a 110-deg field facing forward, half the window area otherwise.
    assert visible.tolist() == [False, True, True, True]
    assert fraction[1:].tolist() == pytest.approx([0.5, 0.5, 0.5], abs=0.03)


def test_visibility_lookup_wraps_azimuth():
    from types import SimpleNamespace

    window = np.zeros((180, 360), dtype=bool)
    window[85:95, 0:10] = True                       # az -180..-170, straddling the image seam side
    scene = SimpleNamespace(width=360, height=180, masks={"Window": window},
                            valid_scene=np.ones((180, 360), dtype=bool))
    lookup = stage.visibility_lookup(scene, "Window", 110, 90)
    visible, fraction = stage._lookup(lookup, np.array([170.0, 100.0, -120.0]), np.zeros(3))
    assert visible.tolist() == [True, False, True]
    assert fraction[0] == pytest.approx(1.0)


def test_python_tables(tmp_path):
    config = stage.load_config(_sources(tmp_path))
    summary = stage.run(config, tmp_path / "out", REPO, r_required=False)
    out = tmp_path / "out"
    assert summary["sealed_area_basis"] == "spherical"
    assert summary["window_in_view_method"] == "gaze_centred_proxy"
    s3 = pd.read_csv(out / "R08_input_S3_eye_trials.csv", encoding="utf-8-sig")
    assert s3.groupby("Participant")["TableShare_within10"].sum().abs().max() < 1e-9
    rmcorr = pd.read_csv(out / "R08d_S3_gaze_repeated_measures_correlation.csv", encoding="utf-8-sig")
    assert rmcorr.set_index("Predictor").loc["TableShare", "RepeatedMeasuresCorrelation"] > 0.2
    view = pd.read_csv(out / "R14b_window_in_view_trial_level.csv", encoding="utf-8-sig")
    assert (view["WindowInView_s"] >= view["WindowTFD_s"] - 1e-9).all()      # a fixated window is in view
    assert view["WindowSelectionGivenInView"].dropna().between(0, 1 + 1e-9).all()
    scan = pd.read_csv(out / "R14a_raw_head_orientation_column_scan.csv", encoding="utf-8-sig")
    assert scan["Status"].item() == "trial_mapping_has_no_CSVFile_column"
    area = pd.read_csv(out / "R13_input_enrichment_by_area_basis.csv", encoding="utf-8-sig")
    shift = (area["LogWindowEnrichment__pixel"] - area["LogWindowEnrichment__spherical"]).dropna()
    assert (shift > 0).all()            # pixel share is smaller for equatorial windows -> higher enrichment
    experience = pd.read_csv(out / "R15a_ExperienceGroup_Q1_4_terms_across_modalities.csv", encoding="utf-8-sig")
    assert experience["Term"].tolist() == ["ExperienceGroupLow"]
    assert experience["GroupingVariable"].str.contains("Q1.4").all()
    assert experience["CI_low"].item() < 0.01 < experience["CI_high"].item()
    consistency = pd.read_csv(out / "R15c_ExperienceGroup_Q1_4_cross_modality_consistency.csv", encoding="utf-8-sig")
    assert consistency["Status"].eq("consistent").all()
    overlap = pd.read_csv(out / "R15d_cross_modality_overlap.csv")
    combined = overlap.loc[overlap["Samples"].eq("eye_primary + questionnaire")].iloc[0]
    assert combined["MatchedTrials"] == len(s3)
    assert combined["ParticipantsWithMatchedTrials"] == s3["Participant"].nunique()
    # Supervisor Commands 02/04/05: pixel audit, vertex table, first-round data, full matched table.
    pixels = pd.read_csv(out / "R11c_AOI_pixel_and_overlap_audit.csv", encoding="utf-8-sig")
    window = pixels.loc[pixels["AOICategory"].eq("Window")]
    assert (window["WithinCategoryOverlapPixels"] == 0).all() and (window["Polygons"] == 2).all()
    assert (window["UnionPixels_polygons"] == window["MaskPixels_used"]).all()
    assert pixels.loc[pixels["AOICategory"].eq("Equipment") & pixels["AOIImageID"].str.startswith("C0"),
                      "Status"].eq("structurally absent").all()
    vertices = pd.read_csv(out / "R11d_AOI_polygon_vertices.csv", encoding="utf-8-sig")
    assert not vertices["OutOfBounds"].any() and vertices.groupby(
        ["AOIImageID", "AOICategory", "PolygonID"])["VertexOrder"].min().eq(1).all()
    first = pd.read_csv(out / "R10_input_first_round_trials.csv", encoding="utf-8-sig")
    assert set(first["Block"]) == {1}
    full = pd.read_csv(out / "R08m_matched_trials_all_fields.csv", encoding="utf-8-sig")
    assert len(full) >= len(s3) and {"S1", "S5", "LogWindowEnrichment", "Table_s", "ValidTrackingRatio"} <= set(full)


def test_experience_group_conflict_between_modalities_blocks(tmp_path):
    config = stage.load_config(_sources(tmp_path, participants=6))
    path = Path(config["questionnaire_manuscript_dir"]) / "Q05_model_input.csv"
    frame = pd.read_csv(path, encoding="utf-8-sig")
    frame.loc[frame["Participant"].eq("P00"), "ExperienceGroup"] = "Low"   # P00 is High in the eye data
    frame.to_csv(path, index=False, encoding="utf-8-sig")
    with pytest.raises(StageBlockedError, match="same Q1.4 grouping"):
        stage.run(config, tmp_path / "out", REPO, r_required=False)


def test_head_orientation_path(tmp_path):
    config_path = _sources(tmp_path, participants=3)
    trials = pd.read_csv(tmp_path / "trials.csv")
    raw = tmp_path / "raw"
    raw.mkdir()
    files = []
    for row in trials.itertuples():
        path = raw / f"{row.Participant}_{row.GlobalTrialOrder}.csv"
        stamp = np.arange(0, 60000, 100)
        yaw = np.where(stamp < 30000, 0.0, 90.0)        # forward for 30 s, then facing the right window
        pd.DataFrame({"Recording Time Stamp[ms]": stamp, "HeadYaw[deg]": yaw, "HeadPitch[deg]": 0.0}).to_csv(path, index=False)
        files.append(str(path))
    trials.assign(CSVFile=files).to_csv(tmp_path / "trials.csv", index=False)
    config = json.loads(config_path.read_text())
    config["r1_models"]["head_orientation"] = {"yaw_column": "HeadYaw[deg]", "pitch_column": "HeadPitch[deg]"}
    config_path.write_text(json.dumps(config))
    summary = stage.run(stage.load_config(config_path), tmp_path / "out", REPO, r_required=False)
    assert summary["window_in_view_method"] == "head_orientation"
    view = pd.read_csv(tmp_path / "out" / "R14b_window_in_view_trial_level.csv", encoding="utf-8-sig")
    # WWR75 windows reach 40.5 deg, inside the forward field; narrower windows only once turned.
    wide = view["WWR"].eq("WWR75")
    assert view.loc[wide, "WindowInView_s"].between(59.8, 60.0).all()
    assert view.loc[~wide, "WindowInView_s"].between(29.8, 30.0).all()
    scan = pd.read_csv(tmp_path / "out" / "R14a_raw_head_orientation_column_scan.csv", encoding="utf-8-sig")
    assert set(scan["Column"]) == {"HeadYaw[deg]", "HeadPitch[deg]"}


def _r_ready() -> bool:
    if not shutil.which("Rscript"):
        return False
    probe = subprocess.run(["Rscript", "-e", "q(status=!all(sapply(c('lme4','emmeans','clubSandwich',"
                                             "'broom.mixed','glmmTMB'),requireNamespace,quietly=TRUE)))"],
                           capture_output=True)
    return probe.returncode == 0


@pytest.mark.skipif(not _r_ready(), reason="R analysis packages are not installed")
def test_r_models_require_reproduced_refits(tmp_path, contract_r):
    config = stage.load_config(_sources(tmp_path))
    with pytest.raises(StageBlockedError, match="do not reproduce"):
        stage.run(config, tmp_path / "first", REPO, r_required=True)
    first = tmp_path / "first"
    assert (first / "WITHHELD_R10a_first_round_vs_full_contrasts.csv").is_file()
    assert not (first / "R10a_first_round_vs_full_contrasts.csv").exists()

    eye = Path(config["eye_stage2_dir"])
    fixed = pd.read_csv(first / "R10b_first_round_vs_full_fixed_effects.csv")
    full = fixed.loc[fixed["model"].eq("eye_full")].copy()
    full["model"] = np.where(full["outcome"].isin(["TableShare", "WindowShare"]),
                             "teacher_eye_lmm_CR2_companion", "teacher_eye_lmm")
    full.assign(**{"df": 20.0, "p.value.BH": 0.5}).to_csv(eye / "12_CR2_robust_results.csv", index=False)
    fixed.loc[fixed["model"].eq("eye_first_round")].assign(model="Sensitivity_Block1").to_csv(
        eye / "14_block1_sensitivity_models.csv", index=False)
    enrichment = pd.read_csv(first / "R13a_enrichment_fixed_effects_by_area_basis.csv")
    enrichment.loc[enrichment["area_basis"].eq("spherical")].assign(model="teacher_eye_lmm").to_csv(
        eye / "10_familyB_primary_models.csv", index=False)

    summary = stage.run(config, tmp_path / "second", REPO, r_required=True)
    out = tmp_path / "second"
    assert summary["refit_status"] == "reproduced"
    contrasts = pd.read_csv(out / "R10a_first_round_vs_full_contrasts.csv")
    assert set(contrasts["sample"]) == {"full", "first_round"}
    assert set(contrasts["modality"]) == {"eye", "questionnaire"}
    assert contrasts[["ci_low", "ci_high"]].notna().all().all()
    within = pd.read_csv(out / "R08b_S3_gaze_within_between_CR2.csv")
    slope = within.loc[within["model"].eq("S3_TableShare_random_intercept")
                       & within["term"].eq("TableShare_within10"), "estimate"].item()
    assert slope > 0
    posthoc = pd.read_csv(out / "R13b_enrichment_WWR_posthoc_by_area_basis.csv")
    assert set(posthoc["area_basis"]) == {"pixel", "spherical"}
    tracking = pd.read_csv(out / "R06e_tracking_failure_tests.csv")
    assert set(tracking["outcome"]) == {"included", "valid_ratio"}
    seconds = pd.read_csv(out / "R01e_seconds_WWR_within_equipment.csv")
    assert len(seconds) == 18
    assert seconds["p_holm_18"].between(0, 1).all()
    assert len(pd.read_csv(out / "R10e_eye_round_interactions_CR2.csv")) == 9
    assert len(pd.read_csv(out / "R08e_S3_ordinal_sensitivity.csv")) == 2
    effects = pd.read_csv(out / "R10h_table2_effects_full_vs_first_round.csv")
    lmm = effects.loc[effects["Layer"].eq("LMM") & effects["Status"].eq("estimated")]
    assert lmm["FitStatus"].eq("fit").all()
    full_cr2 = lmm.loc[lmm["Sample"].eq("full")]
    assert full_cr2["SealedAdjustedP"].notna().all()          # sealed p.value.BH carried over, not recomputed
    assert full_cr2["SealedAdjustedPSource"].str.contains("p.value.BH").all()
    # Supplementary first-round ordered-beta: withheld without a sealed Family A table to verify it ...
    beta_first = effects.loc[effects["Layer"].eq("ordered-beta") & effects["Sample"].eq("first_round")]
    assert len(beta_first) == 6 and beta_first["Status"].str.startswith("withheld").all()
    refit = pd.read_csv(out / "R10i_ordered_beta_full_vs_first_round.csv")
    assert set(refit["model"]) == {"eye_full", "eye_first_round"}
    # ... used once the full-sample fit reproduces the sealed table, withheld again if it does not.
    sealed = refit.loc[refit["model"].eq("eye_full")].assign(model="teacher_eye_ordered_beta_mixed")
    used, status = stage.ordered_beta_refit(out, sealed, 1e-6)
    assert used is not None and status.startswith("estimated (supplementary")
    rows = stage.table2_effects(pd.read_csv(out / "R10b_first_round_vs_full_fixed_effects.csv"),
                                pd.read_csv(out / "R10g_first_round_vs_full_CR2.csv"),
                                pd.read_csv(out / "R10c_first_round_vs_full_diagnostics.csv"), sealed,
                                beta_refit=used, beta_status=status)
    first_beta = rows.loc[rows["Layer"].eq("ordered-beta") & rows["Sample"].eq("first_round")]
    assert first_beta["Status"].str.startswith("estimated (supplementary").all()
    assert first_beta[["Estimate", "CI_low", "CI_high"]].notna().all().all()
    shifted = sealed.assign(estimate=sealed["estimate"] + 0.5)
    assert stage.ordered_beta_refit(out, shifted, 1e-6)[0] is None


def test_unknown_projection_is_reported_not_crashed(tmp_path):
    config = stage.load_config(_sources(tmp_path, participants=6, projection="unknown"))
    summary = stage.run(config, tmp_path / "out", REPO, r_required=False)
    out = tmp_path / "out"
    assert summary["sealed_area_basis"] == "pixel"          # stage 1 used pixel shares for unknown projections
    assert summary["window_in_view_method"] == "not_computed"
    view = pd.read_csv(out / "R14b_window_in_view_trial_level.csv", encoding="utf-8-sig")
    assert view["Status"].str.startswith("not_computed").all()
    area = pd.read_csv(out / "R13_input_enrichment_by_area_basis.csv", encoding="utf-8-sig")
    assert not [c for c in area.columns if c.endswith("__spherical")]
    qa = pd.read_csv(out / "R13_area_basis_QA.csv", encoding="utf-8-sig")
    assert qa["Status"].dropna().str.startswith("not_computed").any()
    geometry = pd.read_csv(out / "R11_R12_AOI_area_and_azimuth_by_image.csv", encoding="utf-8-sig")
    assert geometry["GeometryStatus"].str.startswith("not_computed").sum() == len(geometry) - 3   # 3 empty C0 Equipment masks


def test_projection_override_requires_a_2_to_1_canvas(tmp_path):
    config = stage.load_config(_sources(tmp_path, participants=6, projection="unknown",
                                        settings={"projection_override": "equirectangular"}))
    summary = stage.run(config, tmp_path / "out", REPO, r_required=False)
    assert summary["sealed_area_basis"] == "pixel"
    assert summary["window_in_view_method"] == "gaze_centred_proxy"
    assert "config_override" in summary["geometry_projection"]
    out = tmp_path / "out"
    area = pd.read_csv(out / "R13_input_enrichment_by_area_basis.csv", encoding="utf-8-sig")
    assert area["LogWindowEnrichment__spherical"].notna().any()
    geometry = pd.read_csv(out / "R11_R12_AOI_area_and_azimuth_by_image.csv", encoding="utf-8-sig")
    table = geometry.set_index(["AOIImageID", "AOICategory"]).loc[("C0_WWR15", "Table")]
    assert table["CentroidAzimuth_deg"] == pytest.approx(0.5, abs=1e-6)
    assert table["SealedAOIAreaShare"] == pytest.approx(table["PixelAreaShare"])

    document = json.loads((tmp_path / "aoi" / "C0_WWR15.json").read_text(encoding="utf-8"))
    document["image"]["height"] = 200                       # 360 x 200 is not an equirectangular canvas
    (tmp_path / "aoi" / "C0_WWR15.json").write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(StageBlockedError, match="not 2:1"):
        stage.load_scenes(config)


def test_table2_effects_keep_layers_separate_and_name_missing_terms():
    from paper_analysis.revision.r1_models import _term_levels, table2_effects

    assert _term_levels("WWRWWR75:ExperienceGroupLow") == frozenset({"WWR75", "Low"})
    assert _term_levels("WWRWWR45:ComplexityC1") == _term_levels("ComplexityC1:WWRWWR45")
    fixed = pd.DataFrame([
        {"outcome": "TableShare", "model": m, "term": "ComplexityC1", "estimate": e, "std.error": 0.1,
         "conf.low": e - 0.2, "conf.high": e + 0.2, "p.value": 0.01}
        for m, e in (("eye_full", -0.10), ("eye_first_round", -0.08))])
    cr2 = fixed.drop(columns=["conf.low", "conf.high"]).assign(df=20.0, ci_low=-0.3, ci_high=0.1)
    diagnostics = pd.DataFrame([{"outcome": "TableShare", "model": "eye_full", "n": 434, "participants": 46},
                                {"outcome": "TableShare", "model": "eye_first_round", "n": 220, "participants": 46}])
    beta = pd.DataFrame([{"outcome": "TableShare", "model": "teacher_eye_ordered_beta_mixed", "term": "ComplexityC1",
                          "estimate": -0.5, "std.error.likelihood": 0.2, "conf.low": -0.9, "conf.high": -0.1,
                          "p.value.likelihood": 0.01}])
    effects = [("TableShare", ("C1",)), ("TableShare", ("WWR75", "Low"))]
    out = table2_effects(fixed, cr2, diagnostics, beta, effects)
    c1 = out.loc[out["Effect"].eq("C1")]
    assert set(zip(c1["Layer"], c1["Inference"], c1["Sample"])) == {
        ("ordered-beta", "likelihood Wald CI", "full"), ("ordered-beta", "likelihood Wald CI", "first_round"),
        ("LMM", "model-based Wald CI", "full"), ("LMM", "model-based Wald CI", "first_round"),
        ("LMM", "CR2, Satterthwaite df", "full"), ("LMM", "CR2, Satterthwaite df", "first_round")}
    beta_full = c1.loc[c1["Layer"].eq("ordered-beta") & c1["Sample"].eq("full")].iloc[0]
    assert beta_full["Estimate"] == -0.5 and beta_full["Scale"] == "logit (mean)"
    assert c1.loc[c1["Layer"].eq("ordered-beta") & c1["Sample"].eq("first_round"), "Status"].item().startswith("not_fitted")
    first = c1.loc[c1["Inference"].eq("CR2, Satterthwaite df") & c1["Sample"].eq("first_round")].iloc[0]
    assert first["Trials"] == 220 and first["df"] == 20.0
    assert set(out.loc[out["Effect"].eq("WWR75 x Low"), "Status"]) == {"term_not_found", "not_fitted: the conducted first-round analysis is LMM only"}
    assert set(table2_effects(fixed, cr2, diagnostics, None, effects[:1]).query("Layer == 'ordered-beta' and Sample == 'full'")["Status"]) == {"sealed_ordered_beta_table_missing"}
