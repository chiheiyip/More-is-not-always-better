"""Reviewer 1, batch 2: within-person, area-basis, viewing-geometry and sensitivity evidence.

Reads sealed outputs (eye stage 2, the EEG denominator-sensitivity run, the
batch 0 questionnaire stage) and the AOI definitions; writes a new directory.

R06e-h  eye-data loss by condition and round (tracking-failure bias)
R08     S3 on person-mean-centred Table / Window Share (within vs between person)
R10     principal contrasts, full sample vs first round only (eye + S1-S5)
R11     AOI area per image: pixel share, cos-latitude spherical share, solid angle
R12     AOI azimuth / elevation relative to the forward direction at onset
R13     family B enrichment models under both area bases
R14     window-in-view time: head orientation if configured, else gaze-centred proxy
R15     ExperienceGroup (Q1.4) terms across modalities, sample balance and cross-modality consistency

Grouping variable: every model uses ExperienceGroup, the repository Q1.4 rule (table-tennis
participation frequency; never/rarely + occasionally = Low, sometimes + often = High). The
manuscript calls this the "exercise-frequency group" (Section 2.2, Table A.1). It is NOT the
Q1.5 item that the README calls exercise frequency; Q1.5 enters no model and is not read here.

Azimuth convention: the panorama's horizontal centre is the participant's
forward direction at scene onset (0 deg); positive azimuth is to the right
(increasing image x); elevation is positive upwards.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from paper_analysis.teacher.state import (
    StageBlockedError,
    file_sha256,
    stage_fingerprint,
    write_input_hashes,
    write_run_manifest,
)
from paper_analysis.utils.io import is_truthy, read_table

from .validation import PASSING, compare_coefficients, require_reproduction
from .r1_evidence import _canonical, _condition_mean_table, fixation_seconds, retention, valid_tracking_duration

STAGE = "reviewer-r1-models"
R_SCRIPT = Path("analysis/r/revision_r1_models.R")
PATH_KEYS = {"revision_r_library", "outputs_root", "trial_order_mapping", "scene_aoi_mapping", "eye_stage2_dir",
             "eeg_denominator_dir", "eeg_analysis_contract", "questionnaire_manuscript_dir"}
KEYS = ["Participant", "GlobalTrialOrder"]
HEAD_PATTERN = re.compile(r"head|yaw|pitch|roll|rotation|orientation|camera|hmd|quaternion|euler", re.I)
DEFAULTS = {"fov_deg": {"horizontal": 110.0, "vertical": 90.0}, "table_azimuth_tolerance_deg": 5.0,
            "refit_tolerance": 1e-6, "reml": True, "emmeans_df_method": "kenward-roger",
            "head_orientation": None, "projection_override": None}
UNSPECIFIED_PROJECTIONS = {"", "unknown", "nan", "none"}


def load_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path).resolve()
    config = json.loads(config_path.read_text(encoding="utf-8-sig"))
    for key in PATH_KEYS:
        value = config.get(key)
        if isinstance(value, str) and value.strip():
            candidate = Path(value)
            config[key] = str(candidate if candidate.is_absolute() else (config_path.parent / candidate).resolve())
    rscript = config.get("rscript")
    if isinstance(rscript, str) and rscript and not Path(rscript).is_absolute() \
            and (config_path.parent / rscript).exists():
        config["rscript"] = str((config_path.parent / rscript).resolve())
    config["_config_path"] = str(config_path)
    return config


def _settings(config: dict[str, Any]) -> dict[str, Any]:
    settings = {**DEFAULTS, **config.get("r1_models", {})}
    settings["fov_deg"] = {**DEFAULTS["fov_deg"], **(settings.get("fov_deg") or {})}
    return settings


def _files(config: dict[str, Any]) -> dict[str, Path]:
    eye = Path(config.get("eye_stage2_dir", ""))
    files = {
        "trial_order_mapping": Path(config.get("trial_order_mapping", "")),
        "scene_aoi_mapping": Path(config.get("scene_aoi_mapping", "")),
        "events": eye / "01_fixation_event_level_data.xlsx",
        "qc": eye / "02_trial_quality_control.xlsx",
        "exclusions": eye / "03_exclusion_log.xlsx",
        "trial_aoi": eye / "05_trial_AOI_level_data.xlsx",
        "trial_level": eye / "06_trial_level_eye_tracking_data.xlsx",
        "model_input": eye / "eye_stage2_model_input.csv",
        "family_a": eye / "09_familyA_primary_models.csv",
        "family_b": eye / "10_familyB_primary_models.csv",
        "cr2": eye / "12_CR2_robust_results.csv",
        "block1": eye / "14_block1_sensitivity_models.csv",
    }
    if config.get("questionnaire_manuscript_dir"):
        q = Path(config["questionnaire_manuscript_dir"])
        files.update({"q_input": q / "Q05_model_input.csv", "q_fixed": q / "Q05b_fixed_effects.csv",
                       "q_omnibus": q / "Q05c_omnibus_tests.csv", "q_posthoc": q / "Q07a_wwr_by_experience_posthoc.csv"})
    if config.get("eeg_denominator_dir"):
        from .eeg_layout import resolve_eeg_layout

        eeg = resolve_eeg_layout(config["eeg_denominator_dir"], config.get("eeg_analysis_contract"))["files"]
        files.update({"eeg_factors": eeg["family_factors"], "eeg_trim0": eeg["trim_0"]})
    return files


OPTIONAL = {"exclusions", "family_a", "q_fixed", "q_omnibus", "q_posthoc", "eeg_factors", "eeg_trim0"}


def preflight(config: dict[str, Any], *, pending_questionnaire: bool = False) -> dict[str, Any]:
    files = _files(config)
    optional = OPTIONAL | ({"q_input"} if pending_questionnaire else set())
    missing = [f"{name}: {path}" for name, path in files.items() if name not in optional and not path.is_file()]
    if "q_input" not in files:
        missing.append("questionnaire_manuscript_dir: not configured (batch 0 output with Q05_model_input.csv)")
    if missing:
        raise StageBlockedError("Missing reviewer-R1 batch 2 inputs:\n" + "\n".join(missing))
    return {name: str(path) for name, path in files.items()}


def _write(frame: pd.DataFrame, path: Path) -> Path:
    frame.to_csv(path, index=False, encoding="utf-8-sig")
    return path


# --------------------------------------------------------------------------- geometry
def pixel_angles(width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    azimuth = (np.arange(width) + 0.5) / width * 360.0 - 180.0
    elevation = 90.0 - (np.arange(height) + 0.5) / height * 180.0
    return azimuth, elevation


def _covering_arc(azimuths: np.ndarray) -> tuple[float, float, float]:
    """Smallest arc containing every occupied azimuth: (start, end, extent) in degrees."""
    if azimuths.size == 0:
        return np.nan, np.nan, np.nan
    values = np.sort(np.mod(azimuths + 180.0, 360.0) - 180.0)
    gaps = np.diff(np.concatenate([values, values[:1] + 360.0]))
    largest = int(np.argmax(gaps))
    start = values[(largest + 1) % len(values)]
    end = values[largest]
    extent = 360.0 - gaps[largest]
    return float(start), float(end), float(extent)


def _scene_masks(scene) -> dict[str, np.ndarray]:
    union = np.zeros_like(scene.valid_scene)
    for mask in scene.masks.values():
        union |= mask
    return {**{k: v & scene.valid_scene for k, v in scene.masks.items()},
            "Background": scene.valid_scene & ~union}


def aoi_geometry(scene, fov_h: float, fov_v: float, *, projection: str | None = None,
                 projection_source: str = "mapping") -> list[dict[str, Any]]:
    """R11/R12 rows for one AOI image.

    Pixel and spherical shares are computed here; the sealed `AOIAreaShare` (from the
    image's mapped ProjectionType, as stage 1 used it) is kept alongside for the basis check.
    `projection` is the projection used for geometry (the mapped one unless overridden)."""
    from paper_analysis.teacher.eye import scene_area_rows

    areas = {row["AOICategory"]: row for row in scene_area_rows(scene)}
    projection = projection or scene.projection_type
    equirectangular = projection == "equirectangular"
    azimuth, elevation = pixel_angles(scene.width, scene.height)
    pixel_sr = np.cos(np.deg2rad(elevation))[:, None] * (2 * np.pi / scene.width) * (np.pi / scene.height)
    forward = (np.abs(elevation) <= fov_v / 2)[:, None] & (np.abs(azimuth) <= fov_h / 2)[None, :]
    cos_distance = np.cos(np.deg2rad(elevation))[:, None] * np.cos(np.deg2rad(azimuth))[None, :]
    valid_pixels = int(scene.valid_scene.sum())
    valid_sr = float((pixel_sr * scene.valid_scene).sum())
    rows = []
    for name, mask in _scene_masks(scene).items():
        row = {"AOIImageID": scene.image_id, "AOICategory": name,
               "MappedProjectionType": scene.projection_type or "unknown",
               "GeometryProjection": projection or "unknown", "ProjectionSource": projection_source,
               "PixelArea": int(mask.sum()), "PixelAreaShare": mask.sum() / valid_pixels,
               "SphericalWeightedAreaShare": (float((pixel_sr * mask).sum()) / valid_sr) if equirectangular else np.nan,
               "SealedAOIAreaShare": areas[name]["AOIAreaShare"], "SealedAreaBasis": areas[name]["AreaBasis"]}
        if not equirectangular or not mask.any():
            row["GeometryStatus"] = "empty_mask" if not mask.any() else f"not_computed_projection_{projection or 'unknown'}"
            rows.append(row)
            continue
        weights = pixel_sr * mask
        column_weight = weights.sum(axis=0)
        mean_az = np.degrees(np.arctan2((column_weight * np.sin(np.deg2rad(azimuth))).sum(),
                                        (column_weight * np.cos(np.deg2rad(azimuth))).sum()))
        row_weight = weights.sum(axis=1)
        start, end, extent = _covering_arc(azimuth[column_weight > 0])
        occupied_rows = elevation[row_weight > 0]
        solid_angle = float(weights.sum())
        row.update({
            "GeometryStatus": "ok",
            "SolidAngle_sr": solid_angle,
            "PercentOfFullSphere": 100 * solid_angle / (4 * np.pi),
            "CentroidAzimuth_deg": float(mean_az),
            "CentroidElevation_deg": float((row_weight * elevation).sum() / row_weight.sum()),
            "AzimuthStart_deg": start, "AzimuthEnd_deg": end, "AzimuthExtent_deg": extent,
            "ElevationMin_deg": float(occupied_rows.min()), "ElevationMax_deg": float(occupied_rows.max()),
            "ShareInForwardFieldAtOnset": float((weights * forward).sum() / solid_angle),
            "NearestAngleFromForward_deg": float(np.degrees(np.arccos(np.clip(cos_distance[mask].max(), -1, 1)))),
        })
        rows.append(row)
    return rows


def visibility_lookup(scene, aoi: str, fov_h: float, fov_v: float) -> dict[str, np.ndarray]:
    """1-degree grid: is any part of `aoi` inside an az/el window centred on each direction,
    and what fraction of its solid angle is inside."""
    azimuth, elevation = pixel_angles(scene.width, scene.height)
    mask = scene.masks.get(aoi, np.zeros_like(scene.valid_scene)) & scene.valid_scene
    pixel_sr = np.cos(np.deg2rad(elevation))[:, None] * (2 * np.pi / scene.width) * (np.pi / scene.height)
    az_bin = np.clip(np.floor(azimuth + 180.0).astype(int), 0, 359)
    el_bin = np.clip(np.floor(90.0 - elevation).astype(int), 0, 179)
    grid = np.zeros((180, 360))
    rows, cols = np.nonzero(mask)
    np.add.at(grid, (el_bin[rows], az_bin[cols]), pixel_sr[rows, 0])
    total = grid.sum()
    half_h, half_v = int(round(fov_h / 2)), int(round(fov_v / 2))
    padded = np.concatenate([grid[:, -half_h:], grid, grid[:, :half_h]], axis=1) if half_h else grid
    cumulative = np.zeros((181, padded.shape[1] + 1))
    cumulative[1:, 1:] = padded.cumsum(axis=0).cumsum(axis=1)
    inside = np.zeros_like(grid)
    for e in range(180):
        top, bottom = max(0, e - half_v), min(180, e + half_v + 1)
        left = np.arange(360)
        right = left + 2 * half_h + 1
        inside[e] = (cumulative[bottom, right] - cumulative[top, right]
                     - cumulative[bottom, left] + cumulative[top, left])
    fraction = inside / total if total > 0 else np.zeros_like(inside)
    return {"any": fraction > 1e-12, "fraction": fraction, "total_sr": np.array(total)}


def _lookup(table: dict[str, np.ndarray], az: np.ndarray, el: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a = np.clip(np.floor(np.mod(az + 180.0, 360.0)).astype(int), 0, 359)
    e = np.clip(np.floor(90.0 - el).astype(int), 0, 179)
    return table["any"][e, a], table["fraction"][e, a]


def geometry_projection(scene, override: str | None) -> tuple[str, str]:
    """Projection used for viewing geometry and its source.

    A mapped ProjectionType is always used as given. Only images whose ProjectionType is
    unspecified may take the configured override, and only if the canvas is 2:1 (an
    equirectangular 360 x 180 degree panorama); otherwise the stage stops."""
    mapped = str(scene.projection_type or "").strip().lower()
    if mapped not in UNSPECIFIED_PROJECTIONS or not override:
        return mapped or "unknown", "mapping"
    if str(override).strip().lower() != "equirectangular":
        raise StageBlockedError(f"Unsupported projection_override {override!r}; only 'equirectangular' is allowed")
    if abs(scene.width - 2 * scene.height) > 1:
        raise StageBlockedError(f"projection_override=equirectangular, but AOI image {scene.image_id} is "
                                f"{scene.width} x {scene.height} px, not 2:1")
    return "equirectangular", "config_override (ProjectionType unspecified; 2:1 canvas verified)"


def load_scenes(config: dict[str, Any], image_ids: set[str] | None = None) -> dict[str, dict[str, Any]]:
    from paper_analysis.teacher.eye import load_scene_masks

    mapping_path = Path(config["scene_aoi_mapping"])
    mapping = read_table(mapping_path)
    if "MappingRole" in mapping:
        mapping = mapping.loc[mapping["MappingRole"].fillna("formal").astype(str).str.strip().str.lower().eq("formal")]
    override = _settings(config).get("projection_override")
    scenes = {}
    for _, row in mapping.drop_duplicates("AOIImageID").iterrows():
        image_id = str(row["AOIImageID"])
        if image_ids is not None and image_id not in image_ids:
            continue
        scene = load_scene_masks(row, mapping_path.parent)
        projection, source = geometry_projection(scene, override)
        scenes[image_id] = {"scene": scene, "mapping": row, "projection": projection, "projection_source": source}
    if not scenes or (image_ids and image_ids - scenes.keys()):
        raise StageBlockedError("Missing formal scene mapping for one or more eye trials")
    return scenes


def geometry_tables(scenes: dict[str, dict[str, Any]], settings: dict[str, Any]) -> dict[str, pd.DataFrame]:
    fov = settings["fov_deg"]
    rows = []
    for entry in scenes.values():
        for row in aoi_geometry(entry["scene"], fov["horizontal"], fov["vertical"],
                                projection=entry["projection"], projection_source=entry["projection_source"]):
            for field in ("SceneID", "WWR", "Complexity"):
                row[field] = entry["mapping"].get(field)
            rows.append(row)
    table = pd.DataFrame(rows)
    table["WWR"] = table["WWR"].astype(str)
    tables = table.loc[table["AOICategory"].eq("Table") & table.get("GeometryStatus", "").eq("ok")]
    tolerance = float(settings["table_azimuth_tolerance_deg"])
    if len(tables):
        reference = np.degrees(np.angle(np.exp(1j * np.deg2rad(tables["CentroidAzimuth_deg"])).mean()))
        deviation = np.mod(tables["CentroidAzimuth_deg"] - reference + 180.0, 360.0) - 180.0
        check = pd.DataFrame([{
            "Images": len(tables), "CircularMeanTableAzimuth_deg": reference,
            "MaxAbsDeviation_deg": float(np.abs(deviation).max()),
            "CentroidElevationRange_deg": float(np.ptp(tables["CentroidElevation_deg"])),
            "Tolerance_deg": tolerance,
            "Status": ("start_orientation_consistent" if np.abs(deviation).max() <= tolerance
                       else "table_position_differs_between_images"),
        }])
    else:
        check = pd.DataFrame([{"Images": 0, "Status": "not_computed_no_equirectangular_geometry"}])
    return {"geometry": table, "table_check": check}


# --------------------------------------------------------------------------- R08 / R13 inputs
def within_s3_input(trial_level: pd.DataFrame, questionnaire: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    eye = trial_level.loc[trial_level["IncludedPrimary"].map(is_truthy), KEYS + ["WWR", "Complexity", "TableShare",
                                                                               "WindowShare"]]
    design = [c for c in ("WWR", "Complexity", "ExperienceGroup", "Gender", "Block", "PositionWithinBlock",
                          "OrderGroup") if c in questionnaire]
    merged = questionnaire[KEYS + design + ["S3"]].merge(eye, on=KEYS, how="inner", validate="one_to_one",
                                                         suffixes=("", "_eye"))
    conflicts = int((merged["WWR"].ne(merged["WWR_eye"]) | merged["Complexity"].ne(merged["Complexity_eye"])).sum())
    if conflicts:
        raise StageBlockedError(f"{conflicts} trials have different WWR/Complexity in questionnaire and eye data")
    merged = merged.drop(columns=["WWR_eye", "Complexity_eye"])
    merged = merged.loc[np.isfinite(pd.to_numeric(merged["S3"], errors="coerce"))].copy()
    for share in ("TableShare", "WindowShare"):
        person = merged.groupby("Participant")[share].transform("mean")
        cell = merged.groupby(["Participant", "WWR", "Complexity"])[share].transform("mean")
        grand = merged.groupby("Participant")[share].mean().mean()
        merged[f"{share}_within10"] = (merged[share] - person) / 0.1
        merged[f"{share}_between10"] = (person - grand) / 0.1
        merged[f"{share}_withincond10"] = (merged[share] - cell) / 0.1
    merged["PositionWithinBlockCentered"] = pd.to_numeric(merged["PositionWithinBlock"]) - 3.5
    summary = []
    for share in ("TableShare", "WindowShare"):
        s3_within = merged["S3"] - merged.groupby("Participant")["S3"].transform("mean")
        x = merged[f"{share}_within10"]
        participants = merged["Participant"].nunique()
        r = float(np.corrcoef(s3_within, x)[0, 1]) if x.std() > 0 and s3_within.std() > 0 else np.nan
        dof = len(merged) - participants - 1
        from scipy.stats import t
        tstat = r * np.sqrt(dof / (1 - r ** 2)) if np.isfinite(r) and abs(r) < 1 else np.nan
        both_rounds = merged.groupby(["Participant", "WWR", "Complexity"])["S3"].transform("size").eq(2)
        summary.append({"Predictor": share, "Participants": participants, "Trials": len(merged),
                        "TrialsInConditionsSeenInBothRounds": int(both_rounds.sum()),
                        "RepeatedMeasuresCorrelation": r, "df": dof,
                        "p": float(2 * t.sf(abs(tstat), dof)) if np.isfinite(tstat) else np.nan,
                        "Note": "S3 and share both centred on each participant's mean (Bakdash & Marusich rmcorr)"})
    return merged, pd.DataFrame(summary)


def s3_matching_audit(trial_level: pd.DataFrame, questionnaire: pd.DataFrame,
                      matched: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """R08f-h: who and what could not be matched, and how much S3 varies within a person.

    Matching is by participant and global trial order only (never by row position);
    design agreement on matched trials is enforced in within_s3_input.
    """
    eye = trial_level.loc[trial_level["IncludedPrimary"].map(is_truthy), KEYS + ["WWR", "Complexity"]]
    q = questionnaire[KEYS + [c for c in ("WWR", "Complexity", "S3") if c in questionnaire]].copy()
    q["S3"] = pd.to_numeric(q["S3"], errors="coerce")
    eye_people, q_people = set(eye["Participant"]), set(q["Participant"])
    keys = set(map(tuple, matched[KEYS].to_numpy()))
    rows = []
    for _, row in q.iterrows():
        if (row["Participant"], row["GlobalTrialOrder"]) in keys:
            continue
        reason = ("S3 missing" if not np.isfinite(row["S3"]) else
                  "participant not in primary eye sample" if row["Participant"] not in eye_people else
                  "trial not retained by eye QC")
        rows.append({"Side": "questionnaire_only", **{k: row[k] for k in KEYS + ["WWR", "Complexity"]},
                     "Reason": reason})
    for _, row in eye.iterrows():
        if (row["Participant"], row["GlobalTrialOrder"]) in keys:
            continue
        reason = ("participant not in questionnaire sample" if row["Participant"] not in q_people else
                  "no questionnaire row or S3 missing for this trial")
        rows.append({"Side": "eye_only", **{k: row[k] for k in KEYS + ["WWR", "Complexity"]}, "Reason": reason})
    unmatched = pd.DataFrame(rows, columns=["Side", *KEYS, "WWR", "Complexity", "Reason"])

    distribution = []
    for sample, values in (("questionnaire_all", q["S3"]), ("matched_eye_trials", matched["S3"])):
        values = pd.to_numeric(values, errors="coerce").dropna()
        for score in range(1, 8):
            count = int(values.eq(score).sum())
            distribution.append({"Sample": sample, "S3": score, "Trials": count,
                                 "Percent": 100 * count / len(values) if len(values) else np.nan})
    people = []
    all_mean = q.groupby("Participant")["S3"].agg(["mean", "count"])
    for person, sub in matched.groupby("Participant"):
        values = pd.to_numeric(sub["S3"], errors="coerce")
        people.append({"Participant": person, "MatchedTrials": len(sub),
                       "S3_MeanMatched": values.mean(), "S3_SDMatched": values.std(ddof=1) if len(sub) > 1 else np.nan,
                       "S3_Range": values.max() - values.min(), "S3_DistinctValues": int(values.nunique()),
                       "S3_MeanAllQuestionnaireTrials": all_mean["mean"].get(person, np.nan),
                       "QuestionnaireTrialsWithS3": int(all_mean["count"].get(person, 0)),
                       "NoWithinPersonVariation": bool(values.nunique() <= 1),
                       "SingleMatchedTrial": len(sub) == 1})
    return {"unmatched": unmatched, "distribution": pd.DataFrame(distribution), "participants": pd.DataFrame(people)}


# Effects listed for the manuscript's Table 2 (outcome, factor levels of the term). Verify
# against the submitted Table 2; override with r1_models.table2_effects.
TABLE2_EFFECTS = [
    ("WindowShare", ("WWR45",)), ("WindowShare", ("WWR75",)), ("WindowShare", ("WWR45", "C1")),
    ("TableShare", ("C1",)), ("TableShare", ("WWR75", "C1")), ("TableShare", ("WWR75", "Low")),
    ("RawCompetition", ("C1",)), ("RawCompetition", ("WWR45",)), ("RawCompetition", ("WWR75",)),
    ("RawCompetition", ("WWR75", "C1")), ("RawCompetition", ("WWR75", "Low")),
    ("LogTableEnrichment", ("C1",)), ("LogTableEnrichment", ("WWR75", "C1")),
    ("LogWindowEnrichment", ("WWR75",)),
]
_PREFIXES = ("ExperienceGroup", "Complexity", "Gender", "WWR")


def _term_levels(term: str) -> frozenset:
    parts = []
    for part in str(term).split(":"):
        for prefix in _PREFIXES:
            if part.startswith(prefix) and len(part) > len(prefix):
                part = part[len(prefix):]
                break
        parts.append(part)
    return frozenset(parts)


def _pick(frame: pd.DataFrame, names: tuple[str, ...]):
    for name in names:
        if name in frame:
            return frame[name]
    return pd.Series(np.nan, index=frame.index)


def ordered_beta_refit(outdir: Path, family_a: pd.DataFrame | None,
                       tolerance: float) -> tuple[pd.DataFrame | None, str]:
    """R10k: check the supplementary ordered-beta refit before its first-round rows are used.

    The first-round ordered-beta model was not part of the original sensitivity analysis.
    It is refitted with the primary model's formula; its full-sample fit must reproduce the
    sealed Family A coefficients, otherwise the first-round rows are withheld (not blocked
    stage-wide, because the conducted analysis does not depend on them).
    """
    path = outdir / "R10i_ordered_beta_full_vs_first_round.csv"
    if not path.is_file():
        return None, "not_fitted: refit output missing"
    refit = pd.read_csv(path, encoding="utf-8-sig")
    if family_a is None or not len(family_a):
        return None, "withheld: sealed Family A table missing, refit cannot be verified"
    check = verify(refit, family_a, new_model="eye_full", sealed_model="teacher_eye_ordered_beta_mixed",
                   tolerance=tolerance, label="ordered-beta full refit vs sealed Family A",
                   expected=("TableShare", "WindowShare"))
    _write(check, outdir / "R10k_ordered_beta_refit_check.csv")
    if check.empty or not check["status"].isin(PASSING).all():
        return None, "withheld: full-sample refit did not reproduce sealed Family A"
    return refit, "estimated (supplementary refit of the primary model, verified on the full sample)"


def table2_effects(fixed: pd.DataFrame, cr2: pd.DataFrame, diagnostics: pd.DataFrame,
                   family_a: pd.DataFrame | None, effects=None, *, beta_refit: pd.DataFrame | None = None,
                   beta_status: str = "not_fitted: the conducted first-round analysis is LMM only") -> pd.DataFrame:
    """R10h: every Table 2 effect, full vs first round, one row per model layer and sample.

    Layers are never mixed: ordered-beta (logit scale) and LMM (outcome scale, model-based
    Wald CI or CR2 CI) are separate rows. The full-sample ordered-beta row is the sealed
    Family A estimate. The first-round ordered-beta row comes from a supplementary refit of
    the same model (``beta_refit``), used only when its full-sample fit reproduced the
    sealed table; otherwise the row carries ``beta_status``.
    """
    effects = [(o, tuple(levels)) for o, levels in (effects or TABLE2_EFFECTS)]
    sizes = diagnostics.copy() if len(diagnostics) else pd.DataFrame(columns=["outcome", "model"])
    if "Layer" not in sizes:
        sizes["Layer"] = "LMM"
    sizes = sizes.drop_duplicates(["Layer", "outcome", "model"]).set_index(["Layer", "outcome", "model"])
    layers = []
    lmm = fixed.assign(Layer="LMM", Inference="model-based Wald CI", Scale="outcome scale",
                       SE=_pick(fixed, ("std.error",)), CI_low=_pick(fixed, ("conf.low",)),
                       CI_high=_pick(fixed, ("conf.high",)), df=np.nan, p=_pick(fixed, ("p.value",)))
    layers.append(lmm)
    if len(cr2) and "term" in cr2:
        layers.append(cr2.assign(Layer="LMM", Inference="CR2, Satterthwaite df", Scale="outcome scale",
                                 SE=_pick(cr2, ("std.error",)), CI_low=_pick(cr2, ("ci_low",)),
                                 CI_high=_pick(cr2, ("ci_high",)), df=_pick(cr2, ("df",)),
                                 p=_pick(cr2, ("p.value",))))
    if family_a is not None and len(family_a):
        beta = family_a.loc[family_a["model"].eq("teacher_eye_ordered_beta_mixed")]
        layers.append(beta.assign(model="eye_full", Layer="ordered-beta", Inference="likelihood Wald CI",
                                  Scale="logit (mean)", SE=_pick(beta, ("std.error.likelihood", "std.error")),
                                  CI_low=_pick(beta, ("conf.low",)), CI_high=_pick(beta, ("conf.high",)),
                                  df=np.nan, p=_pick(beta, ("p.value.likelihood", "p.value"))))
    if beta_refit is not None and len(beta_refit):
        first_beta = beta_refit.loc[beta_refit["model"].eq("eye_first_round")]
        if "component" in first_beta:
            first_beta = first_beta.loc[first_beta["component"].isna() | first_beta["component"].eq("cond")]
        layers.append(first_beta.assign(Layer="ordered-beta", Inference="likelihood Wald CI", Scale="logit (mean)",
                                        SE=_pick(first_beta, ("std.error",)), CI_low=_pick(first_beta, ("conf.low",)),
                                        CI_high=_pick(first_beta, ("conf.high",)), df=np.nan,
                                        p=_pick(first_beta, ("p.value",))))
    pool = pd.concat(layers, ignore_index=True)
    pool = pool.loc[pool["model"].isin(["eye_full", "eye_first_round"]) & pool["term"].notna()]
    if "component" in pool:
        pool = pool.loc[pool["component"].isna() | pool["component"].eq("cond")]
    pool["levels"] = pool["term"].map(_term_levels)
    rows = []
    for outcome, levels in effects:
        wanted = frozenset(levels)
        for layer, inference in (("ordered-beta", "likelihood Wald CI"), ("LMM", "model-based Wald CI"),
                                 ("LMM", "CR2, Satterthwaite df")):
            if layer == "ordered-beta" and outcome not in ("TableShare", "WindowShare"):
                continue
            for sample, model in (("full", "eye_full"), ("first_round", "eye_first_round")):
                hit = pool.loc[pool["outcome"].eq(outcome) & pool["Layer"].eq(layer) & pool["Inference"].eq(inference)
                               & pool["model"].eq(model) & pool["levels"].eq(wanted)]
                base = {"Outcome": outcome, "Effect": " x ".join(levels), "Layer": layer, "Inference": inference,
                        "Sample": sample, "Reference": "WWR15, C0, High (Q1.4), Female"}
                if layer == "ordered-beta" and sample == "first_round" and beta_refit is None:
                    rows.append({**base, "Status": beta_status})
                    continue
                if hit.empty:
                    missing_table = layer == "ordered-beta" and (family_a is None or not len(family_a))
                    rows.append({**base, "Status": "sealed_ordered_beta_table_missing" if missing_table
                                 else "term_not_found"})
                    continue
                row = hit.iloc[0]
                size_key = (layer, outcome, model)
                if size_key not in sizes.index:  # sealed ordered-beta full sample: same data as the LMM refit
                    size_key = ("LMM", outcome, model)
                n = sizes["n"].get(size_key, np.nan) if "n" in sizes else np.nan
                participants = sizes["participants"].get(size_key, np.nan) if "participants" in sizes else np.nan
                estimated = np.isfinite(pd.to_numeric(row["estimate"], errors="coerce"))
                supplementary = layer == "ordered-beta" and sample == "first_round"
                rows.append({**base, "Term": row["term"], "Scale": row["Scale"], "Trials": n,
                             "Participants": participants, "Estimate": row["estimate"], "SE": row["SE"],
                             "df": row["df"], "CI_low": row["CI_low"], "CI_high": row["CI_high"], "p": row["p"],
                             "Status": (beta_status if supplementary else "estimated") if estimated
                             else "not_estimable"})
    columns = ["Outcome", "Effect", "Term", "Layer", "Inference", "Scale", "Sample", "Reference", "Participants",
               "Trials", "Estimate", "SE", "df", "CI_low", "CI_high", "p", "Status"]
    return pd.DataFrame(rows).reindex(columns=columns)


ADJUSTED_COLUMNS = ("p.value.BH", "p.value.holm", "q.value", "q", "p.adjusted", "joint_q")


def attach_adjusted_and_fit(effects: pd.DataFrame, sealed: list[tuple[str, str, pd.DataFrame, str | None]],
                            diagnostics: pd.DataFrame) -> pd.DataFrame:
    """Add the adjusted p value recorded in the sealed tables (never recomputed) and the fit status.

    ``sealed`` holds (Layer, Sample, table, source label). A row gets the first adjusted
    column the sealed table has for the same outcome and term; otherwise it stays blank
    and says so. Fit status comes from the refit diagnostics of the same outcome and sample.
    """
    out = effects.copy()
    out["SealedAdjustedP"] = np.nan
    out["SealedAdjustedPSource"] = "no adjusted p in the sealed table"
    for layer, sample, table, label in sealed:
        if table is None or not len(table) or "term" not in table:
            continue
        column = next((c for c in ADJUSTED_COLUMNS if c in table), None)
        if column is None:
            continue
        lookup = table.assign(levels=table["term"].map(_term_levels))
        for index, row in out.loc[out["Layer"].eq(layer) & out["Sample"].eq(sample) & out["Term"].notna()].iterrows():
            hit = lookup.loc[lookup["outcome"].eq(row["Outcome"]) & lookup["levels"].eq(_term_levels(row["Term"]))]
            if len(hit):
                out.loc[index, "SealedAdjustedP"] = pd.to_numeric(hit[column], errors="coerce").iloc[0]
                out.loc[index, "SealedAdjustedPSource"] = f"{label}, column {column} (family as defined there)"
    if len(diagnostics):
        fit = diagnostics.assign(Sample=diagnostics["model"].map({"eye_full": "full", "eye_first_round": "first_round"}))
        fit = fit.dropna(subset=["Sample"]).rename(columns={"outcome": "Outcome", "status": "FitStatus",
                                                            "singular": "Singular", "convergence": "ConvergenceMessage"})
        keep = [c for c in ("FitStatus", "Singular", "ConvergenceMessage") if c in fit]
        if "Layer" not in fit:
            fit["Layer"] = "LMM"
        # Full-sample ordered-beta rows are sealed estimates, so only refits carry a fit status.
        refit = out["Layer"].eq("LMM") | (out["Layer"].eq("ordered-beta") & out["Sample"].eq("first_round"))
        merged = out.loc[refit, ["Layer", "Outcome", "Sample"]].merge(
            fit[["Layer", "Outcome", "Sample", *keep]], how="left", on=["Layer", "Outcome", "Sample"],
            validate="many_to_one")
        for column in keep:
            out.loc[refit, column] = merged[column].to_numpy()
        sealed_beta = out["Layer"].eq("ordered-beta") & out["Sample"].eq("full")
        out.loc[sealed_beta, "FitStatus"] = "sealed estimate (not refitted in this stage)"
    return out


def first_round_trials(model_input: pd.DataFrame) -> pd.DataFrame:
    """R10_input: the primary trials of round 1, i.e. the data of the first-round models."""
    primary = model_input.loc[model_input["IncludedPrimary"].map(is_truthy)]
    return primary.loc[pd.to_numeric(primary["Block"], errors="coerce").eq(1)].copy()


def matched_full(trial_level: pd.DataFrame, questionnaire: pd.DataFrame, seconds: pd.DataFrame,
                 qc: pd.DataFrame) -> pd.DataFrame:
    """R08m: every matched questionnaire-eye trial with all ratings, outcomes, seconds and tracking."""
    outcomes = [c for c in ("TableShare", "WindowShare", "RawCompetition", "LogTableEnrichment",
                            "LogWindowEnrichment", "AdjustedCompetition", "AOIImageID") if c in trial_level]
    eye = trial_level.loc[trial_level["IncludedPrimary"].map(is_truthy), KEYS + ["WWR", "Complexity", *outcomes]]
    design = [c for c in ("WWR", "Complexity", "ExperienceGroup", "Gender", "Block", "PositionWithinBlock",
                          "OrderGroup") if c in questionnaire]
    ratings = [c for c in ("S1", "S2", "S3", "S4", "S5") if c in questionnaire]
    merged = questionnaire[KEYS + design + ratings].merge(eye, on=KEYS, how="inner", validate="one_to_one",
                                                          suffixes=("", "_eye"))
    if (merged["WWR"].ne(merged["WWR_eye"]) | merged["Complexity"].ne(merged["Complexity_eye"])).any():
        raise StageBlockedError("Matched trials disagree on WWR/Complexity between questionnaire and eye data")
    merged = merged.drop(columns=["WWR_eye", "Complexity_eye"])
    time_columns = ["Table_s", "Window_s", "Equipment_s", "SceneRemainder_s", "ValidSceneFixation_s",
                    "RecordingDuration_s"]
    merged = merged.merge(seconds[KEYS + [c for c in time_columns if c in seconds]], on=KEYS, how="left",
                          validate="one_to_one")
    tracking = [c for c in ("ValidTrackingRatio", "SoftwareTrackingRatio") if c in qc]
    merged = merged.merge(qc[KEYS + tracking].drop_duplicates(KEYS), on=KEYS, how="left", validate="one_to_one")
    merged = merged.merge(valid_tracking_duration(qc), on=KEYS, how="left", validate="one_to_one")
    return merged


def aoi_pixel_audit(scenes: dict[str, dict[str, Any]]) -> dict[str, pd.DataFrame]:
    """R11c/R11d: pixel audit of the original AOI polygons and their vertex table.

    The sealed area (SealedAOIAreaShare in R11_R12) and this independent count stand side
    by side; nothing replaces the original algorithm. Masks are drawn from the polygons
    exactly as the eye stage does (one polygon at a time here, to measure overlaps).
    """
    from PIL import Image, ImageDraw

    from paper_analysis.eye_tracking.aoi import load_aoi_document
    from paper_analysis.teacher.eye import _canonical_aoi_name

    audit, vertices = [], []
    for image_id, entry in scenes.items():
        scene = entry["scene"]
        polygons, _ = load_aoi_document(scene.source_json)
        width, height = scene.width, scene.height
        base_size = None
        if scene.base_image is not None:
            with Image.open(scene.base_image) as image:
                base_size = image.size
        by_category: dict[str, list] = {}
        for polygon in polygons:
            category = _canonical_aoi_name(polygon.class_name)
            by_category.setdefault(category, []).append(polygon)
            for order, (x, y) in enumerate(polygon.points, start=1):
                vertices.append({"AOIImageID": image_id, "AOICategory": category, "SourceClass": polygon.class_name,
                                 "PolygonID": polygon.polygon_id, "VertexOrder": order, "X_px": x, "Y_px": y,
                                 "OutOfBounds": bool(x < 0 or y < 0 or x > width or y > height),
                                 "Origin": "top-left of the AOI canvas", "Unit": "pixel",
                                 "CanvasWidth_px": width, "CanvasHeight_px": height})
        common = {"AOIImageID": image_id, "Width_px": width, "Height_px": height, "TotalPixels": width * height,
                  "ValidScenePixels": int(scene.valid_scene.sum()), "ValidSceneReliable": scene.valid_scene_reliable,
                  "BaseImageSize": f"{base_size[0]}x{base_size[1]}" if base_size else "no base image",
                  "BaseImageMatchesCanvas": (base_size == (width, height)) if base_size else np.nan,
                  "BetweenCategoryOverlapPixels_original": scene.original_overlap_pixels,
                  "BetweenCategoryOverlapPixels_after_resolution": scene.overlap_pixels,
                  "OverlapResolution": scene.overlap_resolution or "none recorded"}
        for category in sorted(set(by_category) | set(scene.masks)):
            items = by_category.get(category, [])
            stack = np.zeros((height, width), dtype=np.int32)
            for polygon in items:
                image = Image.new("1", (width, height), 0)
                ImageDraw.Draw(image).polygon(polygon.points, fill=1)
                stack += np.asarray(image, dtype=np.int32)
            union = stack > 0
            mask = scene.masks.get(category)
            audit.append({**common, "AOICategory": category, "Polygons": len(items),
                          "Vertices": sum(len(p.points) for p in items),
                          "VerticesOutOfBounds": sum(1 for p in items for x, y in p.points
                                                     if x < 0 or y < 0 or x > width or y > height),
                          "UnionPixels_polygons": int(union.sum()),
                          "SumOfPolygonPixels": int(stack.sum()),
                          "WithinCategoryOverlapPixels": int(stack.sum() - union.sum()),
                          "MaskPixels_used": int(mask.sum()) if mask is not None else np.nan,
                          "MaskPixelsOutsideValidScene": int((mask & ~scene.valid_scene).sum())
                          if mask is not None else np.nan,
                          "Status": "structurally absent" if not items and mask is not None and not mask.any()
                          else "ok"})
    return {"audit": pd.DataFrame(audit), "vertices": pd.DataFrame(vertices)}


def _enrichment(share: pd.Series, area: pd.Series) -> pd.Series:
    share, area = pd.to_numeric(share, errors="coerce"), pd.to_numeric(area, errors="coerce")
    ok = (share > 0) & (area > 0)
    return np.log((share / area).where(ok))


def area_basis_input(model_input: pd.DataFrame, trial_level: pd.DataFrame, trial_aoi: pd.DataFrame,
                     geometry: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Recompute enrichment on the pixel and spherical bases; check the sealed values first."""
    image = trial_level[KEYS + ["AOIImageID"]].astype({"AOIImageID": str})
    if "AOIImageID" in model_input:
        # The sealed model input already names the image; use it, and require agreement.
        frame = model_input.astype({"AOIImageID": str})
        check = frame[KEYS + ["AOIImageID"]].merge(image, on=KEYS, how="left", validate="one_to_one",
                                                   suffixes=("", "_trial_level"))
        conflict = check["AOIImageID_trial_level"].notna() & check["AOIImageID"].ne(check["AOIImageID_trial_level"])
        if conflict.any():
            raise StageBlockedError(f"{int(conflict.sum())} trials name different AOI images in the eye model "
                                    "input and the trial-level data")
    else:
        frame = model_input.merge(image, on=KEYS, how="left", validate="one_to_one")
    frame = frame.drop(columns=[c for c in frame.columns if c.startswith("Sealed") and c.endswith("Area")])
    area = geometry.pivot_table(index="AOIImageID", columns="AOICategory",
                                values=["PixelAreaShare", "SphericalWeightedAreaShare"], aggfunc="first")
    sealed_area = (trial_aoi.loc[trial_aoi["AOICategory"].isin(["Table", "Window"])]
                   .drop_duplicates(KEYS + ["AOICategory"])
                   .pivot_table(index=KEYS, columns="AOICategory", values="AOIAreaShare", aggfunc="first")
                   .rename(columns=lambda c: f"Sealed{c}Area").reset_index())
    frame = frame.merge(sealed_area, on=KEYS, how="left", validate="one_to_one")
    qa = []
    available = [("pixel", "PixelAreaShare")]
    if geometry["SphericalWeightedAreaShare"].notna().all():
        available.append(("spherical", "SphericalWeightedAreaShare"))
    for basis, column in available:
        for aoi in ("Table", "Window"):
            lookup = area[(column, aoi)] if (column, aoi) in area else pd.Series(dtype=float)
            frame[f"{aoi}Area__{basis}"] = frame["AOIImageID"].map(lookup)
        frame[f"LogTableEnrichment__{basis}"] = _enrichment(frame["TableShare"], frame[f"TableArea__{basis}"])
        frame[f"LogWindowEnrichment__{basis}"] = _enrichment(frame["WindowShare"], frame[f"WindowArea__{basis}"])
        frame[f"AdjustedCompetition__{basis}"] = (frame[f"LogTableEnrichment__{basis}"]
                                                  - frame[f"LogWindowEnrichment__{basis}"])
        for aoi in ("Table", "Window"):
            diff = (frame[f"{aoi}Area__{basis}"] - frame[f"Sealed{aoi}Area"]).abs()
            qa.append({"AreaBasis": basis, "AOI": aoi, "MaxAbsDifferenceFromSealedArea": float(diff.max())})
    if len(available) == 1:
        qa.append({"AreaBasis": "spherical", "AOI": "all", "MaxAbsDifferenceFromSealedArea": np.nan,
                   "Status": "not_computed_projection_not_equirectangular (set r1_models.projection_override)"})
    qa = pd.DataFrame(qa)
    matched = qa.dropna(subset=["MaxAbsDifferenceFromSealedArea"]).groupby("AreaBasis")["MaxAbsDifferenceFromSealedArea"].max()
    sealed_basis = matched.idxmin() if matched.min() < 1e-9 else None
    qa["SealedBasis"] = sealed_basis or "unidentified"
    if sealed_basis is None:
        raise StageBlockedError("Sealed AOIAreaShare matches neither the pixel nor the spherical basis (R13a QA)")
    for outcome in ("LogTableEnrichment", "LogWindowEnrichment", "AdjustedCompetition"):
        recomputed = frame[f"{outcome}__{sealed_basis}"]
        sealed = pd.to_numeric(frame[outcome], errors="coerce")
        both = recomputed.notna() & sealed.notna()
        if (recomputed.notna() != sealed.notna()).any() or (recomputed[both] - sealed[both]).abs().max() > 1e-9:
            raise StageBlockedError(f"Recomputed {outcome} on the sealed {sealed_basis} basis differs from the sealed value")
    keep = [c for c in frame.columns if "__" not in c or c.split("__")[0] in
            ("LogTableEnrichment", "LogWindowEnrichment", "AdjustedCompetition", "TableArea", "WindowArea")]
    return frame[keep], qa


# --------------------------------------------------------------------------- R14
def raw_header_scan(mapping: pd.DataFrame, mapping_path: Path) -> pd.DataFrame:
    from paper_analysis.teacher.eye import _read_csv_header, _resolve

    if "CSVFile" not in mapping:
        return pd.DataFrame([{"Status": "trial_mapping_has_no_CSVFile_column"}])
    paths = {p for p in (_resolve(v, mapping_path.parent) for v in mapping["CSVFile"].dropna()) if p}
    existing = [p for p in sorted(paths) if p.is_file()]
    if not existing:
        return pd.DataFrame([{"Status": "raw_files_unavailable", "FilesListed": len(paths)}])
    counts: dict[str, int] = {}
    for path in existing:
        for column in _read_csv_header(path):
            if HEAD_PATTERN.search(column):
                counts[column] = counts.get(column, 0) + 1
    if not counts:
        return pd.DataFrame([{"Status": "no_head_orientation_like_columns", "FilesScanned": len(existing)}])
    return pd.DataFrame([{"Status": "candidate_columns_found", "Column": c, "FilesWithColumn": n,
                          "FilesScanned": len(existing)} for c, n in sorted(counts.items())])


VIEW_COLUMNS = ["Status", "ObservedHeadTime_s", "ValidSceneTFD_s", "WindowInView_s", "MeanVisibleWindowFraction"]


def window_in_view(events: pd.DataFrame, trial_level: pd.DataFrame, trial_aoi: pd.DataFrame,
                   scenes: dict[str, dict[str, Any]], settings: dict[str, Any], mapping: pd.DataFrame,
                   mapping_path: Path) -> tuple[pd.DataFrame, str]:
    """R14. Needs equirectangular geometry; images without it are reported, not computed."""
    fov = settings["fov_deg"]
    lookups = {i: visibility_lookup(e["scene"], "Window", fov["horizontal"], fov["vertical"])
               for i, e in scenes.items() if e["projection"] == "equirectangular"}
    primary = trial_level.loc[trial_level["IncludedPrimary"].map(is_truthy),
                              KEYS + ["AOIImageID", "WWR", "Complexity", "Block"]].astype({"AOIImageID": str})
    if not lookups:
        out = primary.assign(Status="not_computed_projection_not_equirectangular (set r1_models.projection_override)",
                             Method="not_computed")
        for column in VIEW_COLUMNS[1:] + ["WindowTFD_s", "WindowInViewShare", "WindowSelectionGivenInView"]:
            out[column] = np.nan
        return out, "not_computed"
    window_tfd = (trial_aoi.loc[trial_aoi["AOICategory"].eq("Window"), KEYS + ["TFD"]]
                  .assign(WindowTFD_s=lambda f: pd.to_numeric(f["TFD"], errors="coerce").fillna(0) / 1000))
    head = settings.get("head_orientation")
    rows = []
    if head:
        from paper_analysis.teacher.eye import _resolve
        method = "head_orientation"
        paths = mapping.drop_duplicates(KEYS).set_index(KEYS)["CSVFile"]
        for trial in primary.itertuples(index=False):
            table = lookups.get(trial.AOIImageID)
            path = _resolve(paths.get((trial.Participant, trial.GlobalTrialOrder)), mapping_path.parent)
            if table is None or path is None or not path.is_file():
                rows.append({"Participant": trial.Participant, "GlobalTrialOrder": trial.GlobalTrialOrder,
                             "Status": "no_geometry_or_raw_file"})
                continue
            raw = pd.read_csv(path, encoding="utf-8-sig", low_memory=False,
                              usecols=lambda c: c in {head["yaw_column"], head.get("pitch_column"),
                                                      head.get("timestamp_column", "Recording Time Stamp[ms]")})
            stamp = pd.to_numeric(raw[head.get("timestamp_column", "Recording Time Stamp[ms]")], errors="coerce")
            yaw = pd.to_numeric(raw[head["yaw_column"]], errors="coerce") * float(head.get("yaw_sign", 1)) \
                + float(head.get("yaw_offset_deg", 0))
            pitch = pd.to_numeric(raw[head["pitch_column"]], errors="coerce") * float(head.get("pitch_sign", 1)) \
                if head.get("pitch_column") else pd.Series(0.0, index=raw.index)
            dt = stamp.diff().shift(-1)
            cap = 5 * dt.median()
            ok = yaw.notna() & pitch.notna() & dt.gt(0) & dt.le(cap)
            visible, fraction = _lookup(table, yaw[ok].to_numpy(float), pitch[ok].to_numpy(float))
            seconds = dt[ok].to_numpy(float) / 1000
            if not seconds.size:
                rows.append({"Participant": trial.Participant, "GlobalTrialOrder": trial.GlobalTrialOrder,
                             "Status": "no_valid_head_samples"})
                continue
            rows.append({"Participant": trial.Participant, "GlobalTrialOrder": trial.GlobalTrialOrder,
                         "Status": "ok", "ObservedHeadTime_s": seconds.sum(),
                         "WindowInView_s": float(seconds[visible].sum()),
                         "MeanVisibleWindowFraction": float((seconds * fraction).sum() / seconds.sum())})
    else:
        method = "gaze_centred_proxy"
        valid = events.loc[events["ValidSceneHit"].map(is_truthy)].merge(
            primary[KEYS + ["AOIImageID"]], on=KEYS, how="inner", suffixes=("_event", ""))
        for (participant, order, image), sub in valid.groupby(KEYS + ["AOIImageID"]):
            table, scene = lookups.get(image), scenes.get(image, {}).get("scene")
            if table is None:
                rows.append({"Participant": participant, "GlobalTrialOrder": order,
                             "Status": "projection_not_equirectangular"})
                continue
            az = (pd.to_numeric(sub["FixationX"]).to_numpy(float) + 0.5) / scene.width * 360 - 180
            el = 90 - (pd.to_numeric(sub["FixationY"]).to_numpy(float) + 0.5) / scene.height * 180
            seconds = pd.to_numeric(sub["FixationDuration"]).to_numpy(float) / 1000
            visible, fraction = _lookup(table, az, el)
            rows.append({"Participant": participant, "GlobalTrialOrder": order, "Status": "ok",
                         "ValidSceneTFD_s": seconds.sum(), "WindowInView_s": float(seconds[visible].sum()),
                         "MeanVisibleWindowFraction": float((seconds * fraction).sum() / seconds.sum())})
    out = primary.merge(pd.DataFrame(rows).reindex(columns=KEYS + VIEW_COLUMNS), on=KEYS, how="left").merge(
        window_tfd[KEYS + ["WindowTFD_s"]], on=KEYS, how="left")
    out["WindowTFD_s"] = out["WindowTFD_s"].fillna(0.0)
    denominator = "ObservedHeadTime_s" if head else "ValidSceneTFD_s"
    out["WindowInViewShare"] = out["WindowInView_s"] / out[denominator]
    out["WindowSelectionGivenInView"] = (out["WindowTFD_s"] / out["WindowInView_s"]).where(out["WindowInView_s"] > 0)
    invalid = out["WindowSelectionGivenInView"].gt(1 + 1e-9) | (
        out["WindowInView_s"].eq(0) & out["WindowTFD_s"].gt(0))
    out.loc[invalid, "Status"] = "inconsistent_visibility_and_fixation"
    out.loc[invalid, "WindowSelectionGivenInView"] = np.nan
    out["Method"] = method
    return out, method


# --------------------------------------------------------------------------- R15
GROUPING_VARIABLE = ("ExperienceGroup (Q1.4 table-tennis participation frequency, 2/2 split; "
                     "manuscript 'exercise-frequency group'; not Q1.5)")


def experience_group_terms(files: dict[str, Path], trial_level: pd.DataFrame,
                           questionnaire: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """R15: every ExperienceGroup (Q1.4) term in the sealed models, balance and consistency."""
    rows = []
    cr2 = pd.read_csv(files["cr2"])
    from scipy.stats import t
    for _, r in cr2.loc[cr2["term"].astype(str).str.contains("ExperienceGroup")].iterrows():
        df = float(r.get("df", np.nan))
        margin = t.ppf(0.975, df) * float(r["std.error"]) if np.isfinite(df) else np.nan
        rows.append({"Modality": "eye", "Source": "12_CR2_robust_results.csv", "Model": r.get("model"),
                     "Outcome": r["outcome"], "Term": r["term"], "Estimate": r["estimate"],
                     "CI_low": r["estimate"] - margin, "CI_high": r["estimate"] + margin, "p": r.get("p.value", np.nan),
                     "q": r.get("p.value.BH", np.nan), "q_family": "CR2 BH within eye family and term"})
    if files.get("eeg_factors") and files["eeg_factors"].is_file():
        eeg = pd.read_csv(files["eeg_factors"])
        for _, r in eeg.loc[eeg["term"].astype(str).str.contains("ExperienceGroup")].iterrows():
            rows.append({"Modality": "EEG", "Source": "family_factors.csv", "Model": r.get("model"),
                         "Outcome": r["outcome"], "Term": r["term"], "OnsetTrim_s": r.get("onset_trim_s"),
                         "Family": r.get("family_id"), "Estimate": r["estimate"], "CI_low": r.get("CI_low"),
                         "CI_high": r.get("CI_high"), "p": r.get("p.value", np.nan), "q": r.get("joint_q", np.nan),
                         "q_family": "joint BH within EEG family"})
    if files.get("q_omnibus") and files["q_omnibus"].is_file():
        omnibus = pd.read_csv(files["q_omnibus"], encoding="utf-8-sig")
        term_col = next(c for c in ("model term", "term") if c in omnibus)
        for _, r in omnibus.loc[omnibus[term_col].astype(str).str.contains("ExperienceGroup")].iterrows():
            rows.append({"Modality": "questionnaire", "Source": "Q05c_omnibus_tests.csv (joint tests)",
                         "Outcome": r.get("outcome"), "Term": r[term_col], "Statistic": r.get("F.ratio"),
                         "df1": r.get("df1"), "df2": r.get("df2"), "p": r.get("p.value")})
    terms = pd.DataFrame(rows)
    terms.insert(0, "GroupingVariable", GROUPING_VARIABLE)
    balance = []
    samples = {"eye_primary": trial_level.loc[trial_level["IncludedPrimary"].map(is_truthy)],
               "questionnaire": questionnaire}
    if files.get("eeg_trim0") and files["eeg_trim0"].is_file():
        samples["eeg_common_qc"] = pd.read_csv(files["eeg_trim0"], encoding="utf-8-sig")
    for name, frame in samples.items():
        people = _canonical(frame).drop_duplicates("Participant")
        for factor in ("OrderGroup", "Gender"):
            if factor not in people or "ExperienceGroup" not in people:
                continue
            table = pd.crosstab(people["ExperienceGroup"], people[factor])
            for group, line in table.iterrows():
                for level, count in line.items():
                    balance.append({"GroupingVariable": GROUPING_VARIABLE, "Sample": name, "Factor": factor,
                                    "ExperienceGroup": group, "Level": level, "Participants": int(count)})
    # All modalities must carry the same Q1.4 group for the same person.
    groups = pd.concat([_canonical(frame)[["Participant", "ExperienceGroup"]].drop_duplicates().assign(Sample=name)
                        for name, frame in samples.items() if "ExperienceGroup" in frame], ignore_index=True)
    wide = groups.pivot_table(index="Participant", columns="Sample", values="ExperienceGroup", aggfunc="first")
    distinct = groups.groupby("Participant")["ExperienceGroup"].nunique()
    consistency = wide.reset_index().assign(
        GroupsSeen=lambda f: f["Participant"].map(distinct),
        Status=lambda f: np.where(f["GroupsSeen"].le(1), "consistent", "CONFLICT"))
    conflicts = consistency.loc[consistency["Status"].eq("CONFLICT"), "Participant"].tolist()
    if conflicts:
        raise StageBlockedError(f"ExperienceGroup differs between modality samples for {len(conflicts)} "
                                f"participant(s); all models must use the same Q1.4 grouping (R15c)")
    from itertools import combinations

    indexed = {name: _canonical(frame).set_index(KEYS) for name, frame in samples.items()}
    for name, sample in indexed.items():
        if not sample.index.is_unique:
            raise StageBlockedError(f"Duplicate participant/trial keys in {name}")
    overlap = []
    for size in range(1, len(indexed) + 1):
        for names in combinations(indexed, size):
            common = indexed[names[0]].index
            people = set(common.get_level_values("Participant"))
            for name in names[1:]:
                common = common.intersection(indexed[name].index)
                people.intersection_update(indexed[name].index.get_level_values("Participant"))
                for field in ("WWR", "Complexity", "Block"):
                    if not indexed[names[0]].loc[common, field].eq(indexed[name].loc[common, field]).all():
                        raise StageBlockedError(f"Conflicting {field} on matched trials: {names}")
            overlap.append({"Samples": " + ".join(names), "SharedParticipants": len(people),
                            "ParticipantsWithMatchedTrials": common.get_level_values("Participant").nunique(),
                            "MatchedTrials": len(common)})
    return {"terms": terms, "balance": pd.DataFrame(balance), "consistency": consistency,
            "overlap": pd.DataFrame(overlap)}


# --------------------------------------------------------------------------- R verification
def verify(new: pd.DataFrame, sealed: pd.DataFrame, *, new_model: str | None, sealed_model: str | None,
           tolerance: float, label: str, expected=()) -> pd.DataFrame:
    left = new if new_model is None else new.loc[new["model"].eq(new_model)]
    right = sealed if sealed_model is None else sealed.loc[sealed["model"].eq(sealed_model)]
    return compare_coefficients(left, right, tolerance, label, expected)


def _run_r(config: dict[str, Any], repo_root: Path, task: str, input_path: Path, outdir: Path,
           settings: dict[str, Any], second: str = "") -> None:
    from paper_analysis.teacher.r_runner import invoke_r

    # invoke_r contract: arguments[0] = input file, arguments[1] = output directory.
    invoke_r(config["rscript"], repo_root / R_SCRIPT,
             [str(input_path), str(outdir), task, "1" if settings["reml"] else "0",
              str(settings["emmeans_df_method"]), second])
    # The runner names its log and lock record after the script; keep one per task.
    for suffix in ("execution.log", "runtime_lock.json"):
        produced = outdir / f"{R_SCRIPT.stem}_{suffix}"
        if produced.is_file():
            produced.replace(outdir / f"{R_SCRIPT.stem}_{task}_{suffix}")


def model_warnings(outdir: Path) -> list[dict]:
    warnings = []
    for name in ("R08c_S3_gaze_diagnostics.csv", "R06h_tracking_failure_diagnostics.csv",
                 "R10c_first_round_vs_full_diagnostics.csv", "R13d_enrichment_diagnostics_by_area_basis.csv",
                 "R10f_exploratory_diagnostics.csv", "R10j_ordered_beta_diagnostics.csv"):
        if name == "R10j_ordered_beta_diagnostics.csv" and not (outdir / name).is_file():
            continue
        for row in pd.read_csv(outdir / name).fillna("").to_dict("records"):
            if row["status"] != "fit" or is_truthy(row.get("singular")) or row.get("convergence"):
                warnings.append({"source": name, "outcome": row["outcome"], "model": row.get("model"),
                                 "status": row["status"], "singular": is_truthy(row.get("singular")),
                                 "detail": row.get("convergence") or row.get("diagnostic") or ""})
    return warnings


def _report(outdir: Path, summary: dict[str, Any]) -> None:
    lines = ["# Reviewer 1 evidence, batch 2", ""]
    lines += [f"- {key}: {value}" for key, value in summary.items()]
    if summary["window_in_view_method"] == "gaze_centred_proxy":
        lines.append("R14 uses a gaze-centred proxy. Head direction and actual visibility were not measured.")
    elif summary["window_in_view_method"] == "not_computed":
        lines.append("R14 unavailable. No confirmed equirectangular projection for these images.")
    (outdir / "R00_reviewer_r1_batch2_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(config: dict[str, Any], outdir: str | Path, repo_root: str | Path, *, r_required: bool = True) -> dict[str, Any]:
    outdir, repo_root = Path(outdir), Path(repo_root)
    if outdir.exists() and any(outdir.iterdir()):
        raise StageBlockedError(f"Output directory {outdir} is not empty; existing results are protected")
    preflight(config)
    outdir.mkdir(parents=True, exist_ok=True)
    settings = _settings(config)
    files = _files(config)
    inputs = [p for p in files.values() if p.is_file()]
    write_input_hashes(outdir, inputs)
    summary: dict[str, Any] = {"status": "running"}

    mapping_path = files["trial_order_mapping"]
    mapping = _canonical(read_table(mapping_path))
    qc = _canonical(read_table(files["qc"]))
    trial_level = _canonical(read_table(files["trial_level"]))
    trial_aoi = _canonical(read_table(files["trial_aoi"]))
    events = _canonical(read_table(files["events"]))
    exclusions = _canonical(read_table(files["exclusions"])) if files["exclusions"].is_file() else \
        pd.DataFrame(columns=KEYS + ["Reason"])
    model_input = _canonical(pd.read_csv(files["model_input"], encoding="utf-8-sig"))
    questionnaire = _canonical(pd.read_csv(files["q_input"], encoding="utf-8-sig"))

    # Geometry (R11, R12)
    scenes = load_scenes(config, set(trial_level["AOIImageID"].astype(str)))
    geometry = geometry_tables(scenes, settings)
    summary["geometry_projection"] = "; ".join(sorted({f"{e['projection']} ({e['projection_source']})"
                                                       for e in scenes.values()}))
    _write(geometry["geometry"], outdir / "R11_R12_AOI_area_and_azimuth_by_image.csv")
    _write(geometry["table_check"], outdir / "R12b_table_azimuth_consistency.csv")
    pixels = aoi_pixel_audit(scenes)
    _write(pixels["audit"], outdir / "R11c_AOI_pixel_and_overlap_audit.csv")
    _write(pixels["vertices"], outdir / "R11d_AOI_polygon_vertices.csv")
    summary["table_azimuth_check"] = geometry["table_check"]["Status"].iloc[0]

    # Window in view (R14)
    _write(raw_header_scan(mapping, mapping_path), outdir / "R14a_raw_head_orientation_column_scan.csv")
    view, method = window_in_view(events, trial_level, trial_aoi, scenes, settings, mapping, mapping_path)
    _write(view, outdir / "R14b_window_in_view_trial_level.csv")
    computed = view.loc[view["Status"].eq("ok")]
    by_condition = (_condition_mean_table(computed, ["WindowInView_s", "WindowInViewShare",
                                                      "WindowSelectionGivenInView", "MeanVisibleWindowFraction"])
                    if len(computed) else pd.DataFrame([{"Status": view["Status"].iloc[0] if len(view) else "no_trials"}]))
    _write(by_condition.assign(Method=method), outdir / "R14c_window_in_view_by_condition.csv")
    summary["window_in_view_method"] = method
    summary["window_in_view_trials"] = len(computed)

    # ExperienceGroup / Q1.4 (R15; the manuscript's "exercise-frequency group")
    experience = experience_group_terms(files, trial_level, questionnaire)
    _write(experience["terms"], outdir / "R15a_ExperienceGroup_Q1_4_terms_across_modalities.csv")
    _write(experience["balance"], outdir / "R15b_ExperienceGroup_Q1_4_balance_by_sample.csv")
    _write(experience["consistency"], outdir / "R15c_ExperienceGroup_Q1_4_cross_modality_consistency.csv")

    _write(experience["overlap"], outdir / "R15d_cross_modality_overlap.csv")

    # Inputs for the R models
    s3_input, rmcorr = within_s3_input(trial_level, questionnaire)
    s3_path = _write(s3_input, outdir / "R08_input_S3_eye_trials.csv")
    _write(rmcorr, outdir / "R08d_S3_gaze_repeated_measures_correlation.csv")
    if s3_input.empty:
        raise StageBlockedError("No matched S3 and eye trials")
    audit = s3_matching_audit(trial_level, questionnaire, s3_input)
    _write(audit["unmatched"], outdir / "R08f_S3_eye_unmatched_records.csv")
    _write(audit["distribution"], outdir / "R08g_S3_distribution.csv")
    _write(audit["participants"], outdir / "R08h_S3_participant_variability.csv")
    summary["S3_participants_without_within_variation"] = int(audit["participants"]["NoWithinPersonVariation"].sum())
    summary["S3_eye_participants"] = int(s3_input["Participant"].nunique())
    summary["S3_eye_trials"] = int(len(s3_input))
    seconds_all = fixation_seconds(trial_aoi, qc, trial_level)["trials"]
    _write(matched_full(trial_level, questionnaire, seconds_all, qc), outdir / "R08m_matched_trials_all_fields.csv")
    _write(first_round_trials(model_input), outdir / "R10_input_first_round_trials.csv")
    status = retention(mapping, qc, trial_level, exclusions)["trials"]
    tracking = status.loc[status["IncludedPrimary"].notna()].copy()
    tracking["PositionWithinBlockCentered"] = pd.to_numeric(tracking["PositionWithinBlock"]) - 3.5
    tracking_path = _write(tracking, outdir / "R06_input_tracking_trials.csv")
    area_input, area_qa = area_basis_input(model_input, trial_level, trial_aoi, geometry["geometry"])
    area_path = _write(area_input, outdir / "R13_input_enrichment_by_area_basis.csv")
    _write(area_qa, outdir / "R13_area_basis_QA.csv")
    summary["sealed_area_basis"] = area_qa["SealedBasis"].iloc[0]
    sealed_basis = summary["sealed_area_basis"]

    if r_required:
        tolerance = float(settings["refit_tolerance"])
        _run_r(config, repo_root, "within_s3", s3_path, outdir, settings,
               str(config.get("revision_r_library") or ""))
        ordinal = pd.read_csv(outdir / "R08e_S3_ordinal_sensitivity.csv")
        summary["s3_ordinal"] = ordinal["status"].value_counts().to_dict()
        _run_r(config, repo_root, "tracking", tracking_path, outdir, settings)
        _run_r(config, repo_root, "first_round", files["model_input"], outdir, settings, str(files["q_input"]))
        _run_r(config, repo_root, "area_basis", area_path, outdir, settings)
        first = pd.read_csv(outdir / "R10b_first_round_vs_full_fixed_effects.csv")
        shares = ("TableShare", "WindowShare")
        enrichment = ("LogTableEnrichment", "LogWindowEnrichment", "AdjustedCompetition")
        other = ("RawCompetition", *enrichment)
        checks = [
            verify(first.loc[first["outcome"].isin(["TableShare", "WindowShare"])], pd.read_csv(files["cr2"]),
                   new_model="eye_full", sealed_model="teacher_eye_lmm_CR2_companion", tolerance=tolerance,
                   label="eye full LMM vs sealed CR2 companion", expected=shares),
            verify(first.loc[~first["outcome"].isin(["TableShare", "WindowShare"])], pd.read_csv(files["cr2"]),
                   new_model="eye_full", sealed_model="teacher_eye_lmm", tolerance=tolerance,
                   label="eye full LMM vs sealed family B / raw competition", expected=other),
            verify(first, pd.read_csv(files["block1"]), new_model="eye_first_round",
                   sealed_model="Sensitivity_Block1", tolerance=tolerance, label="eye first round vs sealed Block1", expected=shares + other),
            verify(pd.read_csv(outdir / "R13a_enrichment_fixed_effects_by_area_basis.csv"),
                   pd.read_csv(files["family_b"]), new_model=f"familyB_{sealed_basis}",
                   sealed_model="teacher_eye_lmm", tolerance=tolerance, label=f"family B on sealed {sealed_basis} basis", expected=enrichment),
        ]
        if files["q_fixed"].is_file():
            q_fixed = pd.read_csv(files["q_fixed"], encoding="utf-8-sig")
            q_model = q_fixed["model"].iloc[0] if "model" in q_fixed and len(q_fixed) else None
            checks.append(verify(first, q_fixed, new_model="questionnaire_full", sealed_model=q_model,
                                 tolerance=tolerance, label="questionnaire full vs batch 0 Q05b", expected=("S1", "S2", "S3", "S4", "S5")))
        check = pd.concat(checks, ignore_index=True)
        _write(check, outdir / "R10d_R13e_refit_reproduction_check.csv")
        require_reproduction(check, outdir, ["R10a_first_round_vs_full_contrasts.csv",
                                             "R13b_enrichment_WWR_posthoc_by_area_basis.csv"])
        family_a = pd.read_csv(files["family_a"]) if files["family_a"].is_file() else None
        cr2_first = pd.read_csv(outdir / "R10g_first_round_vs_full_CR2.csv")
        diagnostics = pd.read_csv(outdir / "R10c_first_round_vs_full_diagnostics.csv")
        beta_refit, beta_status = ordered_beta_refit(outdir, family_a, tolerance)
        summary["ordered_beta_first_round"] = beta_status
        if (outdir / "R10j_ordered_beta_diagnostics.csv").is_file():
            diagnostics = pd.concat([diagnostics.assign(Layer="LMM"), pd.read_csv(
                outdir / "R10j_ordered_beta_diagnostics.csv").assign(Layer="ordered-beta")], ignore_index=True)
        effects = table2_effects(first, cr2_first, diagnostics, family_a, settings.get("table2_effects"),
                                 beta_refit=beta_refit, beta_status=beta_status)
        effects = attach_adjusted_and_fit(effects, [
            ("LMM", "full", pd.read_csv(files["cr2"]), "12_CR2_robust_results"),
            ("LMM", "first_round", pd.read_csv(files["block1"]), "14_block1_sensitivity_models"),
            ("ordered-beta", "full", family_a, "09_familyA_primary_models")], diagnostics)
        _write(effects, outdir / "R10h_table2_effects_full_vs_first_round.csv")
        summary["table2_effects"] = effects["Status"].value_counts().to_dict()
        summary["refit_status"] = "reproduced"
        summary["verified_coefficients"] = len(check)
        sensitivity = trial_level.merge(seconds_all[KEYS + ["Table_s", "Window_s", "SceneRemainder_s"]],
                                        on=KEYS, how="inner", validate="one_to_one")
        sensitivity_path = _write(sensitivity, outdir / "R01_input_eye_sensitivity.csv")
        _run_r(config, repo_root, "eye_sensitivity", sensitivity_path, outdir, settings)
        summary["model_warnings"] = model_warnings(outdir)
        diagnostics = pd.read_csv(outdir / "R10f_exploratory_diagnostics.csv")
        summary["exploratory_fit_status"] = diagnostics["status"].value_counts().to_dict()
    summary["status"] = "complete" if r_required else "python_complete_r_skipped"
    _report(outdir, summary)
    write_run_manifest(outdir, stage=STAGE, fingerprint=stage_fingerprint(STAGE, settings, inputs),
                       config_path=config["_config_path"], arguments={"r_required": r_required},
                       repo_root=repo_root, extra={"status": summary["status"],
                                                   "r_script_sha256": file_sha256(repo_root / R_SCRIPT)})
    return summary
