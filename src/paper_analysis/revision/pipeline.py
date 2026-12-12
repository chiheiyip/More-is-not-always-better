"""Run the three revision stages in dependency order, without overwriting results."""
from __future__ import annotations

import json
from pathlib import Path
from uuid import uuid4

import pandas as pd

from paper_analysis.teacher.eye import _resolve
from paper_analysis.teacher.runtime_lock import validate_analysis
from paper_analysis.teacher.state import StageBlockedError, file_sha256, method_contract_hash, stage_fingerprint
from paper_analysis.utils.io import read_table
from . import questionnaire_manuscript as questionnaire, r1_evidence as evidence, r1_models as models
from .targets import targets_from_config

STAGES = {"questionnaire_manuscript": questionnaire, "reviewer_r1_evidence": evidence,
          "reviewer_r1_models": models}


def load_config(path: Path) -> dict:
    config = questionnaire.load_config(path)
    for module in (evidence, models):
        resolved = module.load_config(path)
        config.update({k: resolved[k] for k in module.PATH_KEYS if k in resolved})
    return config


def _external_inputs(config: dict) -> set[Path]:
    paths = {Path(config[key]) for key in ("questionnaire_file", "participant_information")}
    paths.update(evidence._eye_files(config).values())
    paths.update(evidence._eeg_files(config).values())
    paths.update(p for k, p in models._files(config).items() if not k.startswith("q_"))
    for key, columns in (("scene_aoi_mapping", ("AOIFile", "ValidSceneFile")),
                         ("trial_order_mapping", ("CSVFile",))):
        source = Path(config[key])
        table = read_table(source)
        for column in columns:
            if column in table:
                for value in table[column].dropna().unique():
                    path = _resolve(value, source.parent)
                    if path:
                        paths.add(path)
    library = config.get("revision_r_library")
    if library:
        paths.update(p for p in Path(library).rglob("*") if p.is_file())
    return paths


def _hashes(folder: Path) -> dict:
    return {p.relative_to(folder).as_posix(): file_sha256(p)
            for p in folder.rglob("*") if p.is_file() and p != folder / "checkpoint.json"}


def _save(path: Path, data: dict) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, ensure_ascii=False, default=str)


def _stage(module, config, folder: Path, repo: Path, needs_r: bool, signature: str, resume: bool):
    if folder.exists():
        record = folder / "checkpoint.json"
        if not resume or not record.is_file():
            raise StageBlockedError(f"Existing results protected: {folder}. Use a new run ID.")
        saved = json.loads(record.read_text(encoding="utf-8"))
        if saved["signature"] != signature or saved["files"] != _hashes(folder):
            raise StageBlockedError(f"Inputs, code or results changed for {folder.name}. Use a new run ID.")
        return saved["summary"]

    # Failed attempts retain their logs, and never occupy a completed stage name.
    work = folder.with_name(f".{folder.name}-{uuid4().hex[:12]}")
    module.preflight(config)
    summary = module.run(config, work, repo, r_required=needs_r)
    _save(work / "checkpoint.json", {"signature": signature, "files": _hashes(work), "summary": summary})
    work.rename(folder)
    return summary


def _review_index(repo: Path, outdir: Path, stages: dict) -> pd.DataFrame:
    data = json.loads((repo / "configs/reviewer_response_map.json").read_text(encoding="utf-8"))
    rows = []
    for issue in data["reviewer_issues"]:
        if not issue["issue_id"].startswith("BAE1_"):
            continue
        paths = issue["evidence_file"].replace("outputs/revision_runs/<run-id>/", "")
        if paths.startswith("AUTHOR_INPUT_NEEDED"):
            status = "AUTHOR_INPUT_NEEDED"
        elif any(not (outdir / name.strip()).is_file() for name in paths.split(";")):
            status = "INCOMPLETE"
        elif "R14c_" in paths and stages["reviewer_r1_models"]["window_in_view_method"] != "head_orientation":
            status = "LIMITED_GEOMETRY"
        else:
            status = "AVAILABLE_FOR_REVIEW"
        rows.append({"issue": issue["issue_id"], "status": status, "evidence": paths, "action": issue["action"]})
    return pd.DataFrame(rows)


def run_all(config: dict, outdir: Path, repo: Path, *, needs_r=True, resume=False, dry_run=False):
    qdir = outdir / "questionnaire_manuscript"
    config = dict(config, questionnaire_manuscript_dir=str(qdir),
                  questionnaire_sample_decision=str(qdir / "Q03_sample_decision.csv"))
    questionnaire.preflight(config)
    for key in ("questionnaire_manuscript", "r1_evidence"):
        targets_from_config(config.get(key, {}).get("manuscript", {}))
    evidence.preflight(config)
    models.preflight(config, pending_questionnaire=True)
    if needs_r and config.get("revision_r_library") and not Path(config["revision_r_library"]).is_dir():
        raise StageBlockedError("Missing revision R library. Run scripts/install_revision_r_packages.R first.")
    runtime = validate_analysis(config, require_r=needs_r)
    if dry_run:
        return {"status": "preflight_passed", "stages": list(STAGES), "r_required": needs_r,
                "wwr_holm_family": questionnaire.wwr_family(config["questionnaire_manuscript"])}
    if resume and not (outdir / "revision_run.json").is_file():
        raise StageBlockedError("No existing revision run to resume")
    if outdir.exists() and any(outdir.iterdir()) and not resume:
        raise StageBlockedError("Existing run protected. Specify --resume or a new run ID.")
    inputs = _external_inputs(config)
    inputs.update([Path(config["_config_path"]), repo / "configs/reviewer_response_map.json",
                   repo / "scripts/run_reviewer_revision.py"])
    options = {"config": config, "runtime": runtime, "r_required": needs_r, "code": method_contract_hash(repo)}
    signature = stage_fingerprint("revision", options, list(inputs))
    marker = outdir / "revision_run.json"
    if marker.exists():
        if json.loads(marker.read_text(encoding="utf-8"))["signature"] != signature:
            raise StageBlockedError("Run inputs, settings or methods changed. Use a new run ID.")
    else:
        if outdir.exists() and any(outdir.iterdir()):
            raise StageBlockedError("Cannot resume an unrecognized directory")
        outdir.mkdir(parents=True, exist_ok=True)
        _save(marker, {"signature": signature, "runtime": runtime, "code": options["code"]})

    stages = {}
    for name, module in STAGES.items():
        stages[name] = _stage(module, config, outdir / name, repo, needs_r, signature, resume)
    if (stage_fingerprint("revision", options, list(inputs)) != signature
            or method_contract_hash(repo) != options["code"]):
        raise StageBlockedError("Inputs or methods changed during execution. Repeat under a new run ID.")
    q, e, m = stages.values()
    warnings = []
    if not needs_r:
        warnings.append("R_SKIPPED")
    if q["sample_source"] == "reconstructed_unique":
        warnings.append("AUTHOR_CONFIRMATION_REQUIRED")
    if needs_r and q["clmm_ordinal"]["status"] != "complete":
        warnings.append("CLMM_INCOMPLETE")
    if needs_r and m["s3_ordinal"] != {"fit": 2}:
        warnings.append("S3_ORDINAL_INCOMPLETE")
    if needs_r and m["model_warnings"]:
        warnings.append("CHECK_MODEL_DIAGNOSTICS")
    if needs_r and q.get("bootstrap_failed_draws", 0):
        warnings.append("CHECK_BOOTSTRAP_FAILURES")
    if needs_r and q.get("bootstrap_iterations", 0) < 5000:
        warnings.append("BOOTSTRAP_BELOW_5000")
    if any(set(s.get("reconciliation", {})) != {"match"} for s in (q, e)):
        warnings.append("CHECK_MANUSCRIPT_RECONCILIATION")
    if m["window_in_view_method"] != "head_orientation" or m["window_in_view_trials"] != e["eye_trials"]:
        warnings.append("HEAD_VISIBILITY_NOT_FULLY_MEASURED")
    if not e["sequence_consistent"]:
        warnings.append("CHECK_SEQUENCE_MAPPING")
    result = {"status": "complete_with_limitations" if warnings else "complete",
              "limitations": warnings, "stages": stages}
    index = _review_index(repo, outdir, stages).to_csv(index=False)
    table = outdir / "reviewer_evidence.csv"
    report = outdir / "revision_summary.json"
    if table.exists():
        if table.read_bytes() != index.encode("utf-8-sig"):
            raise StageBlockedError("Reviewer evidence index changed")
    else:
        with table.open("xb") as stream:
            stream.write(index.encode("utf-8-sig"))
    if report.exists():
        if json.loads(report.read_text(encoding="utf-8")) != result:
            raise StageBlockedError("Revision summary changed")
    else:
        _save(report, result)
    return result
