"""Reviewer-revision evidence stages (round 1, BAE-D-26-09554).

These stages read sealed inputs/teacher-run outputs and write new, isolated
directories. They are kept out of run_teacher_analysis.py so that existing
stage method fingerprints, and therefore result reuse, are unaffected.

    python scripts/run_reviewer_revision.py questionnaire-manuscript \
        --config configs/questionnaire_manuscript.local.json --phase screen
    python scripts/run_reviewer_revision.py r1-evidence \
        --config configs/reviewer_r1_revision.local.json
    python scripts/run_reviewer_revision.py r1-models \
        --config configs/reviewer_r1_models.local.json
    python scripts/run_reviewer_revision.py teacher-package \
        --run outputs/revision_runs/<run-id> --models-config configs/reviewer_r1_models.local.json
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from paper_analysis.teacher.state import StageBlockedError  # noqa: E402


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    questionnaire = commands.add_parser(
        "questionnaire-manuscript",
        help="Manuscript-aligned questionnaire sample, inference and reconciliation (Q00-Q10).")
    questionnaire.add_argument("--config", required=True, type=Path)
    questionnaire.add_argument("--outdir", type=Path,
                               help="New directory; default outputs_root/revision_runs/<run-id>/questionnaire_manuscript")
    questionnaire.add_argument("--run-id")
    questionnaire.add_argument("--phase", choices=["screen", "all"], default="all",
                               help="screen: Q01/Q02 only (no sample decision, no R)")
    questionnaire.add_argument("--skip-r", action="store_true",
                               help="Write Python outputs only; R-dependent reconciliation rows are marked not run")
    questionnaire.add_argument("--dry-run", action="store_true")
    evidence = commands.add_parser(
        "r1-evidence",
        help="Reviewer 1 eye/EEG descriptive and companion evidence from sealed outputs (R00-R09).")
    evidence.add_argument("--config", required=True, type=Path)
    evidence.add_argument("--outdir", type=Path,
                          help="New directory; default outputs_root/revision_runs/<run-id>/reviewer_r1_evidence")
    evidence.add_argument("--run-id")
    evidence.add_argument("--skip-r", action="store_true",
                          help="Python tables only; no share-model contrasts or total-power models")
    evidence.add_argument("--dry-run", action="store_true")
    models = commands.add_parser(
        "r1-models",
        help="Reviewer 1 within-person, area-basis, viewing-geometry and first-round evidence (R06e-R15).")
    models.add_argument("--config", required=True, type=Path)
    models.add_argument("--outdir", type=Path,
                        help="New directory; default outputs_root/revision_runs/<run-id>/reviewer_r1_models")
    models.add_argument("--run-id")
    models.add_argument("--skip-r", action="store_true",
                        help="Python tables only (geometry, window in view, R08d, R15); no mixed models")
    models.add_argument("--dry-run", action="store_true")
    pipeline = commands.add_parser("all", help="Run questionnaire, eye/EEG evidence and revision models in order.")
    pipeline.add_argument("--config", required=True, type=Path)
    pipeline.add_argument("--outdir", type=Path, help="Run root, with one subdirectory per stage")
    pipeline.add_argument("--run-id")
    pipeline.add_argument("--resume", action="store_true", help="Reuse verified completed stages for this run")
    pipeline.add_argument("--skip-r", action="store_true")
    pipeline.add_argument("--dry-run", action="store_true")
    package = commands.add_parser(
        "teacher-package",
        help="Export a completed revision run as the supervisor's Stage 1 folder (BAE_Revision); no recomputation.")
    package.add_argument("--run", required=True, type=Path, help="Run root written by the 'all' command")
    package.add_argument("--outdir", type=Path,
                         help="New directory; default BAE_Revision/<run-id> beside the run's revision_runs folder")
    package.add_argument("--models-config", type=Path,
                         help="r1-models config, used only to draw the AOI overlay from the scene files")
    package.add_argument("--rules", type=Path, help="Supervisor's Command 00 text, copied as REVISION_RULES.md")
    package.add_argument("--package-config", type=Path,
                         help="JSON with data_corrections (verification folder), author_confirmations and "
                              "external_work; see paper_analysis.revision.package_records")
    package.add_argument("--keep-participant-ids", action="store_true",
                         help="Keep the original participant codes (default: replace them by P01, P02, ...; the map "
                              "is written beside the package, never inside it)")
    return parser


def _repo_commit() -> str | None:
    try:
        result = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, capture_output=True,
                                text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=REPO_ROOT,
                           capture_output=True, text=True).stdout.strip()
    return result.stdout.strip() + ("+uncommitted changes" if dirty else "")


def _teacher_package(args) -> dict:
    import pandas as pd

    from paper_analysis.revision import teacher_package

    run_root = args.run.resolve()
    if not run_root.is_dir():
        raise StageBlockedError(f"Revision run {run_root} does not exist")
    scenes = None
    if args.models_config:
        from paper_analysis.revision import r1_models

        geometry = run_root / "reviewer_r1_models" / "R11_R12_AOI_area_and_azimuth_by_image.csv"
        if not geometry.is_file():
            raise StageBlockedError(f"{geometry} is missing; the AOI overlay needs the r1-models output")
        images = sorted(pd.read_csv(geometry, encoding="utf-8-sig")["AOIImageID"].astype(str).unique())
        scenes = r1_models.load_scenes(r1_models.load_config(args.models_config), images)
    # Default: beside revision_runs/ in the same outputs root (outside git), named after the run.
    root = run_root.parent.parent if run_root.parent.name == "revision_runs" else REPO_ROOT / "outputs"
    outdir = (args.outdir or root / "BAE_Revision" / run_root.name).resolve()
    from paper_analysis.revision.package_records import load_package_config

    return teacher_package.export(run_root, outdir, scenes=scenes, rules=args.rules, repo_commit=_repo_commit(),
                                  pseudonymize=not args.keep_participant_ids,
                                  package_config=load_package_config(args.package_config))


STAGES = {
    "questionnaire-manuscript": ("paper_analysis.revision.questionnaire_manuscript", "questionnaire_manuscript"),
    "r1-evidence": ("paper_analysis.revision.r1_evidence", "reviewer_r1_evidence"),
    "r1-models": ("paper_analysis.revision.r1_models", "reviewer_r1_models"),
}


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    import importlib

    if args.command == "teacher-package":
        try:
            summary = _teacher_package(args)
        except (StageBlockedError, OSError, ValueError, KeyError) as exc:
            print(f"BLOCKED: {exc}", file=sys.stderr)
            return 2
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0
    try:
        if args.command == "all":
            from paper_analysis.revision import pipeline as stage
            folder = ""
        else:
            module, folder = STAGES[args.command]
            stage = importlib.import_module(module)
        config = stage.load_config(args.config)
        run_id = args.run_id or config.get("run_id")
        if getattr(args, "resume", False) and not (run_id or args.outdir):
            raise StageBlockedError("--resume requires a run ID or --outdir")
        run_id = str(run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
        if run_id in (".", "..") or Path(run_id).name != run_id or ":" in run_id:
            raise StageBlockedError("Use one directory name for --run-id")
        outputs_root = Path(config.get("outputs_root") or REPO_ROOT / "outputs")
        outdir = (args.outdir or outputs_root / "revision_runs" / run_id / folder).resolve()
        phase = getattr(args, "phase", "all")
        needs_r = phase == "all" and not args.skip_r
        if args.command == "all":
            summary = stage.run_all(config, outdir, REPO_ROOT, needs_r=needs_r,
                                    resume=args.resume, dry_run=args.dry_run)
        else:
            checks = stage.preflight(config)
            from paper_analysis.teacher.runtime_lock import validate_analysis
            checks["runtime_lock"] = validate_analysis(config, require_r=needs_r)
            if args.dry_run:
                summary = {"phase": phase, "r_required": needs_r, **checks}
            else:
                options = {"phase": phase} if args.command == "questionnaire-manuscript" else {}
                summary = stage.run(config, outdir, REPO_ROOT, r_required=needs_r, **options)
    except subprocess.CalledProcessError as exc:
        print(f"BLOCKED: R exited with code {exc.returncode}. Inspect the execution logs under {outdir}.",
              file=sys.stderr)
        return 2
    except (StageBlockedError, OSError, ValueError, KeyError) as exc:
        print(f"BLOCKED: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({"outdir": str(outdir), **summary}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
