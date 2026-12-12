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
"""
from __future__ import annotations

import argparse
import json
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
    return parser


STAGES = {
    "questionnaire-manuscript": ("paper_analysis.revision.questionnaire_manuscript", "questionnaire_manuscript"),
    "r1-evidence": ("paper_analysis.revision.r1_evidence", "reviewer_r1_evidence"),
    "r1-models": ("paper_analysis.revision.r1_models", "reviewer_r1_models"),
}


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    import importlib

    module, folder = STAGES[args.command]
    stage = importlib.import_module(module)
    phase = getattr(args, "phase", "all")

    config = stage.load_config(args.config)
    run_id = args.run_id or config.get("run_id") or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    outputs_root = Path(config.get("outputs_root") or REPO_ROOT / "outputs")
    outdir = (args.outdir or outputs_root / "revision_runs" / str(run_id) / folder).resolve()
    needs_r = phase == "all" and not args.skip_r
    try:
        checks = stage.preflight(config)
        from paper_analysis.teacher.runtime_lock import validate_analysis
        checks["runtime_lock"] = validate_analysis(config, require_r=needs_r)
        if args.dry_run:
            print(json.dumps({"outdir": str(outdir), "phase": phase, "r_required": needs_r, **checks},
                             ensure_ascii=False, indent=2, default=str))
            return 0
        options = {"phase": phase} if args.command == "questionnaire-manuscript" else {}
        summary = stage.run(config, outdir, REPO_ROOT, r_required=needs_r, **options)
    except StageBlockedError as exc:
        print(f"BLOCKED: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({"outdir": str(outdir), **summary}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
