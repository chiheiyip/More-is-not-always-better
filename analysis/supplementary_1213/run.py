"""Run the 1213 supplementary analyses in their fixed order (see README.md).

Usage:
    python analysis/supplementary_1213/run.py --config configs/supplementary_1213.local.json PART [PART ...]

PART is correction, gap_bounds, transitions, geometry or p25 (or all). Each part writes into a new folder
under the config's ``out_root`` and refuses to run if that folder already holds its tables.
Order matters: geometry needs transitions, p25 needs both.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
PARTS = {
    "correction": ("data_correction", ["data_correction/verify_correction.py"]),
    "gap_bounds": ("gap_bounds", ["01_gaps.py", "02_bound_models.R", "03_descriptives.py"]),
    "transitions": ("transitions_geometry", [f"transitions/{n}" for n in
                                             ("event_audit.py", "sequences.py", "paired.py", "coverage.py")]),
    "geometry": ("transitions_geometry", [f"exploratory/geometry/{n}" for n in
                                          ("fit_geometry.py", "solid_angle.py", "validate.py", "spatial.py",
                                           "fixed.py", "check_fixed.py", "report.py")]),
    "p25": ("p25", [f"exploratory/p25/{n}" for n in
                    ("fit25.py", "patch25.py", "visible25.py", "spot25.py", "candidate25.py",
                     "reviewpoint.py", "summ25.py", "report25.py")]),
}
# Steps that take the WWR levels on the command line (P25: patch25 runs metrics.cv when qc is missing).
LEVEL_ARGS = {"exploratory/p25/patch25.py", "exploratory/p25/visible25.py"}
# The first table each part writes: present means the part already ran into this out_root.
SENTINELS = {"correction": "../correction_recheck.json", "gap_bounds": "B01_gap_by_trial_all684.csv", "transitions": "T01_trial_level.csv",
             "geometry": "G01_geometry_validation.csv", "p25": "qc15.csv"}


def run_part(part: str, config_path: Path, config: dict) -> None:
    folder, steps = PARTS[part]
    out = Path(config["out_root"]) / folder
    if (out / "tables" / SENTINELS[part]).exists():
        raise SystemExit(f"{part}: {out / 'tables'} already holds its tables; use a new out_root")
    env = {**os.environ, "SUPP1213_CONFIG": str(config_path), "PYTHONIOENCODING": "utf-8"}
    for step in steps:
        script = HERE / (f"gap_bounds/{step}" if part == "gap_bounds" else step)
        takes_outdir = part in ("gap_bounds", "correction")
        env["PYTHONPATH"] = os.pathsep.join([str(HERE), str(script.parent)])
        if script.suffix == ".R":
            command = [config["rscript"], str(script), str(out / "local_only" / "bound_model_input.csv"),
                       str(out / "tables"), str(REPO / "analysis" / "r" / "common.R")]
        else:
            command = [sys.executable, "-B", "-X", "utf8", str(script)] + ([str(out)] if takes_outdir else []) \
                + (["15", "45", "75"] if step in LEVEL_ARGS else [])
        print(f"[{part}] {script.relative_to(HERE)}", flush=True)
        if subprocess.run(command, cwd=REPO, env=env).returncode:
            raise SystemExit(f"{part}: {script.name} failed")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("parts", nargs="+", choices=[*PARTS, "all"])
    args = parser.parse_args(argv)
    config_path = args.config.resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    missing = [k for k in ("data_root", "run_local", "package_dir", "code_map", "correction_dir",
                           "python02_dir", "out_root", "rscript") if not config.get(k)]
    if missing:
        raise SystemExit(f"config lacks {', '.join(missing)}")
    if ("correction" in args.parts or "all" in args.parts) and not (config.get("backup_dir")
                                                                    and config.get("eye_data_dir")):
        raise SystemExit("the correction part needs backup_dir and eye_data_dir in the config")
    for part in (list(PARTS) if "all" in args.parts else args.parts):
        run_part(part, config_path, config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
