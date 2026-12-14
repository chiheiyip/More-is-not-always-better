"""Off-map gap time per trial for the 1213 corrected eye data, and bound scenarios.

A gap is a jump between consecutive rows of the aSee mapped CSV larger than
GAP_MS (the nominal sample interval is 4 ms in every file). In the P25 check all
85 long-record fixations missing from the mapped CSV fell inside such gaps, so
gap time is treated as time when gaze could not be mapped onto the fixed scene
image. Gap time also contains saccades, blinks and any other dropped rows: it
is an upper bound on off-map viewing, not a measurement of it.

Usage: python -I 01_gaps.py <outdir>   (paths from $SUPP1213_CONFIG; see ../README.md)
"""
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CONFIG = json.loads(Path(os.environ["SUPP1213_CONFIG"]).read_text(encoding="utf-8"))
RUN = Path(CONFIG["run_local"])
MAPPING = Path(json.loads((RUN / "eye.json").read_text(encoding="utf-8"))["trial_order_mapping"])
PLAN = Path(CONFIG["correction_dir"]) / "CSV_SHA256_plan.csv"
STAGE2 = RUN / "02_eye_stage2" / "eye_stage2_model_input.csv"
SECONDS = RUN / "revision_run" / "reviewer_r1_evidence" / "R01b_fixation_seconds_trial_level.csv"
NOMINAL_S = 0.004
GAP_S = 0.012
KEYS = ["Participant", "GlobalTrialOrder"]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def gap_metrics(path: Path) -> dict:
    stamp = pd.read_csv(path, usecols=["Recording Time Stamp[ms]"])["Recording Time Stamp[ms]"]
    t = pd.to_numeric(stamp, errors="raise").to_numpy() / 1000.0
    dt = np.diff(t)
    if (dt < 0).any():  # five files carry one repeated stamp each; none run backwards
        raise ValueError(f"decreasing timestamps in {path.name}")
    gap = dt[dt > GAP_S]
    return {
        "Rows": len(t),
        "RepeatedStamps": int((dt == 0).sum()),
        "MedianInterval_ms": float(np.median(dt) * 1000),
        "Span_s": float(t[-1] - t[0]),
        "Gap_s": float((gap - NOMINAL_S).sum()),
        "GapCount": int(gap.size),
        "Gap_over500ms_s": float((gap[gap > 0.5] - NOMINAL_S).sum()),
        "LongestGap_s": float(gap.max()) if gap.size else 0.0,
    }


def main(outdir: Path) -> None:
    (outdir / "local_only").mkdir(parents=True, exist_ok=True)
    (outdir / "tables").mkdir(parents=True, exist_ok=True)
    mapping = pd.read_excel(MAPPING)
    plan = pd.read_csv(PLAN)
    stage2 = pd.read_csv(STAGE2)
    seconds = pd.read_csv(SECONDS)

    rows = []
    for record in mapping.itertuples(index=False):
        path = Path(record.CSVFile)
        rows.append({"Participant": record.Participant, "GlobalTrialOrder": record.GlobalTrialOrder,
                     "sha256": sha256(path), **gap_metrics(path)})
    gaps = pd.DataFrame(rows)

    # The files read must be exactly the 684 corrected 1213 files.
    if set(gaps.sha256) != set(plan["new"]) or gaps.sha256.nunique() != 684:
        raise SystemExit("mapped CSV hashes do not equal the 1213 corrected set")
    code = plan.set_index("new")[["code", "trial"]]
    gaps = gaps.join(code, on="sha256")
    if not (gaps.trial == gaps.GlobalTrialOrder).all():
        raise SystemExit("hash-derived trial order disagrees with the mapping")

    data = stage2.merge(gaps, on=KEYS, how="left", validate="one_to_one")
    data = data.merge(seconds.drop(columns=["WWR", "Complexity", "Block"]), on=KEYS, how="left",
                      validate="one_to_one")
    primary = data[data.IncludedPrimary.astype(str).str.lower().eq("true")].copy()
    if len(primary) != 434 or primary.Participant.nunique() != 47 or primary.Table_s.isna().any():
        raise SystemExit("primary sample is not 47 participants / 434 trials with seconds")

    # Consistency: the shares used in the models are the seconds over the valid-scene denominator.
    v = primary.ValidSceneFixation_s
    qa = {
        "max_abs_TableShare_minus_seconds": float((primary.TableShare - primary.Table_s / v).abs().max()),
        "max_abs_WindowShare_minus_seconds": float((primary.WindowShare - primary.Window_s / v).abs().max()),
        "max_abs_span_minus_RecordingDuration_s": float((primary.Span_s - primary.RecordingDuration_s).abs().max()),
        "median_interval_ms_values": sorted(set(np.round(data.MedianInterval_ms, 6))),
    }

    # Fixation fraction of the mapped (non-gap) time, used to turn gap time into fixation time.
    mapped_s = primary.Span_s - primary.Gap_s
    primary["FixationFraction"] = (primary.AllFixations_s / mapped_s).clip(upper=1.0)
    off_fix = primary.FixationFraction * primary.Gap_s
    primary["OffMapFixation_est_s"] = off_fix
    t, w = primary.Table_s, primary.Window_s
    scenarios = {
        # off-map fixations are neither table nor window
        "S1_offmap_other": (t / (v + off_fix), w / (v + off_fix)),
        # every estimated off-map fixation is on the window
        "S2_offmap_window": (t / (v + off_fix), (w + off_fix) / (v + off_fix)),
        # all gap time, including saccades and blinks, is window fixation
        "S3_allgap_window": (t / (v + primary.Gap_s), (w + primary.Gap_s) / (v + primary.Gap_s)),
    }
    for name, (table_share, window_share) in scenarios.items():
        primary[f"TableShare_{name}"] = table_share
        primary[f"WindowShare_{name}"] = window_share
        primary[f"RawCompetition_{name}"] = table_share - window_share
    primary["GapFraction"] = primary.Gap_s / primary.Span_s

    model_cols = ["Participant", "GlobalTrialOrder", "code", "WWR", "Complexity", "Gender", "ExperienceGroup",
                  "Block", "PositionWithinBlockCentered", "OrderGroup", "TableShare", "WindowShare",
                  "RawCompetition", "Gap_s", "GapFraction", "OffMapFixation_est_s", "FixationFraction",
                  "Table_s", "Window_s", "ValidSceneFixation_s", "Span_s"]
    model_cols += [c for c in primary.columns if any(c.endswith(s) for s in scenarios)]
    primary[model_cols].to_csv(outdir / "local_only" / "bound_model_input.csv", index=False, encoding="utf-8-sig")
    keep = ["code", "GlobalTrialOrder", "WWR", "Complexity", "Block", "IncludedPrimary", "ValidTrackingRatio",
            "Rows", "MedianInterval_ms", "Span_s", "Gap_s", "GapCount", "Gap_over500ms_s", "LongestGap_s"]
    data[keep].sort_values(["code", "GlobalTrialOrder"]).to_csv(
        outdir / "tables" / "B01_gap_by_trial_all684.csv", index=False, encoding="utf-8-sig")
    (outdir / "local_only" / "prep_QA.json").write_text(json.dumps(qa, indent=2), encoding="utf-8")
    print(json.dumps(qa, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
