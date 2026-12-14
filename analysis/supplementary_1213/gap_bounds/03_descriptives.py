"""B02b (gap by condition) and B02 (paired WWR75 - WWR15 seconds under the bounds).

The original tables were computed inline after 01_gaps.py; this script rebuilds them from
01_gaps.py's model input. B02b: trial means per condition on the 434 primary trials.
B02: participant x condition means, WWR75 minus WWR15 within each equipment level for
participants with both, mean +- 1.96 SE (normal approximation; descriptive).

Usage: python 03_descriptives.py <outdir>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

MEASURES = {"window s": "Window_s", "table s": "Table_s", "offmap fix est s": "OffMapFixation_est_s",
            "gap s": "Gap_s", "window+offmap upper s": "WindowOffmap_s", "window+allgap extreme s": "WindowGap_s"}


def main(outdir: Path) -> None:
    data = pd.read_csv(outdir / "local_only" / "bound_model_input.csv", encoding="utf-8-sig")
    data["WindowOffmap_s"] = data["Window_s"] + data["OffMapFixation_est_s"]
    data["WindowGap_s"] = data["Window_s"] + data["Gap_s"]
    columns = ["Gap_s", "GapFraction", "OffMapFixation_est_s", "Window_s", "Table_s", "ValidSceneFixation_s"]
    by = data.groupby(["Complexity", "WWR"])
    b02b = by[columns].mean().reset_index()
    b02b.insert(2, "trials", by.size().to_numpy())
    b02b.insert(3, "participants", by["code"].nunique().to_numpy())
    b02b.to_csv(outdir / "tables" / "B02b_gap_by_condition_primary434.csv", index=False, encoding="utf-8-sig")
    means = data.groupby(["code", "Complexity", "WWR"])[list(MEASURES.values())].mean()
    rows = []
    for complexity in ("C0", "C1"):
        sub = means.xs(complexity, level="Complexity")
        for label, column in MEASURES.items():
            wide = sub[column].unstack("WWR")[["WWR15", "WWR75"]].dropna()
            diff = wide["WWR75"] - wide["WWR15"]
            half = 1.96 * diff.std(ddof=1) / np.sqrt(len(diff))
            rows.append({"Complexity": complexity, "measure": label, "pairs": len(diff), "mean": diff.mean(),
                         "lo": diff.mean() - half, "hi": diff.mean() + half})
    pd.DataFrame(rows).to_csv(outdir / "tables" / "B02_paired_W75_minus_W15_seconds_bounds.csv", index=False,
                              encoding="utf-8-sig")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
