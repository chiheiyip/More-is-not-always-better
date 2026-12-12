"""Standalone redraw scripts for the teacher package.

Each script is written next to the step's workbook and reads only its own
``FigXX_Data`` sheet, so a figure can be redrawn without the repository and
without rerunning any statistics.
"""
from __future__ import annotations

from string import Template

HEADER = Template('''"""Redraw $fig from $xlsx (sheet $sheet). Reads the workbook only; no statistics are rerun.

Usage: python $script
Outputs: ../Figures/$fig.svg, .pdf and .png (600 dpi).
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

STEP = Path(__file__).resolve().parent.parent
DATA = pd.read_excel(STEP / "$xlsx", sheet_name="$sheet")
OUT = STEP / "Figures"
OUT.mkdir(exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.spines.top": False,
                     "axes.spines.right": False, "svg.fonttype": "none", "pdf.fonttype": 42})
COLORS = {"Table": "#4C72B0", "Window": "#DD8452", "Remainder": "#8C8C8C", "C0": "#4C72B0", "C1": "#C44E52"}
WWR = ["WWR15", "WWR45", "WWR75"]


def save(fig, name="$fig"):
    for ext in ("svg", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", dpi=600, bbox_inches="tight")
    plt.close(fig)


''')

BODIES = {
    "stacked_share_seconds": '''
panels = [("share_100pct", "Share of valid scene fixation time"), ("absolute_seconds", "Fixation time (s)")]
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
for ax, (panel, label) in zip(axes, panels):
    sub = DATA.loc[DATA["Panel"].eq(panel)].sort_values(["ConditionOrder", "ComponentOrder"])
    conditions = sub.drop_duplicates("Condition").sort_values("ConditionOrder")["Condition"].tolist()
    bottom = np.zeros(len(conditions))
    for component in ["Table", "Window", "Remainder"]:
        values = sub.loc[sub["Component"].eq(component)].set_index("Condition").reindex(conditions)["Mean"]
        values = values.to_numpy(float) * (100 if panel == "share_100pct" else 1)
        ax.bar(conditions, values, bottom=bottom, color=COLORS[component], label=component, width=0.7)
        bottom = bottom + np.nan_to_num(values)
    ax.set_ylabel(label + (" (%)" if panel == "share_100pct" else ""))
    ax.tick_params(axis="x", rotation=45)
axes[0].legend(frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(1.0, 1.0))
fig.tight_layout()
save(fig)
''',
    "condition_means_ci": '''
measures = DATA.drop_duplicates("Measure").sort_values("MeasureOrder")[["Measure", "MeasureLabel"]].to_numpy()
fig, axes = plt.subplots(1, len(measures), figsize=(2.4 * len(measures), 2.6), squeeze=False)
for ax, (measure, label) in zip(axes[0], measures):
    sub = DATA.loc[DATA["Measure"].eq(measure)]
    for offset, complexity in ((-0.08, "C0"), (0.08, "C1")):
        part = sub.loc[sub["Complexity"].eq(complexity)].set_index("WWR").reindex(WWR)
        x = np.arange(len(WWR)) + offset
        ax.errorbar(x, part["Mean"], yerr=[part["Mean"] - part["CI95Low"], part["CI95High"] - part["Mean"]],
                    fmt="o", ms=3.5, capsize=2, lw=0.8, color=COLORS[complexity], label=complexity)
    ax.set_xticks(range(len(WWR)), WWR)
    ax.set_title(label, fontsize=8)
axes[0][0].legend(frameon=False, fontsize=7)
fig.tight_layout()
save(fig)
''',
    "bar_by_image": '''
images = DATA.drop_duplicates("AOIImageID").sort_values("ImageOrder")["AOIImageID"].tolist()
fig, ax = plt.subplots(figsize=(6.4, 2.8))
width = 0.25
for i, category in enumerate(["Table", "Window", "Equipment"]):
    sub = DATA.loc[DATA["AOICategory"].eq(category)].set_index("AOIImageID").reindex(images)
    ax.bar(np.arange(len(images)) + (i - 1) * width, 100 * sub["PixelAreaShare"], width,
           label=category, color={"Table": "#4C72B0", "Window": "#DD8452", "Equipment": "#55A868"}[category])
labels = DATA.drop_duplicates("AOIImageID").sort_values("ImageOrder")["Label"].tolist()
ax.set_xticks(range(len(images)), labels, rotation=45, ha="right")
ax.set_ylabel("AOI pixels / valid scene pixels (%)")
ax.legend(frameon=False, fontsize=7)
fig.tight_layout()
save(fig)
''',
    "zero_share_by_condition": '''
conditions = DATA.drop_duplicates("Condition").sort_values("ConditionOrder")["Condition"].tolist()
fig, ax = plt.subplots(figsize=(4.8, 2.6))
for i, aoi in enumerate(["Table", "Window"]):
    sub = DATA.loc[DATA["AOI"].eq(aoi)].set_index("Condition").reindex(conditions)
    ax.bar(np.arange(len(conditions)) + (i - 0.5) * 0.38, sub["ZeroPercent"], 0.38, label=aoi, color=COLORS[aoi])
ax.set_xticks(range(len(conditions)), conditions, rotation=45)
ax.set_ylabel("Trials with zero fixation (%)")
ax.legend(frameon=False, fontsize=7)
fig.tight_layout()
save(fig)
''',
    "aoi_overlay": '''
from PIL import Image

rows = DATA.sort_values("ImageOrder")
fig, axes = plt.subplots(2, 3, figsize=(9, 3.6))
for ax, (_, row) in zip(axes.ravel(), rows.drop_duplicates("AOIImageID").iterrows()):
    sub = rows.loc[rows["AOIImageID"].eq(row["AOIImageID"])]
    base = sub["BaseImage"].dropna()
    if len(base) and (STEP / base.iloc[0]).is_file():
        ax.imshow(Image.open(STEP / base.iloc[0]).convert("RGB"))
    for _, layer in sub.iterrows():
        mask = np.asarray(Image.open(STEP / layer["MaskFile"]).convert("L")) > 0
        ax.contour(mask, levels=[0.5], colors=[layer["Color"]], linewidths=0.6)
    if pd.notna(row.get("ForwardX_px")):
        ax.axvline(row["ForwardX_px"], color="white", lw=0.6, ls="--")
    ax.set_title(row["Label"], fontsize=7)
    ax.set_axis_off()
fig.tight_layout()
save(fig)
''',
    "flow": '''
import textwrap
nodes = DATA.sort_values("Order")
n = len(nodes)
fig, ax = plt.subplots(figsize=(4.2, 1.1 * n + 0.4))
ax.set_axis_off()
ax.set_xlim(0, 1)
ax.set_ylim(-0.5, n - 0.5)
for i, (_, node) in enumerate(nodes.iterrows()):
    y = n - 1 - i
    label = textwrap.fill(str(node["Node"]), 38)
    text = f"{label}\\n{int(node['Participants'])} participants, {int(node['Trials'])} trials"
    ax.text(0.5, y, text, ha="center", va="center", fontsize=7,
            bbox=dict(boxstyle="round", fc="#F2F2F2", ec="#666666", lw=0.6))
    if i:
        ax.annotate("", xy=(0.5, y + 0.3), xytext=(0.5, y + 0.7), arrowprops=dict(arrowstyle="->", lw=0.6))
save(fig)
''',
    "retention_heatmap": '''
rows = DATA.sort_values("ConditionOrder")
conditions = rows.drop_duplicates("Condition")["Condition"].tolist()
rounds = sorted(rows["Block"].astype(str).unique())
grid = rows.pivot(index="Condition", columns="Block", values="RetentionPercent").reindex(conditions)
fig, ax = plt.subplots(figsize=(3.2, 3.0))
image = ax.imshow(grid.to_numpy(float), vmin=0, vmax=100, cmap="viridis", aspect="auto")
for i, condition in enumerate(conditions):
    for j, block in enumerate(grid.columns):
        cell = rows.loc[rows["Condition"].eq(condition) & rows["Block"].eq(block)].iloc[0]
        ax.text(j, i, f"{cell['IncludedTrials']:.0f}/{cell['RegisteredTrials']:.0f}\\n{cell['RetentionPercent']:.1f}%",
                ha="center", va="center", fontsize=6, color="white" if cell["RetentionPercent"] < 60 else "black")
ax.set_xticks(range(len(grid.columns)), [f"Round {b}" for b in grid.columns])
ax.set_yticks(range(len(conditions)), conditions)
fig.colorbar(image, ax=ax, label="Retained (%)")
fig.tight_layout()
save(fig)
''',
    "reasons_stacked": '''
conditions = DATA.drop_duplicates("Condition").sort_values("ConditionOrder")["Condition"].tolist()
reasons = DATA.groupby("Reason")["Trials"].sum().sort_values(ascending=False).index.tolist()
fig, ax = plt.subplots(figsize=(5.6, 2.8))
bottom = np.zeros(len(conditions))
cmap = plt.get_cmap("tab10")
for i, reason in enumerate(reasons):
    values = DATA.loc[DATA["Reason"].eq(reason)].groupby("Condition")["Trials"].sum().reindex(conditions).fillna(0)
    ax.bar(conditions, values, bottom=bottom, label=reason, color=cmap(i % 10))
    bottom = bottom + values.to_numpy()
ax.set_ylabel("Excluded trials (reason mentions)")
ax.tick_params(axis="x", rotation=45)
ax.legend(frameon=False, fontsize=6, loc="upper left", bbox_to_anchor=(1.0, 1.0))
fig.tight_layout()
save(fig)
''',
    "tracking_distribution": '''
fig, ax = plt.subplots(figsize=(4.2, 2.6))
bins = np.linspace(0, 1, 41)
for retained, color in ((True, "#4C72B0"), (False, "#C44E52")):
    values = DATA.loc[DATA["Retained"].eq(retained), "ValidTrackingRatio"].dropna()
    ax.hist(values, bins=bins, alpha=0.7, color=color, label="retained" if retained else "not retained")
threshold = DATA["Threshold"].dropna().iloc[0]
ax.axvline(threshold, color="black", lw=0.8, ls="--")
ax.text(threshold, ax.get_ylim()[1] * 0.95, f" {threshold:.0%} threshold", fontsize=7, va="top")
ax.set_xlabel("Valid tracking ratio (trials with a computable ratio)")
ax.set_ylabel("Trials")
ax.legend(frameon=False, fontsize=7)
fig.tight_layout()
save(fig)
''',
    "forest": '''
rows = DATA.loc[DATA["Status"].astype(str).str.startswith("estimated")].copy()
outcomes = rows.drop_duplicates("Outcome")["Outcome"].tolist()
if not outcomes:
    fig, ax = plt.subplots(figsize=(4, 1))
    ax.set_axis_off()
    ax.text(0.5, 0.5, "No estimable effects in this layer", ha="center", transform=ax.transAxes)
    save(fig)
    raise SystemExit
fig, axes = plt.subplots(1, len(outcomes), figsize=(2.3 * len(outcomes), 0.4 + 0.35 * rows["Effect"].nunique()),
                         squeeze=False)
for ax, outcome in zip(axes[0], outcomes):
    sub = rows.loc[rows["Outcome"].eq(outcome)]
    effects = sub.drop_duplicates("Effect")["Effect"].tolist()
    for offset, sample, color in ((-0.12, "full", "#4C72B0"), (0.12, "first_round", "#DD8452")):
        part = sub.loc[sub["Sample"].eq(sample)].set_index("Effect").reindex(effects)
        y = np.arange(len(effects)) + offset
        supplementary = part["Status"].astype(str).str.contains("supplementary").any()
        label = {"full": "full sample", "first_round": "round 1"}[sample] + (" (supplementary refit)" if supplementary else "")
        ax.errorbar(part["Estimate"], y, xerr=[part["Estimate"] - part["CI_low"], part["CI_high"] - part["Estimate"]],
                    fmt="o", ms=3, capsize=2, lw=0.8, color=color, label=label)
    ax.axvline(0, color="#999999", lw=0.6)
    ax.set_yticks(range(len(effects)), effects)
    ax.set_ylim(-0.6, len(effects) - 0.4)
    ax.set_title(f"{outcome}\\n({sub['Scale'].iloc[0]})", fontsize=7)
handles, labels = axes[0][0].get_legend_handles_labels()
fig.legend(handles, labels, frameon=False, fontsize=6, loc="lower center", ncol=2)
fig.tight_layout(rect=(0, 0.1, 1, 1))
save(fig)
''',
    "s3_distribution": '''
fig, ax = plt.subplots(figsize=(3.8, 2.4))
for offset, sample, color in ((-0.2, "questionnaire_all", "#8C8C8C"), (0.2, "matched_eye_trials", "#4C72B0")):
    sub = DATA.loc[DATA["Sample"].eq(sample)].sort_values("S3")
    ax.bar(sub["S3"] + offset, sub["Percent"], 0.4, color=color, label=sample)
ax.set_xticks(range(1, 8))
ax.set_xlabel("S3 rating (1-7)")
ax.set_ylabel("Trials (%)")
ax.legend(frameon=False, fontsize=7)
fig.tight_layout()
save(fig)
''',
}


def script_text(kind: str, *, fig: str, xlsx: str, sheet: str) -> str:
    return HEADER.substitute(fig=fig, xlsx=xlsx, sheet=sheet, script=f"{fig}.py") + BODIES[kind].lstrip("\n")
