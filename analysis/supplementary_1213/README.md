# 1213 supplementary analyses

Analyses done after the 1213 correction of the eye files, outside the revision pipeline
(`scripts/run_reviewer_revision.py`). They were written as working scripts in the data folder and
are kept here so that every number given to the supervisor can be rerun from the repository.
The computations are unchanged from those scripts; only the way paths are found differs (all from
one config). Outputs never enter the repository.

```powershell
python analysis/supplementary_1213/run.py --config configs/supplementary_1213.local.json all
```

The config (template: `configs/supplementary_1213.example.json`) names the revision run, the
teacher package (for its AOI masks and participant code map), the correction record and a new
output folder. Tables carry the package participant codes (`code`), never original identifiers;
`local_only/` folders under the output hold intermediate files and stay with the authors.

## Parts and the supervisor's Stage 1 boundary

| Part | Folder | Tables | Boundary |
|---|---|---|---|
| `correction` | `data_correction/` | correction_recheck.json | Audit. Rehashes the backup and current eye files and checks them against the correction record (`verification.json`, `CSV_SHA256_plan.csv`) that the package discloses. |
| `gap_bounds` | `gap_bounds/` | B01-B06 (B02, B02b from `03_descriptives.py`) | Supplementary (R1-6). Gaps from per-sample timestamps; Family A refitted with off-map time assigned three ways. |
| `transitions` | `transitions/` | T01-T08 | Supplementary (R1-1, R1-3). Fixation-to-fixation transitions into the window; no geometry. |
| `geometry` | `exploratory/geometry/` | G01-G07, S01-S04, area_model | **Exploratory, beyond the Stage 1 boundary.** Fits a panorama-to-base-image projection (`fit_geometry.py`), then solid-angle areas (G) and AOI boundaries held at the 75% footprint (S). The supervisor excluded projection recovery and solid-angle correction from Stage 1. |
| `p25` | `exploratory/p25/` | P25 tables | **Exploratory, beyond the Stage 1 boundary.** Scene-video registration for one participant; uses the scene recording and the fitted geometry. |

Order: `transitions` before `geometry` (G04 reads T04; S uses the checked events), both before
`p25`. `gap_bounds` is independent.

Notes
- `transitions/coverage.py` is the T07/T08 part of the original `check_fixed.py`, split off because
  it does not need the fitted geometry; `exploratory/geometry/check_fixed.py` keeps the S04 part.
- `verify25.py` of the P25 work is not included. In the original run it computed `metrics.cv`, then
  `check()` (the `events*.csv` tables) and a landmark check whose output was set aside as a draft;
  `patch25.py` then added the patch check. Its `check()` is identical to `patch25.py`'s, so
  `patch25.py` here runs `cv` (if needed), `check()` and the patch check, for 15, 45 and 75.
- `fit25.py` sets the WWR15 clip start to 753.333 s by hand (incomplete first frames), as in the
  original run.

## 中文说明

1213 眼动更正后在修订流程之外做的补充分析，原为数据目录中的工作脚本，迁入仓库以便老师包中的每个数字都能从仓库重跑。计算逻辑未改，仅路径改由同一配置文件给出。断档界值与注视转移属于补充分析；几何拟合（立体角、75% 固定边界）与 P25 动态视野属于探索性分析，超出老师第一阶段边界（不做投影恢复、不做立体角校正），只作内部核对。
