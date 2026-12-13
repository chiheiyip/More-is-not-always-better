# Reviewer round 1 revision (BAE-D-26-09554)

Evidence for the first-round reviews is produced by `scripts/run_reviewer_revision.py`.
It is deliberately separate from `run_teacher_analysis.py`: new stages read
inputs or sealed teacher-run outputs, write new directories, and never refit or
overwrite primary models. Existing stage method fingerprints are untouched, so
`--reuse-valid` keeps working for the established stages.

## One run for all three stages

Copy `configs/questionnaire_manuscript.example.json` to `configs/revision.local.json`.
Add the top-level `eye_stage2_dir`, `scene_aoi_mapping`, `eeg_denominator_dir`,
`r1_evidence` and `r1_models` settings from the two reviewer examples. Resolve all
placeholders before running. Paths are relative to the config. Use the original
sealed eye stage 2 directory with its full model inputs and the formal No-HF
run for EEG. The program supplies the Q03 and Q05 paths automatically.

```powershell
.venv-analysis\Scripts\python.exe scripts/run_reviewer_revision.py all --config configs/revision.local.json --run-id check01 --dry-run
.venv-analysis\Scripts\python.exe scripts/run_reviewer_revision.py all --config configs/revision.local.json --run-id check01
.venv-analysis\Scripts\python.exe scripts/run_reviewer_revision.py all --config configs/revision.local.json --run-id check01 --resume
```

A dry run checks prerequisites without creating a result directory. Each completed
stage is promoted from a unique working directory. Failed attempts retain their
logs in hidden directories. Resume checks the run configuration, numerical
environment, source code, input files (including AOI and raw tracking files)
and completed outputs. Use a new ID after any change. Resume restarts an
interrupted stage from its beginning. Keep all local settings and outputs private.

Inspect `revision_summary.json` and `reviewer_evidence.csv` at the run root.
Execution status, agreement with the manuscript, author confirmation of the
questionnaire sample and measurement availability are separate checks.
`AVAILABLE_FOR_REVIEW` only indicates that the mapped files exist.
`--skip-r` is for a Python smoke test. Runs with fewer than 5,000 bootstrap
draws are also marked as limited.

Study conventions to verify against acquisition records:

- Panorama horizontal centre = the participant's forward direction at scene onset.
- Participants sat on a swivel chair at a fixed position (no translation).
- The intended start orientation was common to all six conditions. The AOI azimuth comparison only checks image alignment when projection is known.

### Terminology: "exercise frequency" in the manuscript = `ExperienceGroup` (Q1.4)

Every model in this repository and in the manuscript groups participants by
`ExperienceGroup`, which the repository Q1.4 rule derives from the
table-tennis participation-frequency item: "never or rarely" and "occasionally"
→ Low, "sometimes" and "often" → High. The manuscript calls this factor the
**exercise-frequency group** (Section 2.2, Table A.1; 30 Low / 23 High). The
README's "Q1.5 exercise frequency" is a different questionnaire item. It
enters no model, and none of the revision stages read it. When answering
Reviewer 2's exercise-frequency question, refer to the Q1.4 factor and keep
the manuscript wording consistent. Three checks guard the link:

- Batch 0 reads each participant's Q1.4 answer as one of four levels
  (`never_or_rarely`, `occasionally`, `sometimes`, `often`). It stops if the
  registered `ExperienceGroup` is not the 2/2 split of that answer. The
  registry keeps an explicit `ExperienceGroup` column as given, so a group
  built from another item would otherwise go unnoticed.
- Batch 0 reconciles the four levels with Table A.1 (`Sample|ExperienceLevel|…`;
  set `sample.experience_level` in the config, e.g. 9 / 21 / 15 / 8) and uses
  them as an extra constraint in the exclusion reconstruction.
- Batch 2 stops if any participant's group differs between the eye, EEG and
  questionnaire samples (R15c).

## Batch 0 — questionnaire analysis aligned with the manuscript

The manuscript reports S1–S5 for 53 participants / 636 trials after
response-validity screening. The older teacher workflow analysed the 42-person
EEG-valid cohort (`complete.py`, `Questionnaire_42_*`), which is neither the
manuscript sample nor the current No-HF EEG cohort (43 participants). Those
outputs are retained for provenance but superseded for questionnaire inference
by `questionnaire-manuscript`.

The exclusion list and the original questionnaire scripts are not available.
The stage therefore (a) reconstructs the exclusion from the statistics the
manuscript reports and (b) reconciles every recomputed value with the printed
manuscript value. Reconciliation only reports agreement; no specification is
changed to obtain a match.

| Output | Content |
|---|---|
| `Q01_response_validity_indicators.csv` | Duration, duplicate submissions, missingness, straight-lining indicators for every respondent; configured thresholds only |
| `Q02_reconstructed_exclusion_candidates.csv`, `Q02_reconstruction_summary.json` | Every k-participant exclusion whose remaining sample reproduces the reported counts and Table 1 statistics within printed precision (57 choose 4 = 395,010 subsets, < 1 s) |
| `Q02b_candidate_validity_indicators.csv` | Q01 indicators of the candidate exclusions, to identify the screening rule |
| `Q03_sample_decision.csv` | Configured decision: `explicit` list, `reconstructed_unique` (labelled, confirmation pending) or `none` |
| `Q04a`–`Q04f` | Table 1, Table A.1, sex/group/sequence counts (R1-6), sex × group, Fig. B.1/B.2 profiles, condition cells |
| `Q05a`–`Q05e` | LMM diagnostics, fixed effects, omnibus tests, EMMs (incl. rounds, Fig. B.3), contrasts with 95% CI and Holm families |
| `Q06a`–`Q06e` | CR2 fixed effects and CR2/HTZ marginal contrasts, participant-cluster bootstrap (5,000), cumulative-link mixed models |
| `Q07a`–`Q07c` | WWR × ExperienceGroup (Q1.4; manuscript "exercise frequency") post hoc, gender-sensitivity models, Fisher exact test |
| `Q08a`–`Q08b` | Round/position/sequence/gender terms with Holm; conditional round-interaction models |
| `Q09_manuscript_reconciliation.csv` | Manuscript value, computed value, tolerance, match/mismatch |
| `Q09b_holm_family_diagnostic.csv`, `Q09c_holm_family_by_key.csv` | Which multiplicity scheme reproduces the printed adjusted p values: every `LMM|…|p_holm` target re-adjusted from the unadjusted p values under each p source (Kenward–Roger t, asymptotic z, CR2) × family (registered, all-15 WWR, same contrast across outcomes, all contrasts within outcome, Tukey within outcome, unadjusted); diagnostic only |
| `Q10_registry_eeg_valid_check.csv` | Whether the registry EEG-valid flag still reflects the pre-No-HF cohort |

The default `questionnaire_manuscript.holm_family.wwr` value is
`same_contrast_across_outcomes`: each WWR pair is Holm-adjusted across the
five outcomes S1-S5. The configuration also accepts `within_outcome` (three
WWR comparisons per item) and `all15`. The same setting applies to LMM, CR2
and ordinal WWR contrasts. Q05e also reports the within-three, across-five
and all-15 adjustments (`p.value.holm.wwr_within3`, `_across5`, `_all15`).
Other contrast families are unchanged.

Why this default: the manuscript's questionnaire Methods (2.7.3) say only
"within prespecified families of questionnaire tests". "Separately within
outcome" is the eye-tracking rule (2.7.2), not a statement about S1-S5. Every
other questionnaire family (complexity, group, temporal terms) is the same
contrast or term across S1-S5, so the WWR family follows the same design.
The default was set from that design, not from which variant matches more
printed values. Q09b and Q09c still compare every alternative against the
printed targets without changing the analysis; `Registered` marks the
configured family. State the family explicitly in the Methods. Changing the
degrees-of-freedom method requires a separate model run.

### Running locally

1. Copy `configs/questionnaire_manuscript.example.json` to
   `configs/questionnaire_manuscript.local.json` (git-ignored) and fill the
   inputs and the manuscript values exactly as printed.
2. CLMM needs the R package `ordinal`, which is outside the registered primary
   lock. Install it once into a **separate** library, so the locked library is
   never modified:

   ```powershell
   scripts\portable_rscript.cmd scripts\install_revision_r_packages.R .r-env\revision-library
   ```

   Then set `"revision_r_library": "../.r-env/revision-library"` in the local
   config. The analysis appends that folder *after* the locked library, so
   lme4, Matrix, emmeans and every other locked package keep their locked
   versions; `revision_packages_record.json` and `Q06d` record the ordinal
   version. Without it `Q06d` records `blocked_missing_package` with the
   library paths searched; nothing else is affected.
3. Screen and reconstruct (no sample decision, no R):

   ```powershell
   python scripts/run_reviewer_revision.py questionnaire-manuscript --config configs/questionnaire_manuscript.local.json --phase screen
   ```

4. Review `Q02`. Put the confirmed participants under `exclusion.participants`
   (mode `explicit`), or use `reconstructed_unique` if Q02 has exactly one
   candidate and the authors accept it provisionally.
5. Full run (the 5,000-draw bootstrap takes about one hour):

   ```powershell
   python scripts/run_reviewer_revision.py questionnaire-manuscript --config configs/questionnaire_manuscript.local.json --dry-run
   python scripts/run_reviewer_revision.py questionnaire-manuscript --config configs/questionnaire_manuscript.local.json
   ```

Each run writes to a new `revision_runs/<run-id>/questionnaire_manuscript`
directory; a non-empty directory is never overwritten.

## Batch 1 — Reviewer 1 eye-tracking and EEG evidence

`r1-evidence` reads the sealed teacher-run eye stage 2 directory and the formal
`10_eeg_denominator_sensitivity` directory. Descriptives use participant ×
condition means, then condition means with t-based 95% CIs (the manuscript's
Fig. 7 convention).

| Output | Reviewer point | Content |
|---|---|---|
| `R01a`–`R01d` | fixation time in seconds | Table/Window/Equipment/Background/off-stimulus fixation seconds and shares by condition; QA that seconds ÷ valid-scene seconds reproduces the sealed shares |
| `R02a`–`R02e` | Table Share WWR differences with CI | Refit of the sealed ordered-beta models (stops if coefficients are not reproduced, R02e); WWR pairwise contrasts marginally and within C0/C1 on the logit and inverse-logit scales, LMM companion on the proportion scale, CR2/HTZ contrasts; Holm within each set of three |
| `R03a`–`R03b` | zero-window trials | Trials with no window fixation (log Window Enrichment undefined) by condition × round; N of every model |
| `R04` | total power definition | Total 1–45 Hz power = absolute ÷ relative band power; the stage stops if theta/alpha/beta disagree (> 1e-8) |
| `R05a`–`R05b` | is occipital theta driven by the denominator | log10 total power through the production `eeg_audit.R` (unchanged) and the same CR2 factor tests; occipital theta C1−C0 on the relative, log10-absolute and log10-total scales per onset trim. Labelled post hoc; the total-power rows belong to no registered family and have no joint q |
| `R01f`–`R01g` | R1-1 trial table (supervisor Command 01) | Every primary trial: design, QC fields of the sealed run, seconds, shares, `{AOI}_Visited` (equipment empty in C0: structurally absent), valid tracking duration (below); participant × condition means |
| `R01h`–`R01j` | R1-1 descriptives | Per condition: N participants / trials, mean, SD, SE, median, quartiles, t CI and a participant cluster bootstrap CI (5000 resamples, seed 20261212, percentile, all records of a participant resampled together); WWR differences within C0/C1 as differences of condition means and as paired differences (same participants, with N pairs); participant-level pairs |
| `R01k` | R1-1 fixation de-duplication | Rule of the sealed run (one event per Fixation Index within a trial; median coordinates, maximum duration; trials with conflicting coordinates excluded) and counts from the sealed event and conflict tables when present |
| `R06a`–`R06d` | eye-data retention | Registered / retained trials by condition × round and exclusion reason; R06d adds the QC fields, the 60% flag, raw-file status and the exclusion level (single trial vs participant without any retained trial) |
| `R06r` | R1-6 retention margins | Retention overall, by condition, round, condition × round and participant, against all registered participants and against the eye sample; logged reasons per excluded trial and a consistency flag |
| `R06t` | R1-6 tracking quality within retained trials | Valid tracking ratio, recording duration and valid-scene fixation time (mean, SD, median, quartiles, range) by condition × round for retained trials; the ratio alone for trials not retained. Retention cannot show tracking loss inside a retained trial; this table can |
| `R07` | sequence balance | Participants per order group for all registered participants, eye, EEG common-QC and (if given) the questionnaire sample |
| `R09` | — | Reconciliation with the manuscript (46/434; Fig. 7 shares; Table 6 occipital theta; 43/488) |

Run:

```powershell
python scripts/run_reviewer_revision.py r1-evidence --config configs/reviewer_r1_revision.local.json --dry-run
python scripts/run_reviewer_revision.py r1-evidence --config configs/reviewer_r1_revision.local.json
```

`--skip-r` writes the Python tables only (R01, R03, R04, R06, R07 and the
sealed rows of R05b).

Valid tracking duration (seconds). The sealed QC holds the sample counts and the
recording span (last minus first timestamp), not the per-sample timestamps. The
duration is ValidSamples × the trial's mean sample interval,
RecordingDuration / (TotalSamples − 1), exact for regular sampling. It is used only
when the mean interval varies by at most 5% (coefficient of variation) across
trials; otherwise it stays empty and `ValidTrackingDuration_status` says why. The
ratio is never multiplied by a nominal 60 s. AOI time per second of valid tracking
(`*_per_ValidTracking`) is derived from it. The authors should confirm that the eye
tracker sampled at a fixed rate.

R07b lists the condition at every presentation position in each round and
flags conflicting orders within a sequence group. EEG trim tables must have
identical unique participant/trial keys and design assignments. A coefficient
missing on either side, a duplicate, a non-finite value or a difference above
tolerance withholds the corresponding comparison tables.

## Batch 2 — within-person, viewing-geometry and sensitivity evidence

`r1-models` needs a completed batch 0 run (`questionnaire_manuscript_dir`,
for `Q05_model_input.csv`) and the AOI mapping. Every refit is first checked
against the sealed coefficients (`R10d_R13e_refit_reproduction_check.csv`: the eye
LMMs vs `12_CR2_robust_results.csv`, the first-round fits vs
`14_block1_sensitivity_models.csv`, family B on the sealed area basis vs
`10_familyB_primary_models.csv`, the questionnaire vs batch 0 `Q05b`). If any
check fails, the contrast tables are renamed `WITHHELD_*` and the stage stops;
the error names the check, outcome and term of each failure.

A sealed model recorded as `fit_failed` (a row without a term) is not treated as
a broken table. If the refit also produced no coefficients for that outcome, the
check row reads `fit_failed_in_both` and passes: neither run reports estimates
there, and the refit failure stays visible in the diagnostics (pipeline flag
`CHECK_MODEL_DIAGNOSTICS`). If the refit succeeded where the sealed fit failed, the
row reads `sealed_fit_failed`, shows the sealed error message, and the stage stops,
because that refit has nothing to be verified against.

| Output | Reviewer point | Content |
|---|---|---|
| `R06e`–`R06h` | R1-6 tracking-failure bias | Inclusion (logistic GLMM) and valid-tracking ratio (LMM) on WWR × Complexity, round, position and sequence; likelihood-ratio tests per design term; marginal means by condition × round |
| `R08f`–`R08h` | R1-2 matching audit | Every unmatched questionnaire or eye record with its reason; S3 distribution for all questionnaire trials vs matched trials; per participant: matched trials, S3 mean / SD / range, and whether S3 varies within the person at all |
| `R08a`–`R08d` | R1-2 S3 vs gaze within person | S3 on Table / Window Share split into within-person (trial − own mean) and between-person (own mean − grand mean) parts, per 10 percentage points, controlling WWR × Complexity and the registered covariates; random-slope, random-intercept and within-condition (round-to-round) variants; CR2 tests; repeated-measures correlation |
| `R10a`–`R10d` | R1-6 first round only | WWR pairwise and C1 − C0 contrasts with 95% CI for the six eye outcomes and S1–S5, full sample vs round 1 (Block term dropped) |
| `R10g` | R1-6 first round only | CR2 tests (Satterthwaite df, 95% CI) of every fixed effect of the full and round-1 eye LMMs |
| `R10h` | R1-6 first round only | The 14 Table 2 effects, each in three layers kept apart: sealed full-sample ordered-beta (logit scale, likelihood Wald CI), LMM model-based CI, LMM CR2 CI; full sample vs round 1. Each row carries the adjusted p copied from the sealed table (never recomputed) and the fit status. The round-1 ordered-beta rows come from R10i (below). The effect list is `r1_models.table2_effects` and can be overridden in the config |
| `R10i`–`R10k` | R1-6 round-1 ordered-beta (supplementary) | The primary ordered-beta model refitted in this revision (same formula, Block dropped in round 1). Its full-sample fit is compared with the sealed Family A table (R10k); only if every coefficient reproduces are the round-1 rows used in R10h, labelled as a supplementary refit, not an original result. Otherwise they are withheld with the reason; the stage does not stop, because the conducted analysis does not depend on them |
| `R10_input`, `R08m` | supervisor Commands 04/05 | Round-1 trials used by the models; matched questionnaire–eye trials with S1–S5, seconds and tracking fields |
| `R11c`–`R11d` | R1-3 pixel audit | Per scene and AOI: image size, valid-scene pixels, polygon and vertex counts, out-of-bounds vertices, union vs sum of polygon pixels (within-category overlap), between-category overlap before and after resolution, mask pixels outside the valid scene; the polygon vertex table |
| `R11_R12_*`, `R12b` | R1-3 projection, direction, area | Per image and AOI: pixel share, cos-latitude spherical share, solid angle, centroid azimuth / elevation, azimuth extent, share inside the forward field at onset, nearest angle from forward; consistency of the table position across images |
| `R13*` | R1-3 area basis | Which basis the sealed enrichment used (checked against the sealed areas); family B models and the sealed WWR post hoc under both bases. R13b gives Holm-adjusted p (3 pairs) and, because `emmeans` with `adjust = "holm"` returns Bonferroni-adjusted intervals, says so in `CI.adjust.method`; unadjusted p and CI are alongside |
| `R14a`–`R14c` | R1-3 window visible vs selected | Scan of raw headers for head-pose columns; window-in-view time, the share of that time spent fixating the window, and the visible window fraction by condition |
| `R15a`–`R15c` | R2 exercise frequency (= `ExperienceGroup`, Q1.4) | Every `ExperienceGroup` main and interaction term across eye, EEG and questionnaire outputs with CI and q; group × sequence / sex counts per sample; per-participant consistency of the group across modalities (stops on conflict). Q1.5 is not used |

Primary R1-2 model: the random-intercept model of R08b (within- and
between-person parts, CR2 tests). It is designated here before the real-data
run. With about ten matched trials per person, a random slope for the
within-person part is often singular or poorly estimated. The CR2 standard
errors already protect the fixed within-person slope against slope variation
that the model omits. The random-slope and within-condition variants are
sensitivity analyses. The within-person slope is reported whatever its sign.

### Additional exploratory checks

- R01e compares absolute fixation seconds for table, window and scene remainder
  within each equipment condition. The 18 pairwise contrasts share a Holm family.
  The models are ML fits, like the sealed eye models; with Kenward–Roger df,
  emmeans takes the standard errors from a REML refit, exactly as in the sealed
  eye post hoc. The `estimation` and `inference` columns record this per row.
- R03c models zero window fixation as a binary outcome with a participant random
  intercept. Empty event cells, singularity or convergence warnings flag all
  coefficients for withholding. Inspect R10f before any interpretation.
- R08e fits ordinal S3 sensitivity models with a participant random intercept.
  The optional revision library is shared with Q06d.
- R10e reports nine CR2 terms for viewing round interactions with WWR and
  equipment across the two shares and their difference, with Holm adjustment.
- R15d separates shared participants from matched trials for every modality
  combination. Common trials must agree on WWR, equipment and round.

Geometry convention: azimuth 0 is the panorama centre, which is the
participant's forward direction at onset; positive azimuth is to the right.
The forward field is an azimuth × elevation window (default 110° × 90°,
configurable). Without head-pose data, R14 centres that window on each
fixation (`gaze_centred_proxy`). This proxy cannot establish actual head direction or guarantee an upper bound on visibility. Once R14a lists the head-pose columns and
their units and zero direction are confirmed, set `head_orientation` in the
config to compute the head-based measure.

The AOI export leaves `ProjectionType` empty / `unknown`. The stage then
computes pixel shares only (the basis the sealed enrichment used, which matches
the manuscript's "pixels"), and the spherical shares and R14 are recorded as
`not_computed_projection_*` instead of failing. Set
`"r1_models": {"projection_override": "equirectangular"}` only after confirming
that the scene images are 360° × 180° equirectangular panoramas; the override is
refused for any image whose canvas is not 2:1, and the source of the projection
is written next to every geometry row. No head-pose column has been found in the
exports, so with the override R14 is the gaze-centred proxy above, not true head
orientation.

EEG inputs: `eeg_denominator_dir` may be the run root, its
`10_eeg_denominator_sensitivity` folder, or the model folder itself (fresh
`main_1_45`, formal No-HF `audit_models/NoHF_1_45`, or `A`/`B`/`C` of an
eeg_denominator run). `analysis_contract.json` is looked up beside the models,
one level up, and in `<run>/audit_models/` (formal No-HF layout); set
`eeg_analysis_contract` only when it is elsewhere. The resolved folder and
contract are written to the stage summary.

```powershell
python scripts/run_reviewer_revision.py r1-models --config configs/reviewer_r1_models.local.json --dry-run
python scripts/run_reviewer_revision.py r1-models --config configs/reviewer_r1_models.local.json
```

## Supervisor package (`teacher-package`)

`teacher-package` turns one completed run of `all` into the folder layout of the
supervisor's Stage 1 command package (`BAE_Revision/`). It reads only the stage
outputs of that run; it recomputes no statistic. The default destination is
`BAE_Revision/<run-id>` beside `revision_runs/`, so it stays under the
git-ignored outputs root. An existing non-empty folder is never overwritten.

```powershell
python scripts/run_reviewer_revision.py teacher-package --run outputs/revision_runs/<run-id> `
    --models-config configs/reviewer_r1_models.local.json --rules <Command 00 text>.md
```

`--models-config` is needed only for the AOI overlay (Step02 Fig03); without it
that figure is reported as Blocked. `--rules` copies the supervisor's Command 00
text to `REVISION_RULES.md`; that text is not stored in this repository.

| Folder | Reviewer point | Sources |
|---|---|---|
| `Step01_Absolute_TFD` | R1-1 | R01c–R01k, R06t, R09 |
| `Step02_AOI_Audit` | R1-3 | R11_R12, R11c–d, R03a–b, R01b zero counts, R13b / R13 QA, R14a, AOI masks |
| `Step03_EyeTracking_QC` | R1-6 | R06a–R06d, R06r, R06t, R07, R07b |
| `Step04_First_Round` | R1-6 | R10_input, R10a–R10d, R10g–R10k |
| `Step05_Subjective_Gaze_Matching` | R1-2 (data preparation only) | R08m, R08f–R08h, R15d, R01f, Q03, Q05 |
| `Beyond_Stage1` | additional work (category 2), registered in `Additional_Work.xlsx` | R02b–c, R04, R05b, R08b, R08e, R10g (Block and position terms), R06e, R15a–b |

Each step has one workbook (data and statistics sheets, one `FigXX_Data` sheet per
figure, `Data_Dictionary`, `Audit_Log` with the SHA-256 of every source file and
the repository commit), a bilingual report (English first), a standalone script
per figure that reads only its workbook sheet and writes SVG, PDF and 600 dpi PNG,
`README.md` and `STATUS.md`. A missing source makes the affected sheet and figure
`Blocked` with the reason; nothing is filled in. The top level holds
`Input_Inventory.xlsx` (input hashes with paths relative to their common root),
`REVISION_RULES.md`, `Author_Writing_Notes.md` (suggested wording, each with its
basis and risk) and `ACCEPTANCE_CHECKLIST.md`, which also lists participant codes
that look like names.

Each step's `Scripts/` folder also holds the analysis code that produced its
sources (`Scripts/analysis/`), the R session information and `RUN.md` (commands,
run id, commit, per-stage manifests, package versions, seeds).

`Command_Compliance.xlsx` lists every requirement of Commands 00–05 (short
paraphrases; the supervisor's text is not stored here) with its status, the
evidence or the reason, and the risk. Statuses are computed from the package that
was just written (sheets, columns, figures, files, reproduction checks); only items
the package deliberately does not follow, or that need the authors, carry a fixed
status with the reason (`Deviated`, `Needs author input`). Each step's `STATUS.md`
repeats its command's rows, and `ACCEPTANCE_CHECKLIST.md` lists all open items.
The delivery has two categories. Category 1 is what the commands asked for:
`Command_Compliance.xlsx`, with the reason for every item not completed. Category 2
is work we added because it advances the revision. `Additional_Work.xlsx` registers
each item (sheet `Additional_Work`): the reviewer point, why it advances the paper,
which command scope it goes beyond, the basis, the risk, and whether this run
produced it. Its sheet `Questions_on_Commands` lists the points where we question
a command or the manuscript, each with the basis and the risk.
`ACCEPTANCE_CHECKLIST.md` follows the same order (Part 1 requirements, Part 2
additional work, Part 3 questions). The register is code: rerunning the export
rebuilds it, so it is never edited by hand inside a package.
Finally the folder is zipped beside it (`BAE_Revision/<run-id>.zip`) and the archive
is verified.

Participant codes. By default every participant code in the package (all sheets, report
text, figure data) is replaced by `P01`, `P02`, … in order of first appearance in the
registered list, as Command 00 requires de-identified IDs. The map is written beside the
package as `<package>_PARTICIPANT_CODE_MAP_LOCAL_ONLY.csv`, never inside it or the ZIP;
keep it private. Participant-ID columns are matched as text, so numeric codes are
replaced too. After writing, the package is searched for original codes (C00-A8):
every workbook cell, the text of every Word report, and every Markdown, Python, R,
CSV, JSON, text and SVG file (figures keep their text in SVG; the PDF and PNG twins
are drawn from the same sheets). Codes with a letter or CJK character are searched
everywhere; numeric codes only in participant-ID columns, where they would otherwise
match ordinary numbers. Columns whose header looks like a name are flagged. A name
typed into free text that is not a registered participant code cannot be detected:
check free-text fields (QC notes) before submission. `--keep-participant-ids` turns
pseudonymisation off.

Primary exclusion reason. The original QC applies its criteria jointly and logs all
failing ones; it defines no precedence. Step03 keeps every logged reason
(`LoggedReasons`) and, for trials with several, takes the primary reason from a proposed
hierarchy, data availability before derived checks: missing file > valid tracking < 60% >
fixation coordinate conflict > attention-share conservation (`PrimaryReasonRule`). The
supervisor should confirm it; it changes no count.

Valid tracking duration. When the sampling interval is irregular across trials the
duration stays NA with its reason, which Command 01 allows; C01-3e and Fig03 then count
as complete with only the confirmable measures drawn.

Area basis. Command 02 takes the original enrichment denominator to be AOI pixels /
valid scene pixels. The sealed eye pipeline uses cos(latitude)-weighted areas for scenes
the mapping declares equirectangular. `R13_area_basis_QA` identifies the basis whose
shares reproduce the sealed `AOIAreaShare` exactly; Step02 `Enrichment_Formula`, the
writing note on window enrichment and requirement C02-2b follow that result, and a
spherical basis is reported as needing the authors (manuscript Methods vs analysis).

Deliberately not exported (outside the commands, or misleading): the gaze-centred
visibility proxy (it makes "in view" follow "looked at"), R10e, R03c and R01e.
Seconds are descriptive only: seconds = tracked time × share, so a difference in
tracking loss moves seconds without any change in where people looked.
