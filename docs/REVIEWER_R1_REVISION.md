# Reviewer round 1 revision (BAE-D-26-09554)

Evidence for the first-round reviews is produced by `scripts/run_reviewer_revision.py`.
It is deliberately separate from `run_teacher_analysis.py`: new stages read
inputs or sealed teacher-run outputs, write new directories, and never refit or
overwrite primary models. Existing stage method fingerprints are untouched, so
`--reuse-valid` keeps working for the established stages.

Fixed study facts recorded for this revision:

- Panorama horizontal centre = the participant's forward direction at scene onset.
- Participants sat on a swivel chair at a fixed position (no translation).
- Scene start orientation was the same across the six panoramas (verified
  numerically by the AOI-azimuth table in batch 2).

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
| `Q07a`–`Q07c` | WWR × exercise-frequency post hoc, gender-sensitivity models, Fisher exact test |
| `Q08a`–`Q08b` | Round/position/sequence/gender terms with Holm; conditional round-interaction models |
| `Q09_manuscript_reconciliation.csv` | Manuscript value, computed value, tolerance, match/mismatch |
| `Q10_registry_eeg_valid_check.csv` | Whether the registry EEG-valid flag still reflects the pre-No-HF cohort |

Holm families follow the manuscript text: the three WWR pairwise contrasts
within each outcome; the C0−C1, exercise-group and temporal terms across S1–S5.
The all-15 WWR family is reported alongside for transparency.

### Running locally

1. Copy `configs/questionnaire_manuscript.example.json` to
   `configs/questionnaire_manuscript.local.json` (git-ignored) and fill the
   inputs and the manuscript values exactly as printed.
2. CLMM needs the R package `ordinal`, which is outside the registered primary
   lock. Install it into the portable library once
   (`scripts\portable_rscript.cmd -e "install.packages('ordinal')"`). Without it the
   CLMM table records `blocked_missing_package`; nothing else is affected.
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
| `R06a`–`R06d` | eye-data retention | Registered / retained trials by condition × round and exclusion reason |
| `R07` | sequence balance | Participants per order group for eye, EEG common-QC and (if given) the questionnaire sample |
| `R09` | — | Reconciliation with the manuscript (46/434; Fig. 7 shares; Table 6 occipital theta; 43/488) |

Run:

```powershell
python scripts/run_reviewer_revision.py r1-evidence --config configs/reviewer_r1_revision.local.json --dry-run
python scripts/run_reviewer_revision.py r1-evidence --config configs/reviewer_r1_revision.local.json
```

`--skip-r` writes the Python tables only (R01, R03, R04, R06, R07 and the
sealed rows of R05b).
