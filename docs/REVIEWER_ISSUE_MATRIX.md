# Reviewer Issue Matrix

This follows the `nature-response` rule that every reviewer concern must map to a concrete action, evidence output, or explicit author-input placeholder.

| Issue | Repository response | Evidence output | Response posture |
|---|---|---|---|
| Sample size and low-experience imbalance | Supplement low-experience participants and report balance | `outputs/01_sample_qc/group_balance_before_after.csv` | Answer with before/after counts and bounded moderation language. |
| Gender recorded but omitted | Include Gender in models and sensitivity summaries | `outputs/06_robustness/gender_sensitivity.csv` | Treat Gender as covariate/sensitivity factor, not as a new primary claim. |
| R1.11 EEG time/order confounding | Model block/position, EEG theta/alpha trial-index interactions, and previous-condition carryover | `outputs/08_reviewer_response/reviewer_order_fatigue_evidence.md` | Require EEG models, FDR, time interactions, carryover, and sample QA before drafting. |
| R2.5 fatigue/attention dispersion | Evaluate questionnaire, blink, angular scanpath, pupil and EEG order/fatigue proxies | `outputs/08_reviewer_response/reviewer_order_fatigue_evidence.md` | Describe proxies and limitations; do not claim direct proof of fatigue. |
| WWR nonlinear overclaim | Use planned contrasts and soften optimality language | `outputs/06_robustness/nonlinear_wwr_sensitivity.csv` | State exploratory trend only; do not claim definitive optimum. |
| AOI validity | Report AOI area, visited rate, coverage | `outputs/03_eye_tracking/aoi_validation_summary.csv` | Establish measurement validity before interpreting AOI effects. |
| EEG interpretation overclaim | Gate claims through multimodal convergence and claim strength | `outputs/05_multimodal_fusion/claim_support_matrix.csv`, `outputs/07_paper_tables/claim_strength_table.csv` | Require EEG-eye-questionnaire convergence before cognitive-load interpretation. |
| Data/source-data availability | Provide raw/processed/source-data inventory and repository placeholders | `outputs/09_data_package/data_availability_index.csv` | Keep repository DOI/access restrictions as `AUTHOR_INPUT_NEEDED` until confirmed. |

## BAE-D-26-09554, round 1 (`scripts/run_reviewer_revision.py`)

Evidence paths are relative to `outputs/revision_runs/<run-id>/`. See `docs/REVIEWER_R1_REVISION.md`.

| Issue | Repository response | Evidence output | Response posture |
|---|---|---|---|
| BAE1_R1.1_TABLE_VS_WINDOW | Report fixation seconds per AOI and Table Share WWR contrasts with 95% CI (marginal and within C0/C1); revise abstract/conclusion to separate 'more attention to windows' from 'less attention to tables'. | `R01a_fixation_seconds_by_condition.csv`; `R02b_share_WWR_contrasts.csv` | Concede: the data show increased window attention, not reduced table attention, unless the Table Share CIs say otherwise. |
| BAE1_R1.2_DIVERGENT_WITHIN_PERSON | Fit S3 on within- and between-person Table/Window Share (controlling WWR x equipment); state explicitly whether 'divergent' refers to condition means. | `R08b_S3_gaze_within_between_CR2.csv`; `R08d_S3_gaze_repeated_measures_correlation.csv` | Report the within-person slope whatever its sign; otherwise restrict 'divergent' to condition means. |
| BAE1_R1.3_AREA_BASIS_GEOMETRY | Report pixel and spherical AOI areas, solid angle and azimuth per image (forward = panorama centre); refit enrichment under both bases; window-in-view time (head pose or labelled gaze-centred proxy). | `R11_R12_AOI_area_and_azimuth_by_image.csv`; `R13b_enrichment_WWR_posthoc_by_area_basis.csv`; `R14c_window_in_view_by_condition.csv` | State the basis actually used (R13 QA) and correct Section 2.6.2 if it says pixels; a gaze-centred R14 is a proxy only. |
| BAE1_R1.3_ZERO_WINDOW | Report zero-window trials by condition x round, their exclusion from enrichment models (no pseudoconstant) and every model N. | `R03a_zero_window_fixation_by_condition_round.csv`; `R03b_model_sample_sizes.csv` | Factual; frame WWR75-WWR45 as the only significant enrichment pair. |
| BAE1_R1.4_EQUIPMENT_MANIPULATION | Describe the result as the effect of the tested equipment arrangement; add a floor plan with tables, equipment, circulation and observer position. | AUTHOR_INPUT_NEEDED: floor plan figure and revised wording | Narrow the claim to the tested arrangement. |
| BAE1_R1.5_POST_HOC_THETA | Label the result post hoc in the abstract; describe the trims as a robustness check on overlapping data; report C1-C0 for relative, absolute and total power with CI. | `R05b_occipital_theta_relative_absolute_total.csv`; `R04_total_power_derivation_QA.csv` | Label post hoc; the total-power rows are an unregistered companion. |
| BAE1_R1.6_RETENTION | Report retention and exclusion reasons by condition x round, and model inclusion / valid-tracking ratio on condition and round. | `R06a_eye_retention_by_condition_round.csv`; `R06b_eye_exclusion_reasons_by_condition_round.csv`; `R06e_tracking_failure_tests.csv` | Report whether loss depends on condition; do not claim absence of bias from a non-significant test alone. |
| BAE1_R1.6_REPEATED_S3 | Report the order of each sequence and participants per sequence per modality; first-round vs full contrasts with 95% CI for eye outcomes and S1-S5. | `R07_sequence_group_counts.csv`; `R10a_first_round_vs_full_contrasts.csv` | Compare magnitudes and CIs; first-round data have half the trials. |
| BAE1_QUESTIONNAIRE_SAMPLE | Re-derive the questionnaire sample and all questionnaire inference; reconcile every printed value. | `Q09_manuscript_reconciliation.csv` | Any mismatch with the printed values is reported, not tuned away. |
| BAE1_R2.1_ACRONYMS | Define every acronym at first use. | AUTHOR_INPUT_NEEDED: manuscript text | Author text/figure change. |
| BAE1_R2.2_FIGURE_QUALITY | Re-export the graphical abstract and Fig. 2 at publication resolution. | AUTHOR_INPUT_NEEDED: figures | Author text/figure change. |
| BAE1_R2.3_PERFORMERS | Replace with the intended term (e.g. players/users). | AUTHOR_INPUT_NEEDED: manuscript text | Author text/figure change. |
| BAE1_R2.4_RECRUITMENT | Add recruitment route and compensation. | AUTHOR_INPUT_NEEDED: study records | Author text/figure change. |
| BAE1_R2.5_COMPLEXITY_LEVEL | Explain the design rationale and cite the Feature Congestion ordering (Table B.1) as a manipulation check, not as proof of a perceptual threshold. | AUTHOR_INPUT_NEEDED: design rationale | Author text/figure change. |
| BAE1_R2.6_EXERCISE_FREQUENCY | Summarise every `ExperienceGroup` (Q1.4; the manuscript's exercise-frequency group) main and interaction term across questionnaire, eye and EEG with CI and q, plus group balance and cross-modality consistency. | `R15a_ExperienceGroup_Q1_4_terms_across_modalities.csv`; `R15b_ExperienceGroup_Q1_4_balance_by_sample.csv`; `R15c_ExperienceGroup_Q1_4_cross_modality_consistency.csv` | Descriptive synthesis; no new claim. State that exercise frequency means Q1.4 table-tennis participation frequency, not Q1.5. |
