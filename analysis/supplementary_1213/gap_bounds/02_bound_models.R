# Family A eye models refitted under off-map gap bound scenarios.
# Same formula, families, CR2 companion, BH family (A, by term) and Holm
# post hoc as eye_stage2_analysis.R; only the outcome columns change.
# Usage: Rscript 02_bound_models.R <bound_model_input.csv> <outdir> <common.R>
args <- commandArgs(trailingOnly = TRUE)
source(args[[3]])
assert_packages()
input <- read_teacher_csv(args[[1]])
outdir <- args[[2]]
dir.create(outdir, recursive = TRUE, showWarnings = FALSE)
for (v in c("Participant", "WWR", "Complexity", "Gender", "OrderGroup", "ExperienceGroup")) {
  input[[v]] <- factor(input[[v]])
}
rhs <- paste0(" ~ WWR * Complexity + WWR * ExperienceGroup + Complexity * ExperienceGroup",
              " + Gender + Block + PositionWithinBlockCentered + OrderGroup + (1|Participant)")
scenarios <- c("S0_baseline", "S1_offmap_other", "S2_offmap_window", "S3_allgap_window")
column <- function(outcome, scenario) {
  if (scenario == "S0_baseline") outcome else paste0(outcome, "_", scenario)
}

fixed <- list(); cr2 <- list(); post <- list(); diag <- list()
for (scenario in scenarios) {
  for (outcome in c("TableShare", "WindowShare", "RawCompetition")) {
    data <- input
    data$y <- data[[column(outcome, scenario)]]
    data <- data[is.finite(data$y), , drop = FALSE]
    f <- stats::as.formula(paste0("y", rhs))
    is_share <- outcome != "RawCompetition"
    model <- if (is_share) {
      glmmTMB::glmmTMB(f, data = data, family = glmmTMB::ordbeta(link = "logit"))
    } else lme4::lmer(f, data = data, REML = FALSE)
    name <- if (is_share) "ordered_beta" else "lmm"
    tf <- tidy_mixed(model, outcome, name); tf$scenario <- scenario
    fixed[[length(fixed) + 1]] <- tf
    companion <- if (is_share) lme4::lmer(f, data = data, REML = FALSE) else model
    cr <- cr2_rows(companion, outcome, if (is_share) "lmm_CR2_companion" else name, data$Participant)
    cr$scenario <- scenario
    cr2[[length(cr2) + 1]] <- cr
    emm <- emmeans::emmeans(model, ~ WWR)
    pw <- as.data.frame(emmeans::contrast(emm, "pairwise", adjust = "holm"))
    pw$outcome <- outcome; pw$scenario <- scenario; pw$model <- name
    post[[length(post) + 1]] <- pw
    cmp <- as.data.frame(emmeans::contrast(emmeans::emmeans(model, ~ WWR | Complexity),
                                           "pairwise", adjust = "holm"))
    cmp$outcome <- outcome; cmp$scenario <- scenario; cmp$model <- name; cmp$by <- "Complexity"
    post[[length(post) + 1]] <- cmp
    diag[[length(diag) + 1]] <- data.frame(
      scenario = scenario, outcome = outcome, model = name, n = stats::nobs(model),
      converged = if (is_share) isTRUE(model$sdr$pdHess) else !lme4::isSingular(companion))
  }
}
cr2_frame <- bind_rows_fill(cr2)
cr2_frame$family <- "A"
cr2_frame <- bh_within_family(cr2_frame, c("scenario", "family", "term"))
fixed_frame <- merge(bind_rows_fill(fixed),
                     cr2_frame[, c("scenario", "outcome", "term", "std.error", "df", "p.value", "p.value.BH")],
                     by = c("scenario", "outcome", "term"), all.x = TRUE, suffixes = c(".likelihood", ".CR2"))

# Gap time itself on the same design: does unmappable time depend on condition?
gap <- list()
for (outcome in c("Gap_s", "GapFraction")) {
  data <- input
  f <- stats::as.formula(paste0(outcome, rhs))
  m <- lme4::lmer(f, data = data, REML = FALSE)
  g <- cr2_rows(m, outcome, "lmm", data$Participant)
  g$p.value.Holm_within_outcome <- p.adjust(g$p.value, "holm")
  gap[[length(gap) + 1]] <- g
  pw <- as.data.frame(emmeans::contrast(emmeans::emmeans(m, ~ WWR | Complexity), "pairwise", adjust = "holm"))
  pw$outcome <- outcome
  gap[[length(gap) + 1]] <- pw
}

write_csv_utf8(fixed_frame, file.path(outdir, "B04_familyA_fixed_effects_by_scenario.csv"))
write_csv_utf8(bind_rows_fill(post), file.path(outdir, "B05_WWR_posthoc_Holm_by_scenario.csv"))
write_csv_utf8(bind_rows_fill(diag), file.path(outdir, "B06_model_diagnostics.csv"))
write_csv_utf8(bind_rows_fill(gap), file.path(outdir, "B03_gap_models.csv"))
write_session_info(outdir)
