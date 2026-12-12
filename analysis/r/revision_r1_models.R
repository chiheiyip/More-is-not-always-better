# Reviewer round 1, batch 2 companion models (BAE-D-26-09554).
# usage: revision_r1_models.R input outdir task [reml df_method] [second_input]
#   (input first and outdir second: the contract of paper_analysis.teacher.r_runner.invoke_r)
#   within_s3    R08  S3 on person-mean-centred gaze shares (within / between person)
#   tracking     R06e eye-data loss by condition and round
#   first_round  R10  principal contrasts, full sample vs first round only
#                     (input = eye model input, second_input = questionnaire Q05 input or "")
#   area_basis   R13  family B enrichment models under the sealed and the alternative area basis
# Nothing here overwrites or replaces a registered model; every table is a revision companion.
args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 3) stop("usage: revision_r1_models.R input outdir task [reml df_method] [second_input]")
file_arg <- grep("^--file=", commandArgs(FALSE), value = TRUE)
script_dir <- dirname(normalizePath(sub("^--file=", "", file_arg[[1]])))
source(file.path(script_dir, "common.R"))
assert_packages()
input <- read_teacher_csv(args[[1]])
outdir <- args[[2]]
task <- args[[3]]
reml <- length(args) >= 4 && identical(trimws(args[[4]]), "1")
df_method <- if (length(args) >= 5) trimws(args[[5]]) else "default"
second_input <- if (length(args) >= 6 && nzchar(trimws(args[[6]]))) trimws(args[[6]]) else ""
dir.create(outdir, recursive = TRUE, showWarnings = FALSE)
if (!identical(df_method, "default")) emmeans::emm_options(lmer.df = df_method)

factor_levels <- list(
  WWR = c("WWR15", "WWR45", "WWR75"), Complexity = c("C0", "C1"),
  ExperienceGroup = c("High", "Low"), Gender = c("Female", "Male")
)
standardise <- function(frame) {
  for (field in names(factor_levels)) {
    if (field %in% names(frame)) frame[[field]] <- factor(as.character(frame[[field]]), levels = factor_levels[[field]])
  }
  if ("OrderGroup" %in% names(frame)) frame$OrderGroup <- factor(frame$OrderGroup)
  frame$Participant <- factor(frame$Participant)
  if (!"PositionWithinBlockCentered" %in% names(frame) && "PositionWithinBlock" %in% names(frame)) {
    frame$PositionWithinBlockCentered <- frame$PositionWithinBlock - 3.5
  }
  frame
}
input <- standardise(input)

registered_rhs <- paste0(
  "WWR * Complexity + WWR * ExperienceGroup + Complexity * ExperienceGroup + ",
  "Gender + Block + PositionWithinBlockCentered + OrderGroup"
)
fit_lmer <- function(formula, data, REML = FALSE) {
  tryCatch(lme4::lmer(formula, data = data, REML = REML), error = function(e) e)
}
cr2_safe <- function(model, outcome, model_name) {
  tryCatch(cr2_rows(model, outcome, model_name, NULL), error = function(e) data.frame(
    outcome = outcome, model = model_name, term = NA, cr2_status = paste("CR2 failed:", conditionMessage(e)),
    stringsAsFactors = FALSE))
}
diagnostic <- function(model, outcome, model_name, extra = list()) {
  if (inherits(model, "error")) {
    row <- data.frame(outcome = outcome, model = model_name, status = "fit_failed",
                      diagnostic = conditionMessage(model), stringsAsFactors = FALSE)
    for (name in names(extra)) row[[name]] <- extra[[name]]
    return(row)
  }
  messages <- model@optinfo$conv$lme4$messages
  row <- data.frame(outcome = outcome, model = model_name, status = "fit",
                    n = stats::nobs(model), participants = nlevels(droplevels(stats::model.frame(model)$Participant)),
                    singular = lme4::isSingular(model),
                    convergence = if (length(messages)) paste(messages, collapse = "; ") else "",
                    formula = paste(deparse(stats::formula(model)), collapse = ""), stringsAsFactors = FALSE)
  for (name in names(extra)) row[[name]] <- extra[[name]]
  row
}
wwr_pairs <- list("WWR45-WWR15" = c(-1, 1, 0), "WWR75-WWR15" = c(-1, 0, 1), "WWR75-WWR45" = c(0, -1, 1))
contrast_table <- function(model, outcome, model_name, sample) {
  rows <- list()
  wwr <- emmeans::emmeans(model, ~ WWR)
  pair <- as.data.frame(summary(emmeans::contrast(wwr, method = wwr_pairs, adjust = "none"),
                                infer = c(TRUE, TRUE)))
  pair$p.value.holm <- stats::p.adjust(pair$p.value, "holm")
  pair$effect <- "WWR"
  rows[[1]] <- pair
  complexity <- emmeans::emmeans(model, ~ Complexity)
  c10 <- as.data.frame(summary(emmeans::contrast(complexity, method = list("C1-C0" = c(-1, 1))),
                               infer = c(TRUE, TRUE)))
  c10$p.value.holm <- c10$p.value
  c10$effect <- "Complexity"
  rows[[2]] <- c10
  out <- bind_rows_fill(lapply(rows, function(x) {
    names(x)[names(x) %in% c("lower.CL", "asymp.LCL")] <- "ci_low"
    names(x)[names(x) %in% c("upper.CL", "asymp.UCL")] <- "ci_high"
    names(x)[names(x) %in% c("t.ratio", "z.ratio")] <- "statistic"
    x
  }))
  out$outcome <- outcome; out$model <- model_name; out$sample <- sample
  out
}

if (task == "within_s3") {
  # Predictors are prepared in Python: <Share>_within10 = trial minus the participant's mean, and
  # <Share>_between10 = participant mean minus the grand mean of participant means, both in
  # 10-percentage-point units; <Share>_withincond10 = trial minus the participant's mean for the
  # same WWR x Complexity condition (the two rounds of one condition).
  fixed <- list(); robust <- list(); diagnostics <- list()
  controls <- "WWR * Complexity + ExperienceGroup + Gender + Block + PositionWithinBlockCentered + OrderGroup"
  for (share in c("TableShare", "WindowShare")) {
    within <- paste0(share, "_within10"); between <- paste0(share, "_between10")
    data <- input[is.finite(input$S3) & is.finite(input[[within]]), , drop = FALSE]
    specs <- list(
      random_slope = paste0("S3 ~ ", within, " + ", between, " + ", controls, " + (1 + ", within, " || Participant)"),
      random_intercept = paste0("S3 ~ ", within, " + ", between, " + ", controls, " + (1 | Participant)"),
      within_condition = paste0("S3 ~ ", share, "_withincond10 + ", between, " + ", controls, " + (1 | Participant)")
    )
    for (name in names(specs)) {
      model_name <- paste0("S3_", share, "_", name)
      model <- fit_lmer(stats::as.formula(specs[[name]]), data, REML = reml)
      diagnostics[[length(diagnostics) + 1]] <- diagnostic(model, "S3", model_name, list(predictor = share))
      if (inherits(model, "error")) next
      tidy <- tidy_mixed(model, "S3", model_name)
      tidy$predictor <- share
      fixed[[length(fixed) + 1]] <- tidy
      cr2 <- cr2_safe(model, "S3", model_name)
      cr2$predictor <- share
      if ("std.error" %in% names(cr2)) {
        cr2$ci_low <- cr2$estimate - stats::qt(0.975, cr2$df) * cr2$std.error
        cr2$ci_high <- cr2$estimate + stats::qt(0.975, cr2$df) * cr2$std.error
      }
      robust[[length(robust) + 1]] <- cr2
    }
  }
  fixed <- bind_rows_fill(fixed); robust <- bind_rows_fill(robust)
  keep <- function(frame) frame[grepl("_within10$|_between10$|_withincond10$", frame$term), , drop = FALSE]
  write_csv_utf8(fixed, file.path(outdir, "R08a_S3_gaze_fixed_effects.csv"))
  # Sensitivity only. Estimate the within-person slope on the latent ordinal scale.
  if (nzchar(second_input) && dir.exists(second_input)) .libPaths(c(.libPaths(), second_input))
  ordinal_rows <- lapply(c("TableShare", "WindowShare"), function(share) {
    if (!requireNamespace("ordinal", quietly = TRUE)) {
      return(data.frame(predictor = share, status = "blocked_missing_package"))
    }
    within <- paste0(share, "_within10")
    form <- as.formula(paste0("ordered(S3) ~ ", within, " + ", share, "_between10 + ",
                              controls, " + (1|Participant)"))
    tryCatch({
      fit <- ordinal::clmm(form, data = input, link = "logit", Hess = TRUE)
      beta <- fit$beta[[within]]
      se <- sqrt(vcov(fit)[within, within])
      data.frame(predictor = share, term = within, estimate = beta, std.error = se,
                 ci_low = beta - qnorm(0.975) * se, ci_high = beta + qnorm(0.975) * se,
                 n = nobs(fit), scale = "cumulative logit", analysis = "exploratory",
                 status = if (fit$optRes$convergence == 0 && is.finite(se)) "fit" else "check_convergence")
    }, error = function(e) data.frame(predictor = share, status = "fit_failed", diagnostic = conditionMessage(e)))
  })
  write_csv_utf8(bind_rows_fill(ordinal_rows), file.path(outdir, "R08e_S3_ordinal_sensitivity.csv"))
  write_csv_utf8(keep(robust), file.path(outdir, "R08b_S3_gaze_within_between_CR2.csv"))
  write_csv_utf8(bind_rows_fill(diagnostics), file.path(outdir, "R08c_S3_gaze_diagnostics.csv"))
} else if (task == "eye_sensitivity") {
  # Separate exploratory families. No coefficient here replaces a primary eye result.
  seconds <- list(); diagnostics <- list(); interactions <- list()
  for (outcome in c("Table_s", "Window_s", "SceneRemainder_s")) {
    form <- as.formula(paste0(outcome, " ~ ", registered_rhs, " + (1|Participant)"))
    # ML fit, as in the sealed eye models (eye_stage2 / fit_lmer_or_record), so these
    # exploratory estimates are on the same footing as the primary eye results. With
    # lmer.df = "kenward-roger", emmeans (pbkrtest) takes the SE from a REML refit and
    # computes KR df: the same ML-estimate / REML-KR-inference pairing as the sealed
    # eye post hoc. Recorded per row below. Keep data = input in scope for that refit.
    fit <- tryCatch(lme4::lmer(form, data = input, REML = FALSE), error = function(e) e)
    diagnostics[[outcome]] <- diagnostic(fit, outcome, "fixation_seconds")
    if (inherits(fit, "error")) next
    grid <- emmeans::emmeans(fit, ~ WWR | Complexity)
    pairs <- as.data.frame(summary(emmeans::contrast(grid, method = wwr_pairs, adjust = "none"),
                                   infer = c(TRUE, TRUE)))
    pairs$outcome <- outcome
    pairs$estimation <- "ML (as sealed eye models)"
    pairs$inference <- paste0("emmeans lmer.df = ", emmeans::get_emm_option("lmer.df"),
                              if (identical(emmeans::get_emm_option("lmer.df"), "kenward-roger"))
                                " (SE from REML refit)" else "")
    seconds[[outcome]] <- pairs
  }
  secs <- bind_rows_fill(seconds)
  if (nrow(secs)) {
    secs$p_holm_18 <- p.adjust(secs$p.value, "holm", n = 18L)
    secs$analysis <- "exploratory"
  }
  write_csv_utf8(secs, file.path(outdir, "R01e_seconds_WWR_within_equipment.csv"))
  input$ZeroWindow <- as.integer(input$WindowShare == 0)
  zero <- tryCatch(lme4::glmer(as.formula(paste0("ZeroWindow ~ ", registered_rhs, " + (1|Participant)")),
                   data = input, family = binomial(), control = lme4::glmerControl(optimizer = "bobyqa")),
                   error = function(e) e)
  diagnostics$zero <- diagnostic(zero, "ZeroWindow", "zero_fixation_logit")
  if (!inherits(zero, "error")) {
    coeff <- tidy_mixed(zero, "ZeroWindow", "zero_fixation_logit")
    coeff$analysis <- "exploratory"
    cells <- with(input, table(WWR, Complexity, ZeroWindow))
    coeff$empty_outcome_cells <- sum(cells == 0)
    if (any(cells == 0) || nzchar(diagnostics$zero$convergence) || diagnostics$zero$singular) {
      coeff$status <- "withhold_inference_check_separation_or_convergence"
      diagnostics$zero$status <- "check_separation_or_convergence"
    }
    write_csv_utf8(coeff, file.path(outdir, "R03c_zero_window_logit.csv"))
  }
  for (outcome in c("TableShare", "WindowShare", "RawCompetition")) {
    form <- as.formula(paste0(outcome, " ~ ", registered_rhs,
                             " + WWR:Block + Complexity:Block + (1|Participant)"))
    fit <- fit_lmer(form, input)
    diagnostics[[outcome]] <- diagnostic(fit, outcome, "round_interaction")
    if (inherits(fit, "error")) next
    robust <- cr2_safe(fit, outcome, "round_interaction")
    interactions[[outcome]] <- robust[grepl(":Block|Block:", robust$term), , drop = FALSE]
  }
  terms <- bind_rows_fill(interactions)
  if (nrow(terms)) {
    terms$p_holm_9 <- p.adjust(terms$p.value, "holm", n = 9L)
    terms$analysis <- "exploratory"
  }
  write_csv_utf8(terms, file.path(outdir, "R10e_eye_round_interactions_CR2.csv"))
  write_csv_utf8(bind_rows_fill(diagnostics), file.path(outdir, "R10f_exploratory_diagnostics.csv"))
} else if (task == "tracking") {
  input$Included <- as.integer(as.logical(input$Included))
  rhs <- "WWR * Complexity + factor(Block) + PositionWithinBlockCentered + OrderGroup"
  models <- list(
    included = list(formula = paste0("Included ~ ", rhs, " + (1 | Participant)"), family = "binomial"),
    valid_ratio = list(formula = paste0("ValidTrackingRatio ~ ", rhs, " + (1 | Participant)"), family = "gaussian")
  )
  omnibus <- list(); means <- list(); diagnostics <- list(); fixed <- list()
  for (name in names(models)) {
    spec <- models[[name]]
    data <- input[is.finite(input[[if (name == "included") "Included" else "ValidTrackingRatio"]]), , drop = FALSE]
    fit <- function(formula) {
      if (spec$family == "binomial") {
        tryCatch(lme4::glmer(formula, data = data, family = stats::binomial(),
                             control = lme4::glmerControl(optimizer = "bobyqa")), error = function(e) e)
      } else fit_lmer(formula, data, REML = FALSE)
    }
    full <- fit(stats::as.formula(spec$formula))
    diagnostics[[length(diagnostics) + 1]] <- if (inherits(full, "error")) {
      data.frame(outcome = name, status = "fit_failed", diagnostic = conditionMessage(full))
    } else data.frame(outcome = name, status = "fit", n = stats::nobs(full), singular = lme4::isSingular(full),
                      formula = spec$formula)
    if (inherits(full, "error")) next
    fixed[[length(fixed) + 1]] <- tidy_mixed(full, name, paste0("tracking_", name))
    # Likelihood-ratio tests of each design term (ML fits), dropping the term and its interactions.
    reduced <- list(
      "WWR (main + interaction)" = sub("WWR \\* Complexity", "Complexity", spec$formula),
      "Complexity (main + interaction)" = sub("WWR \\* Complexity", "WWR", spec$formula),
      "WWR x Complexity" = sub("WWR \\* Complexity", "WWR + Complexity", spec$formula),
      "Round" = sub(" \\+ factor\\(Block\\)", "", spec$formula)
    )
    for (term in names(reduced)) {
      small <- fit(stats::as.formula(reduced[[term]]))
      if (inherits(small, "error")) next
      test <- stats::anova(small, full)
      omnibus[[length(omnibus) + 1]] <- data.frame(
        outcome = name, term = term, chisq = test$Chisq[[2]], df = test$Df[[2]],
        p.value = test$`Pr(>Chisq)`[[2]], stringsAsFactors = FALSE)
    }
    grid <- as.data.frame(summary(emmeans::emmeans(full, ~ WWR * Complexity | Block,
                                                   type = "response", at = list(Block = c(1, 2)))))
    grid$outcome <- name
    means[[length(means) + 1]] <- grid
  }
  write_csv_utf8(bind_rows_fill(omnibus), file.path(outdir, "R06e_tracking_failure_tests.csv"))
  write_csv_utf8(bind_rows_fill(means), file.path(outdir, "R06f_tracking_failure_marginal_means.csv"))
  write_csv_utf8(bind_rows_fill(fixed), file.path(outdir, "R06g_tracking_failure_fixed_effects.csv"))
  write_csv_utf8(bind_rows_fill(diagnostics), file.path(outdir, "R06h_tracking_failure_diagnostics.csv"))
} else if (task == "first_round") {
  rows <- list(); fixed <- list(); diagnostics <- list(); robust <- list()
  run_set <- function(data, outcomes, modality, REML) {
    for (outcome in outcomes) {
      for (sample in c("full", "first_round")) {
        subset <- if (sample == "full") data else data[data$Block == 1, , drop = FALSE]
        subset <- subset[is.finite(subset[[outcome]]), , drop = FALSE]
        rhs <- if (sample == "full") registered_rhs else sub(" \\+ Block", "", registered_rhs)
        model_name <- paste0(modality, "_", sample)
        model <- fit_lmer(stats::as.formula(paste0(outcome, " ~ ", rhs, " + (1|Participant)")), subset, REML = REML)
        diagnostics[[length(diagnostics) + 1]] <<- diagnostic(model, outcome, model_name)
        if (inherits(model, "error")) next
        fixed[[length(fixed) + 1]] <<- tidy_mixed(model, outcome, model_name)
        # CR2 (Satterthwaite df) so full and first-round use the inference of the sealed companion.
        robust[[length(robust) + 1]] <<- cr2_safe(model, outcome, model_name)
        table <- contrast_table(model, outcome, model_name, sample)
        table$modality <- modality
        rows[[length(rows) + 1]] <<- table
      }
    }
  }
  eye <- input[as.logical(input$IncludedPrimary) %in% TRUE, , drop = FALSE]
  run_set(eye, c("TableShare", "WindowShare", "RawCompetition", "LogTableEnrichment",
                 "LogWindowEnrichment", "AdjustedCompetition"), "eye", FALSE)
  # Supplementary refit of the primary ordered-beta model (same formula as the sealed
  # Family A model, Block dropped where it is constant). The full-sample fit is checked
  # against the sealed table in Python before the first-round fit is used; neither is
  # an original result.
  beta_rows <- list(); beta_diag <- list()
  for (outcome in c("TableShare", "WindowShare")) {
    for (sample in c("full", "first_round")) {
      subset <- if (sample == "full") eye else eye[eye$Block == 1, , drop = FALSE]
      subset <- subset[is.finite(subset[[outcome]]), , drop = FALSE]
      rhs <- if (sample == "full") registered_rhs else sub(" \\+ Block", "", registered_rhs)
      model_name <- paste0("eye_", sample)
      form <- stats::as.formula(paste0(outcome, " ~ ", rhs, " + (1|Participant)"))
      model <- tryCatch(glmmTMB::glmmTMB(form, data = subset, family = glmmTMB::ordbeta(link = "logit")),
                        error = function(e) e)
      if (inherits(model, "error")) {
        beta_diag[[length(beta_diag) + 1]] <- data.frame(outcome = outcome, model = model_name, status = "fit_failed",
          diagnostic = conditionMessage(model), stringsAsFactors = FALSE)
        next
      }
      pd_hess <- isTRUE(model$sdr$pdHess)
      converged <- identical(as.integer(model$fit$convergence), 0L)
      beta_diag[[length(beta_diag) + 1]] <- data.frame(outcome = outcome, model = model_name,
        status = if (pd_hess && converged) "fit" else "fit_with_warnings", n = stats::nobs(model),
        participants = nlevels(droplevels(subset$Participant)), singular = !pd_hess,
        convergence = if (converged) "" else paste("optimizer code", model$fit$convergence, model$fit$message),
        formula = paste(deparse(form), collapse = ""), stringsAsFactors = FALSE)
      tidy <- broom.mixed::tidy(model, effects = "fixed", conf.int = TRUE)
      # All components are kept so the full-sample rows pair one-to-one with the sealed table.
      tidy$outcome <- outcome; tidy$model <- model_name; tidy$status <- "fit"
      tidy$source <- "supplementary refit of the primary ordered-beta model (revision)"
      beta_rows[[length(beta_rows) + 1]] <- tidy
    }
  }
  write_csv_utf8(bind_rows_fill(beta_rows), file.path(outdir, "R10i_ordered_beta_full_vs_first_round.csv"))
  write_csv_utf8(bind_rows_fill(beta_diag), file.path(outdir, "R10j_ordered_beta_diagnostics.csv"))
  if (nzchar(second_input)) {
    questionnaire <- standardise(read_teacher_csv(second_input))
    run_set(questionnaire, intersect(c("S1", "S2", "S3", "S4", "S5"), names(questionnaire)), "questionnaire", reml)
  }
  write_csv_utf8(bind_rows_fill(rows), file.path(outdir, "R10a_first_round_vs_full_contrasts.csv"))
  write_csv_utf8(bind_rows_fill(fixed), file.path(outdir, "R10b_first_round_vs_full_fixed_effects.csv"))
  write_csv_utf8(bind_rows_fill(diagnostics), file.path(outdir, "R10c_first_round_vs_full_diagnostics.csv"))
  cr2 <- bind_rows_fill(robust)
  if (nrow(cr2) && all(c("std.error", "df") %in% names(cr2))) {
    q <- stats::qt(0.975, cr2$df)
    cr2$ci_low <- cr2$estimate - q * cr2$std.error
    cr2$ci_high <- cr2$estimate + q * cr2$std.error
    cr2$inference <- "CR2, Satterthwaite df"
  }
  write_csv_utf8(cr2, file.path(outdir, "R10g_first_round_vs_full_CR2.csv"))
} else if (task == "area_basis") {
  data <- input[as.logical(input$IncludedPrimary) %in% TRUE, , drop = FALSE]
  bases <- unique(sub("^.*__", "", grep("__", names(data), value = TRUE)))
  fixed <- list(); post <- list(); robust <- list(); diagnostics <- list()
  for (basis in bases) {
    for (outcome in c("LogTableEnrichment", "LogWindowEnrichment", "AdjustedCompetition")) {
      column <- paste0(outcome, "__", basis)
      subset <- data[is.finite(data[[column]]), , drop = FALSE]
      subset[[outcome]] <- subset[[column]]
      model_name <- paste0("familyB_", basis)
      model <- fit_lmer(stats::as.formula(paste0(outcome, " ~ ", registered_rhs, " + (1|Participant)")), subset)
      diagnostics[[length(diagnostics) + 1]] <- diagnostic(model, outcome, model_name, list(area_basis = basis))
      if (inherits(model, "error")) next
      tidy <- tidy_mixed(model, outcome, model_name); tidy$area_basis <- basis
      fixed[[length(fixed) + 1]] <- tidy
      # Same post hoc as the sealed 11_WWR_posthoc_Holm.csv (emmeans defaults, Holm over three pairs).
      grid <- emmeans::emmeans(model, ~ WWR)
      pair <- as.data.frame(summary(emmeans::contrast(grid, "pairwise", adjust = "holm"), infer = c(TRUE, TRUE)))
      # Unadjusted p and interval alongside: with adjust = "holm" emmeans adjusts the p values by Holm
      # but the intervals by Bonferroni, so both are labelled.
      raw <- as.data.frame(summary(emmeans::contrast(grid, "pairwise", adjust = "none"), infer = c(TRUE, TRUE)))
      bounds <- intersect(c("lower.CL", "upper.CL", "asymp.LCL", "asymp.UCL"), names(raw))
      pair$p.value.unadjusted <- raw$p.value
      pair$CI_low.unadjusted <- raw[[bounds[1]]]
      pair$CI_high.unadjusted <- raw[[bounds[2]]]
      pair$p.adjust.method <- "holm (3 pairs)"
      pair$CI.adjust.method <- "bonferroni (emmeans with adjust = holm)"
      pair$outcome <- outcome; pair$area_basis <- basis
      post[[length(post) + 1]] <- pair
      cr2 <- cr2_safe(model, outcome, model_name); cr2$area_basis <- basis
      robust[[length(robust) + 1]] <- cr2
    }
  }
  write_csv_utf8(bind_rows_fill(fixed), file.path(outdir, "R13a_enrichment_fixed_effects_by_area_basis.csv"))
  write_csv_utf8(bind_rows_fill(post), file.path(outdir, "R13b_enrichment_WWR_posthoc_by_area_basis.csv"))
  write_csv_utf8(bind_rows_fill(robust), file.path(outdir, "R13c_enrichment_CR2_by_area_basis.csv"))
  write_csv_utf8(bind_rows_fill(diagnostics), file.path(outdir, "R13d_enrichment_diagnostics_by_area_basis.csv"))
} else {
  stop("Unknown task: ", task)
}
write_session_info(outdir)
