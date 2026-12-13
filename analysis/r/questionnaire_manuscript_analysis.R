# Manuscript-aligned S1-S5 inference (manuscript Section 2.7.3 / Results 3.1).
#
# usage: questionnaire_manuscript_analysis.R input outdir iterations seed reml df_method
#   input      prepared formal questionnaire trials (one row per participant x scene)
#   outdir     output directory
#   iterations participant-cluster bootstrap draws (manuscript: 5000; 0 skips)
#   seed       RNG seed for the bootstrap draws
#   reml       1 = REML estimation (lme4 default), 0 = ML
#   df_method  emmeans lmer.df option ("kenward-roger", "satterthwaite", "asymptotic")
#
# Every output row states its estimator and adjustment. Nothing in this script
# chooses a specification from the results; reconciliation with the manuscript
# happens afterwards in Python and only reports agreement.
args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 6) {
  stop("usage: questionnaire_manuscript_analysis.R input outdir iterations seed reml df_method")
}
file_arg <- grep("^--file=", commandArgs(FALSE), value = TRUE)
script_dir <- dirname(normalizePath(sub("^--file=", "", file_arg[[1]])))
source(file.path(script_dir, "common.R"))
assert_packages()

input <- read_teacher_csv(args[[1]])
outdir <- args[[2]]
iterations <- as.integer(args[[3]])
seed <- as.integer(args[[4]])
reml <- identical(trimws(args[[5]]), "1")
df_method <- trimws(args[[6]])
# Default: the same WWR contrast across S1-S5, as for every other questionnaire contrast family.
wwr_family <- if (length(args) >= 7) trimws(args[[7]]) else "same_contrast_across_outcomes"
if (!wwr_family %in% c("within_outcome", "same_contrast_across_outcomes", "all15")) {
  stop("Unsupported WWR Holm family")
}
adjust_wwr <- function(frame, scheme = wwr_family) {
  # Preserve the intended family size even when a fit is missing.
  if (scheme == "all15") return(stats::p.adjust(frame$p.value, "holm", n = 15L))
  within <- scheme == "within_outcome"
  stats::ave(frame$p.value, if (within) frame$outcome else frame$contrast,
             FUN = function(p) stats::p.adjust(p, "holm", n = if (within) 3L else 5L))
}
dir.create(outdir, recursive = TRUE, showWarnings = FALSE)
emmeans::emm_options(lmer.df = df_method)

outcomes <- intersect(paste0("S", 1:5), names(input))
if (!length(outcomes)) stop("No S1-S5 outcome columns in the prepared input")
input$Participant <- factor(input$Participant)
input$WWR <- factor(input$WWR, levels = c("WWR15", "WWR45", "WWR75"))
input$Complexity <- factor(input$Complexity, levels = c("C0", "C1"))
input$ExperienceGroup <- factor(input$ExperienceGroup, levels = c("High", "Low"))
input$Gender <- factor(input$Gender)
input$OrderGroup <- factor(input$OrderGroup)
input$Block <- as.numeric(input$Block)
input$PositionWithinBlockCentered <- as.numeric(input$PositionWithinBlock) - 3.5
for (column in c("WWR", "Complexity", "ExperienceGroup")) {
  if (any(is.na(input[[column]]))) stop("Unrecognised level in ", column)
}

fixed_rhs <- paste(
  "WWR * Complexity + WWR * ExperienceGroup + Complexity * ExperienceGroup",
  "+ Gender + Block + PositionWithinBlockCentered + OrderGroup"
)
formula_for <- function(outcome, rhs = fixed_rhs) {
  stats::as.formula(paste0(outcome, " ~ ", rhs, " + (1|Participant)"))
}

fit_lmm <- function(formula, data) {
  warnings <- character()
  model <- withCallingHandlers(
    tryCatch(lme4::lmer(formula, data = data, REML = reml), error = function(e) e),
    warning = function(w) {
      warnings <<- c(warnings, conditionMessage(w))
      invokeRestart("muffleWarning")
    }
  )
  list(model = model, warnings = warnings)
}

convergence_messages <- function(model) {
  messages <- c(model@optinfo$conv$lme4$messages, model@optinfo$warnings)
  paste(unlist(messages), collapse = " | ")
}

key_rows <- list()
add_key <- function(key, value) {
  key_rows[[length(key_rows) + 1]] <<- data.frame(
    key = key, value = as.numeric(value), stringsAsFactors = FALSE
  )
}

contrast_frame <- function(emm, contrasts, outcome, family, estimator) {
  result <- summary(
    emmeans::contrast(emm, method = contrasts, adjust = "none"),
    infer = c(TRUE, TRUE), level = 0.95
  )
  result <- as.data.frame(result)
  names(result)[names(result) %in% c("lower.CL", "asymp.LCL")] <- "ci_low"
  names(result)[names(result) %in% c("upper.CL", "asymp.UCL")] <- "ci_high"
  names(result)[names(result) == "z.ratio"] <- "t.ratio"
  result$outcome <- outcome
  result$family <- family
  result$estimator <- estimator
  result
}

# Equal-weight marginal contrasts with CR2 (HTZ) inference, as in the EEG
# factor-level reanalysis: L comes from the emmeans reference grid.
cr2_contrasts <- function(model, emm, contrasts, V, outcome, family) {
  linfct <- emmeans::contrast(emm, method = contrasts)@linfct
  labels <- names(contrasts)
  rows <- list()
  beta <- lme4::fixef(model)
  if (ncol(linfct) != length(beta)) {
    stop("Rank-deficient fixed effects in ", outcome, "; marginal CR2 contrasts are undefined")
  }
  for (i in seq_len(nrow(linfct))) {
    L <- matrix(linfct[i, ], nrow = 1, dimnames = list(NULL, names(beta)))
    test <- as.data.frame(clubSandwich::Wald_test(model, constraints = L, vcov = V, test = "HTZ"))
    estimate <- drop(L %*% beta)
    se <- sqrt(drop(L %*% as.matrix(V) %*% t(L)))
    margin <- stats::qt(0.975, test$df_denom) * se
    rows[[i]] <- data.frame(
      outcome = outcome, family = family, contrast = labels[[i]],
      estimate = estimate, std.error = se, df = test$df_denom,
      ci_low = estimate - margin, ci_high = estimate + margin,
      p.value = test$p_val, estimator = "CR2_HTZ_equal_weight_marginal",
      stringsAsFactors = FALSE
    )
  }
  do.call(rbind, rows)
}

wwr_contrasts <- list(
  "WWR45-WWR15" = c(-1, 1, 0),
  "WWR75-WWR15" = c(-1, 0, 1),
  "WWR75-WWR45" = c(0, -1, 1)
)
complexity_contrast <- list("C0-C1" = c(1, -1))
experience_contrast <- list("Low-High" = c(-1, 1))
round_contrast <- list("Round2-Round1" = c(-1, 1))

models <- list()
diagnostics <- list()
fixed_rows <- list()
cr2_fixed_rows <- list()
omnibus_rows <- list()
emm_rows <- list()
contrast_rows <- list()
cr2_contrast_rows <- list()
interaction_posthoc_rows <- list()
temporal_rows <- list()

for (outcome in outcomes) {
  data <- input[is.finite(input[[outcome]]), , drop = FALSE]
  fitted <- fit_lmm(formula_for(outcome), data)
  model <- fitted$model
  if (inherits(model, "error")) {
    diagnostics[[outcome]] <- data.frame(
      outcome = outcome, status = "fit_failed", diagnostic = conditionMessage(model),
      stringsAsFactors = FALSE
    )
    next
  }
  models[[outcome]] <- model
  singular <- lme4::isSingular(model)
  messages <- convergence_messages(model)
  diagnostics[[outcome]] <- data.frame(
    outcome = outcome, status = "fit", reml = reml, df_method = df_method,
    n = stats::nobs(model), participants = length(unique(data$Participant)),
    singular = singular, converged = !nzchar(messages) && !length(fitted$warnings),
    convergence_messages = paste(c(messages, fitted$warnings), collapse = " | "),
    formula = paste(deparse(formula_for(outcome)), collapse = ""),
    stringsAsFactors = FALSE
  )
  add_key(paste0("Diag|", outcome, "|n"), stats::nobs(model))
  add_key(paste0("Diag|", outcome, "|participants"), length(unique(data$Participant)))
  add_key(paste0("Diag|", outcome, "|singular"), as.numeric(singular))

  fixed <- broom.mixed::tidy(model, effects = "fixed", conf.int = TRUE)
  fixed$outcome <- outcome
  fixed_rows[[outcome]] <- fixed
  cr2 <- cr2_rows(model, outcome, "manuscript_LMM", data$Participant)
  cr2_fixed_rows[[outcome]] <- cr2

  omnibus <- as.data.frame(emmeans::joint_tests(model))
  omnibus$outcome <- outcome
  omnibus$df_method <- df_method
  omnibus_rows[[outcome]] <- omnibus
  for (i in seq_len(nrow(omnibus))) {
    term <- trimws(omnibus$`model term`[[i]])
    add_key(paste0("Omnibus|", outcome, "|", term, "|F"), omnibus$F.ratio[[i]])
    add_key(paste0("Omnibus|", outcome, "|", term, "|p"), omnibus$p.value[[i]])
  }

  emm_wwr <- emmeans::emmeans(model, ~ WWR)
  emm_complexity <- emmeans::emmeans(model, ~ Complexity)
  emm_experience <- emmeans::emmeans(model, ~ ExperienceGroup)
  emm_cell <- emmeans::emmeans(model, ~ WWR * Complexity)
  emm_round <- emmeans::emmeans(model, ~ Block, at = list(Block = c(1, 2)))
  for (item in list(
    list("WWR", emm_wwr), list("Complexity", emm_complexity),
    list("ExperienceGroup", emm_experience), list("WWR:Complexity", emm_cell),
    list("Round", emm_round)
  )) {
    frame <- as.data.frame(summary(item[[2]], level = 0.95))
    names(frame)[names(frame) %in% c("lower.CL", "asymp.LCL")] <- "ci_low"
    names(frame)[names(frame) %in% c("upper.CL", "asymp.UCL")] <- "ci_high"
    frame$outcome <- outcome
    frame$grid <- item[[1]]
    emm_rows[[length(emm_rows) + 1]] <- frame
  }

  contrasts <- rbind(
    contrast_frame(emm_wwr, wwr_contrasts, outcome, "WWR_pairwise", "LMM_EMM"),
    contrast_frame(emm_complexity, complexity_contrast, outcome, "Complexity", "LMM_EMM"),
    contrast_frame(emm_experience, experience_contrast, outcome, "ExperienceGroup", "LMM_EMM"),
    contrast_frame(emm_round, round_contrast, outcome, "Round", "LMM_EMM")
  )
  contrast_rows[[outcome]] <- contrasts

  V <- clubSandwich::vcovCR(model, cluster = data$Participant, type = "CR2")
  cr2_contrast_rows[[outcome]] <- rbind(
    cr2_contrasts(model, emm_wwr, wwr_contrasts, V, outcome, "WWR_pairwise"),
    cr2_contrasts(model, emm_complexity, complexity_contrast, V, outcome, "Complexity"),
    cr2_contrasts(model, emm_experience, experience_contrast, V, outcome, "ExperienceGroup")
  )

  by_group <- as.data.frame(summary(
    emmeans::contrast(emmeans::emmeans(model, ~ WWR | ExperienceGroup),
                      method = wwr_contrasts, adjust = "none"),
    infer = c(TRUE, TRUE)
  ))
  by_group$posthoc_family <- "WWR pairwise within ExperienceGroup"
  by_wwr <- as.data.frame(summary(
    emmeans::contrast(emmeans::emmeans(model, ~ ExperienceGroup | WWR),
                      method = experience_contrast, adjust = "none"),
    infer = c(TRUE, TRUE)
  ))
  by_wwr$posthoc_family <- "ExperienceGroup contrast within WWR"
  posthoc <- bind_rows_fill(list(by_group, by_wwr))
  names(posthoc)[names(posthoc) %in% c("lower.CL", "asymp.LCL")] <- "ci_low"
  names(posthoc)[names(posthoc) %in% c("upper.CL", "asymp.UCL")] <- "ci_high"
  posthoc$outcome <- outcome
  posthoc$p.value.holm <- stats::ave(
    posthoc$p.value, posthoc$posthoc_family, FUN = function(p) stats::p.adjust(p, "holm")
  )
  interaction_posthoc_rows[[outcome]] <- posthoc

  slope <- as.data.frame(summary(
    emmeans::emtrends(model, ~ 1, var = "PositionWithinBlockCentered"),
    infer = c(TRUE, TRUE)
  ))
  names(slope)[names(slope) %in% c("lower.CL", "asymp.LCL")] <- "ci_low"
  names(slope)[names(slope) %in% c("upper.CL", "asymp.UCL")] <- "ci_high"
  names(slope)[names(slope) == "PositionWithinBlockCentered.trend"] <- "estimate"
  order_row <- omnibus[trimws(omnibus$`model term`) == "OrderGroup", , drop = FALSE]
  gender_row <- omnibus[trimws(omnibus$`model term`) == "Gender", , drop = FALSE]
  round_row <- contrasts[contrasts$family == "Round", , drop = FALSE]
  temporal_rows[[outcome]] <- data.frame(
    outcome = outcome,
    term = c("Round2-Round1", "PositionWithinBlock (per position)", "OrderGroup (omnibus)", "Gender (omnibus)"),
    estimate = c(round_row$estimate, slope$estimate, NA, NA),
    ci_low = c(round_row$ci_low, slope$ci_low, NA, NA),
    ci_high = c(round_row$ci_high, slope$ci_high, NA, NA),
    F.ratio = c(NA, NA, order_row$F.ratio[1], gender_row$F.ratio[1]),
    p.value = c(round_row$p.value, slope$p.value, order_row$p.value[1], gender_row$p.value[1]),
    stringsAsFactors = FALSE
  )
}

# Select the family from configuration only. Keep alternatives for reconciliation.
contrasts_all <- bind_rows_fill(contrast_rows)
contrasts_all$p.value.holm <- NA_real_
is_wwr <- contrasts_all$family == "WWR_pairwise"
wwr_rows <- contrasts_all[is_wwr, , drop = FALSE]
contrasts_all$p.value.holm[is_wwr] <- adjust_wwr(wwr_rows)
contrasts_all$p.value.holm.wwr_all15 <- NA_real_
contrasts_all$p.value.holm.wwr_all15[is_wwr] <- adjust_wwr(wwr_rows, "all15")
contrasts_all$p.value.holm.wwr_across5 <- NA_real_
contrasts_all$p.value.holm.wwr_across5[is_wwr] <- adjust_wwr(wwr_rows, "same_contrast_across_outcomes")
contrasts_all$p.value.holm.wwr_within3 <- NA_real_
contrasts_all$p.value.holm.wwr_within3[is_wwr] <- adjust_wwr(wwr_rows, "within_outcome")
for (family in c("Complexity", "ExperienceGroup", "Round")) {
  rows <- contrasts_all$family == family
  contrasts_all$p.value.holm[rows] <- stats::p.adjust(contrasts_all$p.value[rows], "holm")
}
contrasts_all$holm_family <- ifelse(
  is_wwr, wwr_family, "same contrast across S1-S5"
)
for (i in seq_len(nrow(contrasts_all))) {
  stem <- paste0("LMM|", contrasts_all$outcome[[i]], "|", contrasts_all$contrast[[i]], "|")
  add_key(paste0(stem, "estimate"), contrasts_all$estimate[[i]])
  add_key(paste0(stem, "ci_low"), contrasts_all$ci_low[[i]])
  add_key(paste0(stem, "ci_high"), contrasts_all$ci_high[[i]])
  add_key(paste0(stem, "p"), contrasts_all$p.value[[i]])
  add_key(paste0(stem, "p_holm"), contrasts_all$p.value.holm[[i]])
}

temporal <- bind_rows_fill(temporal_rows)
temporal$p.value.holm <- stats::ave(
  temporal$p.value, temporal$term, FUN = function(p) stats::p.adjust(p, "holm")
)
temporal$holm_family <- "same term across S1-S5"
for (i in seq_len(nrow(temporal))) {
  stem <- paste0("Temporal|", temporal$outcome[[i]], "|", temporal$term[[i]], "|")
  add_key(paste0(stem, "estimate"), temporal$estimate[[i]])
  add_key(paste0(stem, "p_holm"), temporal$p.value.holm[[i]])
}
temporal_terms <- c("Round2-Round1", "PositionWithinBlock (per position)", "OrderGroup (omnibus)")
trigger <- any(
  temporal$p.value.holm[temporal$term %in% temporal_terms] < 0.05, na.rm = TRUE
)
add_key("Temporal|trigger_round_interaction_models", as.numeric(trigger))

cr2_all <- bind_rows_fill(cr2_contrast_rows)
cr2_all$p.value.holm <- NA_real_
cr2_wwr <- cr2_all$family == "WWR_pairwise"
cr2_all$p.value.holm[cr2_wwr] <- adjust_wwr(cr2_all[cr2_wwr, , drop = FALSE])
cr2_all$holm_family <- ifelse(cr2_wwr, wwr_family, "same contrast across S1-S5")
for (family in c("Complexity", "ExperienceGroup")) {
  rows <- cr2_all$family == family
  cr2_all$p.value.holm[rows] <- stats::p.adjust(cr2_all$p.value[rows], "holm")
}
for (i in seq_len(nrow(cr2_all))) {
  stem <- paste0("CR2|", cr2_all$outcome[[i]], "|", cr2_all$contrast[[i]], "|")
  add_key(paste0(stem, "estimate"), cr2_all$estimate[[i]])
  add_key(paste0(stem, "ci_low"), cr2_all$ci_low[[i]])
  add_key(paste0(stem, "ci_high"), cr2_all$ci_high[[i]])
  add_key(paste0(stem, "p_holm"), cr2_all$p.value.holm[[i]])
}

posthoc_all <- bind_rows_fill(interaction_posthoc_rows)
if (nrow(posthoc_all)) {
  significant <- posthoc_all[is.finite(posthoc_all$p.value.holm) & posthoc_all$p.value.holm < 0.05, , drop = FALSE]
  for (outcome in outcomes) {
    add_key(
      paste0("PostHoc|", outcome, "|WWRxExperience|n_holm_significant"),
      sum(significant$outcome == outcome)
    )
  }
}

# Conditional WWR x round and Complexity x round models (manuscript: fitted only
# when a temporal term meets the Holm-corrected trigger criterion).
round_interaction_rows <- list()
if (trigger) {
  for (outcome in names(models)) {
    data <- input[is.finite(input[[outcome]]), , drop = FALSE]
    rhs <- paste(fixed_rhs, "+ WWR:Block + Complexity:Block")
    fitted <- fit_lmm(formula_for(outcome, rhs), data)
    if (inherits(fitted$model, "error")) {
      round_interaction_rows[[outcome]] <- data.frame(outcome = outcome, status = "fit_failed",
                                                      diagnostic = conditionMessage(fitted$model))
      next
    }
    tests <- as.data.frame(emmeans::joint_tests(fitted$model))
    tests$outcome <- outcome
    round_interaction_rows[[outcome]] <- tests
  }
}
write_csv_utf8(
  if (trigger) bind_rows_fill(round_interaction_rows) else data.frame(
    status = "not_fitted",
    reason = "no round, position or sequence-group term met the Holm-adjusted trigger"
  ),
  file.path(outdir, "Q08b_round_interaction_models.csv")
)

# Gender sensitivity and participant-level gender x experience association.
gender_rows <- list()
for (outcome in names(models)) {
  data <- input[is.finite(input[[outcome]]), , drop = FALSE]
  specs <- list(
    primary_with_gender = fixed_rhs,
    without_gender = sub("\\+ Gender ", "", fixed_rhs),
    gender_by_experience = paste(fixed_rhs, "+ Gender:ExperienceGroup")
  )
  for (name in names(specs)) {
    fitted <- if (name == "primary_with_gender") list(model = models[[outcome]]) else
      fit_lmm(formula_for(outcome, specs[[name]]), data)
    if (inherits(fitted$model, "error")) {
      gender_rows[[length(gender_rows) + 1]] <- data.frame(outcome = outcome, specification = name,
        status = "fit_failed", diagnostic = conditionMessage(fitted$model))
      next
    }
    tests <- as.data.frame(emmeans::joint_tests(fitted$model))
    tests <- tests[trimws(tests$`model term`) %in% c(
      "ExperienceGroup", "WWR:ExperienceGroup", "Complexity:ExperienceGroup",
      "Gender", "ExperienceGroup:Gender"
    ), , drop = FALSE]
    experience <- contrast_frame(
      emmeans::emmeans(fitted$model, ~ ExperienceGroup), experience_contrast,
      outcome, "ExperienceGroup", "LMM_EMM"
    )
    tests$low_minus_high <- experience$estimate
    tests$low_minus_high_ci_low <- experience$ci_low
    tests$low_minus_high_ci_high <- experience$ci_high
    tests$outcome <- outcome
    tests$specification <- name
    tests$status <- "fit"
    gender_rows[[length(gender_rows) + 1]] <- tests
  }
}
write_csv_utf8(bind_rows_fill(gender_rows), file.path(outdir, "Q07b_gender_sensitivity_models.csv"))

participants <- unique(input[c("Participant", "ExperienceGroup", "Gender")])
if (any(duplicated(participants$Participant))) stop("Participant-level Gender/ExperienceGroup is not constant")
fisher_table <- table(participants$Gender, participants$ExperienceGroup)
fisher <- stats::fisher.test(fisher_table)
fisher_frame <- as.data.frame.matrix(fisher_table)
fisher_frame$Gender <- rownames(fisher_frame)
fisher_frame$fisher_p_two_sided <- fisher$p.value
fisher_frame$odds_ratio <- unname(fisher$estimate)
write_csv_utf8(fisher_frame, file.path(outdir, "Q07c_experience_by_gender_fisher.csv"))
add_key("Fisher|ExperienceGroup_x_Gender|p", fisher$p.value)

# Participant-cluster bootstrap: the same resampled participant sets are used
# for every outcome; each resampled participant receives a new cluster label.
bootstrap_rows <- list()
bootstrap_summary <- list()
if (iterations > 0 && length(models)) {
  set.seed(seed)
  ids <- levels(droplevels(input$Participant))
  draws <- matrix(sample.int(length(ids), length(ids) * iterations, replace = TRUE),
                  nrow = iterations)
  for (outcome in names(models)) {
    model <- models[[outcome]]
    targets <- list(
      emmeans::contrast(emmeans::emmeans(model, ~ WWR), method = wwr_contrasts)@linfct,
      emmeans::contrast(emmeans::emmeans(model, ~ Complexity), method = complexity_contrast)@linfct
    )
    L <- do.call(rbind, targets)
    rownames(L) <- c(names(wwr_contrasts), names(complexity_contrast))
    beta_names <- names(lme4::fixef(model))
    data <- input[is.finite(input[[outcome]]), , drop = FALSE]
    cluster_rows <- split(seq_len(nrow(data)), data$Participant)
    cluster_labels <- paste0("boot_", seq_along(ids))
    estimates <- matrix(NA_real_, nrow = iterations, ncol = nrow(L),
                        dimnames = list(NULL, rownames(L)))
    failures <- character()
    for (b in seq_len(iterations)) {
      selected <- cluster_rows[ids[draws[b, ]]]
      boot <- data[unlist(selected, use.names = FALSE), , drop = FALSE]
      boot$Participant <- factor(rep(cluster_labels, lengths(selected)))
      fitted <- fit_lmm(formula_for(outcome), boot)
      if (inherits(fitted$model, "error")) {
        failures <- c(failures, paste0(b, ": ", conditionMessage(fitted$model)))
        next
      }
      beta <- lme4::fixef(fitted$model)
      if (!identical(names(beta), beta_names)) {
        failures <- c(failures, paste0(b, ": fixed-effect columns differ (rank deficiency)"))
        next
      }
      estimates[b, ] <- drop(L %*% beta)
    }
    point <- drop(L %*% lme4::fixef(model))
    for (k in seq_len(ncol(estimates))) {
      values <- estimates[, k]
      values <- values[is.finite(values)]
      row <- data.frame(
        outcome = outcome, contrast = colnames(estimates)[[k]], estimate = point[[k]],
        ci_low = stats::quantile(values, 0.025, names = FALSE),
        ci_high = stats::quantile(values, 0.975, names = FALSE),
        successful_draws = length(values), failed_draws = iterations - length(values),
        iterations = iterations, seed = seed, method = "participant_cluster_percentile",
        stringsAsFactors = FALSE
      )
      bootstrap_summary[[length(bootstrap_summary) + 1]] <- row
      stem <- paste0("Boot|", outcome, "|", row$contrast, "|")
      add_key(paste0(stem, "ci_low"), row$ci_low)
      add_key(paste0(stem, "ci_high"), row$ci_high)
      add_key(paste0(stem, "failed_draws"), row$failed_draws)
    }
    bootstrap_rows[[outcome]] <- data.frame(
      outcome = outcome, failure = if (length(failures)) failures else NA_character_
    )
  }
}
write_csv_utf8(bind_rows_fill(bootstrap_summary), file.path(outdir, "Q06b_cluster_bootstrap_contrasts.csv"))
write_csv_utf8(bind_rows_fill(bootstrap_rows), file.path(outdir, "Q06c_cluster_bootstrap_failures.csv"))

# Cumulative-link mixed models (ordinal outcomes). The ordinal package is not in
# the registered primary lock; its absence is recorded, never silently skipped.
# A separate revision library (PAPER_ANALYSIS_REVISION_RLIB, set by the Python
# stage from config revision_r_library) is appended AFTER the locked library, so
# every locked package (lme4, Matrix, emmeans, ...) still resolves to its locked
# version and only packages absent from the lock, such as ordinal, come from it.
revision_library <- Sys.getenv("PAPER_ANALYSIS_REVISION_RLIB", "")
if (nzchar(revision_library)) {
  if (!dir.exists(revision_library)) stop("Configured revision R library does not exist: ", revision_library)
  .libPaths(c(.libPaths(), normalizePath(revision_library, winslash = "/")))
}
ordinal_load <- tryCatch({ loadNamespace("ordinal"); "" }, error = function(e) conditionMessage(e))
clmm_rows <- list()
if (!nzchar(ordinal_load)) {
  ordinal_version <- as.character(utils::packageVersion("ordinal"))
  for (outcome in names(models)) {
    data <- input[is.finite(input[[outcome]]), , drop = FALSE]
    data$ordinal_response <- factor(data[[outcome]], ordered = TRUE)
    formula <- stats::as.formula(paste0("ordinal_response ~ ", fixed_rhs, " + (1|Participant)"))
    model <- tryCatch(ordinal::clmm(formula, data = data, link = "logit", Hess = TRUE),
                      error = function(e) e)
    if (inherits(model, "error")) {
      clmm_rows[[outcome]] <- data.frame(outcome = outcome, status = "fit_failed",
                                         diagnostic = conditionMessage(model), ordinal_version = ordinal_version)
      next
    }
    frames <- list(
      contrast_frame(emmeans::emmeans(model, ~ Complexity, mode = "latent"),
                     complexity_contrast, outcome, "Complexity", "CLMM_latent_logit"),
      contrast_frame(emmeans::emmeans(model, ~ WWR, mode = "latent"),
                     wwr_contrasts, outcome, "WWR_pairwise", "CLMM_latent_logit")
    )
    frame <- bind_rows_fill(frames)
    frame$status <- if (isTRUE(model$optRes$convergence == 0) &&
                        all(is.finite(frame$p.value))) "fit" else "check_convergence"
    frame$convergence_code <- model$optRes$convergence
    frame$max_abs_gradient <- max(abs(model$gradient))
    frame$ordinal_version <- ordinal_version
    clmm_rows[[outcome]] <- frame
  }
  clmm <- bind_rows_fill(clmm_rows)
  if ("p.value" %in% names(clmm)) {
    clmm$p.value.holm <- NA_real_
    clmm$holm_family <- ifelse(clmm$family == "WWR_pairwise", wwr_family, "same contrast across S1-S5")
    for (family in c("Complexity", "WWR_pairwise")) {
      rows <- !is.na(clmm$family) & clmm$family == family
      clmm$p.value.holm[rows] <- if (family == "Complexity") {
        stats::p.adjust(clmm$p.value[rows], "holm", n = 5L)
      } else {
        adjust_wwr(clmm[rows, , drop = FALSE])
      }
    }
    for (i in which(!is.na(clmm$contrast))) {
      stem <- paste0("CLMM|", clmm$outcome[[i]], "|", clmm$contrast[[i]], "|")
      add_key(paste0(stem, "estimate"), clmm$estimate[[i]])
      add_key(paste0(stem, "p_holm"), clmm$p.value.holm[[i]])
    }
  }
} else {
  clmm <- data.frame(status = "blocked_missing_package",
                     diagnostic = paste0("R package 'ordinal' could not be loaded (", ordinal_load,
                                         "); install it with scripts/install_revision_r_packages.R ",
                                         "and set revision_r_library"),
                     library_paths = paste(.libPaths(), collapse = "; "))
}
add_key("CLMM|available", as.numeric(!nzchar(ordinal_load)))
write_csv_utf8(clmm, file.path(outdir, "Q06d_clmm_ordinal_models.csv"))

write_csv_utf8(bind_rows_fill(diagnostics), file.path(outdir, "Q05a_model_diagnostics.csv"))
write_csv_utf8(bind_rows_fill(fixed_rows), file.path(outdir, "Q05b_fixed_effects.csv"))
write_csv_utf8(bind_rows_fill(omnibus_rows), file.path(outdir, "Q05c_omnibus_tests.csv"))
write_csv_utf8(bind_rows_fill(emm_rows), file.path(outdir, "Q05d_estimated_marginal_means.csv"))
write_csv_utf8(contrasts_all, file.path(outdir, "Q05e_contrasts_holm.csv"))
write_csv_utf8(bind_rows_fill(cr2_fixed_rows), file.path(outdir, "Q06a_cr2_fixed_effects.csv"))
write_csv_utf8(cr2_all, file.path(outdir, "Q06e_cr2_marginal_contrasts.csv"))
write_csv_utf8(posthoc_all, file.path(outdir, "Q07a_wwr_by_experience_posthoc.csv"))
write_csv_utf8(temporal, file.path(outdir, "Q08a_temporal_terms.csv"))
write_csv_utf8(bind_rows_fill(key_rows), file.path(outdir, "Q_key_results_R.csv"))
write_session_info(outdir)
