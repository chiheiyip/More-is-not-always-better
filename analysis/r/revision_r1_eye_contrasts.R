# Reviewer 1 (1): WWR contrasts for Table Share and Window Share with 95% CIs.
#
# usage: revision_r1_eye_contrasts.R input outdir
#   input   sealed eye_stage2_model_input.csv (unchanged teacher-run input)
#   outdir  output directory
#
# The ordered-beta primary models and Gaussian CR2 companions are refitted with
# exactly the stage-2 formula; their fixed effects are written so Python can
# verify they reproduce the sealed 09_familyA_primary_models.csv before any
# contrast is reported. Contrasts are marginal over the other factors (equal
# weights) and, because of the WWR x Complexity interaction, also within C0/C1.
args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 2) stop("usage: revision_r1_eye_contrasts.R input outdir")
file_arg <- grep("^--file=", commandArgs(FALSE), value = TRUE)
script_dir <- dirname(normalizePath(sub("^--file=", "", file_arg[[1]])))
source(file.path(script_dir, "common.R"))
assert_packages()
input <- read_teacher_csv(args[[1]])
outdir <- args[[2]]
dir.create(outdir, recursive = TRUE, showWarnings = FALSE)
input$IncludedPrimary <- as.logical(input$IncludedPrimary)
input <- input[input$IncludedPrimary %in% TRUE, , drop = FALSE]
for (column in c("Participant", "WWR", "Complexity", "Gender", "OrderGroup", "ExperienceGroup")) {
  input[[column]] <- factor(input[[column]])
}
formula_for <- function(outcome) stats::as.formula(paste0(
  outcome,
  " ~ WWR * Complexity + WWR * ExperienceGroup + ",
  "Complexity * ExperienceGroup + Gender + Block + ",
  "PositionWithinBlockCentered + OrderGroup + (1|Participant)"
))
wwr_contrasts <- list(
  "WWR45-WWR15" = c(-1, 1, 0), "WWR75-WWR15" = c(-1, 0, 1), "WWR75-WWR45" = c(0, -1, 1)
)
standardise <- function(frame) {
  frame <- as.data.frame(frame)
  names(frame)[names(frame) %in% c("lower.CL", "asymp.LCL")] <- "ci_low"
  names(frame)[names(frame) %in% c("upper.CL", "asymp.UCL")] <- "ci_high"
  names(frame)[names(frame) == "z.ratio"] <- "t.ratio"
  frame
}
contrast_rows <- function(emm, label, outcome, model, scale) {
  frame <- standardise(summary(
    emmeans::contrast(emm, method = wwr_contrasts, adjust = "none"),
    infer = c(TRUE, TRUE), level = 0.95
  ))
  frame$outcome <- outcome
  frame$model <- model
  frame$scale <- scale
  frame$grid <- label
  if (!"Complexity" %in% names(frame)) frame$Complexity <- "marginal"
  frame
}

fixed_rows <- list(); contrast_list <- list(); emm_list <- list(); cr2_list <- list()
for (outcome in c("TableShare", "WindowShare")) {
  data <- input[is.finite(input[[outcome]]), , drop = FALSE]
  beta_model <- glmmTMB::glmmTMB(formula_for(outcome), data = data,
                                 family = glmmTMB::ordbeta(link = "logit"))
  lmm <- lme4::lmer(formula_for(outcome), data = data, REML = FALSE)
  fixed_rows[[length(fixed_rows) + 1]] <- tidy_mixed(beta_model, outcome, "teacher_eye_ordered_beta_mixed")
  fixed_rows[[length(fixed_rows) + 1]] <- tidy_mixed(lmm, outcome, "teacher_eye_lmm_CR2_companion")

  for (spec in list(list("marginal", ~ WWR), list("within_Complexity", ~ WWR | Complexity))) {
    beta_emm <- emmeans::emmeans(beta_model, spec[[2]])
    contrast_list[[length(contrast_list) + 1]] <- contrast_rows(
      beta_emm, spec[[1]], outcome, "ordered_beta", "logit (log odds ratio)")
    response <- emmeans::regrid(beta_emm, transform = "response")
    contrast_list[[length(contrast_list) + 1]] <- contrast_rows(
      response, spec[[1]], outcome, "ordered_beta",
      "inverse-logit of the linear predictor (continuous-component mean), proportion")
    lmm_emm <- emmeans::emmeans(lmm, spec[[2]])
    contrast_list[[length(contrast_list) + 1]] <- contrast_rows(
      lmm_emm, spec[[1]], outcome, "lmm_companion", "proportion (model-based Kenward-Roger)")
    for (item in list(list("ordered_beta_response", response), list("lmm_companion", lmm_emm))) {
      frame <- standardise(summary(item[[2]], level = 0.95))
      frame$outcome <- outcome; frame$model <- item[[1]]; frame$grid <- spec[[1]]
      if (!"Complexity" %in% names(frame)) frame$Complexity <- "marginal"
      emm_list[[length(emm_list) + 1]] <- frame
    }
    # CR2 (HTZ) inference for the companion LMM on the proportion scale.
    V <- clubSandwich::vcovCR(lmm, cluster = data$Participant, type = "CR2")
    linfct <- emmeans::contrast(lmm_emm, method = wwr_contrasts)@linfct
    labels <- as.data.frame(summary(emmeans::contrast(lmm_emm, method = wwr_contrasts)))
    beta <- lme4::fixef(lmm)
    for (i in seq_len(nrow(linfct))) {
      L <- matrix(linfct[i, ], nrow = 1, dimnames = list(NULL, names(beta)))
      test <- as.data.frame(clubSandwich::Wald_test(lmm, constraints = L, vcov = V, test = "HTZ"))
      estimate <- drop(L %*% beta)
      se <- sqrt(drop(L %*% as.matrix(V) %*% t(L)))
      margin <- stats::qt(0.975, test$df_denom) * se
      cr2_list[[length(cr2_list) + 1]] <- data.frame(
        outcome = outcome, grid = spec[[1]],
        Complexity = if ("Complexity" %in% names(labels)) as.character(labels$Complexity[[i]]) else "marginal",
        contrast = as.character(labels$contrast[[i]]), estimate = estimate, std.error = se,
        df = test$df_denom, ci_low = estimate - margin, ci_high = estimate + margin,
        p.value = test$p_val, model = "lmm_companion", scale = "proportion (CR2/HTZ)",
        stringsAsFactors = FALSE
      )
    }
  }
}
contrasts <- bind_rows_fill(contrast_list)
contrasts$p.value.holm <- stats::ave(
  contrasts$p.value,
  interaction(contrasts$outcome, contrasts$model, contrasts$scale, contrasts$grid,
              contrasts$Complexity, drop = TRUE),
  FUN = function(p) stats::p.adjust(p, "holm")
)
contrasts$holm_family <- "three WWR pairwise contrasts within outcome, model, scale and grid cell"
cr2 <- bind_rows_fill(cr2_list)
cr2$p.value.holm <- stats::ave(
  cr2$p.value, interaction(cr2$outcome, cr2$grid, cr2$Complexity, drop = TRUE),
  FUN = function(p) stats::p.adjust(p, "holm")
)
write_csv_utf8(bind_rows_fill(fixed_rows), file.path(outdir, "R02a_refit_fixed_effects.csv"))
write_csv_utf8(contrasts, file.path(outdir, "R02b_share_WWR_contrasts.csv"))
write_csv_utf8(cr2, file.path(outdir, "R02c_share_WWR_contrasts_CR2.csv"))
write_csv_utf8(bind_rows_fill(emm_list), file.path(outdir, "R02d_share_marginal_means.csv"))
write_session_info(outdir)
