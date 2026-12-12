# Install the R packages used only by the reviewer-revision sensitivity analyses
# (currently: ordinal, for the cumulative-link mixed models in Q06d) into a
# SEPARATE library. The registered primary lock and its library are untouched.
#
#   scripts\portable_rscript.cmd scripts\install_revision_r_packages.R .r-env\revision-library
#   Rscript scripts/install_revision_r_packages.R .r-env/revision-library [repos]
#
# Then set "revision_r_library": "<that folder>" in
# configs/questionnaire_manuscript.local.json. The analysis appends this library
# after the locked one, so locked packages (Matrix, lme4, ...) keep their locked
# versions; only packages missing from the lock are installed here.
args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 1L) stop("Usage: install_revision_r_packages.R <library_dir> [repos]")
library_dir <- args[[1]]
repos <- if (length(args) >= 2L) args[[2]] else "https://cloud.r-project.org"
packages <- c("ordinal")

dir.create(library_dir, recursive = TRUE, showWarnings = FALSE)
library_dir <- normalizePath(library_dir, winslash = "/")
locked <- .libPaths()
# Dependencies already present in the locked library are not reinstalled.
.libPaths(c(locked, library_dir))
installed_anywhere <- rownames(utils::installed.packages(lib.loc = .libPaths()))
missing <- setdiff(packages, installed_anywhere)
if (length(missing)) {
  db <- utils::available.packages(repos = repos)
  needed <- unique(unlist(tools::package_dependencies(missing, db = db,
                                                      which = c("Depends", "Imports", "LinkingTo"),
                                                      recursive = TRUE)))
  needed <- setdiff(c(missing, needed), installed_anywhere)
  utils::install.packages(needed, lib = library_dir, repos = repos, dependencies = FALSE)
} else {
  message("All revision packages are already available; nothing to install.")
}

record <- lapply(packages, function(p) {
  path <- find.package(p, lib.loc = .libPaths(), quiet = TRUE)
  list(package = p,
       version = if (length(path)) as.character(utils::packageVersion(p, lib.loc = dirname(path))) else "not-installed",
       library = if (length(path)) normalizePath(dirname(path), winslash = "/") else NA_character_)
})
installed_here <- utils::installed.packages(lib.loc = library_dir)[, c("Package", "Version"), drop = FALSE]
summary <- list(
  R = as.character(getRversion()), platform = R.version$platform, repos = repos,
  library = library_dir, locked_library = locked,
  requested = record,
  installed_in_revision_library = stats::setNames(as.list(installed_here[, "Version"]), installed_here[, "Package"])
)
for (p in packages) {
  ok <- tryCatch({ loadNamespace(p); TRUE }, error = function(e) { message(conditionMessage(e)); FALSE })
  if (!ok) stop("Package ", p, " was installed but cannot be loaded with the locked library first")
}
record_path <- file.path(library_dir, "revision_packages_record.json")
writeLines(jsonlite::toJSON(summary, auto_unbox = TRUE, pretty = TRUE), record_path, useBytes = TRUE)
cat("Revision packages ready in", library_dir, "\n")
cat(readLines(record_path), sep = "\n")
