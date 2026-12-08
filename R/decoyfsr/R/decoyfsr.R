.dfs_state <- new.env(parent = emptyenv())

# Locate the Python interpreter that has decoyfs: option, environment variable, then the "r-decoyfs" virtualenv.
.find_python <- function() {
  py <- getOption("decoyfsr.python", Sys.getenv("DECOYFSR_PYTHON", ""))
  if (nzchar(py)) {
    return(list(kind = "python", path = py))
  }
  if (reticulate::virtualenv_exists("r-decoyfs")) {
    return(list(kind = "virtualenv", path = "r-decoyfs"))
  }
  NULL
}

.service <- function() {
  if (!is.null(.dfs_state$service)) {
    return(.dfs_state$service)
  }
  found <- .find_python()
  if (!is.null(found) && !reticulate::py_available()) {
    if (found$kind == "python") {
      reticulate::use_python(found$path, required = TRUE)
    } else {
      reticulate::use_virtualenv(found$path, required = TRUE)
    }
  }
  svc <- tryCatch(reticulate::import("decoyfs.app.service", convert = TRUE), error = function(e) NULL)
  if (is.null(svc)) {
    stop("The Python library 'decoyfs' was not found. Run decoyfs_install() once, or set ",
         "options(decoyfsr.python = '<path to python>') to an interpreter that has it.", call. = FALSE)
  }
  .dfs_state$service <- svc
  svc
}

# Make a data.frame safe to hand to pandas: factors -> character, integers -> double (so NA is NaN).
.prep_data <- function(data) {
  if (!is.data.frame(data)) {
    stop("'data' must be a data.frame.", call. = FALSE)
  }
  data <- as.data.frame(data, stringsAsFactors = FALSE)
  for (nm in names(data)) {
    col <- data[[nm]]
    if (is.factor(col)) {
      data[[nm]] <- as.character(col)
    } else if (is.integer(col)) {
      data[[nm]] <- as.numeric(col)
    } else if (inherits(col, c("Date", "POSIXct", "POSIXlt"))) {
      data[[nm]] <- as.character(col)
    }
  }
  data
}

.chr <- function(x) as.list(as.character(x))

# Read a pandas table from the Python result as a plain data.frame (NULL when the table is absent).
.tbl <- function(svc, res, name) .pytable(svc, reticulate::py_get_attr(res, name))

.pytable <- function(svc, obj) {
  if (inherits(obj, "python.builtin.NoneType") || identical(class(obj)[1], "python.builtin.NoneType")) {
    return(NULL)
  }
  cols <- svc$table_to_columns(obj)
  cols <- lapply(cols, function(v) {
    v <- lapply(v, function(z) if (is.null(z)) NA else z)
    unlist(v, use.names = FALSE)
  })
  as.data.frame(cols, stringsAsFactors = FALSE, check.names = FALSE)
}

#' Install the Python library used by decoyfsr
#'
#' Creates a private Python virtual environment called \code{r-decoyfs} and installs
#' \code{decoyfs} in it. Run it once.
#'
#' @param source Name or local path of the Python package. Defaults to the PyPI package.
#' @param gui Also install the dependencies of the graphical interface (Streamlit).
#' @param python Optional path to a Python 3.9+ interpreter used to create the environment.
#' @param ... Passed to \code{reticulate::virtualenv_install()}.
#' @return Invisibly, the environment name.
#' @export
decoyfs_install <- function(source = "decoyfs", gui = FALSE, python = NULL, ...) {
  pkg <- if (gui) paste0(source, "[gui]") else source
  if (!reticulate::virtualenv_exists("r-decoyfs")) {
    reticulate::virtualenv_create("r-decoyfs", python = python)
  }
  reticulate::virtualenv_install("r-decoyfs", pkg, ignore_installed = FALSE, ...)
  message("Done. Restart R and call library(decoyfsr).")
  invisible("r-decoyfs")
}

#' List the rankers, controls, policies and comparators available
#' @return A named list of character vectors.
#' @export
decoyfs_modules <- function() {
  svc <- .service()
  list(
    presets = names(svc$PRESETS),
    rankers = unlist(svc$RANKER_LABELS),
    controls = unlist(svc$CONTROL_LABELS),
    comparators = vapply(svc$COMPARATORS, function(x) x[[1]], character(1)),
    models = unlist(svc$MODELS)
  )
}

#' Check a table before running the analysis
#'
#' Counts samples, variables and classes, and warns about small samples, more variables than
#' samples, heavy missingness, identifier-like columns and variables that separate the classes
#' almost perfectly (possible information leak).
#'
#' @param data A data.frame with one row per sample.
#' @param target Name of the outcome column.
#' @param exclude Names of columns to leave out.
#' @return A list with \code{n}, \code{p}, \code{classes}, \code{missing_share} and \code{warnings}.
#' @export
decoy_profile <- function(data, target, exclude = character()) {
  .service()$profile_table(.prep_data(data), target, reticulate::tuple(.chr(exclude)))
}

#' Select features with decoy controls
#'
#' @param data A data.frame with one row per sample.
#' @param target Name of the outcome column (a class label).
#' @param exclude Names of columns to leave out (identifiers, dates, free text, post-outcome measurements).
#' @param preset \code{"strict"} (every ranker must confirm a feature), \code{"balanced"} (at least half)
#'   or \code{"exploratory"} (any ranker).
#' @param rankers Ranking methods; see \code{decoyfs_modules()$rankers}. Default: all seven.
#' @param controls Decoy types: \code{"random"}, \code{"shadow"}, \code{"block"}.
#' @param alpha Shadow quantile is \code{1 - alpha}.
#' @param stability Add a subsampling stability filter (slower).
#' @param evaluate Compare with other strategies by cross-validation, repeating the selection inside every fold.
#' @param comparators Subset of \code{"none"}, \code{"fixed_k"}, \code{"cv_k"}, \code{"boruta"}, \code{"nabfs"}.
#' @param models One or more classifiers for the comparison: \code{"logreg"}, \code{"knn"}, \code{"xgb"}, \code{"mlp"}.
#'   Each is evaluated on the same folds.
#' @param cv Number of folds.
#' @param n_repeats Repetitions of the cross-validation.
#' @param seed Random seed.
#' @param high_cardinality \code{"drop"} or \code{"ordinal"} for categorical variables with more than 12 levels.
#' @param progress Print progress messages.
#' @return An object of class \code{decoyfs_result}: a list with \code{selected} (variables kept),
#'   \code{variables}, \code{report} (one row per encoded column), \code{summary} and \code{folds}
#'   (cross-validated comparison), \code{reduced} (outcome plus selected columns), \code{warnings},
#'   \code{notes}, \code{methods} (paragraph for a manuscript) and \code{.py} (the Python result).
#'
#' The proportion of decoys among the selected features is an empirical estimate, not a formal
#' false-discovery guarantee. Only the cross-validated figures are out-of-sample.
#' @examples
#' \dontrun{
#' res <- decoy_select(my_data, target = "diagnosis", exclude = "patient_id")
#' res
#' res$selected
#' decoy_report(res, "decoyfs_output")
#' }
#' @export
decoy_select <- function(data, target, exclude = character(), preset = "balanced",
                         rankers = c("anova", "chi2q", "l1lr", "mi", "relieff", "rf", "xgb_gain"),
                         controls = c("random", "shadow"), alpha = 0.05, stability = FALSE,
                         evaluate = TRUE, comparators = c("none", "fixed_k", "cv_k"),
                         models = "logreg", cv = 5, n_repeats = 1, seed = 0,
                         high_cardinality = "drop", progress = interactive()) {
  svc <- .service()
  cfg <- svc$AnalysisConfig(
    preset = preset, rankers = reticulate::tuple(as.list(rankers)), controls = reticulate::tuple(as.list(controls)),
    alpha = alpha, stability = isTRUE(stability), comparators = reticulate::tuple(as.list(comparators)),
    models = reticulate::tuple(as.list(models)), cv = as.integer(cv), n_repeats = as.integer(n_repeats),
    random_state = as.integer(seed),
    high_cardinality = high_cardinality, exclude = reticulate::tuple(as.list(as.character(exclude))),
    evaluate = isTRUE(evaluate)
  )
  say <- if (progress) function(m, f) message(sprintf("[%3.0f%%] %s", 100 * f, m)) else NULL
  res <- svc$run_analysis(.prep_data(data), target, cfg, progress = say)
  out <- list(
    selected = as.character(unlist(res$selected_variables)),
    selected_columns = as.character(unlist(res$selected_encoded)),
    variables = .tbl(svc, res, "variables"),
    report = .tbl(svc, res, "report"),
    summary = .tbl(svc, res, "summary"),
    folds = .tbl(svc, res, "comparison"),
    predictions = .tbl(svc, res, "predictions"),
    reduced = .tbl(svc, res, "reduced"),
    warnings = as.character(unlist(res$profile$warnings)),
    notes = as.character(unlist(res$notes)),
    n = res$profile$n, p = res$profile$p,
    seconds = res$seconds,
    methods = svc$methods_text(res),
    .py = res
  )
  class(out) <- "decoyfs_result"
  out
}

#' Final dataset with the selected features
#'
#' Rebuilds the table you started from, keeping the outcome and the features chosen by a strategy.
#'
#' @param result Output of \code{decoy_select()}.
#' @param data The data.frame that was analysed.
#' @param strategy \code{"DecoyFS"} or the name of a compared strategy (see \code{names(result$subsets)}).
#' @param min_votes Optional. Keep the features confirmed by at least this many rankers instead of using \code{strategy}
#'   (ignores the stability filter).
#' @param mode \code{"original"} (your columns) or \code{"encoded"} (the numeric matrix used by the analysis).
#' @param keep Extra columns to carry along, for example an identifier.
#' @return A data.frame with the rows that have a known outcome.
#' @export
decoy_dataset <- function(result, data, strategy = "DecoyFS", min_votes = NULL, mode = "original", keep = character()) {
  stopifnot(inherits(result, "decoyfs_result"))
  svc <- .service()
  res <- result$.py
  if (!is.null(min_votes)) {
    cols <- svc$vote_subset(res, as.integer(min_votes))
  } else {
    subsets <- res$subsets
    if (!strategy %in% names(subsets)) {
      stop("Unknown strategy '", strategy, "'. Available: ", paste(names(subsets), collapse = ", "), call. = FALSE)
    }
    cols <- subsets[[strategy]]
  }
  out <- svc$make_dataset(.prep_data(data), res, reticulate::tuple(as.list(as.character(unlist(cols)))), mode,
                          reticulate::tuple(.chr(keep)))
  .pytable(svc, out)
}

#' Write the report files
#'
#' Writes \code{feature_report.csv}, \code{variables.csv}, \code{reduced_dataset.csv}, \code{encoding.csv},
#' \code{cv_summary.csv}, \code{cv_folds.csv}, \code{config.json}, \code{methods.txt} and \code{report.html}.
#'
#' @param result Output of \code{decoy_select()}.
#' @param outdir Directory to write to (created if needed).
#' @return Invisibly, the path of \code{report.html}.
#' @export
decoy_report <- function(result, outdir = "decoyfs_output") {
  stopifnot(inherits(result, "decoyfs_result"))
  path <- .service()$write_report(result$.py, normalizePath(outdir, winslash = "/", mustWork = FALSE))
  message("Report written to ", path)
  invisible(path)
}

#' Start the graphical interface
#'
#' Needs the Python extras: \code{decoyfs_install(gui = TRUE)}.
#' @param port Local port.
#' @export
decoy_gui <- function(port = 8501) {
  .service()
  py <- reticulate::py_config()$python
  system2(py, c("-m", "decoyfs.app.cli", "--port", port), wait = FALSE)
  invisible(NULL)
}

#' @export
print.decoyfs_result <- function(x, ...) {
  cat(sprintf("DecoyFS: %d of %d variables selected (%d samples, %.0f s)\n",
              length(x$selected), x$p, x$n, x$seconds))
  cat("Selected:", if (length(x$selected)) paste(x$selected, collapse = ", ") else "none", "\n")
  for (w in c(x$warnings, x$notes)) cat("Warning:", w, "\n")
  if (!is.null(x$summary)) {
    cat("\nCross-validated comparison (selection repeated inside every fold):\n")
    print(x$summary[, c("model", "selector", "features", "auroc", "balanced_accuracy", "f1_macro")], row.names = FALSE)
  }
  invisible(x)
}
