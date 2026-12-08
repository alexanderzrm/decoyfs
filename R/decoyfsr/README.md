# decoyfsr

R interface to the [DecoyFS](https://github.com/alexanderzrm/decoyfs) Python library: decoy-referenced feature selection for
tabular classification. It is a thin wrapper that calls Python through [reticulate](https://rstudio.github.io/reticulate/);
the method itself is not reimplemented, so R and Python give the same results for the same seed.

## Install

```r
install.packages("reticulate")
# from the repository folder:
install.packages("R/decoyfsr", repos = NULL, type = "source")   # or: remotes::install_github("alexanderzrm/decoyfs", subdir = "R/decoyfsr")

library(decoyfsr)
decoyfs_install()            # once: private Python environment "r-decoyfs" with the decoyfs library
# decoyfs_install(source = "C:/path/to/DecoyFS", gui = TRUE)   # from a local copy, with the graphical interface
```

A Python 3.10+ installation is needed (reticulate can download one: `reticulate::install_python()`). On Windows, a Python from the
Microsoft Store cannot be loaded by R; use the installer from python.org.

## Use

```r
library(decoyfsr)
decoy_profile(my_data, "diagnosis", exclude = "patient_id")      # checks and warnings
res <- decoy_select(my_data, target = "diagnosis", exclude = "patient_id",
                    preset = "balanced", comparators = c("none", "fixed_k", "cv_k"),
                    models = c("logreg", "knn"), cv = 5)       # one or more classifiers
res                         # selected variables and cross-validated comparison
res$selected                # character vector
res$reduced                 # data.frame: outcome + selected columns
res$summary                 # AUROC, balanced accuracy, F1 ... per model and selector (selection repeated inside each fold)
res$predictions             # out-of-fold class probabilities
decoy_dataset(res, my_data)                   # your original columns, restricted to the selected variables
decoy_dataset(res, my_data, strategy = "Top 25 % of features by consensus rank")   # or the subset of another strategy
decoy_dataset(res, my_data, min_votes = 5)    # or the variables confirmed by at least 5 rankers
cat(res$methods)            # methods paragraph for a manuscript
decoy_report(res, "decoyfs_output")   # HTML report, CSV tables, config.json
decoy_gui()                 # graphical interface in the browser
decoyfs_modules()           # available rankers, controls, comparators, models
```

Factors and dates are converted to text, and integers to numeric, before the data are passed to Python; categorical variables are
then encoded as described in `docs/gui.md`.

To use a specific interpreter: `options(decoyfsr.python = "C:/path/to/python.exe")` or the environment variable `DECOYFSR_PYTHON`.

## Tests

```r
testthat::test_dir("R/decoyfsr/tests/testthat")
```
They are skipped when the Python library is not available.

## Status

Version 0.1.0. Tested on Windows with R 4.3 and Python 3.12. The package is not on CRAN.
