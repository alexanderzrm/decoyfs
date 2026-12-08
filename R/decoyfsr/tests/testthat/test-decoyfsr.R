skip_if_no_decoyfs <- function() {
  skip_if(is.null(decoyfsr:::.find_python()) && !reticulate::py_module_available("decoyfs"),
          "Python library decoyfs not available")
}

make_table <- function(n = 200) {
  set.seed(1)
  y <- rbinom(n, 1, 0.5)
  data.frame(
    id = seq_len(n), signal = y * 1.5 + rnorm(n), noise1 = rnorm(n), noise2 = rnorm(n),
    site = factor(sample(c("A", "B", "C"), n, TRUE)), age = as.integer(sample(20:80, n, TRUE)),
    dx = ifelse(y == 1, "case", "control")
  )
}

test_that("profile flags an identifier column", {
  skip_if_no_decoyfs()
  p <- decoy_profile(make_table(), "dx")
  expect_equal(p$n, 200)
  expect_true(any(grepl("identifier", p$warnings)))
})

test_that("decoy_select finds the informative variable and writes a report", {
  skip_if_no_decoyfs()
  d <- make_table()
  d$age[3] <- NA
  res <- decoy_select(d, "dx", exclude = "id", comparators = "none", cv = 3, progress = FALSE)
  expect_s3_class(res, "decoyfs_result")
  expect_true("signal" %in% res$selected)
  expect_equal(colnames(res$reduced)[1], "dx")
  expect_equal(nrow(res$summary), 2)
  expect_true("model" %in% names(res$summary))
  ds <- decoy_dataset(res, d)
  expect_true("signal" %in% colnames(ds) && !"noise1" %in% colnames(ds))
  expect_equal(nrow(ds), 200)
  expect_true(is.numeric(res$summary$auroc) && is.numeric(res$report$votes))
  out <- file.path(tempdir(), "dfs_out")
  decoy_report(res, out)
  expect_true(file.exists(file.path(out, "report.html")))
})
