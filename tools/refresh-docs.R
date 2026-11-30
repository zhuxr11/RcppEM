Rcpp::compileAttributes()
roxygen2::roxygenise(load_code = function(path) {
  pkgload::load_all(path, export_all = FALSE, helpers = FALSE,
                   attach_testthat = FALSE, recompile = FALSE)
  asNamespace("RcppEM")
})
stopifnot(any(grepl("Full-covariance Gaussian", readLines("man/fit_em.Rd"), fixed = TRUE)))
source("tools/check-docs.R")
