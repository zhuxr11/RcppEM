options(repos = c(CRAN = "https://cloud.r-project.org"))
pkgbuild::clean_dll()
Rcpp::compileAttributes()
roxygen2::roxygenise()
source("tools/check-docs.R")
# Remove the documentation loader's debug objects before installation.
pkgbuild::clean_dll()
renv::snapshot(packages = c("extraDistr", "Rcpp", "RcppArmadillo", "roxygen2", "usethis",
                           "testthat", "pkgbuild", "pkgload", "knitr", "rmarkdown", "renv", "desc", "methods"),
               prompt = FALSE)
renv::install(".", rebuild = TRUE)
