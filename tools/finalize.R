options(repos = c(CRAN = "https://cloud.r-project.org"))
pkgbuild::clean_dll()
Rcpp::compileAttributes()
roxygen2::roxygenise()
source("tools/check-docs.R")
# Remove the documentation loader's debug objects before installation.
pkgbuild::clean_dll()
renv::snapshot(prompt = FALSE)
renv::install(".", rebuild = TRUE)
