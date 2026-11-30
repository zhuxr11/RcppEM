library(RcppEM)
testthat::test_dir("tests/testthat", stop_on_failure = TRUE)
stopifnot(all(c("MviBinomial", "MvGaussian", "MviGaussian", "ArmadilloKMeans") %in%
              getNamespaceExports("RcppEM")))
cat("Installed R class exports and package tests passed.\n")
