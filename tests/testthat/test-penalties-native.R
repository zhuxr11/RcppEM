penalty_native <- new.env(parent=globalenv())
local({
  previous <- Sys.getenv("PKG_CPPFLAGS",unset=NA_character_)
  on.exit(if (is.na(previous)) Sys.unsetenv("PKG_CPPFLAGS") else Sys.setenv(PKG_CPPFLAGS=previous))
  include <- testthat::test_path("..","..","inst","include")
  if (dir.exists(include)) Sys.setenv(PKG_CPPFLAGS=paste(if(is.na(previous)) "" else previous,
    paste0("-I",shQuote(normalizePath(include,winslash="/")))))
  Rcpp::sourceCpp(testthat::test_path("fixtures","penalties.cpp"),env=penalty_native,showOutput=TRUE)
})
test_that("native typed compound fits and empty-component prior modes work", {
  checks <- penalty_native$penalty_native_checks()
  for (name in names(checks)) expect_true(checks[[name]],info=name)
})

test_that("all conjugate Gamma priors define empty-component modes and support typed counts", {
  checks <- penalty_native$conjugate_empty_checks()
  for (name in names(checks)) expect_true(checks[[name]], info=name)
})
