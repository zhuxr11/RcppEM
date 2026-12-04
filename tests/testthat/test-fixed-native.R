fixed_native <- new.env(parent = globalenv())
local({
  previous <- Sys.getenv("PKG_CPPFLAGS", unset = NA_character_)
  on.exit({
    if (is.na(previous)) Sys.unsetenv("PKG_CPPFLAGS")
    else Sys.setenv(PKG_CPPFLAGS = previous)
  })
  include <- testthat::test_path("..", "..", "inst", "include")
  if (dir.exists(include))
    Sys.setenv(PKG_CPPFLAGS = paste(if (is.na(previous)) "" else previous,
      paste0("-I", shQuote(normalizePath(include, winslash = "/")))))
  Rcpp::sourceCpp(testthat::test_path("fixtures", "fixed.cpp"),
                 env = fixed_native, showOutput = TRUE)
})
test_that("typed fixed() owns matrices and cubes and dispatches conditional extensions", {
  expect_true(all(unlist(fixed_native$test_fixed_native())))
  x <- array(4, c(3,2,1))
  model <- fixed(fixed_native$fixed_cube_component(), offset = array(1.5, c(1,2,1)))
  fit <- fit_em(x, model)
  expect_equal(fit$parameters[[1]]$offset, array(1.5, c(1,2,1)))
  expect_equal(fit$parameters[[1]]$bias, 2.5)
})
test_that("hooks cannot change fixed values at any mutable stage", {
  for (stage in 0:2)
    expect_error(fit_em(matrix(c(1,2,4), ncol=1), fixed(mv_gaussian(), mean=0),
      hooks=fixed_native$fixed_edit_hook(stage)), "conflicts with fixed")
})
test_that("warnings reflect only the remaining free update", {
  f <- NULL
  expect_warning(f <- fit_em(matrix(c(1,2,4), ncol=1), fixed(mv_gaussian(), mean=0),
    hooks=fixed_native$fixed_edit_hook(1, "covariance")), "M-step does not use old")
  expect_equal(f$parameters[[1]]$covariance[1], 7)
  expect_warning(fit_em(matrix(c(1,2,4), ncol=1), fixed(mvi_gamma(), shape=2),
    hooks=fixed_native$fixed_edit_hook(1, "scale")), "M-step does not use old")
  expect_silent(fit_em(matrix(c(1,2,4), ncol=1), fixed(mvi_gamma(), scale=2),
    hooks=fixed_native$fixed_edit_hook(1, "shape")))
})
test_that("extraDistr headers support typed data, fixed blocks and blind initialization", {
  out <- fixed_native$extra_native_checks()
  x <- c(.2,.5,1,3); w <- c(1,2,0,1)
  expect_equal(out$median[1],.5)
  expect_equal(out$scale[1],weighted.mean(abs(x-.5),w))
  expect_equal(out$fixed_scale[1],weighted.mean(x,w))
  expect_equal(out$typed_scale[1],sqrt(weighted.mean(x^2,w)),tolerance=1e-7)
  expect_true(out$empty_preserved)
  expect_true(out$repeatable_blind)
  expect_true(out$conditional_ignores_old)
})

test_that("Bernoulli headers support integer data, penalty and explicit trial validation", {
  out <- fixed_native$bernoulli_native_checks()
  expect_equal(out$probability[1], 5.5 / 7)
  expect_equal(drop(out$log_density), extraDistr::dbern(c(0,1,1), 5.5 / 7, log = TRUE))
  expect_equal(out$fixed_likelihood, sum(c(1,2,3) * extraDistr::dbern(c(0,1,1), .25, log = TRUE)))
  expect_true(out$missing_trials_rejected)
  expect_true(out$empty_preserved)
  expect_true(out$repeatable_blind)
})
