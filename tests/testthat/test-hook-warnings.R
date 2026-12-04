# Compile once for the tests in this file. Source checkouts need inst/include;
# installed-package checks obtain their headers through Rcpp::depends instead.
hook_warning_fixture <- new.env(parent = globalenv())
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
  Rcpp::sourceCpp(testthat::test_path("fixtures", "hook-warnings.cpp"),
                  env = hook_warning_fixture, showOutput = TRUE)
})

capture_hook_warnings <- function(expr) {
  messages <- character()
  value <- withCallingHandlers(expr, warning = function(w) {
    messages <<- c(messages, conditionMessage(w))
    invokeRestart("muffleWarning")
  })
  list(value = value, warnings = messages)
}

run_warning_fit <- function(x, distribution, key, cube = FALSE, N = NULL) {
  fit_em(matrix(x, ncol = 1), distribution, N = N,
         hooks = hook_warning_fixture$warning_shift_hooks(key, cube = cube),
         control = list(max_iterations = 3, tolerance = 0))
}

test_that("data-only distributions warn once and name their own family", {
  cases <- list(
    list(mvi_binomial(), "probability", c(0, 1, 1), "MviBinomial", 1),
    list(mvi_bernoulli(), "probability", c(0, 1, 1), "MviBernoulli"),
    list(mv_gaussian(), "mean", c(1, 2, 4), "MvGaussian"),
    list(mvi_gaussian(), "mean", c(1, 2, 4), "MviGaussian"),
    list(mvi_poisson(), "lambda", c(1, 2, 4), "MviPoisson"),
    list(mvi_exponential(), "scale", c(1, 2, 4), "MviExponential"),
    list(mvi_lognormal(), "meanlog", c(1, 2, 4), "MviLogNormal"),
    list(mvi_uniform(), "upper", c(1, 2, 4), "MviUniform"),
    list(mvi_geometric(), "mean", c(1, 2, 4), "MviGeometric"),
    list(mvi_gamma(shape = 2), "scale", c(1, 2, 4), "MviGamma"),
    list(mvi_weibull(shape = 2), "scale", c(1, 2, 4), "MviWeibull"),
    list(mvi_negative_binomial(size = 2), "mean", c(1, 2, 4), "MviNegativeBinomial")
  )
  for (case in cases) {
    N <- if (length(case) > 4) case[[5]] else NULL
    observed <- capture_hook_warnings(run_warning_fit(case[[3]], case[[1]], case[[2]], N = N))
    expect_length(observed$warnings, 1)
    expect_match(observed$warnings, paste0(case[[4]], " (component 1)"), fixed = TRUE)
    expect_match(observed$warnings, "does not use old parameter values", fixed = TRUE)
    reference <- fit_em(matrix(case[[3]], ncol = 1), case[[1]], N = N,
                        control = list(max_iterations = 3, tolerance = 0))
    expect_equal(observed$value$parameters, reference$parameters)
  }
})

test_that("updates that use old values remain silent", {
  cases <- list(
    list(mvi_beta(), "shape1", c(0.2, 0.4, 0.7)),
    list(mvi_gamma(), "shape", c(1, 2, 4)),
    list(mvi_weibull(), "shape", c(1, 2, 4)),
    list(mvi_negative_binomial(), "size", c(1, 2, 4)),
    list(mvi_chisquared(), "df", c(1, 2, 4)),
    list(mvi_student_t(), "location", c(1, 2, 4)),
    list(mvi_cauchy(), "location", c(1, 2, 4)),
    list(mvi_logistic(), "location", c(1, 2, 4))
  )
  for (case in cases)
    expect_silent(run_warning_fit(case[[3]], case[[1]], case[[2]]))
  start <- list(alpha = 1, parameters = list(list(
    mean = matrix(2, 1, 1), covariance = matrix(1, 1, 1))))
  changed <- fit_em(matrix(c(1, 2, 4), ncol = 1), hook_warning_fixture$warning_old_gaussian(),
    initial = start, hooks = hook_warning_fixture$warning_shift_hooks("mean", 1),
    control = list(max_iterations = 1))
  expect_equal(changed$parameters[[1]]$mean[1], 3)
  expect_silent(run_warning_fit(c(1, 2, 4), mv_gaussian(), "absent_parameter"))
  expect_silent(fit_em(matrix(c(1, 2, 4), ncol = 1), mv_gaussian()))
})

test_that("warnings are specific to the component changed by the hook", {
  observed <- capture_hook_warnings(fit_em(matrix(c(0.2, 0.5, 1, 3, 4), ncol = 1),
    list(mv_gaussian(), mvi_exponential()),
    hooks = hook_warning_fixture$warning_shift_hooks("scale"),
    control = list(max_iterations = 3, tolerance = 0)))
  expect_length(observed$warnings, 1)
  expect_match(observed$warnings, "MviExponential (component 2)", fixed = TRUE)
})

test_that("cube distributions and unidentified parameters are handled correctly", {
  counts <- array(c(3, 1, 2, 4, 1, 2), dim = c(3, 2, 1))
  initial <- list(alpha = 1, parameters = list(list(probability = matrix(c(0.7, 0.3), 2, 1))))
  cube_hook <- hook_warning_fixture$warning_shift_hooks("probability", cube = TRUE)
  observed <- capture_hook_warnings(fit_em(counts, mvi_multinomial(), initial = initial,
    hooks = cube_hook, control = list(max_iterations = 3, tolerance = 0)))
  expect_length(observed$warnings, 1)
  expect_match(observed$warnings, "MviMultinomial", fixed = TRUE)
  expect_silent(fit_em(counts * 0, mvi_multinomial(), initial = initial,
    hooks = cube_hook, control = list(max_iterations = 1)))
  simplex <- array(c(0.2, 0.4, 0.7, 0.8, 0.6, 0.3), dim = c(3, 2, 1))
  expect_silent(fit_em(simplex, mvi_dirichlet(),
    hooks = hook_warning_fixture$warning_shift_hooks("concentration", cube = TRUE),
    control = list(max_iterations = 2)))
  expect_silent(fit_em(matrix(0, 3, 1), mvi_binomial(), N = 0,
    hooks = hook_warning_fixture$warning_shift_hooks("probability"),
    control = list(max_iterations = 1)))
  start <- list(alpha = c(1, 0), parameters = list(
    list(mean = matrix(0, 1, 1), covariance = matrix(2, 1, 1)),
    list(mean = matrix(10, 1, 1), covariance = matrix(1, 1, 1))))
  observed <- capture_hook_warnings(fit_em(matrix(c(-1, 1), ncol = 1), mv_gaussian(),
    K = 2, initial = start, hooks = hook_warning_fixture$warning_shift_hooks("mean"),
    control = list(max_iterations = 2, tolerance = 0)))
  expect_length(observed$warnings, 1)
  expect_match(observed$warnings, "component 1", fixed = TRUE)
  expect_equal(observed$value$parameters[[2]]$mean[1], 10.2)
})