test_that("unnamed control and parameter lists produce errors instead of crashing", {
  x <- matrix(c(-2, -1, 1, 2), ncol = 1)
  expect_error(fit_em(x, mvi_gaussian(), control = list(1)), "control must be a named list")
  expect_error(fit_em(x, mvi_gaussian(), initial = list(alpha = 1, parameters = list(list(1)))),
               "Component parameters must be named")
  expect_error(fit_em(x, mvi_gaussian(), initial = list(alpha = 1, parameters = list(list()))),
               "[Pp]arameter|mean|covariance")
})
