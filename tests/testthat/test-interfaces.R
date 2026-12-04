test_that("all module classes have usable public namespace exports", {
  classes <- c("MviBernoulli", "MviBinomial", "MvGaussian", "MviGaussian", "ArmadilloKMeans", "MviPoisson", "MviExponential", "MviLogNormal", "MviUniform", "MviBeta", "MviGamma", "MviChiSquared", "MviWeibull", "MviNegativeBinomial", "MviGeometric", "MviStudentT", "MviCauchy", "MviLogistic", "MviDirichlet", "MviMultinomial")
  for (name in classes) {
    constructor <- getExportedValue("RcppEM", name)
    object <- methods::new(constructor)
    expect_type(object$pointer(), "externalptr")
  }
})
test_that("module objects and owning handles are interchangeable", {
  dist <- methods::new(MviBinomial, 0.5)
  x <- matrix(c(0L, 0L, 1L, 1L), ncol = 1)
  a <- fit_em(x, dist, K = 2, N = 1)
  handle <- dist$pointer()
  rm(dist)
  gc()
  b <- fit_em(x, handle, K = 2, N = 1)
  expect_equal(a, b)
  gaussian <- methods::new(MvGaussian, 0.1)
  expect_equal(gaussian$min_eigenvalue, 0.1)
  expect_equal(mvi_binomial(0.5)$prob_penalty, 0.5)
})

test_that("vectorized fitting equals independent single fits and preserves names", {
  x <- matrix(c(0, 0, 1, 1), ncol = 1)
  y <- matrix(c(-3, -2, 2, 3), ncol = 1)
  distributions <- list(mvi_bernoulli(0.5),
                        list(mv_gaussian(0.01), mv_gaussian(0.1)))
  controls <- list(list(seed = 8), list(initialization = "random", seed = 9))
  weights <- list(NULL, c(1, 2, 3, 4))
  fits <- fit_em_vec(list(binary = x, continuous = y), distributions, K = c(2, 2),
                    weights = weights, control = controls)
  expect_named(fits, c("binary", "continuous"))
  expect_equal(fits[[1]], fit_em(x, distributions[[1]], K = 2, control = controls[[1]]))
  expect_equal(fits[[2]], fit_em(y, distributions[[2]], weights = weights[[2]],
                                control = controls[[2]]))
  expect_equal(fit_em_vec(list(), list()), list())
  expect_error(fit_em_vec(list(x, y), distributions, weights = list(NULL)), "one entry")
  expect_error(fit_em_vec(list(x, matrix(NA_real_)), distributions), "Fit 2:")
})
