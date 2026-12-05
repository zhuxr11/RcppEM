test_that("ClusterR selects a count up to K using k-means scores", {
  x <- matrix(c(-10, -9.9, -9.8, 0, 0.1, 0.2, 10, 10.1, 10.2), ncol = 1)
  for (criterion in c("AIC", "BIC")) {
    strategy <- cluster_r_kmeans(criterion, starts = 10)
    fit <- fit_em(x, mvi_gaussian(), K = 3, clustering = strategy,
                  control = list(max_iterations = 0, seed = 9))
    expect_length(fit$alpha, 3)
    expect_equal(ncol(fit$responsibilities), 3)
    expect_match(fit$initialization$method, criterion)
    small <- fit_em(x * 0.001, mvi_gaussian(), K = 3, clustering = strategy,
                    control = list(max_iterations = 0, seed = 9))
    expect_length(small$alpha, 1)
  }
})

test_that("ClusterR selection validates inputs and preserves the R RNG", {
  x <- matrix(c(-5, -4.9, -4.8, 4.8, 4.9, 5), ncol = 1)
  strategy <- cluster_r_kmeans("BIC")
  set.seed(42)
  seed <- .Random.seed
  fit <- fit_em(x, mvi_gaussian(), K = 3, clustering = strategy)
  expect_identical(.Random.seed, seed)
  expect_equal(fit, fit_em(x, mvi_gaussian(), K = 3, clustering = strategy))
  expect_error(fit_em(x, mvi_gaussian(), K = 5, clustering = strategy), "minus 2")
  expect_error(fit_em(x, list(mvi_gaussian(), mvi_gaussian()), clustering = strategy), "single component")
  expect_error(fit_em(x, mvi_gaussian(), K = 2, clustering = strategy,
                      control = list(initialization = "random")), "requires k-means")
  expect_error(fit_em(x, mvi_gaussian(), K = 2, clustering = strategy,
                      initial = list(alpha = c(.5, .5), parameters = list(list(), list()))),
               "no supplied initial")
  expect_error(cluster_r_kmeans("invalid"))
  expect_error(cluster_r_kmeans(starts = 0))
  expect_error(cluster_r_kmeans(smoothing = 1), "smoothing")
  ties <- matrix(rep(c(-1, 1), each = 3), ncol = 1)
  expect_warning(tied <- fit_em(ties, mvi_gaussian(), K = 3, clustering = strategy), "distinct")
  expect_lte(length(tied$alpha), 2)
})

test_that("ClusterR selection supports batch fits and zero weights", {
  x <- matrix(c(-10, -9.9, -9.8, 0, 0.1, 0.2, 10, 10.1, 10.2, 999), ncol = 1)
  strategy <- cluster_r_kmeans("AIC", starts = 10)
  weights <- c(rep(1, 9), 0)
  single <- fit_em(x, mvi_gaussian(), K = 3, weights = weights, clustering = strategy)
  batch <- fit_em_vec(list(x), list(mvi_gaussian()), K = 3, weights = list(weights),
                      clustering = list(strategy))
  expect_equal(batch[[1]], single)
})
