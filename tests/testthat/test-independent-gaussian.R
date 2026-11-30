test_that("MviGaussian estimates weighted feature variances and product densities", {
  x <- rbind(c(-3, -1), c(-1, 0), c(1, 2), c(4, 6))
  w <- c(0, 0.5, 2, 3)
  fit <- fit_em(x, mvi_gaussian(0.01), weights = w)
  mu <- colSums(x * w) / sum(w)
  variance <- colSums(sweep(x, 2, mu)^2 * w) / sum(w)
  expect_equal(drop(fit$parameters[[1]]$mean), mu)
  expect_equal(fit$parameters[[1]]$covariance, diag(variance))
  expected <- vapply(seq_len(ncol(x)), function(j)
    dnorm(x[, j], mu[j], sqrt(variance[j]), log = TRUE), numeric(nrow(x)))
  expect_equal(fit$log_likelihood, sum(w * rowSums(expected)))
  expect_identical(fit$component_names, "MviGaussian")
  expect_equal(methods::new(MviGaussian, 0.1)$min_eigenvalue, 0.1)
})

test_that("diagonal covariance constraints are optimized directly", {
  x <- cbind(-1:1, -1:1)
  independent <- fit_em(x, mvi_gaussian(0.5))
  full <- fit_em(x, mv_gaussian(0.5))
  expect_equal(independent$parameters[[1]]$covariance, diag(rep(2 / 3, 2)))
  expect_false(isTRUE(all.equal(diag(independent$parameters[[1]]$covariance),
                               diag(full$parameters[[1]]$covariance))))
  constant <- cbind(-1:1, rep(7, 3))
  floored <- fit_em(constant, mvi_gaussian(0.25))
  expect_equal(floored$parameters[[1]]$covariance, diag(c(2 / 3, 0.25)))
  expect_error(fit_em(constant, mvi_gaussian(0)), "variances must be positive")
})

test_that("full and independent Gaussian components can share one model", {
  x <- rbind(c(-2, -1), c(0, 1), c(3, 2), c(4, 5))
  start <- list(alpha = c(0.3, 0.7), parameters = list(
    list(mean = c(0, 0), covariance = matrix(c(2, 0.5, 0.5, 3), 2)),
    list(mean = c(2, 1), covariance = diag(c(3, 2)))))
  models <- list(mv_gaussian(0.1), mvi_gaussian(0.1))
  fitted <- fit_em(x, models, initial = start, control = list(max_iterations = 1))
  centered <- x
  log_full <- -0.5 * (2 * log(2 * pi) + log(det(start$parameters[[1]]$covariance)) +
    rowSums((centered %*% solve(start$parameters[[1]]$covariance)) * centered))
  log_independent <- dnorm(x[, 1], 2, sqrt(3), log = TRUE) +
    dnorm(x[, 2], 1, sqrt(2), log = TRUE)
  density <- cbind(exp(log_full), exp(log_independent))
  numerator <- sweep(density, 2, start$alpha, "*")
  r <- numerator / rowSums(numerator)
  expect_equal(fitted$m_step_responsibilities, r)
  mu <- colSums(x * r[, 2]) / sum(r[, 2])
  v <- colSums(sweep(x, 2, mu)^2 * r[, 2]) / sum(r[, 2])
  expect_equal(drop(fitted$parameters[[2]]$mean), mu)
  expect_equal(fitted$parameters[[2]]$covariance, diag(pmax(v, 0.1)))
  expect_identical(fitted$component_names, c("MvGaussian", "MviGaussian"))
  invalid <- start
  invalid$parameters[[2]]$covariance[1, 2] <- 0.1
  expect_error(fit_em(x, models, initial = invalid), "must be diagonal")
})

test_that("clustering configuration and initialization diagnostics are exposed", {
  x <- matrix(c(-4, -3, -2, 2, 3, 4), ncol = 1)
  strategy <- armadillo_kmeans(max_iterations = 10, retries = 1,
                              seed_mode = "static_spread", smoothing = 0.05)
  direct <- methods::new(ArmadilloKMeans, 10L, 1L, "static_spread", 0.05)
  fit <- fit_em(x, mv_gaussian(), K = 2, clustering = strategy)
  expect_equal(fit, fit_em(x, mv_gaussian(), K = 2, clustering = direct))
  expect_identical(fit$initialization$method, "kmeans")
  expect_equal(fit$initialization$clustering_attempts, 1)
  expect_equal(fit$initialization$message, "")
  fits <- fit_em_vec(list(x, x), list(mv_gaussian(), mvi_gaussian()),
                    K = 2, clustering = list(strategy, strategy))
  expect_equal(fits[[1]], fit)
  random <- fit_em(x, mv_gaussian(), K = 2,
                   control = list(initialization = "random"))
  expect_identical(random$initialization$method, "random")
  expect_equal(random$initialization$clustering_attempts, 0)
  expect_error(armadillo_kmeans(seed_mode = "invalid"), "seed_mode")
  expect_error(armadillo_kmeans(smoothing = 1), "smoothing")
  expect_error(armadillo_kmeans(retries = -1))
})

test_that("independent Gaussian log densities avoid premature square overflow", {
  x <- matrix(c(1e200, -1e200), ncol = 1)
  fit <- fit_em(x, mvi_gaussian(0),
    initial = list(alpha = 1,
      parameters = list(list(mean = 0, covariance = matrix(1e300)))),
    control = list(max_iterations = 0))
  expect_true(is.finite(fit$log_likelihood))
  expect_equal(fit$log_likelihood, sum(dnorm(x, 0, 1e150, log = TRUE)),
               tolerance = 1e-13)
})
