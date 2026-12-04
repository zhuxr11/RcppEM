test_that("binomial updates use weighted successes and trials", {
  x <- matrix(c(1L, 2L, 4L, 0L, 1L, 2L), 3, 2)
  N <- matrix(c(2L, 4L, 5L, 1L, 3L, 4L), 3, 2)
  w <- c(0.5, 2, 1)
  fit <- fit_em(x, mvi_binomial(), weights = w, N = N)
  expected <- colSums(w * x) / colSums(w * N)
  expect_equal(drop(fit$parameters[[1]]$probability), expected)
  expect_equal(fit$alpha, 1)
  expected_ll <- sum(w * rowSums(matrix(dbinom(x, N,
    rep(expected, each = nrow(x)), log = TRUE), nrow(x))))
  expect_equal(fit$log_likelihood, expected_ll)
  penalized <- fit_em(x, mvi_binomial(0.5), weights = w, N = N)
  expect_equal(drop(penalized$parameters[[1]]$probability),
               (colSums(w * x) + 0.5) / (colSums(w * N) + 1))
  expect_equal(penalized$objective, penalized$log_likelihood +
    0.5 * sum(log(penalized$parameters[[1]]$probability) +
              log1p(-penalized$parameters[[1]]$probability)))
})

test_that("one EM iteration agrees with independently computed responsibilities", {
  x <- matrix(c(0, 1, 2), ncol = 1)
  N <- matrix(2, 3, 1)
  w <- c(1, 2, 3)
  alpha <- c(0.3, 0.7)
  p <- c(0.2, 0.8)
  joint <- cbind(alpha[1] * dbinom(x, 2, p[1]),
                 alpha[2] * dbinom(x, 2, p[2]))
  r <- joint / rowSums(joint)
  q <- w * r
  fit <- fit_em(x, mvi_binomial(), K = 2, N = N, weights = w,
    initial = list(alpha = alpha, parameters = lapply(p,
      function(value) list(probability = value))),
    control = list(max_iterations = 1))
  expect_equal(fit$m_step_responsibilities, r)
  expect_equal(fit$alpha, colSums(q) / sum(w))
  expect_equal(vapply(fit$parameters, function(a) a$probability[1], 0),
               colSums(q * drop(x)) / (2 * colSums(q)))
  final_joint <- cbind(fit$alpha[1] * dbinom(x, 2, fit$parameters[[1]]$probability[1]),
                       fit$alpha[2] * dbinom(x, 2, fit$parameters[[2]]$probability[1]))
  expect_equal(fit$responsibilities, final_joint / rowSums(final_joint))
})

test_that("Bernoulli, zero trials, and boundary probabilities are valid", {
  x <- matrix(c(0L, 1L, 1L, 0L), ncol = 1)
  a <- fit_em(x, mvi_binomial(), N = 1)
  b <- fit_em(x, mvi_binomial(), N = matrix(1L, 4, 1))
  expect_equal(a, b)
  zero <- fit_em(matrix(0L, 3, 1), mvi_binomial(), N = 1)
  expect_equal(zero$parameters[[1]]$probability[1], 0)
  expect_equal(zero$log_likelihood, 0)
  no_trials <- fit_em(matrix(0L, 3, 1), mvi_binomial(), N = matrix(0L, 3, 1))
  expect_equal(no_trials$parameters[[1]]$probability[1], 0.5)
  expect_equal(no_trials$log_likelihood, 0)
})

test_that("full covariance and Gaussian likelihood match direct calculations", {
  x <- rbind(c(-2, -1), c(-1, 0), c(1, 2), c(2, 1))
  w <- c(1, 2, 0.5, 1)
  mean <- colSums(w * x) / sum(w)
  centered <- sweep(x, 2, mean)
  covariance <- crossprod(centered, w * centered) / sum(w)
  fit <- fit_em(x, mv_gaussian(0), weights = w)
  expect_equal(drop(fit$parameters[[1]]$mean), mean)
  expect_equal(fit$parameters[[1]]$covariance, covariance)
  expect_gt(abs(covariance[1, 2]), 0.1)
  direct <- -ncol(x) / 2 * log(2 * pi) -
    as.numeric(determinant(covariance, logarithm = TRUE)$modulus) / 2 -
    rowSums((centered %*% solve(covariance)) * centered) / 2
  expect_equal(fit$log_likelihood, sum(w * direct))
  replicated <- fit_em(x[c(1, 2, 2, 3, 4), ], mv_gaussian())
  frequency <- fit_em(x, mv_gaussian(), weights = c(1, 2, 1, 1))
  expect_equal(replicated$parameters, frequency$parameters)
})

test_that("covariance flooring solves the stated constrained update", {
  x <- cbind(-2:2, rep(0, 5))
  fit <- fit_em(x, mv_gaussian(0.25))
  expect_equal(fit$parameters[[1]]$covariance, diag(c(2, 0.25)))
  expect_error(fit_em(x, mv_gaussian(0)), "positive definite")
})

test_that("sample weights and invalid observations are checked", {
  x <- matrix(c(0, 1), 2, 1)
  expect_equal(fit_em(x, mvi_binomial(), N = 1, weights = c(1, 1)),
               fit_em(x, mvi_binomial(), N = 1))
  expect_error(fit_em(x, mvi_binomial(), N = 1, weights = c(0, 0)), "positive")
  expect_error(fit_em(x, mvi_binomial(), N = 1, weights = c(-1, 1)), "nonnegative")
  expect_error(fit_em(x, mvi_binomial(), N = 1, weights = c(NA, 1)), "finite")
  expect_error(fit_em(x, mvi_binomial(), N = matrix(1, 2, 2)), "same dimensions")
  expect_error(fit_em(matrix(1.5), mvi_binomial(), N = matrix(2)), "integers")
  expect_error(fit_em(matrix(2), mvi_binomial(), N = 1), "0 <= X <= N", fixed = TRUE)
  expect_error(fit_em(matrix(NA_real_), mv_gaussian()), "finite")
  start <- list(alpha = 1, parameters = list(list(probability = 0)))
  expect_error(fit_em(x, mvi_binomial(), N = 1, initial = start), "zero probability")
  ignored <- fit_em(x, mvi_binomial(), N = 1, initial = start, weights = c(1, 0))
  expect_equal(ignored$log_likelihood, 0)
  expect_equal(drop(ignored$responsibilities), c(1, 1))
})

test_that("component lists retain individual hyperparameters and reject mixed measures", {
  x <- matrix(c(0, 0, 1, 1), ncol = 1)
  start <- list(alpha = c(0.5, 0.5),
                parameters = list(list(probability = 0.3), list(probability = 0.7)))
  fit <- fit_em(x, list(mvi_binomial(0), mvi_binomial(2)), N = 1,
    initial = start, control = list(max_iterations = 1))
  expect_equal(fit$parameters[[1]]$probability[1], 0.3)
  expect_equal(fit$parameters[[2]]$probability[1], (1.4 + 2) / (2 + 4))
  expect_error(fit_em(x, list(mvi_bernoulli(), mv_gaussian())),
               "same observation measure")
  expect_error(fit_em(x, list(mvi_binomial()), K = 2), "K must equal")
})

test_that("initialization is reproducible and standard objectives are nondecreasing", {
  x <- rbind(c(-4, -3), c(-3, -4), c(-2, -3), c(2, 3), c(3, 4), c(4, 3))
  control <- list(seed = 21, initialization = "random")
  set.seed(123)
  before <- .Random.seed
  a <- fit_em(x, mv_gaussian(0.01), K = 2, control = control)
  expect_identical(.Random.seed, before)
  b <- fit_em(x, mv_gaussian(0.01), K = 2, control = control)
  expect_equal(a, b)
  expect_true(all(diff(a$objective_history) >= -1e-8))
  expect_equal(a$objective_decreases, 0)
  expect_equal(rowSums(a$responsibilities), rep(1, nrow(x)))
  expect_error(fit_em(x, mv_gaussian(), K = 7), "positive-weight")
})

test_that("large binomial counts retain accurate log masses", {
  n <- 2^52
  cases <- list(c(x = n / 2, p = 0.5),
                c(x = 1, p = 1 / n),
                c(x = n - 1, p = 1 - 2^-52))
  for (case in cases) {
    fit <- fit_em(matrix(case[["x"]]), mvi_binomial(), N = matrix(n),
      initial = list(alpha = 1, parameters = list(list(probability = case[["p"]]))),
      control = list(max_iterations = 0))
    expect_equal(fit$log_likelihood, dbinom(case[["x"]], n, case[["p"]], log = TRUE),
                 tolerance = 1e-13)
  }
})

test_that("MviBinomial broadcasts scalar and per-feature trials consistently", {
  x <- rbind(c(0L, 1L), c(1L, 2L), c(4L, 5L), c(5L, 6L))
  w <- c(1, 0.5, 2, 1)
  family <- mvi_binomial(0.5)
  full_scalar <- matrix(6L, nrow(x), ncol(x))
  full_feature <- matrix(rep(c(5L, 6L), each = nrow(x)), nrow(x))
  scalar <- fit_em(x, family, K = 2, weights = w, N = 6L)
  feature <- fit_em(x, family, K = 2, weights = w, N = c(5L, 6L))
  expect_equal(scalar, fit_em(x, family, K = 2, weights = w, N = full_scalar))
  expect_equal(feature, fit_em(x, family, K = 2, weights = w, N = full_feature))
  expect_equal(feature, fit_em(x, family, K = 2, weights = w, N = c(5, 6)))
  expect_equal(feature, fit_em(x, family, K = 2, weights = w, N = matrix(c(5, 6), 1)))
  expect_equal(feature, fit_em(x, family, K = 2, weights = w, N = matrix(c(5, 6), 2)))
  fit <- fit_em(x, mvi_binomial(), weights = w, N = c(5, 6))
  expect_equal(drop(fit$parameters[[1]]$probability), colSums(w * x) / (sum(w) * c(5, 6)))
  fits <- fit_em_vec(list(x, x), list(family, family), K = 2,
                    weights = list(w, w), N = list(6, c(5, 6)))
  expect_equal(fits, list(scalar, feature))
  expect_error(fit_em(x, family, N = c(5, 6, 7)), "one count per feature")
  # A vector always indexes features, including when there is only one feature.
  expect_error(fit_em(matrix(0, 3, 1), family, N = c(1, 2, 3)), "one count per feature")
  expect_error(fit_em(x, family, N = numeric()), "nonempty")
  expect_error(fit_em(x, family, N = 1.5), "integers")
  expect_error(fit_em(x, family, N = c(4, 6)), "0 <= X <= N", fixed = TRUE)
  expect_error(fit_em(x, mv_gaussian(), N = 6), "do not apply")
  zero <- fit_em(matrix(0, 3, 2), mvi_binomial(), N = 0)
  expect_equal(zero$log_likelihood, 0)
})
