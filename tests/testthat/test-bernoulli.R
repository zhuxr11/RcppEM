test_that("Bernoulli uses weighted proportions and the symmetric beta penalty", {
  x <- cbind(c(0, 1, 1, 0), c(1, 0, 1, 0))
  w <- c(0.5, 2, 1, 0)
  for (penalty in c(0, 0.5, 2)) {
    fit <- fit_em(x, mvi_bernoulli(penalty), weights = w)
    p <- (colSums(w * x) + penalty) / (sum(w) + 2 * penalty)
    expected_ll <- sum(w * rowSums(matrix(extraDistr::dbern(
      as.vector(x), rep(p, each = nrow(x)), log = TRUE), nrow(x))))
    expect_equal(drop(fit$parameters[[1]]$probability), p)
    expect_equal(fit$log_likelihood, expected_ll)
    expect_equal(fit$objective, expected_ll + penalty * sum(log(p) + log1p(-p)))
    binomial <- fit_em(x, mvi_binomial(penalty), weights = w, N = 1)
    expect_equal(fit$parameters, binomial$parameters)
    expect_equal(fit$objective, binomial$objective)
    expect_equal(fit$component_names, "MviBernoulli")
  }
})

test_that("Bernoulli mixtures apply the penalized update after the E-step", {
  x <- c(0, 1, 1, 0)
  w <- c(1, 2, 3, 0.5)
  p <- c(0.2, 0.8)
  penalty <- c(0, 0.5)
  alpha <- c(0.3, 0.7)
  joint <- cbind(alpha[1] * extraDistr::dbern(x, p[1]),
                 alpha[2] * extraDistr::dbern(x, p[2]))
  responsibilities <- joint / rowSums(joint)
  q <- w * responsibilities
  model <- list(mvi_bernoulli(penalty[1]), mvi_bernoulli(penalty[2]))
  fit <- fit_em(x, model, weights = w,
    initial = list(alpha = alpha, parameters = lapply(p, function(v) list(probability = v))),
    control = list(max_iterations = 1))
  expect_equal(fit$m_step_responsibilities, responsibilities)
  expect_equal(fit$alpha, colSums(q) / sum(w))
  expect_equal(vapply(fit$parameters, function(v) v$probability[1], 0),
               (colSums(q * x) + penalty) / (colSums(q) + 2 * penalty))
})

test_that("Bernoulli supports fixed and boundary probabilities", {
  for (value in c(0, 1)) {
    fit <- fit_em(rep(value, 3), mvi_bernoulli())
    expect_equal(fit$parameters[[1]]$probability[1], value)
    expect_equal(fit$log_likelihood, 0)
    expect_equal(fit$objective, 0)
  }
  x <- c(0, 1, 1)
  w <- c(1, 2, 3)
  p <- 0.25
  fit <- fit_em(x, fixed(mvi_bernoulli(0.5), probability = p), weights = w)
  expect_equal(fit$parameters[[1]]$probability[1], p)
  expect_equal(fit$log_likelihood, sum(w * extraDistr::dbern(x, p, log = TRUE)))
  expect_equal(fit$objective, fit$log_likelihood + 0.5 * (log(p) + log1p(-p)))
  expect_error(fit_em(x, fixed(mvi_bernoulli(0.5), probability = 0)), "strictly between")
  expect_error(fit_em(x, fixed(mvi_bernoulli(), probability = 0)), "zero probability")
  ignored <- fit_em(c(0, 1), fixed(mvi_bernoulli(), probability = 0), weights = c(1, 0))
  expect_equal(ignored$log_likelihood, 0)
})

test_that("Bernoulli validates binary support and binomial requires explicit trials", {
  for (x in list(c(0, 2), c(0, -1), c(0, 0.5), c(0, NA), c(0, Inf)))
    expect_error(fit_em(x, mvi_bernoulli()), "0 or 1|finite")
  expect_error(fit_em(c(0, 1), mvi_bernoulli(), N = 1), "do not apply")
  expect_error(fit_em(c(0, 1), mvi_binomial()), "require explicit trial counts N")
  expect_error(fit_em(c(0, 1), fixed(mvi_binomial(), probability = 0.5)),
               "require explicit trial counts N")
  expect_error(fit_em_vec(list(c(0, 1)), list(mvi_binomial())),
               "Fit 1:.*require explicit trial counts N")
  for (penalty in c(-1, NA_real_, Inf))
    expect_error(mvi_bernoulli(penalty), "finite and nonnegative")
})

test_that("Bernoulli module handles and vectorized fits retain configuration", {
  family <- methods::new(MviBernoulli, 0.5)
  expect_equal(family$prob_penalty, 0.5)
  handle <- family$pointer()
  rm(family)
  gc()
  x <- c(0, 0, 1, 1)
  control <- list(seed = 17, initialization = "random")
  fit <- fit_em(x, mvi_bernoulli(0.5), K = 2, control = control)
  expect_equal(fit_em(x, handle, K = 2, control = control), fit)
  expect_equal(fit_em(matrix(x, ncol = 1), handle, K = 2, control = control), fit)
  fits <- fit_em_vec(list(binary = x, counts = x),
    list(mvi_bernoulli(0.5), mvi_binomial(0.5)), K = 2,
    N = list(NULL, 1), control = list(control, control))
  expect_equal(fits$binary, fit)
  expect_equal(fits$counts$parameters, fit$parameters)
})
