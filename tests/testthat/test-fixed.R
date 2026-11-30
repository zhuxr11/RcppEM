fixed_matrix <- function(x) matrix(x, ncol = 1)
fixed_start <- function(...) list(alpha = 1, parameters = list(list(...)))
fixed_one <- function(x, model, start, weights = NULL) {
  fit_em(fixed_matrix(x), model, weights = weights, initial = start,
         control = list(max_iterations = 1))
}

test_that("Gaussian covariance is conditional on the fixed mean", {
  x <- cbind(c(1, 2, 4, 7), c(3, 1, 5, 2))
  w <- c(1, 2, 3, 0)
  mu <- matrix(c(-1, 2), ncol = 1)
  centered <- sweep(x, 2, mu[, 1])
  expected <- crossprod(centered, centered * w) / sum(w)
  for (family in list(mv_gaussian, mvi_gaussian)) {
    f <- fit_em(x, fixed(family(), mean = mu), weights = w)
    expect_equal(f$parameters[[1]]$mean, mu)
    cov <- if (identical(family, mvi_gaussian)) diag(diag(expected)) else expected
    expect_equal(f$parameters[[1]]$covariance, cov, tolerance = 1e-10)
    expect_equal(f$objective_decreases, 0)
    known_cov <- diag(c(2, 3))
    g <- fit_em(x, fixed(family(), covariance = known_cov), weights = w)
    expect_equal(g$parameters[[1]]$mean[, 1], colSums(x * w) / sum(w))
    expect_identical(g$parameters[[1]]$covariance, known_cov)
  }
})

test_that("scalar broadcasting, owning copies, nested fixing and model lists work", {
  x <- cbind(c(0, 1, 3, 5), c(1, 2, 4, 6))
  mu <- matrix(c(0, 2), 2, 1)
  model <- fixed(mv_gaussian(), mean = mu)
  mu[] <- 99
  expect_equal(fit_em(x, model)$parameters[[1]]$mean[, 1], c(0, 2))
  expect_equal(fit_em(x, fixed(mv_gaussian(), mean = 0))$parameters[[1]]$mean,
               matrix(0, 2, 1))
  nested <- fixed(model, mean = c(1, 2), covariance = diag(2))
  all_fixed <- fit_em(x, nested, K = 2)
  for (p in all_fixed$parameters) {
    expect_equal(p$mean[, 1], c(1, 2))
    expect_identical(p$covariance, diag(2))
  }
  original <- fit_em(x, mv_gaussian())
  expect_equal(original$parameters[[1]]$mean[, 1], colMeans(x))
  models <- list(fixed(mvi_poisson(), lambda = 2),
                 list(fixed(mv_gaussian(), mean = c(0, 0)),
                      fixed(mvi_exponential(), scale = c(3, 4))))
  batch <- fit_em_vec(list(x, x), models)
  expect_equal(batch[[1]]$parameters[[1]]$lambda[, 1], c(2, 2))
  expect_equal(batch[[2]]$parameters[[1]]$mean[, 1], c(0, 0))
  expect_equal(batch[[2]]$parameters[[2]]$scale[, 1], c(3, 4))
  expect_equal(sum(batch[[2]]$alpha), 1)
})

test_that("closed conditional scale and bound updates use fixed values", {
  x <- c(1, 2, 4)
  w <- c(1, 2, 3)
  avg <- function(z) weighted.mean(z, w)
  cases <- list(
    list(fixed(mvi_lognormal(), meanlog = 0), "varlog", avg(log(x)^2)),
    list(fixed(mvi_lognormal(), varlog = 2), "meanlog", avg(log(x))),
    list(fixed(mvi_gamma(), shape = 2), "scale", avg(x) / 2),
    list(fixed(mvi_weibull(), shape = 2), "scale", sqrt(avg(x^2))),
    list(fixed(mvi_negative_binomial(), size = 2), "mean", avg(x)),
    list(fixed(mvi_uniform(), lower = -2), "upper", 4),
    list(fixed(mvi_uniform(), upper = 6), "lower", 1)
  )
  for (case in cases) {
    f <- fit_em(fixed_matrix(x), case[[1]], weights = w)
    expect_equal(as.numeric(f$parameters[[1]][[case[[2]]]]), case[[3]])
    expect_equal(f$objective_decreases, 0)
  }
  narrow <- fit_em(fixed_matrix(c(2, 2)), fixed(mvi_uniform(min_width = 2), lower = 2))
  expect_equal(as.numeric(narrow$parameters[[1]]$upper), 4)
  mix <- fit_em(fixed_matrix(c(-2, -1, 1, 2)),
    list(fixed(mvi_uniform(), upper = 0), fixed(mvi_uniform(), lower = 0)))
  expect_equal(mix$parameters[[1]]$upper[1], 0)
  expect_equal(mix$parameters[[2]]$lower[1], 0)
  expect_equal(mix$responsibilities, rbind(c(1,0), c(1,0), c(0,1), c(0,1)))
})

test_that("Gamma, Beta, Weibull and negative binomial take conditional Newton steps", {
  x <- c(1, 2, 4)
  a <- 2
  s <- 2
  expected <- a - (mean(log(x)) - log(s) - digamma(a)) / (-trigamma(a))
  f <- fixed_one(x, fixed(mvi_gamma(), scale = s), fixed_start(shape = a, scale = s))
  expect_equal(f$parameters[[1]]$shape[1], expected)
  expect_equal(f$parameters[[1]]$scale[1], s)
  expect_gte(diff(f$objective_history), -1e-10)

  x <- c(.2, .4, .6, .8)
  a <- 2
  b <- 3
  expected <- a - (digamma(a+b) - digamma(a) + mean(log(x))) /
    (trigamma(a+b) - trigamma(a))
  f <- fixed_one(x, fixed(mvi_beta(), shape2 = b), fixed_start(shape1 = a, shape2 = b))
  expect_equal(f$parameters[[1]]$shape1[1], expected)
  expect_equal(f$parameters[[1]]$shape2[1], b)
  mirrored <- fixed_one(1-x, fixed(mvi_beta(), shape1 = b), fixed_start(shape1 = b, shape2 = a))
  expect_equal(mirrored$parameters[[1]]$shape2[1], expected)
  bounded <- fit_em(fixed_matrix(x), fixed(mvi_beta(max_concentration = 10), shape1 = 9.9))
  expect_lte(bounded$parameters[[1]]$shape2[1], .1 + 1e-10)

  x <- c(1, 2, 4)
  a <- 1
  s <- 2
  z <- log(x/s)
  expected <- a - (1/a + mean(z) - mean(exp(a*z)*z)) /
    (-1/a^2 - mean(exp(a*z)*z^2))
  f <- fixed_one(x, fixed(mvi_weibull(), scale = s), fixed_start(shape = a, scale = s))
  expect_equal(f$parameters[[1]]$shape[1], expected)
  expect_equal(f$parameters[[1]]$scale[1], s)
  expect_gte(diff(f$objective_history), -1e-10)

  x <- c(0, 1, 2, 6)
  r <- 1
  mu <- 2.5
  g <- mean(digamma(r+x)-digamma(r)) + log(r/(r+mu)) + (mu-mean(x))/(r+mu)
  h <- mean(trigamma(r+x)-trigamma(r)) + 1/r-1/(r+mu) - (mu-mean(x))/(r+mu)^2
  f <- fixed_one(x, fixed(mvi_negative_binomial(), mean = mu), fixed_start(mean = mu, size = r))
  expect_equal(f$parameters[[1]]$size[1], r-g/h)
  expect_equal(f$parameters[[1]]$mean[1], mu)
  expect_gte(diff(f$objective_history), -1e-10)
})

test_that("Student t, Cauchy and logistic respect conditional location and scale", {
  x <- c(-2, 1, 4)
  for (df in c(1, 4)) {
    family <- if (df == 1) mvi_cauchy() else mvi_student_t(df = df)
    u <- (df+1)/(df+(x/2)^2)
    f <- fixed_one(x, fixed(family, location = 0), fixed_start(location = 0, scale = 2))
    expect_equal(f$parameters[[1]]$scale[1], sqrt(mean(u*x^2)))
    expect_equal(f$parameters[[1]]$location[1], 0)
    g <- fixed_one(x, fixed(family, scale = 2), fixed_start(location = 0, scale = 2))
    expect_equal(g$parameters[[1]]$location[1], sum(u*x)/sum(u))
    expect_equal(g$parameters[[1]]$scale[1], 2)
  }
  f <- fit_em(fixed_matrix(x), fixed(mvi_logistic(), location = 0))
  optimum <- optimize(function(s) -sum(dlogis(x, 0, s, log = TRUE)), c(.01, 10))$minimum
  expect_equal(f$parameters[[1]]$scale[1], optimum, tolerance = 1e-4)
  expect_equal(f$parameters[[1]]$location[1], 0)
  g <- fit_em(fixed_matrix(x), fixed(mvi_logistic(), scale = 2))
  optimum <- optimize(function(mu) -sum(dlogis(x, mu, 2, log = TRUE)), range(x))$minimum
  expect_equal(g$parameters[[1]]$location[1], optimum, tolerance = 1e-4)
  expect_equal(g$parameters[[1]]$scale[1], 2)
})

test_that("single-block families and cube components can be completely fixed", {
  x <- fixed_matrix(c(0, 1, 1))
  for (case in list(list(mvi_binomial(), "probability", .25),
                   list(mvi_poisson(), "lambda", 3),
                   list(mvi_exponential(), "scale", 2),
                   list(mvi_chisquared(), "df", 2))) {
    model <- do.call(fixed, c(list(case[[1]]), setNames(list(case[[3]]), case[[2]])))
    data <- if (case[[2]] == "df") x+1 else x
    f <- fit_em(data, model)
    expect_equal(f$parameters[[1]][[case[[2]]]][1], case[[3]])
  }
  f <- fit_em(x, fixed(mvi_geometric(), mean = 2))
  expect_equal(f$parameters[[1]]$size[1], 1)
  expect_equal(f$parameters[[1]]$mean[1], 2)
  counts <- array(c(2, 1, 3, 1, 3, 2, 4, 1, 2, 1, 3, 4), c(2, 3, 2))
  prob <- matrix(c(.2, .3, .5, .3, .3, .4), 3, 2)
  f <- fit_em(counts, fixed(mvi_multinomial(), probability = prob), K = 2)
  expect_identical(f$parameters[[1]]$probability, prob)
  expect_identical(f$parameters[[2]]$probability, prob)
  simplex <- counts
  for (j in 1:2) simplex[,,j] <- counts[,,j] / rowSums(counts[,,j])
  concentration <- matrix(c(2, 3, 4, 3, 4, 5), 3, 2)
  g <- fit_em(simplex, fixed(mvi_dirichlet(), concentration = concentration))
  expect_identical(g$parameters[[1]]$concentration, concentration)
})

test_that("invalid constraints and conflicting initial values fail clearly", {
  x <- matrix(c(1, 2, 4, 2, 3, 5), 3, 2)
  expect_error(fixed(mv_gaussian()), "uniquely named")
  expect_error(fixed(mv_gaussian(), 1), "uniquely named")
  expect_error(fixed(mv_gaussian(), mean = 1, mean = 2), "uniquely named")
  expect_error(fit_em(x, fixed(mv_gaussian(), typo = 0)), "Unknown fixed parameter")
  expect_error(fit_em(x, fixed(mv_gaussian(), mean = matrix(0, 1, 2))), "Wrong dimensions")
  expect_error(fit_em(x, fixed(mv_gaussian(), mean = array(0, c(2, 1, 1)))), "Wrong type")
  expect_error(fit_em(x, fixed(mv_gaussian(), mean = Inf)), "finite")
  expect_error(fit_em(x, fixed(mv_gaussian(), covariance = -diag(2))), "positive definite")
  expect_error(fit_em(x, fixed(mvi_gamma(shape = 2), shape = 3)), "fixed_shape")
  expect_error(fit_em(x, fixed(mvi_geometric(), size = 2)), "fixed_size")
  expect_error(fit_em(x, fixed(mvi_beta(max_concentration = 10), shape1 = 10)), "no positive")
  expect_error(fixed_one(c(1,2), fixed(mv_gaussian(), mean = 0),
                         fixed_start(mean = 1, covariance = 1)), "conflicts with fixed")
})
test_that("a tiny free Beta shape is updated from its actual old value", {
  x <- c(.1, .2, .3)
  a <- 1e-10
  b <- 1
  g <- digamma(a+b)-digamma(a)+mean(log(x))
  h <- trigamma(a+b)-trigamma(a)
  f <- fixed_one(x, fixed(mvi_beta(), shape2=b), fixed_start(shape1=a, shape2=b))
  # Compare the ratio so an absolute test tolerance cannot conceal the old floor.
  expect_equal(f$parameters[[1]]$shape1[1]/(a-g/h), 1, tolerance=1e-8)
  expect_equal(f$parameters[[1]]$shape2[1], b)
})