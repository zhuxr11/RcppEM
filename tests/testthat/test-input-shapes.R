test_that("vectors are observation columns and conversions emit messages", {
  cases <- list(
    list(x = c(-3, -2, -1, 2, 3, 4), distribution = mv_gaussian(0.01), N = NULL),
    list(x = c(0L, 1L, 2L, 8L, 9L, 10L), distribution = mvi_binomial(0.5), N = 10)
  )
  for (case in cases) {
    x <- case$x
    original <- x
    w <- c(1, 2, 0.5, 1, 2, 3)
    expect_message(
      compact <- fit_em(x, case$distribution, K = 2, weights = w, N = case$N),
      "Converting data vector to a 6 x 1 matrix", fixed = TRUE
    )
    expanded <- fit_em(matrix(x, ncol = 1), case$distribution, K = 2,
                       weights = w, N = case$N)
    expect_equal(compact, expanded)
    expect_equal(dim(compact$responsibilities), c(6L, 2L))
    expect_identical(x, original)
    expect_equal(suppressMessages(fit_em(array(x, length(x)), case$distribution,
                                        K = 2, weights = w, N = case$N)), expanded)
  }
  expect_silent(suppressMessages(fit_em(c(1, 2, 3), mvi_poisson())))
})

test_that("two-dimensional simplex and count data have one feature", {
  simplex <- rbind(c(.1, .2, .7), c(.2, .3, .5),
                   c(.7, .2, .1), c(.8, .1, .1))
  cases <- list(
    list(x = simplex, distribution = mvi_dirichlet()),
    list(x = matrix(as.integer(10 * simplex), nrow = 4),
         distribution = mvi_multinomial())
  )
  for (case in cases) {
    x <- case$x
    original <- x
    cube <- array(x, c(nrow(x), ncol(x), 1L))
    for (distribution in list(case$distribution, case$distribution$pointer(),
                              list(case$distribution, case$distribution))) {
      expect_message(
        compact <- fit_em(x, distribution, weights = c(1, 2, .5, 3)),
        "Converting 2D data to a 4 x 3 x 1 array", fixed = TRUE
      )
      expanded <- fit_em(cube, distribution, weights = c(1, 2, .5, 3))
      expect_equal(compact, expanded)
      expect_identical(x, original)
      expect_equal(dim(compact$parameters[[1]][[1]]), c(3L, 1L))
    }
  }
  expect_silent(suppressMessages(fit_em(simplex, mvi_dirichlet())))
})

test_that("independent fits apply conversions according to each component", {
  simplex <- rbind(c(.2, .3, .5), c(.3, .5, .2), c(.5, .1, .4))
  data <- list(poisson = c(1L, 3L, 2L), dirichlet = simplex,
               multinomial = matrix(c(1L, 2L, 4L, 3L, 1L, 2L), nrow = 2))
  distributions <- list(mvi_poisson(), mvi_dirichlet(), mvi_multinomial())
  expect_message(fits <- fit_em_vec(data, distributions), "Converting")
  expect_named(fits, names(data))
  explicit <- list(matrix(data[[1]], ncol = 1),
                   array(data[[2]], c(3, 3, 1)), array(data[[3]], c(2, 3, 1)))
  for (i in seq_along(explicit)) {
    expect_equal(fits[[i]], fit_em(explicit[[i]], distributions[[i]]))
  }
})

test_that("ambiguous or unsupported ranks remain invalid", {
  expect_error(fit_em(c(.2, .3, .5), mvi_dirichlet()),
               "observations-by-coordinates matrix")
  expect_error(fit_em(array(1, c(2, 2, 2, 2)), mvi_poisson()), "matrix")
  expect_error(fit_em(matrix(1:6, 2), mvi_multinomial(), N = 3),
               "N is not accepted")
  expect_error(fit_em(1:3, list()), "must not be empty")
})
