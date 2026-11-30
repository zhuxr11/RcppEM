fit_single <- function(x, family, weights = rep(1, NROW(x)), ...) {
  fit_em(if (is.null(dim(x))) matrix(x, ncol = 1) else x, family,
         weights = weights, control = list(initialization = "random", tolerance = 1e-11), ...)
}
