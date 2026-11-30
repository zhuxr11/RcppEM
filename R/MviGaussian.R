#' Independent-feature multivariate Gaussian components
#'
#' MviGaussian specializes the C++ MvGaussian class with a diagonal covariance
#' constraint. Use \code{mvi_gaussian(min_eigenvalue)} or
#' \code{methods::new(MviGaussian, min_eigenvalue)} to construct its R module
#' object. Conditional on a component, features are independent.
#'
#' @param min_eigenvalue Nonnegative lower bound on each feature variance.
#'   The default is 1e-6. Zero requests unconstrained variance estimation;
#'   zero fitted variances then cause an error.
#' @section Probability density function:
#' For a p-dimensional observation, the parameters are feature means
#' \eqn{\mu_{jk}} and variances \eqn{v_{jk}>0}, with
#' \eqn{\Sigma_k=\operatorname{diag}(v_{1k},\ldots,v_{pk})}. The density is
#' \deqn{f_k(x_i)=\prod_{j=1}^p(2\pi v_{jk})^{-1/2}
#' \exp\left[-\frac{(x_{ij}-\mu_{jk})^2}{2v_{jk}}\right].}
#'
#' @section Parameter-update derivation:
#' With \eqn{q_{ik}=w_i r_{ik}} and \eqn{n_k=\sum_i q_{ik}}, the
#' expected complete-data objective, dropping constants, is
#' \deqn{Q_k=-\frac12\sum_j\left[n_k\log v_{jk}+
#' \frac{\sum_iq_{ik}(x_{ij}-\mu_{jk})^2}{v_{jk}}\right].}
#' For \eqn{n_k>0}, differentiating with respect to the mean gives
#' \deqn{\frac{\partial Q_k}{\partial\mu_{jk}}=
#' \frac{\sum_iq_{ik}(x_{ij}-\mu_{jk})}{v_{jk}}=0,\qquad
#' \mu_{jk}^{\mathrm{new}}=\frac{\sum_iq_{ik}x_{ij}}{n_k}.}
#' Substituting this mean and writing
#' \eqn{A_{jk}=\sum_iq_{ik}(x_{ij}-\mu_{jk}^{\mathrm{new}})^2},
#' differentiation with respect to the variance gives
#' \deqn{\frac{\partial Q_k}{\partial v_{jk}}=
#' -\frac{n_k}{2v_{jk}}+\frac{A_{jk}}{2v_{jk}^2}.}
#' Its sign changes from positive to negative at \eqn{A_{jk}/n_k}.
#' With the fixed constraint \eqn{v_{jk}\ge\epsilon}, this yields
#' \deqn{v_{jk}^{\mathrm{new}}=\max\left(\epsilon,
#' \frac{\sum_iq_{ik}(x_{ij}-\mu_{jk}^{\mathrm{new}})^2}{n_k}\right).}
#' The variance denominator is the effective weight n_k. The constraint
#' applies directly to feature variances; full-covariance eigenvalue clipping
#' followed by removing off-diagonal entries would solve a different problem.
#' If n_k=0, the previous parameters are retained.
#'
#' @section Initialization and parameter representation:
#' Initialization uses these same weighted mean and variance formulas with
#' soft counts from successful clustering or explicit random initialization.
#' When clustering fails, blind initialization selects positive-weight data
#' rows as means and uses global weighted feature variances with the same bound.
#' The parameter list contains \code{mean}, a p-by-1 matrix, and
#' \code{covariance}, a diagonal p-by-p matrix. Supplied covariances must have
#' exactly zero off-diagonal entries and satisfy the variance bound.
#' Density evaluation sums scalar C++ \code{R::dnorm(x, mean, sd, true)} calls,
#' using standard deviations (the square roots of variances) and log densities.
#' This family can share one mixture with [MvGaussian] components.
#'
#' @return An Rcpp module object with a read-only min_eigenvalue property
#'   and an owning pointer() handle method.
#' @name MviGaussian
#' @aliases Rcpp_MviGaussian-class
#' @seealso [MvGaussian], [MviBinomial], [fit_em()], [RcppEM-extension]
#' @examples
#' x <- rbind(c(-3, -2), c(-2, -3), c(2, 3), c(3, 2))
#' fit <- fit_em(x, mvi_gaussian(), K = 2)
#' fit$parameters[[1]]$covariance
#' mixed <- fit_em(x, list(mv_gaussian(), mvi_gaussian()))
#' @export
mvi_gaussian <- function(min_eigenvalue = 1e-6) {
  methods::new(MviGaussian, min_eigenvalue)
}
