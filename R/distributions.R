#' Independent-feature multivariate binomial components
#'
#' Construct a reusable C++ binomial component through 'Rcpp' Modules.
#' Use \code{mvi_binomial(prob_penalty)} or construct the module class directly
#' with \code{methods::new(MviBinomial, prob_penalty)}. The class stores
#' hyperparameters only; fitting does not modify it.
#'
#' See [RcppEM-penalties] for related probability and shape hyperpriors.
#'
#' @param prob_penalty Nonnegative symmetric beta-prior coefficient \eqn{r}. Zero gives
#'   maximum likelihood. A positive value gives MAP estimation with independent
#'   \eqn{\mathrm{Beta}(r+1,r+1)} priors.
#'
#' @section Probability mass function:
#' Observations \eqn{X} and trial counts \eqn{N} are n-by-p matrices.
#' Rows are observations and columns are features. Conditional on component k,
#' features are independent and
#' \deqn{f_k(x_i;p_k,N_i)=\prod_{j=1}^p {N_{ij}\choose x_{ij}}
#'       p_{jk}^{x_{ij}}(1-p_{jk})^{N_{ij}-x_{ij}}.}
#' The parameters are feature probabilities \eqn{0\le p_{jk}\le1};
#' \eqn{N} is fixed data, not estimated. The complete PMF, including binomial
#' coefficients, is used when reporting the likelihood. Bernoulli is exactly
#' the case \eqn{N_{ij}=1}. Binomial models require explicit N, including \eqn{N=1};
#' use [mvi_bernoulli()] for binary data without N.
#'
#' @section Parameter update:
#' Write \eqn{q_{ik}=w_i r_{ik}} for sample-weighted responsibilities.
#' Dropping constants, the component objective is
#' \deqn{Q_k=\sum_j\left[
#'  \left(\sum_iq_{ik}x_{ij}+r\right)\log p_{jk}
#'  +\left(\sum_iq_{ik}(N_{ij}-x_{ij})+r\right)\log(1-p_{jk})
#' \right].}
#' Differentiation with respect to one feature probability gives
#' \deqn{\frac{\partial Q_k}{\partial p_{jk}}=
#' \frac{\sum_iq_{ik}x_{ij}+r}{p_{jk}}-
#' \frac{\sum_iq_{ik}(N_{ij}-x_{ij})+r}{1-p_{jk}}.}
#' Solving for zero yields
#' \deqn{p_{jk}^{\mathrm{new}}=
#' \frac{\sum_iq_{ik}x_{ij}+r}{\sum_iq_{ik}N_{ij}+2r}.}
#' This maximizes the concave scalar objective; with \eqn{r=0} the solution may be
#' on the boundary. If the denominator is zero, the parameter is unidentified
#' and its previous value is retained (initially 0.5).
#' The log penalty is \eqn{r\sum_j[\log p_{jk}+\log(1-p_{jk})]};
#' constants depending only on \eqn{r} are omitted from the reported objective.
#'
#' @section Initialization:
#' The same probability update is used with sample-weighted, softened initial
#' assignments from successful clustering or explicit random initialization. Unidentified feature
#' probabilities start at 0.5. Thus the initial estimator respects both the
#' trial counts and the component's beta-prior coefficient. When clustering
#' fails, the blind initializer receives data and weights and instead draws
#' each feature probability from Uniform(0.1, 0.9) using a local component seed.
#'
#' @section Parameter representation:
#' One component's parameter list contains \code{probability}, a p-by-1
#' matrix (a length-p vector is also accepted for initialization).
#' Supply N separately to each fit. A scalar is shared across observations and
#' features; a length-p vector supplies feature counts shared across observations;
#' an n-by-p matrix supplies counts per cell. Row or column matrices of length p
#' also represent feature counts. The virtual trial_count() method implements
#' these rules inside MviBinomial, without materializing a repeated matrix.
#' In the typed C++ Data object, use a 1-by-1 matrix for a scalar or a row/column
#' matrix for feature counts. Empty trials is an error for binomial components.
#' Counts must be finite, integer-valued,
#' and satisfy \eqn{0\le X_{ij}\le N_{ij}}. Zero trials carry no information.
#' R numeric counts must not exceed \eqn{2^{53}-1}. The header API additionally
#' supports \code{arma::Mat<std::int64_t>}; likelihood and optimization
#' arithmetic still have finite floating-point precision. Scalar log masses
#' use the C++ function \code{R::dbinom} for counts up to \eqn{2^{53}-1}.
#' Larger typed integer counts use a long-double Stirling/deviance calculation,
#' preserving the integer difference N - X before conversion. Its precision
#' depends on the platform's long-double representation. A 'bit64' integer64
#' object is not interpreted as an ordinary numeric matrix.
#'
#' @return A concrete 'Rcpp' module object with a read-only \code{prob_penalty} property.
#'   Its pointer() method returns an owning C++ handle for the fitting wrappers.
#'   External pointers are session-local; reconstruct objects after
#'   serialization rather than reusing saved pointer values.
#' @name MviBinomial
#' @aliases Rcpp_MviBinomial-class
#' @seealso [fit_em()], [MviBernoulli], [MvGaussian], [RcppEM-extension]
#' @examples
#' dist <- mvi_binomial(prob_penalty = 0.5)
#' x <- matrix(c(1, 3, 8, 9), ncol = 1)
#' N <- matrix(10L, nrow(x), ncol(x))
#' fit <- fit_em(x, dist, K = 2, N = N)
#' fit$parameters
#' direct <- methods::new(MviBinomial, 0.5)
#' @export
mvi_binomial <- function(prob_penalty = 0) {
  methods::new(MviBinomial, prob_penalty)
}

#' Multivariate Gaussian components with full covariance
#'
#' Construct a reusable C++ Gaussian component through 'Rcpp' Modules.
#' Use \code{mv_gaussian(min_eigenvalue)} or directly construct the module
#' class with \code{methods::new(MvGaussian, min_eigenvalue)}.
#' Each component estimates correlations among features.
#'
#' @param min_eigenvalue Nonnegative lower bound on every covariance eigenvalue.
#'   The default 1e-6 imposes a positive-definite covariance constraint. Zero
#'   requests the unconstrained covariance update and errors on singular fits.
#'
#' @section Probability density function:
#' For a p-dimensional observation \eqn{x_i}, each component has a mean vector
#' \eqn{\mu_k} and a symmetric positive-definite covariance \eqn{\Sigma_k}.
#' Its density with respect to p-dimensional Lebesgue measure is
#' \deqn{f_k(x_i;\mu_k,\Sigma_k)=
#' (2\pi)^{-p/2}|\Sigma_k|^{-1/2}
#' \exp\left[-\frac12(x_i-\mu_k)^\mathsf{T}\Sigma_k^{-1}(x_i-\mu_k)\right].}
#' Data are an n-by-p matrix. Features are not assumed independent.
#'
#' @section Parameter update:
#' Let \eqn{q_{ik}=w_i r_{ik}} and \eqn{n_k=\sum_iq_{ik}}.
#' Ignoring parameter-independent terms, the component objective is
#' \deqn{Q_k=-\frac{n_k}{2}\log|\Sigma_k|
#' -\frac12\sum_iq_{ik}(x_i-\mu_k)^\mathsf{T}
#'                 \Sigma_k^{-1}(x_i-\mu_k).}
#' Differentiating in the mean gives
#' \eqn{\Sigma_k^{-1}\sum_iq_{ik}(x_i-\mu_k)=0}, hence
#' \deqn{\mu_k^{\mathrm{new}}=\frac{\sum_iq_{ik}x_i}{n_k}.}
#' Write \eqn{P_k=\Sigma_k^{-1}} and
#' \eqn{T_k=\sum_iq_{ik}(x_i-\mu_k^{\mathrm{new}})(x_i-\mu_k^{\mathrm{new}})^\mathsf{T}}.
#' The covariance part is \eqn{(n_k/2)\log|P_k|-\operatorname{tr}(P_kT_k)/2}.
#' Its matrix derivative is \eqn{(n_k/2)P_k^{-1}-T_k/2};
#' setting it to zero yields \eqn{\Sigma_k=T_k/n_k}, the
#' maximum-likelihood covariance
#' \deqn{S_k=\frac{\sum_iq_{ik}
#' (x_i-\mu_k^{\mathrm{new}})(x_i-\mu_k^{\mathrm{new}})^\mathsf{T}}{n_k}.}
#' The denominator is \eqn{n_k}, not \eqn{n_k-1}.
#'
#' With the fixed constraint \eqn{\Sigma_k\succeq\epsilon I}, diagonalize
#' \eqn{S_k=U\operatorname{diag}(s_j)U^\mathsf{T}}. Maximizing the constrained
#' objective reduces to minimizing \eqn{\log d_j+s_j/d_j} for
#' \eqn{d_j\ge\epsilon}, giving
#' \deqn{\Sigma_k^{\mathrm{new}}=
#' U\operatorname{diag}(\max(s_j,\epsilon))U^\mathsf{T}.}
#' This is an eigenvalue constraint, not addition of a ridge to \eqn{S_k}.
#' For \eqn{n_k=0}, the previous mean and covariance are retained.
#'
#' @section Initialization:
#' Weighted, softened successful clustering or explicit random assignments replace the E-step
#' responsibilities in the mean and covariance formulas above. The same fixed
#' covariance constraint is enforced, including for degenerate clusters.
#' When clustering fails, the blind initializer selects positive-weight data
#' rows as means and uses the global weighted covariance with the same bound.
#'
#' @section Parameter representation and numerics:
#' One component's parameter list contains \code{mean}, a p-by-1 matrix
#' (or a length-p initialization vector), and \code{covariance}, a p-by-p
#' matrix. Supplied covariances must already satisfy the eigenvalue constraint.
#' Evaluation uses Cholesky factorization and triangular solves rather than
#' explicit inversion. Covariance estimates can be singular when components
#' contain too little information; a positive eigenvalue bound prevents this.
#' The bound depends on measurement units, so rescaling data may be appropriate.
#'
#' @return A concrete 'Rcpp' module object with a read-only min_eigenvalue
#'   property and an owning pointer() handle method.
#' @name MvGaussian
#' @aliases Rcpp_MvGaussian-class
#' @seealso [fit_em()], [MviGaussian], [MviBinomial], [RcppEM-extension]
#' @examples
#' x <- rbind(c(-3, -2), c(-2, -3), c(2, 3), c(3, 2))
#' fit <- fit_em(x, mv_gaussian(), K = 2)
#' fit$parameters[[1]]$covariance
#' # Per-component hyperparameters in one mixture:
#' fit2 <- fit_em(x, list(mv_gaussian(0.01), mv_gaussian(0.1)))
#' @export
mv_gaussian <- function(min_eigenvalue = 1e-6) {
  methods::new(MvGaussian, min_eigenvalue)
}
