#' Independent-feature Dirichlet components on simplex-valued data
#'
#' @param max_conc Upper bound on the sum of concentrations per feature.
#' @section Data and PDF:
#' Supply an array with dimensions observations, coordinates, features, in that
#' order. A matrix (two-dimensional array) holds observation rows and coordinate
#' columns for one feature; conversion to a one-feature array emits a message.
#' In C++ use \code{arma::Cube<double>}. Every coordinate is strictly
#' between zero and one and each observation-feature vector sums to one.
#' A feature has d dependent simplex coordinates, with concentrations
#' \eqn{a_c>0} and total \eqn{A=\sum_c a_c}. Its density is
#' \deqn{f(x;a)=\frac{\Gamma(A)}{\prod_c\Gamma(a_c)}
#'                  \prod_c x_c^{a_c-1}.}
#' Densities multiply across features, not across simplex coordinates.
#' The parameter \code{concentration} is a coordinates-by-features matrix.
#' R has no scalar Dirichlet density in its math API, so evaluation uses
#' \code{R::lgammafn} and log coordinates.
#'
#' @section Parameter derivation and explicit updates:
#' Put \eqn{l_c=\langle\log X_c\rangle}. The weighted objective is
#' \deqn{Q/W=\log\Gamma(A)-\sum_c\log\Gamma(a_c)+\sum_c(a_c-1)l_c.}
#' All right-hand-side quantities below use the OLD outer EM iterate:
#' \deqn{A^{(t)}=\sum_c a_c^{(t)},\quad
#' g_c^{(t)}=\psi(A^{(t)})-\psi(a_c^{(t)})+l_c,\quad
#' d_c^{(t)}=-\psi_1(a_c^{(t)}),\quad z^{(t)}=\psi_1(A^{(t)}).}
#' The Hessian is diagonal plus a rank-one term. Its inverse gives an explicit
#' Newton update without a generic root solver:
#' \deqn{b^{(t)}=
#' \frac{\sum_c g_c^{(t)}/d_c^{(t)}}{1/z^{(t)}+\sum_c1/d_c^{(t)}},\qquad
#' a_c^{(t+1)}=a_c^{(t)}-\eta
#' \frac{g_c^{(t)}-b^{(t)}}{d_c^{(t)}}.}
#' R's \code{R::digamma} and \code{R::trigamma} evaluate the special functions;
#' 'RcppEM' does not reimplement them. If the full step exceeds the concentration
#' cap, the equality-constrained Newton correction is
#' \deqn{b^{(t)}=
#' \frac{A_{\max}-A^{(t)}+\sum_c g_c^{(t)}/d_c^{(t)}}
#' {\sum_c1/d_c^{(t)}}.}
#' Starting from \eqn{\eta=1} (or the largest positive-feasible fraction), halve \eqn{\eta}
#' until concentrations remain positive, their sum satisfies the cap, and \eqn{Q}
#' does not decrease beyond rounding tolerance. Exactly ONE joint vector step
#' is taken per outer EM iteration from the previous concentrations.
#' No inner convergence loop is run. If no acceptable step is found, retain the
#' previous vector. This is a generalized EM update; outer iterations provide
#' the repeated refinement. The right-hand side uses OLD values throughout
#' this joint block, while any subsequent parameter block sees the NEW vector.
#' Constant observations can drive unconstrained concentration to infinity;
#' the fixed upper bound makes that case finite.
#'

#' @section Covariance:
#' With \eqn{m_c=a_c/A}, within-feature covariance is
#' \deqn{\operatorname{Cov}(X)=[\operatorname{diag}(m)-mm^\mathsf{T}]/(A+1).}
#' It is singular because coordinates sum to one. Between-feature covariance
#' is zero conditional on a component.
#'
#' @section Initialization:
#' Clustering flattens coordinates and features into columns while preserving
#' observation rows. The family update uses weighted assignments. If clustering
#' fails, the main fit warns and this family initializes by the same estimator
#' with locally perturbed sample weights and the original cube data.
#'
#' @inherit MviPoisson return
#' @references Minka, T. P. (2000, revised 2012). Estimating a Dirichlet distribution.
#' \url{https://tminka.github.io/papers/dirichlet/minka-dirichlet.pdf}
#' @name MviDirichlet
#' @aliases Rcpp_MviDirichlet-class
#' @seealso [MviBeta], [MviMultinomial], [RcppEM-distributions]
#' @examples
#' x <- array(c(0.2, 0.3, 0.7, 0.7, 0.6, 0.2, 0.1, 0.1, 0.1),
#'            dim = c(3, 3, 1))
#' fit <- fit_em(x, mvi_dirichlet(), K = 1)
#' fit$parameters[[1]]$concentration
#' @export
mvi_dirichlet <- function(max_conc = 1e6) {
  methods::new(MviDirichlet, max_conc)
}

#' Independent-feature multinomial components on category-count data
#'
#' @param prob_penalty Nonnegative symmetric Dirichlet log-prior coefficient.
#'   Zero gives maximum likelihood; positive \eqn{r} uses concentrations \eqn{r+1}.
#'
#' @section Data and PMF:
#' Supply an array with dimensions observations, categories, features. A matrix
#' (two-dimensional array) holds observation rows and category columns for one
#' feature; conversion to a one-feature array emits a message.
#' In C++ use \code{arma::Cube<std::int64_t>} or \code{arma::Cube<double>}.
#' Counts and their per-observation-feature totals must be nonnegative integers
#' no larger than \eqn{2^{53}-1}. The total \eqn{N_i=\sum_c x_{ic}} is conditioned on
#' and inferred from data; the separate N argument is not accepted.
#' For category probabilities \eqn{p_c\ge0}, \eqn{\sum_c p_c=1},
#' \deqn{f(x_i;p,N_i)=\frac{N_i!}{\prod_c x_{ic}!}\prod_c p_c^{x_{ic}}.}
#' The multivariate-feature model multiplies these PMFs over features.
#' Evaluation uses sequential conditional binomials via \code{R::dbinom},
#' retaining the full normalizing constant. A total of one is categorical.
#'
#' @section Parameter derivation:
#' Define \eqn{C_c=\sum_iq_i x_{ic}}. The parameter-dependent objective is
#' \eqn{\sum_c C_c\log p_c}. A Lagrange multiplier for \eqn{\sum_c p_c=1}
#' gives \eqn{C_c/p_c=\lambda}, and summing gives
#' \eqn{\lambda=\sum_iq_iN_i}. Therefore
#' \deqn{p_c^{\mathrm{new}}=\frac{\sum_iq_i x_{ic}}{\sum_iq_i N_i}.}
#' With \eqn{r} equal to \code{prob_penalty}, add the Dirichlet log-prior term
#' \deqn{P(p)=r\sum_{c=1}^d\log p_c.}
#' The same Lagrange-multiplier argument gives
#' \deqn{p_c^{\mathrm{new}}=\frac{C_c+r}{\sum_v C_v+dr}.}
#' Positive \eqn{r} makes every probability interior, even for unseen categories.
#' With no effective trials it returns the uniform prior mode. If both
#' effective trials and penalty are zero, retain the previous vector.
#' This is MAP under \eqn{\mathrm{Dirichlet}(r+1,\ldots,r+1)}, not a posterior-mean convention.
#' The penalty enters the reported objective once per component-feature;
#' see [RcppEM-penalties].
#' The parameter \code{probability} is a categories-by-features matrix.
#' This differs from MviBinomial, which models separate independent trials
#' for each scalar feature rather than mutually exclusive categories.
#'
#' @section Covariance:
#' Conditional on a fixed total N within a feature,
#' \deqn{\operatorname{Cov}(X)=N[\operatorname{diag}(p)-pp^\mathsf{T}].}
#' This covariance is singular and structurally determined by the probabilities.
#'
#' @section Initialization:
#' Clustering uses flattened category proportions (uniform when the total is
#' zero). Parameter initialization uses the weighted count update above.
#' On clustering failure the main fit warns and initialization uses locally
#' perturbed sample weights with the original data.
#' @inherit MviPoisson return
#' @name MviMultinomial
#' @aliases Rcpp_MviMultinomial-class
#' @seealso [MviBinomial], [MviDirichlet], [fit_em()]
#' @examples
#' x <- array(c(3, 1, 2, 4, 1, 0), dim = c(2, 3, 1))
#' fit_em(x, mvi_multinomial())$parameters
#' @export
mvi_multinomial <- function(prob_penalty = 0) methods::new(MviMultinomial, prob_penalty)
