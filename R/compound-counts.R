#' Independent-feature beta-binomial mixture components
#'
#' @param max_conc Upper bound on \eqn{a+b} (\code{shape1 + shape2}) for each feature.
#'
#' @section Data, parameters, and PMF:
#' Each feature has a latent probability \eqn{p_i\sim\mathrm{Beta}(a,b)}, followed
#' by \eqn{X_i\mid p_i\sim\mathrm{Binomial}(N_i,p_i)}. Integrating \eqn{p_i} gives
#' \deqn{f(x_i;a,b,N_i)={N_i\choose x_i}
#'             \frac{B(x_i+a,N_i-x_i+b)}{B(a,b)}.}
#' Unlike a binomial with a fixed probability, this models extra variation
#' among observations. The mean success probability is \eqn{a/(a+b)}; it does not
#' determine the concentration \eqn{a+b}. With \eqn{A=a+b} and \eqn{\mu=a/A},
#' \eqn{\operatorname{Var}(X_i)=N_i\mu(1-\mu)(N_i+A)/(1+A)}.
#' Data have observation rows and feature columns; vectors convert with a
#' message to one feature. Supply N as a scalar, per-feature vector, or a
#' matrix matching data, exactly as for [MviBinomial]. Counts must satisfy
#' \eqn{0\le X\le N} and \eqn{N\le 2^{53}-1}, including typed integer C++ inputs. Use
#' \code{arma::Mat<std::int64_t>} or \code{arma::Mat<double>} in C++.
#' Parameters \code{shape1} and \code{shape2} are features-by-1 matrices.
#' Features are conditionally independent within each component.
#' The PMF uses \code{R::lbeta} in an algebraically equivalent form that avoids
#' cancellation of log-binomial coefficients at large counts.
#'
#' @section Parameter update derivation:
#' Put \eqn{q_i=w_i r_{ik}}, \eqn{W=\sum_i q_i}, \eqn{A=a+b}, and
#' \eqn{Q=\sum_iq_i\log f(x_i;a,b,N_i)}.
#' Differentiating \eqn{Q} with respect to \eqn{a} gives
#' \deqn{g_a=\sum_iq_i[\psi(x_i+a)-\psi(a)+\psi(A)-\psi(N_i+A)],}
#' \deqn{h_a=\sum_iq_i[\psi_1(x_i+a)-\psi_1(a)+\psi_1(A)-\psi_1(N_i+A)].}
#' For \eqn{h_a<0}, propose \eqn{a^{\mathrm{new}}=a^{\mathrm{old}}-g_a/h_a}. For nonnegative
#' curvature propose a bounded ascent displacement in the gradient direction.
#' Bound and halve the displacement until \eqn{a>0}, \eqn{a+b\le A_{\max}}, and
#' \eqn{Q} does not decrease beyond rounding tolerance. Here \eqn{A_{\max}}
#' is \code{max_conc}. Then update \eqn{b} using the
#' NEW \eqn{a} and OLD \eqn{b}, with \eqn{x_i} replaced by \eqn{N_i-x_i}
#' and \eqn{a} exchanged with \eqn{b} in
#' the two derivative formulas. There is one accepted step per free shape
#' per outer iteration, not a nested convergence loop. \code{R::digamma} and
#' \code{R::trigamma} evaluate the derivatives.
#' At a binding concentration cap, if all coordinate scores are nonnegative,
#' a coordinate-only sweep cannot improve the fit by increasing a shape.
#' Instead take one joint transfer step from the lowest-score to the
#' highest-score coordinate, preserving \eqn{A}. Define
#' \eqn{z=\sum_iq_i[\psi_1(A)-\psi_1(N_i+A)]} and \eqn{d_c=h_c-z}.
#' The common rank-one curvature cancels in this direction, so its derivatives
#' are \eqn{g_{\mathrm{hi}}-g_{\mathrm{lo}}} and \eqn{d_{\mathrm{hi}}+d_{\mathrm{lo}}}. The proposal is
#' \eqn{\delta=-(g_{\mathrm{hi}}-g_{\mathrm{lo}})/(d_{\mathrm{hi}}+d_{\mathrm{lo}})}, bounded to keep both shapes
#' positive and damped against \eqn{Q}. Apply
#' \deqn{a_{\mathrm{hi}}^{\mathrm{new}}=a_{\mathrm{hi}}^{\mathrm{old}}+\delta,\qquad
#'       a_{\mathrm{lo}}^{\mathrm{new}}=a_{\mathrm{lo}}^{\mathrm{old}}-\delta.}
#' This single block step replaces the coordinate
#' sweep for that iteration; fixed shapes are never exchanged.
#' [fixed()] may hold either shape or both. With no effective trials,
#' retain the unidentified parameters. If every \eqn{N_i=1}, the
#' data identify only the mean probability, so concentration depends on the
#' starting value. See [RcppEM-penalties] for weight conventions.
#'
#' @section Initialization:
#' Clustering uses binomial proportions and passes weighted responsibilities
#' to the family update. On clustering failure the EM driver warns, and
#' initialization uses the original data and locally perturbed weights.
#' Initial shapes are one, reduced equally if required by the concentration cap.
#'
#' @inherit MviPoisson return
#' @references Stan Development Team. Beta-binomial distribution.
#' \url{https://mc-stan.org/docs/functions-reference/bounded_discrete_distributions.html}
#' @name MviBetaBinomial
#' @aliases Rcpp_MviBetaBinomial-class
#' @seealso [MviBinomial], [MviBeta], [MviDirichletMultinomial], [fixed()]
#' @examples
#' x <- matrix(c(0, 1, 3, 8, 10), ncol = 1)
#' fit_em(x, mvi_beta_binomial(), N = 10)$parameters
#' @export
mvi_beta_binomial <- function(max_conc = 1e6) {
  methods::new(MviBetaBinomial, max_conc)
}

#' Independent-feature Dirichlet-multinomial mixture components
#'
#' @param max_conc Upper bound on the sum of concentrations per feature.
#'
#' @section Data, parameters, and PMF:
#' Each observation-feature probability vector follows \eqn{\mathrm{Dirichlet}(a)}, and its
#' counts conditional on that vector follow a multinomial distribution.
#' Write \eqn{A=\sum_c a_c} and \eqn{N_i=\sum_c x_{ic}}. The marginal PMF is
#' \deqn{f(x_i;a)=\frac{N_i!}{\prod_c x_{ic}!}
#' \frac{\Gamma(A)}{\Gamma(A+N_i)}
#' \prod_c\frac{\Gamma(a_c+x_{ic})}{\Gamma(a_c)}.}
#' Data dimensions are observations, categories, features, in that order.
#' A matrix converts with a message to observations-by-categories-by-one-feature.
#' Use \code{arma::Cube<std::int64_t>} or \code{arma::Cube<double>} in C++.
#' Counts and observation-feature totals are integers between zero and \eqn{2^{53}-1}. The
#' separate N argument is not accepted; totals are computed from the data.
#' The \code{concentration} parameter is a categories-by-features matrix.
#' Categories within a feature are dependent; features are independent.
#' With \eqn{\mu=a/A}, covariance within a feature is
#' \deqn{\operatorname{Cov}(X_i)=\frac{N_i(N_i+A)}{1+A}
#'       [\operatorname{diag}(\mu)-\mu\mu^{\mathsf{T}}].}
#' PMFs use an exact conditional beta-binomial factorization, evaluated with
#' \code{R::lbeta}. With two categories this equals [MviBetaBinomial].
#'
#' @section Parameter update derivation:
#' For \eqn{q_i=w_i r_{ik}}, let \eqn{Q=\sum_i q_i\log f(x_i;a)}.
#' Differentiating with other coordinates held at their latest values gives
#' \deqn{g_c=\sum_iq_i[\psi(x_{ic}+a_c)-\psi(a_c)+\psi(A)-\psi(N_i+A)],}
#' \deqn{h_c=\sum_iq_i[\psi_1(x_{ic}+a_c)-\psi_1(a_c)+\psi_1(A)-\psi_1(N_i+A)].}
#' Take one safeguarded Newton coordinate step
#' \eqn{a_c^{\mathrm{new}}=a_c^{\mathrm{old}}-g_c/h_c}, with the ascent fallback and damping
#' described in [MviBetaBinomial]. Coordinates are updated in input order;
#' later coordinates use earlier NEW values in \eqn{A}. One sweep occurs per outer
#' EM iteration. Coordinate order can affect the path and stopping iterate.
#' At the concentration cap, the single sum-preserving transfer step described
#' in [MviBetaBinomial] replaces the sweep when all scores are nonnegative.
#' With zero effective totals, retain unidentified concentrations.
#' [fixed()] can hold the whole concentration matrix. For total-one data only
#' mean category probabilities are identified, not their concentration.
#'
#' @section Initialization:
#' Clustering uses flattened category proportions, uniform for zero totals.
#' Parameter initialization uses the sequential family update;
#' on clustering failure the EM driver warns and passes the original data
#' with locally perturbed weights. Initial concentrations are one, reduced
#' equally if required by the sum cap.
#'
#' @inherit MviPoisson return
#' @references Stan Development Team. Dirichlet-multinomial distribution.
#' \url{https://mc-stan.org/docs/functions-reference/multivariate_discrete_distributions.html}
#' @name MviDirichletMultinomial
#' @aliases Rcpp_MviDirichletMultinomial-class
#' @seealso [MviMultinomial], [MviDirichlet], [MviBetaBinomial], [RcppEM-penalties]
#' @examples
#' x <- array(c(3, 1, 2, 4, 1, 0), dim = c(2, 3, 1))
#' fit_em(x, mvi_dirichlet_multinomial())$parameters
#' @export
mvi_dirichlet_multinomial <- function(max_conc = 1e6) {
  methods::new(MviDirichletMultinomial, max_conc)
}
