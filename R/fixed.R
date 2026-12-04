#' Fix named distribution parameters during mixture estimation
#'
#' Decorate a component with parameter values that remain fixed during
#' initialization and every EM iteration. Free parameters are updated
#' conditionally on these values. Both matrix and cube components are supported.
#'
#' @param distribution One concrete distribution object or an owning component
#'   handle, including a component already returned by `fixed()`.
#' @param ... Named numeric parameter values. Each name fixes its entire parameter
#'   block. A dimensionless scalar broadcasts to every entry; a vector supplies
#'   a features-by-one column; matrices and three-dimensional arrays must have
#'   the exact parameter dimensions. Values are copied and owned by the result.
#' @return An owning component handle accepted by [fit_em()] and [fit_em_vec()],
#'   including within a list of components. Like other native component handles,
#'   it must be reconstructed after restarting R, rather than restored from RDS.
#'
#' @details
#' A single decorated component with `K > 1` gives every component the same
#' fixed values. Use a list of decorated components for different fixed values.
#' Reapplying `fixed()` merges constraints, with the outermost value taking
#' precedence. It does not mutate the original distribution object.
#'
#' Unknown names, incompatible dimensions and invalid values are rejected when
#' data establish the parameter dimensions. Existing distribution constraints
#' remain active, including covariance floors and constructor-specified shape,
#' size or degrees of freedom. A conflicting fixed value is an error.
#' Supply all parameters in an explicit `initial` object, including fixed
#' values. Initial values and hooks must preserve fixed values exactly; a
#' conflict raises an error. Free parameters and mixing weights remain mutable.
#'
#' Supported names are `probability` (binomial, multinomial), `mean` and
#' `covariance` (Gaussian), `lambda` (Poisson), `scale` (exponential),
#' `mean` and `size` (negative binomial and geometric), `meanlog` and `varlog`
#' (lognormal), `lower` and `upper` (uniform), `shape1` and `shape2` (Beta),
#' `shape` and `scale` (Gamma and Weibull), `df` (chi-squared), `location` and
#' `scale` (Student t, Cauchy, logistic), and `concentration` (Dirichlet).
#' Multinomial probabilities and Dirichlet concentrations are coordinates by
#' features matrices, even though their observations are cubes. Student t
#' degrees of freedom remain a constructor argument. This interface does not
#' fix individual entries of a block or mixing weights.
#'
#' @section Conditional M-steps:
#' Write \eqn{q_i=w_i r_{ik}}, \eqn{W=\sum_i q_i} and
#' \eqn{\overline{g(x)}=\sum_i q_i g(x_i)/W} for one component and feature.
#' A fixed block is held constant in the weighted complete-data objective.
#' If every block is fixed, no distribution update is required. Empty components
#' retain unpenalized free parameters; enabled priors may update free parameters
#' without observations. Mixing weights still receive their usual update.
#' The formulas below describe the unpenalized case. With positive penalties,
#' add their derivatives to the conditional objective as documented in
#' [RcppEM-penalties] and the corresponding distribution help page.
#'
#' For a Gaussian with fixed mean \eqn{m}, differentiating the covariance
#' objective gives
#' \deqn{\Sigma^{\mathrm{new}}=\overline{(x-m)(x-m)^T}.}
#' MviGaussian keeps only its diagonal. Covariance floors are applied as usual.
#' With covariance fixed, \eqn{\mu^{\mathrm{new}}=\bar{x}}. The lognormal analog is
#' \eqn{v^{\mathrm{new}}=\overline{(\log x-m)^2}} with fixed meanlog; with varlog fixed,
#' \eqn{m^{\mathrm{new}}=\overline{\log x}}. Restoring a fixed mean after an unconstrained
#' variance update would give a different, incorrect conditional update.
#'
#' A uniform with fixed lower bound \eqn{l} has
#' \eqn{u^{\mathrm{new}}=\max(\max_{q_i>0}x_i,l+\mathrm{min\_width})}; with fixed upper
#' bound \eqn{u}, \eqn{l^{\mathrm{new}}=\min(\min_{q_i>0}x_i,u-\mathrm{min\_width})}.
#' Positive responsibilities outside the fixed support are invalid. During
#' initialization such observations receive zero mass for this component.
#'
#' For the following numerical updates, let \eqn{g=(Q/W)'(t^{\mathrm{old}})} and
#' \eqn{H=(Q/W)''(t^{\mathrm{old}})}. One safeguarded Newton step is
#' \deqn{t^{\mathrm{new}}=t^{\mathrm{old}}-\lambda g/H,\quad 0<\lambda\leq1.}
#' Nonnegative curvature uses a bounded ascent direction instead. Bounds and
#' backtracking ensure a valid nondecreasing conditional objective;
#' if no step is accepted the old value is retained. This is one update per
#' outer EM iteration, not an inner solve to convergence.
#'
#' For Beta with shape \eqn{a} free and \eqn{b} fixed, differentiation of
#' \eqn{Q/W=\log\Gamma(a+b)-\log\Gamma(a)+(a-1)\overline{\log x}+C}
#' gives
#' \deqn{g=\psi(a+b)-\psi(a)+\overline{\log x},\qquad
#' H=\psi_1(a+b)-\psi_1(a).}
#' Interchange \eqn{a,b} and replace \eqn{\log x} by \eqn{\log(1-x)} when
#' shape2 is free. The free shape cannot exceed max_conc minus the
#' fixed shape. When both shapes are free the existing joint Newton update applies.
#'
#' For Gamma with scale \eqn{s} fixed,
#' \eqn{Q/W=(a-1)\overline{\log x}-\bar{x}/s-\log\Gamma(a)-a\log s}, so
#' \deqn{g=\overline{\log x}-\log s-\psi(a),\qquad H=-\psi_1(a).}
#' With shape fixed, \eqn{s^{\mathrm{new}}=\bar{x}/a}, subject to min_scale.
#' With both free the existing profile-shape step followed by scale update applies.
#'
#' For Weibull with scale \eqn{s} fixed, put \eqn{z_i=\log(x_i/s)}.
#' Differentiating \eqn{Q/W=\log a-a\log s+(a-1)\overline{\log x}
#' -\overline{\exp(a z)}} gives
#' \deqn{g=1/a+\bar{z}-\overline{\exp(a z)z},\qquad
#' H=-1/a^2-\overline{\exp(a z)z^2}.}
#' With shape fixed, \eqn{s^{\mathrm{new}}=(\overline{x^a})^{1/a}}, subject to min_scale.
#'
#' For negative binomial with mean \eqn{\mu} fixed and size \eqn{r} free,
#' differentiating its weighted log mass gives
#' \deqn{g=\overline{\psi(r+x)-\psi(r)}+\log\{r/(r+\mu)\}
#'       +(\mu-\bar{x})/(r+\mu),}
#' \deqn{H=\overline{\psi_1(r+x)-\psi_1(r)}+1/r-1/(r+\mu)
#'       -(\mu-\bar{x})/(r+\mu)^2.}
#' With size fixed, \eqn{\mu^{\mathrm{new}}=\bar{x}}. When both are free, mean is
#' updated first and its new value is used in the size step. For all-zero data
#' with zero mean the size is unidentified and is retained.
#'
#' Student t and Cauchy retain their latent weights
#' \eqn{u_i=(\nu+1)/(\nu+((x_i-m^{\mathrm{old}})/s^{\mathrm{old}})^2)}.
#' A free location is \eqn{m^{\mathrm{new}}=\sum_i q_i u_i x_i/\sum_i q_i u_i}; a free
#' scale is \eqn{s^{\mathrm{new}}=\sqrt{\sum_i q_i u_i(x_i-m)^2/W}}, using the fixed
#' location or its just-updated value and applying min_scale.
#' Logistic skips each fixed block in its sequential location/scale Newton
#' updates, using the fixed value in the remaining score and curvature; see
#' [MviLogistic] for the unconstrained family equations.
#'
#' @section C++ ownership and extension:
#' `RcppEM::fixed(component, RcppEM::Parameters{{"mean", mean}})` accepts a
#' concrete component by value or a shared pointer to a component. Use a shared
#' pointer when preserving a polymorphic dynamic type. The returned shared
#' pointer owns a `FixedComponent<Array>`. `Parameters` is an STL map whose
#' variant owns `double`, `arma::Mat<double>` or `arma::Cube<double>` values.
#' There are no C varargs and no references to temporary parameter arguments.
#' The decorator also copies Armadillo views of external memory, so moved views
#' do not retain borrowed storage.
#'
#' Custom components using `Parameters` can fix all blocks without an extra
#' M-step. To support partial fixing, override the virtual method
#' `update_free_parameters(data, q, parameters, fixed_parameters)`; the last
#' argument contains resolved fixed values and is const. The default throws,
#' rather than performing an unconstrained update. IndependentMatrix subclasses
#' may override `update_free_feature(data, q, feature, parameters, fixed_parameters)`.
#' Override `prepare_fixed_parameters()` if fixed values change which free
#' initial values are valid, `fixed_initialization_weights()` to account for
#' restricted support, and `uses_previous_free_parameters()` for hook warnings.
#' A subclass changing its parent's update equations must also specialize its
#' inherited conditional-update method. Other custom `Param` types remain
#' supported by the EM engine but are not accepted by this decorator.
#'
#' @examples
#' x <- matrix(c(1, 2, 4), ncol = 1)
#' model <- fixed(mv_gaussian(), mean = 0)
#' fit <- fit_em(x, model)
#' fit$parameters[[1]]  # covariance is mean(x^2), because the mean is fixed
#'
#' components <- list(fixed(mv_gaussian(), mean = 0),
#'                    fixed(mv_gaussian(), mean = 4))
#' fit_em(x, components)$alpha
#' @seealso [fit_em()], [fit_em_vec()], [RcppEM-extension]
#' @export
fixed <- function(distribution, ...) {
  values <- list(...)
  keys <- names(values)
  if (!length(values) || is.null(keys) || anyNA(keys) || any(!nzchar(keys)) ||
      anyDuplicated(keys))
    stop("fixed() requires uniquely named parameter values.", call. = FALSE)
  if (any(vapply(values, inherits, logical(1), what = "integer64")))
    stop("Fixed parameter values must use ordinary numeric storage.", call. = FALSE)
  .fixed_component(distribution, values)
}
