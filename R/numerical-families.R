#' Independent-feature gamma components
#'
#' @param shape NULL to estimate shape, or a positive fixed scalar/feature vector.
#' @param max_shape Upper bound on estimated shape.
#' @param min_scale Positive lower bound on scale.
#' @section PDF and one-step parameter update:
#' With shape a and scale s,
#' \deqn{f(x;a,s)=x^{a-1}e^{-x/s}/[\Gamma(a)s^a],\quad x>0.}
#' Let \eqn{m=\langle X\rangle} and \eqn{l=\langle\log X\rangle}. Then
#' \eqn{Q/W=(a-1)l-m/s-\log\Gamma(a)-a\log s}. The scale score
#' \eqn{m/s^2-a/s} gives the conditional maximizer
#' \eqn{s_*(a)=\max(s_{\min},m/a)}. Evaluate the profile derivatives at OLD shape:
#' \deqn{g^{(t)}=l-\log s_*(a^{(t)})-\psi(a^{(t)}),\qquad
#' h^{(t)}=\begin{cases}1/a^{(t)}-\psi_1(a^{(t)}),&m/a^{(t)}\ge s_{\min},\\
#' -\psi_1(a^{(t)}),&m/a^{(t)}<s_{\min}.\end{cases}}
#' Take one bounded, damped Newton step, then use its NEW shape for scale:
#' \deqn{a^{(t+1)}=a^{(t)}-\eta\,g^{(t)}/h^{(t)},\qquad
#' s^{(t+1)}=\max(s_{\min},m/a^{(t+1)}).}
#' Shape proposals respect 1e-8 and max_shape; damping prevents objective
#' decrease. There is no inner convergence loop. With fixed shape, only the
#' exact scale update is needed. Keys: \code{shape}, \code{scale}.

#' @inheritSection RcppEM-distributions Data and initialization
#' @inherit MviPoisson return
#' @param rate_penalty Nonnegative Gamma prior strength \eqn{r}; zero disables the prior.
#'   Positive \eqn{r} uses shape \eqn{r+1} and rate \eqn{r}, with mode one in
#'   the parameter specified below. See [RcppEM-penalties].
#' @section Conjugate Gamma penalty:
#' Let \eqn{q_i=w_i r_{ik}} and \eqn{W=\sum_i q_i}. The sampling density is
#' unchanged. The unpenalized update formulas above apply when \eqn{r=0};
#' for \eqn{r>0}, add
#' \eqn{P(\theta)=r(\log\theta-\theta)} once per component-feature.
#' The prior acts on rate \eqn{\theta=1/s}, conditionally on shape \eqn{a}.
#' With \eqn{m=\langle X\rangle}, \eqn{l=\langle\log X\rangle} and \eqn{t=r/W},
#' the penalized normalized objective is
#' \deqn{F(a,s)=(a-1)l-m/s-\log\Gamma(a)-a\log s-t(\log s+1/s).}
#' Differentiating in rate gives \eqn{\theta_*=(Wa+r)/(Wm+r)}; thus
#' \deqn{s_*(a)=\max(s_{\min},(m+t)/(a+t)).}
#' For free scale above its floor, the profile derivatives are
#' \deqn{g=l-\log s_*(a)-\psi(a),\qquad h=1/(a+t)-\psi_1(a).}
#' With fixed scale or an active scale floor, \eqn{h=-\psi_1(a)} instead.
#' Evaluate these at OLD shape, take one bounded damped Newton step against
#' \eqn{F}, then update free scale with the accepted NEW shape.
#' Fixed shape skips the Newton step. The Gamma prior is conjugate for the rate
#' conditional on shape; it is not a conjugate prior for the shape itself.
#' With no effective observations, a free penalized parameter takes its constrained
#' prior mode; other unidentified parameters retain their previous values.
#' [fixed()] leaves held values unchanged. No Jacobian is added when evaluating
#' this prior through the stored scale or variance: MAP is defined in the named
#' rate, precision, or shape parameterization.
#' @name MviGamma
#' @aliases Rcpp_MviGamma-class
#' @seealso [MviExponential], [MviChiSquared], [RcppEM-distributions]
#' @export
mvi_gamma <- function(shape = NULL, max_shape = 1e6, min_scale = 1e-8, rate_penalty = 0) {
  methods::new(MviGamma, as.numeric(shape), max_shape, min_scale, rate_penalty)
}

#' Independent-feature chi-squared components
#'
#' @param max_df Upper bound on estimated positive degrees of freedom.
#' @section PDF and one-step parameter update:
#' Chi-squared with degrees of freedom \eqn{\nu} is Gamma with shape \eqn{\nu/2} and scale \eqn{2}:
#' \deqn{f(x;\nu)=x^{\nu/2-1}e^{-x/2}/[2^{\nu/2}\Gamma(\nu/2)],\quad x>0.}
#' Put \eqn{y=\langle\log X\rangle-\log 2}. The score is
#' \eqn{[y-\psi(\nu/2)]/2} and curvature \eqn{-\psi_1(\nu/2)/4}.
#' One explicit Newton step is
#' \deqn{\nu^{(t+1)}=\nu^{(t)}+
#' \eta\,\frac{2[y-\psi(\nu^{(t)}/2)]}{\psi_1(\nu^{(t)}/2)}.}
#' The proposal stays positive and at most max_df, with damping if needed.
#' No inverse-digamma function or inner root solve is used. Key: \code{df}.

#' @inheritSection RcppEM-distributions Data and initialization
#' @inherit MviPoisson return
#' @name MviChiSquared
#' @aliases Rcpp_MviChiSquared-class
#' @seealso [MviGamma], [RcppEM-distributions]
#' @export
mvi_chisquared <- function(max_df = 1e6) methods::new(MviChiSquared, max_df)

#' Independent-feature Weibull components
#'
#' @param shape NULL to estimate shape, or a positive fixed scalar/feature vector.
#' @param max_shape Upper bound on estimated shape.
#' @param min_scale Positive lower bound on scale.
#' @section PDF and one-step parameter update:
#' With shape a and scale s,
#' \deqn{f(x;a,s)=(a/s)(x/s)^{a-1}\exp[-(x/s)^a],\quad x>0.}
#' \eqn{Q/W=\log a-a\log s+(a-1)\langle\log X\rangle-\langle(X/s)^a\rangle}.
#' Differentiating in scale gives
#' \eqn{s_*(a)=\max(s_{\min},\langle X^a\rangle^{1/a})}.
#' With fixed shape this is an exact update. At OLD shape, let
#' \eqn{L=\log s_*(a)}, \eqn{u=\langle X^a\log X\rangle/\langle X^a\rangle},
#' \eqn{v=\langle X^a(\log X)^2\rangle/\langle X^a\rangle-u^2}, and
#' \eqn{\rho=\langle X^a\rangle e^{-aL}}. Profile derivatives are
#' \deqn{g=1/a+\langle\log X\rangle-L-\rho(u-L),\qquad
#' h=\begin{cases}-1/a^2-v,&s_*(a)>s_{\min},\\
#' -1/a^2-\rho[v+(u-L)^2],&s_*(a)=s_{\min}.\end{cases}}
#' One explicit update and the subsequent scale update are
#' \deqn{a^{(t+1)}=a^{(t)}-\eta\,g^{(t)}/h^{(t)},\qquad
#' s^{(t+1)}=s_*(a^{(t+1)}).}
#' The proposed shape respects its bounds and is damped to prevent Q decrease.
#' Scale uses the NEW shape; there is no inner convergence loop.
#' Power sums are stabilized by subtracting the largest log observation.
#' Keys: \code{shape}, \code{scale}.

#' @inheritSection RcppEM-distributions Data and initialization
#' @inherit MviPoisson return
#' @name MviWeibull
#' @aliases Rcpp_MviWeibull-class
#' @seealso [MviExponential], [RcppEM-distributions]
#' @export
mvi_weibull <- function(shape = NULL, max_shape = 1e6, min_scale = 1e-8) {
  methods::new(MviWeibull, as.numeric(shape), max_shape, min_scale)
}

#' Independent-feature Student t components with fixed degrees of freedom
#'
#' @param df Fixed positive degrees of freedom, scalar or one per feature.
#' @param min_scale Positive lower bound on scale.
#' @section PDF:
#' With location \eqn{\mu}, scale \eqn{s} and fixed degrees of freedom \eqn{\nu},
#' \deqn{f(x;\mu,s,\nu)=\frac{\Gamma((\nu+1)/2)}
#' {\Gamma(\nu/2)\sqrt{\nu\pi}s}
#' [1+(x-\mu)^2/(\nu s^2)]^{-(\nu+1)/2}.}
#' The scale is not the standard deviation; the variance is
#' \eqn{s^2\nu/(\nu-2)} only when \eqn{\nu>2}.
#' @section Augmented EM update:
#' Introduce \eqn{U\sim\mathrm{Gamma}(\nu/2,\mathrm{rate}=\nu/2)} and
#' \eqn{X\mid U\sim N(\mu,s^2/U)}. The conditional expected precision is
#' \deqn{u_i=(\nu+1)/[\nu+((x_i-\mu^{\mathrm{old}})/s^{\mathrm{old}})^2].}
#' The augmented objective depending on \eqn{\mu} and \eqn{s} is
#' \eqn{-W\log s-\sum_iq_i u_i(x_i-\mu)^2/(2s^2)}. Its derivatives give
#' \deqn{\mu^{\mathrm{new}}=\frac{\sum_iq_i u_i x_i}{\sum_iq_i u_i},\qquad
#' s^{\mathrm{new}}=\max(s_{\min},\sqrt{\sum_iq_i u_i(x_i-\mu^{\mathrm{new}})^2/W}).}
#' One such inner EM step is performed per outer iteration, increasing the
#' component likelihood; it is not the joint weighted t MLE in a single step.
#' Degrees of freedom are not estimated. Parameter keys: \code{location},
#' \code{scale}; fixed df remains configuration of the component object.
#' @inheritSection RcppEM-distributions Data and initialization
#' @inherit MviPoisson return
#' @name MviStudentT
#' @aliases Rcpp_MviStudentT-class
#' @seealso [MviCauchy], [RcppEM-distributions]
#' @export
mvi_student_t <- function(df = 4, min_scale = 1e-8) {
  methods::new(MviStudentT, as.numeric(df), min_scale)
}

#' Independent-feature Cauchy components
#'
#' @param min_scale Positive lower bound on scale.
#' @section PDF and update:
#' \deqn{f(x;\mu,s)=1/\{\pi s[1+((x-\mu)/s)^2]\}.}
#' MviCauchy inherits [MviStudentT] with fixed \code{df = 1} and uses the same
#' augmented EM derivation with
#' \eqn{u_i=2/[1+((x_i-\mu^{\mathrm{old}})/s^{\mathrm{old}})^2]}.
#' Thus \eqn{\mu^{\mathrm{new}}=\sum q_i u_i x_i/\sum q_i u_i} and
#' \eqn{s^{\mathrm{new}}=\max(s_{\min},\sqrt{\sum q_i u_i(x_i-\mu^{\mathrm{new}})^2/W})}.
#' Its mean and covariance do not exist; \code{location} is not a mean.
#' Parameter keys: \code{location}, \code{scale}.
#' @inheritSection RcppEM-distributions Data and initialization
#' @inherit MviPoisson return
#' @name MviCauchy
#' @aliases Rcpp_MviCauchy-class
#' @seealso [MviStudentT], [fit_em()]
#' @export
mvi_cauchy <- function(min_scale = 1e-8) methods::new(MviCauchy, min_scale)

#' Independent-feature logistic components
#'
#' @param min_scale Positive lower bound on scale.
#' @section PDF and sequential one-step updates:
#' Writing \eqn{z=(x-\mu)/s},
#' \deqn{f(x;\mu,s)=e^{-z}/[s(1+e^{-z})^2].}
#' At OLD location and scale, put \eqn{t_i=\tanh(z_i/2)}. The location
#' gradient and curvature are
#' \eqn{g_\mu=\langle t_i\rangle/s} and
#' \eqn{h_\mu=-\langle1-t_i^2\rangle/(2s^2)}. First update
#' \deqn{\mu^{(t+1)}=\mu^{(t)}-\eta_\mu g_\mu/h_\mu.}
#' Recompute z and t using this NEW location and the OLD scale.
#' In log-scale \eqn{v=\log s}, the derivatives are
#' \deqn{g_v=\langle z_i t_i\rangle-1,\qquad
#' h_v=-\langle z_i t_i+z_i^2(1-t_i^2)/2\rangle.}
#' Then update
#' \deqn{v^{(t+1)}=v^{(t)}-\eta_v g_v/h_v,\qquad
#' s^{(t+1)}=\exp(v^{(t+1)}).}
#' Each proposal is bounded and damped to prevent Q decrease. The location
#' optimum lies within the observed range; the scale optimum is at most the
#' largest absolute residual from the NEW location, or the scale floor.
#' There is one update per block and no inner convergence loop.
#' Keys: \code{location}, \code{scale}.

#' @inheritSection RcppEM-distributions Data and initialization
#' @inherit MviPoisson return
#' @name MviLogistic
#' @aliases Rcpp_MviLogistic-class
#' @seealso [RcppEM-distributions], [fit_em()]
#' @export
mvi_logistic <- function(min_scale = 1e-8) methods::new(MviLogistic, min_scale)
