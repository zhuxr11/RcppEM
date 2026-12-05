#' Additional component families from 'extraDistr'
#'
#' These families use the public vectorized C++ density wrappers installed by
#' 'extraDistr'. Likelihood calls are batched by feature. The wrappers resolve
#' registered DLL callables (and perform first-use R signature validation);
#' they are not scalar R math-library functions. Weighted parameter updates
#' run in 'RcppEM' C++ without R optimizer callbacks or inner convergence loops.
#'
#' The equations use q for sample-weighted responsibilities and
#' \eqn{\langle h(X)\rangle=\sum_iq_i h(x_i)/\sum_iq_i}. Empty unpenalized components
#' retain their old parameters. Scale floors and shape caps are fixed model
#' constraints. Safeguarded updates follow [RcppEM-distributions].
#'
#' @section Supported families:
#' \link{MviBernoulli}, \link{MviLaplace}, \link{MviHalfNormal}, \link{MviHalfT}, \link{MviHalfCauchy},
#' \link{MviRayleigh}, \link{MviWald}, \link{MviPareto}, \link{MviPower}, \link{MviGumbel},
#' \link{MviKumaraswamy}, \link{MviInverseGamma}, \link{MviInverseChiSquared},
#' \link{MviFrechet} and \link{MviBetaPrime}. Frechet location is zero, beta-prime
#' scale is one, half-family location is zero, and half-t df is fixed.
#' These restrictions are part of the model specification.
#'
#' @section Further families:
#' Existing components already represent bivariate Gaussian,
#' categorical counts, Dirichlet, gamma-Poisson, location-scale t, multinomial,
#' beta-binomial and Dirichlet-multinomial. Additional candidates include
#' logarithmic, Gompertz, Lomax, zero-inflated and truncated families. They need
#' their own weighted updates and support handling. GEV/GPD, triangular and
#' similar parameter-dependent supports need additional constraints.
#' Availability of a C++ density alone does not provide an EM component.
#'
#' @references \url{https://CRAN.R-project.org/package=extraDistr}
#' @seealso [RcppEM-distributions], [fixed()], [fit_em()]
#' @name RcppEM-extraDistr
NULL

#' Independent-feature multivariate Bernoulli components
#'
#' Construct a reusable binary-data component with [mvi_bernoulli()] or
#' \code{methods::new(MviBernoulli, prob_penalty)}. Each observation must be 0 or 1.
#' The separate N argument is not accepted; use [mvi_binomial()] with explicit
#' N for general trial counts.
#'
#' @inheritParams MviBinomial
#' @section Probability mass function:
#' Conditional on component k, features are independent:
#' \deqn{f_k(x_i;p_k)=\prod_j p_{jk}^{x_{ij}}(1-p_{jk})^{1-x_{ij}}.}
#' The implementation calls \code{extraDistr::cpp_dbern} once per feature.
#' Probabilities may equal zero or one when penalty is zero, with impossible
#' events assigned log probability minus infinity.
#'
#' @section Parameter update:
#' With sample-weighted responsibilities \eqn{q_{ik}=w_i r_{ik}} and
#' symmetric beta-prior coefficient \eqn{r}, differentiation of
#' \deqn{Q_k=\sum_j[(\sum_iq_{ik}x_{ij}+r)\log p_{jk}
#'       +(\sum_iq_{ik}(1-x_{ij})+r)\log(1-p_{jk})]}
#' gives the closed-form maximizer
#' \deqn{p_{jk}^{\mathrm{new}}=\frac{\sum_iq_{ik}x_{ij}+r}{\sum_iq_{ik}+2r}.}
#' Zero penalty gives the weighted sample proportion; positive penalty gives
#' MAP estimation under independent \eqn{\mathrm{Beta}(r+1,r+1)} priors and requires interior
#' probabilities. The reported log penalty is
#' \eqn{r\sum_j[\log p_{jk}+\log(1-p_{jk})]}.
#' A zero denominator retains the previous probability. [fixed()] can hold the
#' entire probability block constant.
#'
#' @section Representation and initialization:
#' The parameter \code{probability} is a features-by-1 matrix. Initialization
#' applies the same weighted update to initial assignments using binary data
#' for clustering. Before updating, probabilities start at 0.5; blind fallback
#' draws from Uniform(0.1, 0.9), as for [MviBinomial].
#' The C++ template \code{RcppEM::MviBernoulli<Scalar>} accepts integer or
#' floating-point matrices and an empty trials matrix.
#'
#' @return An 'Rcpp' module object with a read-only \code{prob_penalty} property and owning
#'   pointer() method. Reconstruct session-local pointers after serialization.
#' @name MviBernoulli
#' @aliases Rcpp_MviBernoulli-class
#' @seealso [MviBinomial], [RcppEM-extraDistr], [fit_em()], [fixed()]
#' @examples
#' fit <- fit_em(c(0, 1, 1, 0), mvi_bernoulli(), weights = c(1, 2, 3, 1))
#' fit$parameters
#' @export
mvi_bernoulli <- function(prob_penalty = 0) methods::new(MviBernoulli, prob_penalty)

#' Independent-feature laplace components
#'
#' @param min_scale Positive lower bound on scale.
#' @section Density and weighted updates:
#' For location m and scale s, \eqn{f(x)=\exp(-|x-m|/s)/(2s)}.
#' The weighted objective is \eqn{-\log(2s)-\langle|X-m|\rangle/s}.
#' A weighted median minimizes the absolute deviation; the lower weighted
#' median is selected when it is not unique. Then
#' \eqn{s^{\mathrm{new}}=\max(s_{\min},\langle|X-m^{\mathrm{new}}|\rangle)}.
#' With either block fixed, update only the other conditionally.
#' Parameter keys: \code{location}, \code{scale}.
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
#' The prior acts on inverse scale \eqn{\theta=1/s}.
#' Location remains the weighted median, or its fixed value.
#' With \eqn{D=\sum_i q_i|x_i-\mu^{\mathrm{new}}|}, the conditional kernel is
#' \eqn{(W+r)\log\theta-(D+r)\theta}, so
#' \deqn{s^{\mathrm{new}}=\max(s_{\min},(D+r)/(W+r)).}
#' With no effective observations, a free penalized parameter takes its constrained
#' prior mode; other unidentified parameters retain their previous values.
#' [fixed()] leaves held values unchanged. No Jacobian is added when evaluating
#' this prior through the stored scale or variance: MAP is defined in the named
#' rate, precision, or shape parameterization.
#' @name MviLaplace
#' @aliases Rcpp_MviLaplace-class
#' @seealso \link{RcppEM-extraDistr}, [fit_em()], [fixed()]
#' @export
mvi_laplace <- function(min_scale = 1e-8, rate_penalty = 0) {
  methods::new(MviLaplace, min_scale, rate_penalty)
}

#' Independent-feature half normal components
#'
#' @param min_scale Positive lower bound on scale.
#' @section Density and weighted updates:
#' \eqn{f(x;s)=2\phi(x/s)/s} for \eqn{x\ge0}. The scale-dependent
#' objective is \eqn{-\log s-\langle X^2\rangle/(2s^2)}, giving
#' \eqn{s^{\mathrm{new}}=\max(s_{\min},\sqrt{\langle X^2\rangle})}.
#' Location is zero. Parameter key: \code{scale}.
#' @inheritSection RcppEM-distributions Data and initialization
#' @inherit MviPoisson return
#' @param prec_penalty Nonnegative Gamma prior strength \eqn{r}; zero disables the prior.
#'   Positive \eqn{r} uses shape \eqn{r+1} and rate \eqn{r}, with mode one in
#'   the parameter specified below. See [RcppEM-penalties].
#' @section Conjugate Gamma penalty:
#' Let \eqn{q_i=w_i r_{ik}} and \eqn{W=\sum_i q_i}. The sampling density is
#' unchanged. The unpenalized update formulas above apply when \eqn{r=0};
#' for \eqn{r>0}, add
#' \eqn{P(\theta)=r(\log\theta-\theta)} once per component-feature.
#' The prior acts on precision \eqn{\theta=1/s^2}.
#' With \eqn{D=\sum_i q_i x_i^2}, the conditional kernel is
#' \eqn{(W/2+r)\log\theta-(D/2+r)\theta}, giving
#' \deqn{s^{\mathrm{new}}=\max(s_{\min},\sqrt{(D+2r)/(W+2r)}).}
#' With no effective observations, a free penalized parameter takes its constrained
#' prior mode; other unidentified parameters retain their previous values.
#' [fixed()] leaves held values unchanged. No Jacobian is added when evaluating
#' this prior through the stored scale or variance: MAP is defined in the named
#' rate, precision, or shape parameterization.
#' @name MviHalfNormal
#' @aliases Rcpp_MviHalfNormal-class
#' @seealso \link{RcppEM-extraDistr}, [fit_em()], [fixed()]
#' @export
mvi_half_normal <- function(min_scale = 1e-8, prec_penalty = 0) {
  methods::new(MviHalfNormal, min_scale, prec_penalty)
}

#' Independent-feature half t components
#'
#' @param df Fixed positive degrees of freedom, scalar or one per feature.
#' @param min_scale Positive lower bound on scale.
#' @section Density and weighted updates:
#' \eqn{f(x;s,\nu)=2t_\nu(x/s)/s} for \eqn{x\ge0}, with fixed
#' positive df. The latent Gamma precision has conditional mean
#' \eqn{u_i=(\nu+1)/[\nu+(x_i/s^{\mathrm{old}})^2]}.
#' One augmented EM update gives
#' \eqn{s^{\mathrm{new}}=\max(s_{\min},\sqrt{\langle u_i X^2\rangle})}.
#' Location is zero and df is configuration, not an estimated parameter.
#' Parameter key: \code{scale}.
#' @inheritSection RcppEM-distributions Data and initialization
#' @inherit MviPoisson return
#' @name MviHalfT
#' @aliases Rcpp_MviHalfT-class
#' @seealso \link{RcppEM-extraDistr}, [fit_em()], [fixed()]
#' @export
mvi_half_t <- function(df = 4, min_scale = 1e-8) {
  methods::new(MviHalfT, as.numeric(df), min_scale)
}

#' Independent-feature half cauchy components
#'
#' @param min_scale Positive lower bound on scale.
#' @section Density and weighted updates:
#' \eqn{f(x;s)=2/\{\pi s[1+(x/s)^2]\}} for \eqn{x\ge0}.
#' This is \link{MviHalfT} with \code{df = 1} and uses its augmented scale update.
#' Location is zero. Parameter key: \code{scale}.
#' @inheritSection RcppEM-distributions Data and initialization
#' @inherit MviPoisson return
#' @name MviHalfCauchy
#' @aliases Rcpp_MviHalfCauchy-class
#' @seealso \link{RcppEM-extraDistr}, [fit_em()], [fixed()]
#' @export
mvi_half_cauchy <- function(min_scale = 1e-8) {
  methods::new(MviHalfCauchy, min_scale)
}

#' Independent-feature rayleigh components
#'
#' @param min_scale Positive lower bound on scale.
#' @section Density and weighted updates:
#' \eqn{f(x;s)=x\exp[-x^2/(2s^2)]/s^2} for \eqn{x>0}.
#' The scale score is \eqn{-2/s+\langle X^2\rangle/s^3}, giving
#' \eqn{s^{\mathrm{new}}=\max(s_{\min},\sqrt{\langle X^2\rangle/2})}.
#' Zero has zero density and is outside the fitted support.
#' Parameter key: \code{scale}.
#' @inheritSection RcppEM-distributions Data and initialization
#' @inherit MviPoisson return
#' @param prec_penalty Nonnegative Gamma prior strength \eqn{r}; zero disables the prior.
#'   Positive \eqn{r} uses shape \eqn{r+1} and rate \eqn{r}, with mode one in
#'   the parameter specified below. See [RcppEM-penalties].
#' @section Conjugate Gamma penalty:
#' Let \eqn{q_i=w_i r_{ik}} and \eqn{W=\sum_i q_i}. The sampling density is
#' unchanged. The unpenalized update formulas above apply when \eqn{r=0};
#' for \eqn{r>0}, add
#' \eqn{P(\theta)=r(\log\theta-\theta)} once per component-feature.
#' The prior acts on precision \eqn{\theta=1/s^2}.
#' With \eqn{D=\sum_i q_i x_i^2}, the conditional kernel is
#' \eqn{(W+r)\log\theta-(D/2+r)\theta}, giving
#' \deqn{s^{\mathrm{new}}=\max(s_{\min},\sqrt{(D/2+r)/(W+r)}).}
#' With no effective observations, a free penalized parameter takes its constrained
#' prior mode; other unidentified parameters retain their previous values.
#' [fixed()] leaves held values unchanged. No Jacobian is added when evaluating
#' this prior through the stored scale or variance: MAP is defined in the named
#' rate, precision, or shape parameterization.
#' @name MviRayleigh
#' @aliases Rcpp_MviRayleigh-class
#' @seealso \link{RcppEM-extraDistr}, [fit_em()], [fixed()]
#' @export
mvi_rayleigh <- function(min_scale = 1e-8, prec_penalty = 0) {
  methods::new(MviRayleigh, min_scale, prec_penalty)
}

#' Independent-feature wald components
#'
#' @param max_shape Upper bound on shape; must lie between 1 and 1e10.
#' @param min_mean Positive lower bound on the Wald mean.
#' @section Density and weighted updates:
#' For mean m and shape a,
#' \deqn{f(x;m,a)=\sqrt{a/(2\pi x^3)}
#' \exp[-a(x-m)^2/(2m^2x)],\quad x>0.}
#' The scores give \eqn{m^{\mathrm{new}}=\max(m_{\min},\langle X\rangle)} and
#' \eqn{a^{\mathrm{new}}=\min(a_{\max},1/\langle(X-m^{\mathrm{new}})^2/[(m^{\mathrm{new}})^2X]\rangle)}.
#' Zero residual variance selects the shape cap. Fixed blocks are retained;
#' the shape statistic is computed around the fixed mean when present.
#' Parameter keys: \code{mean}, \code{shape}.
#' @inheritSection RcppEM-distributions Data and initialization
#' @inherit MviPoisson return
#' @param shape_penalty Nonnegative Gamma prior strength \eqn{r}; zero disables the prior.
#'   Positive \eqn{r} uses shape \eqn{r+1} and rate \eqn{r}, with mode one in
#'   the parameter specified below. See [RcppEM-penalties].
#' @section Conjugate Gamma penalty:
#' Let \eqn{q_i=w_i r_{ik}} and \eqn{W=\sum_i q_i}. The sampling density is
#' unchanged. The unpenalized update formulas above apply when \eqn{r=0};
#' for \eqn{r>0}, add
#' \eqn{P(\theta)=r(\log\theta-\theta)} once per component-feature.
#' The prior acts on \code{shape} \eqn{\lambda} conditional on mean \eqn{\mu}.
#' First update mean to its constrained weighted average, or retain its fixed value.
#' Put \eqn{D=\sum_i q_i(x_i-\mu^{\mathrm{new}})^2/[(\mu^{\mathrm{new}})^2x_i]}.
#' The conditional kernel is
#' \eqn{(W/2+r)\log\lambda-(D/2+r)\lambda}, hence
#' \deqn{\lambda^{\mathrm{new}}=\min(\lambda_{\max},(W/2+r)/(D/2+r)).}
#' With no effective observations, a free penalized parameter takes its constrained
#' prior mode; other unidentified parameters retain their previous values.
#' [fixed()] leaves held values unchanged. No Jacobian is added when evaluating
#' this prior through the stored scale or variance: MAP is defined in the named
#' rate, precision, or shape parameterization.
#' @name MviWald
#' @aliases Rcpp_MviWald-class
#' @seealso \link{RcppEM-extraDistr}, [fit_em()], [fixed()]
#' @export
mvi_wald <- function(max_shape = 1e6, min_mean = 1e-8, shape_penalty = 0) {
  methods::new(MviWald, max_shape, min_mean, shape_penalty)
}

#' Independent-feature pareto components
#'
#' @param max_shape Upper bound on shape; must lie between 1 and 1e10.
#' @section Density and weighted updates:
#' \eqn{f(x;a,s)=a s^a x^{-a-1}} for \eqn{x\ge s>0}.
#' The weighted support constraint and increasing scale objective give
#' \eqn{s^{\mathrm{new}}=\min_{i:q_i>0}x_i}. The shape score gives
#' \eqn{a^{\mathrm{new}}=\min(a_{\max},1/\langle\log(X/s^{\mathrm{new}})\rangle)}.
#' Constant data select the shape cap. A fixed scale filters initialization
#' support and must not exceed any positive-responsibility observation.
#' Parameter keys: \code{shape}, \code{scale}.
#' @inheritSection RcppEM-distributions Data and initialization
#' @inherit MviPoisson return
#' @param shape_penalty Nonnegative Gamma prior strength \eqn{r}; zero disables the prior.
#'   Positive \eqn{r} uses shape \eqn{r+1} and rate \eqn{r}, with mode one in
#'   the parameter specified below. See [RcppEM-penalties].
#' @section Conjugate Gamma penalty:
#' Let \eqn{q_i=w_i r_{ik}} and \eqn{W=\sum_i q_i}. The sampling density is
#' unchanged. The unpenalized update formulas above apply when \eqn{r=0};
#' for \eqn{r>0}, add
#' \eqn{P(\theta)=r(\log\theta-\theta)} once per component-feature.
#' The prior acts on shape \eqn{a}. First update free scale to the smallest
#' positive-weight observation, or retain its fixed value. With
#' \eqn{D=\sum_i q_i\log(x_i/s^{\mathrm{new}})}, the conditional kernel is
#' \eqn{(W+r)\log a-(D+r)a}, giving
#' \deqn{a^{\mathrm{new}}=\min(a_{\max},(W+r)/(D+r)).}
#' With no effective observations, a free penalized parameter takes its constrained
#' prior mode; other unidentified parameters retain their previous values.
#' [fixed()] leaves held values unchanged. No Jacobian is added when evaluating
#' this prior through the stored scale or variance: MAP is defined in the named
#' rate, precision, or shape parameterization.
#' @name MviPareto
#' @aliases Rcpp_MviPareto-class
#' @seealso \link{RcppEM-extraDistr}, [fit_em()], [fixed()]
#' @export
mvi_pareto <- function(max_shape = 1e6, shape_penalty = 0) {
  methods::new(MviPareto, max_shape, shape_penalty)
}

#' Independent-feature power components
#'
#' @param max_shape Upper bound on shape; must lie between 1 and 1e10.
#' @section Density and weighted updates:
#' \eqn{f(x;a,s)=a x^{a-1}/s^a} on \eqn{0<x\le s}.
#' 'extraDistr' names its scale alpha and its shape beta; 'RcppEM' uses
#' the explicit names scale and shape. The density at \eqn{x=s} (\code{scale}) is defined
#' by its continuous limit, \eqn{a/s}, whereas 'extraDistr' returns zero
#' at that single endpoint. This preserves normalization and permits the
#' endpoint MLE. Maximizing over the support endpoint gives
#' \eqn{s^{\mathrm{new}}=\max_{i:q_i>0}x_i}; then
#' \eqn{a^{\mathrm{new}}=\min(a_{\max},1/\langle\log(s^{\mathrm{new}}/X)\rangle)}.
#' Constant data select the shape cap. Fixed-scale initialization excludes
#' observations above that scale. Parameter keys: \code{shape}, \code{scale}.
#' @inheritSection RcppEM-distributions Data and initialization
#' @inherit MviPoisson return
#' @param shape_penalty Nonnegative Gamma prior strength \eqn{r}; zero disables the prior.
#'   Positive \eqn{r} uses shape \eqn{r+1} and rate \eqn{r}, with mode one in
#'   the parameter specified below. See [RcppEM-penalties].
#' @section Conjugate Gamma penalty:
#' Let \eqn{q_i=w_i r_{ik}} and \eqn{W=\sum_i q_i}. The sampling density is
#' unchanged. The unpenalized update formulas above apply when \eqn{r=0};
#' for \eqn{r>0}, add
#' \eqn{P(\theta)=r(\log\theta-\theta)} once per component-feature.
#' The prior acts on shape \eqn{a}. First update free scale to the largest
#' positive-weight observation, or retain its fixed value. With
#' \eqn{D=\sum_i q_i\log(s^{\mathrm{new}}/x_i)}, the conditional kernel is
#' \eqn{(W+r)\log a-(D+r)a}, giving
#' \deqn{a^{\mathrm{new}}=\min(a_{\max},(W+r)/(D+r)).}
#' With no effective observations, a free penalized parameter takes its constrained
#' prior mode; other unidentified parameters retain their previous values.
#' [fixed()] leaves held values unchanged. No Jacobian is added when evaluating
#' this prior through the stored scale or variance: MAP is defined in the named
#' rate, precision, or shape parameterization.
#' @name MviPower
#' @aliases Rcpp_MviPower-class
#' @seealso \link{RcppEM-extraDistr}, [fit_em()], [fixed()]
#' @export
mvi_power <- function(max_shape = 1e6, shape_penalty = 0) {
  methods::new(MviPower, max_shape, shape_penalty)
}

#' Independent-feature gumbel components
#'
#' @param min_scale Positive lower bound on scale.
#' @section Density and weighted updates:
#' For maxima, \eqn{f(x;m,s)=\exp[-z-\exp(-z)]/s},
#' where \eqn{z=(x-m)/s}. Conditional on scale,
#' \eqn{m_*(s)=-s\log\langle\exp(-X/s)\rangle}.
#' Let E and V be the mean and variance under weights proportional to
#' \eqn{q_i\exp(-x_i/s)}, and set \eqn{D=(\langle X\rangle-E)/s}.
#' In log-scale v, the profile score and curvature are
#' \eqn{g=-1+D}, \eqn{h=-D-V/s^2}. Take one safeguarded Newton
#' step in v, then recompute location at the new scale.
#' With fixed location, use \eqn{g=-1+\langle z(1-e^{-z})\rangle} and
#' \eqn{h=\langle-z+z(1-z)e^{-z}\rangle} instead.
#' Exponential sums are centered before evaluation.
#' Parameter keys: \code{location}, \code{scale}.
#' @inheritSection RcppEM-distributions Data and initialization
#' @inherit MviPoisson return
#' @name MviGumbel
#' @aliases Rcpp_MviGumbel-class
#' @seealso \link{RcppEM-extraDistr}, [fit_em()], [fixed()]
#' @export
mvi_gumbel <- function(min_scale = 1e-8) {
  methods::new(MviGumbel, min_scale)
}

#' Independent-feature kumaraswamy components
#'
#' @param max_shape Upper bound on shape; must lie between 1 and 1e10.
#' @section Density and weighted updates:
#' \eqn{f(x;a,b)=abx^{a-1}(1-x^a)^{b-1}} on \eqn{0<x<1}.
#' With \eqn{L=\langle\log X\rangle}, the objective is
#' \eqn{\log a+\log b+(a-1)L+(b-1)\langle\log(1-X^a)\rangle}.
#' At the old a and b, the a score and curvature are
#' \deqn{g=1/a+L-(b-1)\langle X^a\log X/(1-X^a)\rangle,}
#' \deqn{h=-1/a^2-(b-1)\langle X^a(\log X)^2/(1-X^a)^2\rangle.}
#' Take one safeguarded a step, then conditionally set
#' \eqn{b^{\mathrm{new}}=-1/\langle\log(1-X^{a^{\mathrm{new}}})\rangle}.
#' Both shapes are constrained to between 1e-8 and max_shape. Fixed blocks skip their
#' updates. Parameter keys: \code{shape1}, \code{shape2}.
#' @inheritSection RcppEM-distributions Data and initialization
#' @inherit MviPoisson return
#' @param shape2_penalty Nonnegative Gamma prior strength \eqn{r}; zero disables the prior.
#'   Positive \eqn{r} uses shape \eqn{r+1} and rate \eqn{r}, with mode one in
#'   the parameter specified below. See [RcppEM-penalties].
#' @section Conjugate Gamma penalty:
#' Let \eqn{q_i=w_i r_{ik}} and \eqn{W=\sum_i q_i}. The sampling density is
#' unchanged. The unpenalized update formulas above apply when \eqn{r=0};
#' for \eqn{r>0}, add
#' \eqn{P(\theta)=r(\log\theta-\theta)} once per component-feature.
#' The prior acts only on \code{shape2}, denoted \eqn{b}, conditionally on
#' \code{shape1}, denoted \eqn{a}. Its log prior is constant during the shape1
#' step, so take the same safeguarded shape1 update using OLD shape2. Then put
#' \eqn{D=-\sum_i q_i\log(1-x_i^{a^{\mathrm{new}}})}.
#' The conditional shape2 kernel is \eqn{(W+r)\log b-(D+r)b}, giving
#' \deqn{b^{\mathrm{new}}=\min(b_{\max},\max(10^{-8},(W+r)/(D+r))).}
#' Fixed shape1 is used directly; fixed shape2 skips its update.
#' With no effective observations, a free penalized parameter takes its constrained
#' prior mode; other unidentified parameters retain their previous values.
#' [fixed()] leaves held values unchanged. No Jacobian is added when evaluating
#' this prior through the stored scale or variance: MAP is defined in the named
#' rate, precision, or shape parameterization.
#' @name MviKumaraswamy
#' @aliases Rcpp_MviKumaraswamy-class
#' @seealso \link{RcppEM-extraDistr}, [fit_em()], [fixed()]
#' @export
mvi_kumaraswamy <- function(max_shape = 1e6, shape2_penalty = 0) {
  methods::new(MviKumaraswamy, max_shape, shape2_penalty)
}

#' Independent-feature inverse gamma components
#'
#' @param max_shape Upper bound on shape; must lie between 1 and 1e10.
#' @param min_scale Positive lower bound on scale.
#' @section Density and weighted updates:
#' Here scale b matches the 'extraDistr' R argument beta (the reciprocal-Gamma rate).
#' Its native C++ callable instead takes \eqn{1/b}, which the adapter supplies:
#'
#' \deqn{f(x;a,b)=b^a x^{-a-1}\exp(-b/x)/\Gamma(a),\quad x>0.}
#' Put \eqn{M=\langle1/X\rangle}, \eqn{L=\langle\log X\rangle}.
#' The conditional scale is \eqn{b_*(a)=\max(b_{\min},a/M)}.
#' The profile score is \eqn{g=\log b_*(a)-\psi(a)-L}.
#' Curvature is \eqn{1/a-\psi_1(a)} when the scale floor is inactive,
#' and \eqn{-\psi_1(a)} otherwise. Take one safeguarded shape step,
#' then recompute scale. With fixed scale use it in the score and use
#' curvature \eqn{-\psi_1(a)}. Shape is in between 1e-8 and max_shape.
#' Parameter keys: \code{shape}, \code{scale}.
#' @inheritSection RcppEM-distributions Data and initialization
#' @inherit MviPoisson return
#' @param scale_penalty Nonnegative Gamma prior strength \eqn{r}; zero disables the prior.
#'   Positive \eqn{r} uses shape \eqn{r+1} and rate \eqn{r}, with mode one in
#'   the parameter specified below. See [RcppEM-penalties].
#' @section Conjugate Gamma penalty:
#' Let \eqn{q_i=w_i r_{ik}} and \eqn{W=\sum_i q_i}. The sampling density is
#' unchanged. The unpenalized update formulas above apply when \eqn{r=0};
#' for \eqn{r>0}, add
#' \eqn{P(\theta)=r(\log\theta-\theta)} once per component-feature.
#' The prior acts on the stored inverse-gamma \code{scale} \eqn{b}, which appears
#' as a rate for \eqn{1/X}. Put \eqn{m=\langle1/X\rangle},
#' \eqn{l=\langle\log X\rangle} and \eqn{t=r/W}. The penalized normalized objective is
#' \deqn{F(a,b)=a\log b-\log\Gamma(a)-(a+1)l-bm+t(\log b-b).}
#' The conditional scale maximizer is
#' \deqn{b_*(a)=\max(b_{\min},(a+t)/(m+t)).}
#' For free scale above its floor the profile derivatives are
#' \deqn{g=\log b_*(a)-\psi(a)-l,\qquad h=1/(a+t)-\psi_1(a).}
#' With fixed scale or an active floor, \eqn{h=-\psi_1(a)} instead.
#' Take one safeguarded Newton shape step against \eqn{F}, then use the NEW
#' shape in the free scale update. Fixed shape skips the Newton step.
#' With no effective observations, a free penalized parameter takes its constrained
#' prior mode; other unidentified parameters retain their previous values.
#' [fixed()] leaves held values unchanged. No Jacobian is added when evaluating
#' this prior through the stored scale or variance: MAP is defined in the named
#' rate, precision, or shape parameterization.
#' @name MviInverseGamma
#' @aliases Rcpp_MviInverseGamma-class
#' @seealso \link{RcppEM-extraDistr}, [fit_em()], [fixed()]
#' @export
mvi_inverse_gamma <- function(max_shape = 1e6, min_scale = 1e-8, scale_penalty = 0) {
  methods::new(MviInverseGamma, max_shape, min_scale, scale_penalty)
}

#' Independent-feature inverse chisquared components
#'
#' @param max_df Upper bound on df; must lie between 1 and 1e10.
#' @section Density and weighted updates:
#' This is the unscaled inverse chi-squared law: \eqn{1/X\sim\chi^2_\nu}.
#' Its density is inverse-gamma with shape \eqn{\nu/2} and scale \eqn{1/2},
#' matching \code{extraDistr::dinvchisq(x, df)} with tau omitted.
#' Put \eqn{Y=-\langle\log X\rangle-\log2}. The df score and curvature are
#' \eqn{g=[Y-\psi(\nu/2)]/2}, \eqn{h=-\psi_1(\nu/2)/4}.
#' Take one safeguarded Newton step in df, constrained to between 1e-8 and max_df.
#' Parameter key: \code{df}. Scaled inverse chi-squared models can instead
#' use \link{MviInverseGamma} with appropriately fixed shape.
#' @inheritSection RcppEM-distributions Data and initialization
#' @inherit MviPoisson return
#' @name MviInverseChiSquared
#' @aliases Rcpp_MviInverseChiSquared-class
#' @seealso \link{RcppEM-extraDistr}, [fit_em()], [fixed()]
#' @export
mvi_inverse_chisquared <- function(max_df = 1e6) {
  methods::new(MviInverseChiSquared, max_df)
}

#' Independent-feature frechet components
#'
#' @param max_shape Upper bound on shape; must lie between 1 and 1e10.
#' @param min_scale Positive lower bound on scale.
#' @section Density and weighted updates:
#' Location is fixed at zero. For shape a and scale s,
#' \eqn{f(x;a,s)=(a/s)(x/s)^{-a-1}\exp[-(x/s)^{-a}]}, \eqn{x>0}.
#' Put \eqn{Y=-\log X}, \eqn{M=\langle e^{aY}\rangle} and
#' \eqn{b=\log s_*(a)=\max(\log s_{\min},-\log(M)/a)}.
#' Let u and V be the mean and variance of Y under weights proportional to
#' \eqn{q_i e^{aY_i}}, and \eqn{\rho=M e^{ab}}. The profile score is
#' \eqn{g=1/a+b-\langle\log X\rangle-\rho(b+u)}.
#' Curvature is \eqn{-1/a^2-V} off the scale floor, and
#' \eqn{-1/a^2-\rho[V+(b+u)^2]} on it or when scale is fixed.
#' Take one safeguarded shape step and recompute scale. Shape is in
#' between 1e-8 and max_shape. Parameter keys: \code{shape}, \code{scale}.
#' @inheritSection RcppEM-distributions Data and initialization
#' @inherit MviPoisson return
#' @name MviFrechet
#' @aliases Rcpp_MviFrechet-class
#' @seealso \link{RcppEM-extraDistr}, [fit_em()], [fixed()]
#' @export
mvi_frechet <- function(max_shape = 1e6, min_scale = 1e-8) {
  methods::new(MviFrechet, max_shape, min_scale)
}

#' Independent-feature beta prime components
#'
#' @param max_conc Upper bound on the sum of beta-prime shapes.
#' @section Density and weighted updates:
#' Scale is fixed at one:
#' \eqn{f(x;a,b)=x^{a-1}(1+x)^{-a-b}/B(a,b)}, \eqn{x>0}.
#' The transformation \eqn{Y=X/(1+X)} gives a \eqn{\mathrm{Beta}(a,b)} variate.
#' Reuse the joint Beta Newton update with sufficient statistics
#' \eqn{L_1=-\langle\log(1+1/X)\rangle},
#' \eqn{L_2=-\langle\log(1+X)\rangle}.
#' Compute these logs directly to avoid rounding Y to one.
#' The Jacobian is parameter-independent. Partial fixing uses the same
#' conditional shape update as [MviBeta]; the sum of shapes is capped.
#' Parameter keys: \code{shape1}, \code{shape2}.
#' @inheritSection RcppEM-distributions Data and initialization
#' @inherit MviPoisson return
#' @name MviBetaPrime
#' @aliases Rcpp_MviBetaPrime-class
#' @seealso \link{RcppEM-extraDistr}, [fit_em()], [fixed()]
#' @export
mvi_beta_prime <- function(max_conc = 1e6) {
  methods::new(MviBetaPrime, max_conc)
}
