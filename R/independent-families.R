#' Available component families and numerical conventions
#'
#' All Mvi classes multiply feature densities conditional on a mixture component.
#' MvGaussian instead estimates a full covariance. See [fit_em()] for the common
#' weighted EM derivation. In the formulas below, suppress component and feature
#' indices, write \eqn{q_i=w_i r_{ik}}, \eqn{W=\sum_iq_i}, and
#' \eqn{\langle g(X)\rangle=\sum_iq_i g(x_i)/W}. Empty components retain
#' unpenalized parameters; enabled priors may update free parameters without
#' effective observations. See [RcppEM-penalties].
#'
#' @section Families:
#' Matrix data: [MviBinomial], [MvGaussian], [MviGaussian], [MviPoisson],
#' [MviExponential], [MviGeometric], [MviNegativeBinomial], [MviLogNormal],
#' [MviUniform], [MviBeta], [MviGamma], [MviChiSquared], [MviWeibull],
#' [MviStudentT], [MviCauchy], [MviLogistic], and [MviBetaBinomial].
#' Additional continuous families are listed in \link{RcppEM-extraDistr}.
#' Three-dimensional data: [MviDirichlet], [MviMultinomial], and
#' [MviDirichletMultinomial].
#' [MviBernoulli] models binary data; [MviBinomial] requires explicit N.
#' Categorical is MviMultinomial with a total of one.
#'
#' @section Explicit updates and numerical estimation:
#' A formula with the new parameter on the left and only old parameters,
#' sufficient statistics and available special functions on the right is an
#' explicit update. Beta, Dirichlet and Gamma shape estimation use Newton
#' updates of this form with R's digamma/trigamma functions. Each outer EM iteration takes one accepted step,
#' with damping as needed; this differs from obtaining the
#' final MLE in one evaluation. The iteration index denotes the outer EM iteration that determines q.
#'
#' When a bracketed root is needed, the public native C++ functions
#' \code{RcppEM::uniroot()} and \code{RcppEM::uniroot_result()} use R's copied
#' zeroin numerical body and a C++ port of stats::uniroot control flow. They
#' call only C++ functions. UnirootOptions exposes interval extension,
#' supplied endpoint values, convergence checking, tolerance, maximum
#' iterations and trace. Public defaults match R (tolerance \eqn{\epsilon^{1/4}}, where
#' \eqn{\epsilon} is machine precision; \code{max_iterations = 1000},
#' \code{extend_int = "no"}, and \code{check_convergence = false}).
#' Current supplied families do not require this solver for parameter updates.
#' It is available for downstream extensions. See [RcppEM-uniroot].
#'
#' Shape/size upper bounds and scale/variance lower bounds are fixed constraints
#' on estimation, including supplied initial parameters. They prevent infinite
#' concentration or collapsed components; changing a bound changes the model.
#' Estimated Gamma/Weibull shapes and negative-binomial sizes have lower bound
#' 1e-8. Their upper bounds, Dirichlet/Beta total-concentration bounds, and the
#' chi-squared df bound must lie between 1 and 1e10. Fixed shapes/sizes need only be
#' finite and positive. Numeric solutions are approximate; the returned objective
#' history and objective_decreases report the actual fitting behavior.
#' Student t/Cauchy use an additional latent-scale EM step; logistic uses
#' sequential Newton steps. These increase the component objective without
#' requiring its joint maximizer in each outer iteration.
#'
#' @section Data and initialization:
#' Matrices have observations in rows and features in columns. Cube arrays
#' have observations first, coordinates/categories second, and features last.
#' New scalar-family parameter vectors are stored as features-by-1 matrices.
#' Gamma, Weibull, chi-squared and lognormal use strictly positive observations;
#' Beta uses the open unit interval. Observations outside a scalar family's
#' support have zero density and can be handled by another compatible component.
#' No observations are clipped. Dirichlet requires interior simplex observations.
#' Mixing continuous densities and discrete masses in one model is rejected.
#'
#' Successful clustering supplies weighted soft assignments to each family's
#' update. For these new families, a failed clustering attempt triggers the main
#' fit warning and a family update using locally perturbed positive sample
#' weights and the data. Scalar families exclude unsupported observations from
#' initialization. Without supported positive-weight observations, unpenalized
#' initialization retains baseline values; enabled priors may determine free
#' parameters instead. The component classes
#' and their virtual methods remain extensible through the installed headers.
#'
#' @section Scope of the R math-library audit:
#' Central F with unknown degrees of freedom, noncentral beta/chi-squared/F/t,
#' hypergeometric population parameters, and Wilcoxon/signed-rank distribution
#' indices are not implemented: their estimation does not have the scalar
#' update structure used here and needs dedicated constrained or discrete
#' optimization. Studentized-range/Tukey has no scalar PDF in the R math API.
#' R exposes multinomial sampling but no scalar dmultinom C API; its mass is
#' evaluated by a conditional-binomial factorization. Dirichlet is an additional
#' family, evaluated using log gamma functions.
#'
#' @section Dependence and covariance:
#' Independence here is within a component; mixing components can induce
#' marginal dependence. Multinomial, Dirichlet and Dirichlet-multinomial have dependent coordinates
#' inside each feature and independent features. Their covariance is structured,
#' not an arbitrary full matrix. A full-covariance lognormal can be built by a
#' multivariate normal on log observations; a multivariate t uses a scatter
#' matrix (finite covariance only when \eqn{\nu>2}). Cauchy has no finite covariance.
#' Correlated Poisson, negative-binomial, gamma, exponential, beta, Weibull,
#' logistic and uniform models require a specified joint construction, such as
#' shared latent variables or a copula. They are not obtained just by adding a
#' covariance parameter to these independent-feature classes.
#'
#' @references
#' \url{https://stat.ethz.ch/R-manual/R-devel/library/stats/html/uniroot.html}
#'
#' \url{https://stat.ethz.ch/R-manual/R-devel/library/stats/html/Distributions.html}
#' @name RcppEM-distributions
NULL

#' Independent-feature Poisson components
#'
#' @section PMF and update:
#' \deqn{f(x;\lambda)=e^{-\lambda}\lambda^x/x!,\quad x=0,1,\ldots.}
#' The feature objective is \eqn{Q/W=\langle X\rangle\log\lambda-\lambda+C}.
#' Its derivative is \eqn{\langle X\rangle/\lambda-1}, giving
#' \deqn{\lambda^{\mathrm{new}}=\langle X\rangle.}
#' The boundary value zero is allowed. The parameter key is \code{lambda}.
#' @inheritSection RcppEM-distributions Data and initialization
#' @return A reusable concrete Rcpp module component with a pointer() method.
#' @param rate_penalty Nonnegative Gamma prior strength \eqn{r}; zero disables the prior.
#'   Positive \eqn{r} uses shape \eqn{r+1} and rate \eqn{r}, with mode one in
#'   the parameter specified below. See [RcppEM-penalties].
#' @section Conjugate Gamma penalty:
#' Let \eqn{q_i=w_i r_{ik}} and \eqn{W=\sum_i q_i}. The sampling density is
#' unchanged. The unpenalized update formulas above apply when \eqn{r=0};
#' for \eqn{r>0}, add
#' \eqn{P(\theta)=r(\log\theta-\theta)} once per component-feature.
#' For \eqn{S=\sum_i q_i x_i} and \eqn{W=\sum_i q_i},
#' \eqn{Q+P=(S+r)\log\lambda-(W+r)\lambda+C}.
#' Setting its derivative to zero gives
#' \deqn{\lambda^{\mathrm{new}}=(S+r)/(W+r).}
#' The prior acts on \code{lambda}; even all-zero counts give a positive estimate
#' when \eqn{r>0}.
#' With no effective observations, a free penalized parameter takes its constrained
#' prior mode; other unidentified parameters retain their previous values.
#' [fixed()] leaves held values unchanged. No Jacobian is added when evaluating
#' this prior through the stored scale or variance: MAP is defined in the named
#' rate, precision, or shape parameterization.
#' @name MviPoisson
#' @aliases Rcpp_MviPoisson-class
#' @seealso [fit_em()], [RcppEM-distributions]
#' @export
mvi_poisson <- function(rate_penalty = 0) {
  methods::new(MviPoisson, rate_penalty)
}

#' Independent-feature exponential components
#'
#' @param min_scale Positive lower bound on the scale.
#' @section PDF and update:
#' The scale parameterization, used by \code{R::dexp}, is
#' \deqn{f(x;s)=s^{-1}\exp(-x/s),\quad x\ge0.}
#' \eqn{Q/W=-\log s-\langle X\rangle/s}; its derivative
#' \eqn{-1/s+\langle X\rangle/s^2} gives
#' \deqn{s^{\mathrm{new}}=\max(s_{\min},\langle X\rangle),\qquad rate^{\mathrm{new}}=1/s^{\mathrm{new}}.}
#' The stored parameter is \code{scale}, not rate.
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
#' The prior acts on rate \eqn{\theta=1/s}, with stored \code{scale} \eqn{s}.
#' For \eqn{S=\sum_i q_i x_i}, \eqn{Q+P=(W+r)\log\theta-(S+r)\theta+C}, hence
#' \deqn{\theta^{\mathrm{new}}=(W+r)/(S+r),\qquad
#' s^{\mathrm{new}}=\max(s_{\min},(S+r)/(W+r)).}
#' With no effective observations, a free penalized parameter takes its constrained
#' prior mode; other unidentified parameters retain their previous values.
#' [fixed()] leaves held values unchanged. No Jacobian is added when evaluating
#' this prior through the stored scale or variance: MAP is defined in the named
#' rate, precision, or shape parameterization.
#' @name MviExponential
#' @aliases Rcpp_MviExponential-class
#' @seealso [fit_em()], [MviGamma]
#' @export
mvi_exponential <- function(min_scale = 1e-8, rate_penalty = 0) {
  methods::new(MviExponential, min_scale, rate_penalty)
}

#' Independent-feature geometric components
#'
#' Counts are failures before the first success, matching R's dgeom.
#' @param prob_penalty Nonnegative symmetric \eqn{\mathrm{Beta}(c+1,c+1)} coefficient \eqn{c}
#'   on success probability. Zero retains maximum likelihood.
#' @section Probability penalty:
#' Write \eqn{W=\sum_i q_i}, \eqn{S=\sum_i q_i x_i}, and let \eqn{c} be \code{prob_penalty}. Adding
#' \eqn{c[\log p+\log(1-p)]} gives
#' \deqn{p^{\mathrm{new}}=\frac{W+c}{W+S+2c},\qquad
#' \mu^{\mathrm{new}}=\frac{S+c}{W+c}.}
#' Positive \eqn{c} keeps \eqn{p} interior, including all-zero observations; \eqn{W=0} gives
#' the prior mode \eqn{p=1/2}. Fixed mean remains unchanged.
#' See [RcppEM-penalties] for objective and weight conventions.
#' @section PMF and update:
#' \deqn{f(x;p)=p(1-p)^x,\quad x=0,1,\ldots.}
#' \eqn{Q/W=\log p+\langle X\rangle\log(1-p)}; setting
#' \eqn{1/p-\langle X\rangle/(1-p)=0} gives
#' \deqn{\mu^{\mathrm{new}}=\langle X\rangle,\qquad p^{\mathrm{new}}=1/(1+\mu^{\mathrm{new}}).}
#' MviGeometric inherits MviNegativeBinomial with fixed \code{size = 1}.
#' Stored parameter keys are \code{mean} and \code{size} (equal to one).
#' @inheritSection RcppEM-distributions Data and initialization
#' @inherit MviPoisson return
#' @name MviGeometric
#' @aliases Rcpp_MviGeometric-class
#' @seealso [MviNegativeBinomial], [fit_em()]
#' @export
mvi_geometric <- function(prob_penalty = 0) methods::new(MviGeometric, prob_penalty)

#' Independent-feature negative-binomial components
#'
#' @param size NULL to estimate size, or a positive fixed scalar/feature vector.
#' @param max_size Upper bound on estimated size; ignored for fixed size.
#' @param prob_penalty Nonnegative \eqn{\mathrm{Beta}(c+1,c+1)} log-prior coefficient \eqn{c}
#'   on success probability \eqn{p=r/(r+\mu)}, where \eqn{r} is \code{size} and \eqn{\mu} is \code{mean}. Zero disables this term.
#' @section Penalties and conditional updates:
#' Let \eqn{c} denote \code{prob_penalty}. Add
#' \deqn{P(\mu,r)=c[\log p+\log(1-p)],\quad p=r/(r+\mu).}
#' This is the log prior defined in \eqn{(p,r)} coordinates, evaluated through
#' the stored \code{mean} and \code{size} parameters; no change-of-variable Jacobian is added.
#' With \eqn{W=\sum_i q_i} and \eqn{S=\sum_i q_i x_i}, the conditional mean update is
#' \deqn{\mu^{\mathrm{new}}=\frac{r^{\mathrm{old}}(S+c)}{Wr^{\mathrm{old}}+c}.}
#' With fixed size this is equivalently
#' \eqn{p^{\mathrm{new}}=(Wr+c)/(Wr+S+2c)}. If mean is fixed, skip its update.
#' For the subsequent size step, let the unpenalized conditional score and
#' curvature at the NEW/fixed mean be
#' \deqn{g_0=\langle\psi(X+r)-\psi(r)\rangle-\log(1+\mu/r)
#'             +(\mu-\langle X\rangle)/(r+\mu),}
#' \deqn{h_0=\langle\psi_1(X+r)-\psi_1(r)\rangle+
#' \mu/[r(r+\mu)]-(\mu-\langle X\rangle)/(r+\mu)^2.}
#' Add the penalty derivatives to the unnormalized objective derivatives:
#' \deqn{g= Wg_0+c[1/r-2/(r+\mu)],}
#' \deqn{h= Wh_0+c[-1/r^2+2/(r+\mu)^2].}
#' Apply one safeguarded size step \eqn{r^{\mathrm{new}}=r^{\mathrm{old}}-g/h}. A fixed size is not updated.
#' Positive \eqn{c} requires positive mean; fixing \eqn{\mu=0} is incompatible with it.
#' With \eqn{W=0}, free mean takes the value of size (so \eqn{p=1/2}) and
#' unidentified size is retained. With fixed mean, take a conditional size step.
#' There is no prior on size. See [RcppEM-penalties].
#' @section PMF:
#' With mean \eqn{\mu\ge0} and size \eqn{r>0},
#' \deqn{f(x;\mu,r)=\frac{\Gamma(x+r)}{\Gamma(r)\Gamma(x+1)}
#'       \left(\frac{r}{r+\mu}\right)^r
#'       \left(\frac{\mu}{r+\mu}\right)^x.}
#' The variance is \eqn{\mu+\mu^2/r}, and success probability
#' \eqn{p=r/(r+\mu)}. Scalar evaluation uses \code{R::dnbinom_mu}.
#' @section Sequential parameter updates:
#' The following formulas have \code{prob_penalty = 0}.
#' The mean score is \eqn{r(\langle X\rangle-\mu)/[\mu(r+\mu)]}, so first
#' \deqn{\mu^{(t+1)}=\langle X\rangle.}
#' With this NEW mean and OLD size, compute
#' \deqn{g^{(t)}=\langle\psi(X+r^{(t)})-\psi(r^{(t)})\rangle
#'               -\log(1+\mu^{(t+1)}/r^{(t)}),}
#' \deqn{h^{(t)}=\langle\psi_1(X+r^{(t)})-\psi_1(r^{(t)})\rangle
#' +\frac{\mu^{(t+1)}}{r^{(t)}(r^{(t)}+\mu^{(t+1)})}.}
#' For negative curvature, take one explicit step
#' \deqn{r^{(t+1)}=r^{(t)}-\eta\,g^{(t)}/h^{(t)}.}
#' If curvature is nonnegative, propose an ascent step of length
#' \eqn{\max(1,|r^{(t)}|)} in the score direction instead. Bound the proposal
#' between \eqn{10^{-8}} and \code{max_size} and halve its displacement until \eqn{Q} does not decrease.
#' This is one generalized EM step, with no inner root or convergence loop.
#' For counts up to 128, reciprocal sums evaluate the exact digamma/trigamma
#' differences with less cancellation. Fixed size needs only the mean update.
#' If all weighted counts are zero, \eqn{\mu=0} and size is unidentified, so retain
#' its previous value. A Poisson-like optimum may reach \code{max_size}.
#' Parameter keys: \code{mean}, \code{size}.

#' @inheritSection RcppEM-distributions Data and initialization
#' @inherit MviPoisson return
#' @name MviNegativeBinomial
#' @aliases Rcpp_MviNegativeBinomial-class
#' @seealso [MviGeometric], [MviPoisson], [RcppEM-distributions]
#' @export
mvi_negative_binomial <- function(size = NULL, max_size = 1e6, prob_penalty = 0) {
  methods::new(MviNegativeBinomial, as.numeric(size), max_size, prob_penalty)
}

#' Independent-feature lognormal components
#'
#' @param min_variance Positive lower bound on the variance of log observations.
#' @section PDF and update:
#' \deqn{f(x;\mu,v)=\frac{1}{x\sqrt{2\pi v}}
#' \exp[-(\log x-\mu)^2/(2v)],\quad x>0.}
#' The Jacobian term \eqn{-\log x} is parameter-independent. Differentiating
#' the Gaussian objective for log observations gives
#' \deqn{\mu^{\mathrm{new}}=\langle\log X\rangle,\qquad
#' v^{\mathrm{new}}=\max(v_{\min},\langle(\log X-\mu^{\mathrm{new}})^2\rangle).}
#' Parameter keys are \code{meanlog} and \code{varlog}. Clustering uses log
#' observations for positive cells (zero for unsupported cells).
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
#' The prior acts on log-scale precision \eqn{\theta=1/v}, not on \code{meanlog}.
#' First estimate the weighted mean of log observations, or retain its fixed value.
#' Put \eqn{D=\sum_i q_i(\log x_i-\mu^{\mathrm{new}})^2}. Then
#' \eqn{Q+P=(W/2+r)\log\theta-(D/2+r)\theta+C}, so
#' \deqn{v^{\mathrm{new}}=\max(v_{\min},(D+2r)/(W+2r)).}
#' With no effective observations, a free penalized parameter takes its constrained
#' prior mode; other unidentified parameters retain their previous values.
#' [fixed()] leaves held values unchanged. No Jacobian is added when evaluating
#' this prior through the stored scale or variance: MAP is defined in the named
#' rate, precision, or shape parameterization.
#' @name MviLogNormal
#' @aliases Rcpp_MviLogNormal-class
#' @seealso [MvGaussian], [MviGaussian], [fit_em()]
#' @export
mvi_lognormal <- function(min_variance = 1e-6, prec_penalty = 0) {
  methods::new(MviLogNormal, min_variance, prec_penalty)
}

#' Independent-feature uniform components
#'
#' @param min_width Positive lower bound on interval width.
#' @section PDF and update:
#' \deqn{f(x;a,b)=(b-a)^{-1}1_{\{a\le x\le b\}}.}
#' Finite Q requires the interval to contain every positive-responsibility
#' observation; on that feasible set \eqn{Q=-W\log(b-a)} decreases with width.
#' Let \eqn{l=\min_{i:q_i>0}x_i}, \eqn{u=\max_{i:q_i>0}x_i}. One maximizer is
#' \deqn{d^{\mathrm{new}}=\max(d_{\min},u-l),\quad
#' a^{\mathrm{new}}=(l+u)/2-d^{\mathrm{new}}/2,\quad b^{\mathrm{new}}=a^{\mathrm{new}}+d^{\mathrm{new}}.}
#' Parameter keys are \code{lower} and \code{upper}. Softened initialization
#' gives every component the full data range; use hard clustering
#' (\code{smoothing = 0}) or supplied intervals to explore distinct uniform components.
#' @inheritSection RcppEM-distributions Data and initialization
#' @inherit MviPoisson return
#' @name MviUniform
#' @aliases Rcpp_MviUniform-class
#' @seealso [ArmadilloKMeans], [fit_em()]
#' @export
mvi_uniform <- function(min_width = 1e-6) methods::new(MviUniform, min_width)

#' Independent-feature beta components
#'
#' @param max_conc Upper bound on \eqn{a+b} (\code{shape1 + shape2}) for each feature.
#' @section PDF and explicit parameter updates:
#' \deqn{f(x;a,b)=x^{a-1}(1-x)^{b-1}/B(a,b),\quad 0<x<1.}
#' \eqn{B(a,b)=\Gamma(a)\Gamma(b)/\Gamma(a+b)}. Let
#' \eqn{l_1=\langle\log X\rangle}, \eqn{l_2=\langle\log(1-X)\rangle}.
#' The objective is
#' \eqn{Q/W=(a-1)l_1+(b-1)l_2-\log B(a,b)}. At OLD parameters its gradient is
#' \deqn{g^{(t)}=\begin{pmatrix}
#' l_1-\psi(a^{(t)})+\psi(a^{(t)}+b^{(t)})\\
#' l_2-\psi(b^{(t)})+\psi(a^{(t)}+b^{(t)})
#' \end{pmatrix},}
#' with \eqn{H_{11}=\psi_1(a+b)-\psi_1(a)},
#' \eqn{H_{22}=\psi_1(a+b)-\psi_1(b)}, and
#' \eqn{H_{12}=H_{21}=\psi_1(a+b)}, all at the old iterate.
#' The explicit update is
#' \deqn{\begin{pmatrix}a^{(t+1)}\\b^{(t+1)}\end{pmatrix}
#' =\begin{pmatrix}a^{(t)}\\b^{(t)}\end{pmatrix}
#' -\eta[H^{(t)}]^{-1}g^{(t)}.}
#' The implementation uses the two-coordinate version of the diagonal-plus-
#' rank-one formula in [MviDirichlet]. That help topic derives the correction
#' at the concentration cap and the damping rule. Every right-hand-side
#' special function is evaluated using R's digamma/trigamma at OLD parameters.
#' Each step is explicit; convergence to the estimate remains iterative.
#' Parameter keys are \code{shape1} and \code{shape2}.

#' @inheritSection RcppEM-distributions Data and initialization
#' @inherit MviPoisson return
#' @name MviBeta
#' @aliases Rcpp_MviBeta-class
#' @seealso [MviDirichlet], [RcppEM-distributions]
#' @export
mvi_beta <- function(max_conc = 1e6) {
  methods::new(MviBeta, max_conc)
}
