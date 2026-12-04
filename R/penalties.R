#' Conjugate-prior penalties in mixture components
#'
#' Optional Beta, Gamma and Dirichlet priors change the fitted objective.
#' They are separate from numerical bounds and from latent distributions in
#' compound sampling models. Every penalty strength defaults to zero.
#'
#' @section Beta penalties:
#' Set \code{prob_penalty} to \eqn{r\ge0}. Bernoulli, binomial, geometric and
#' negative binomial use the \eqn{\mathrm{Beta}(r+1,r+1)} prior on success
#' probability \eqn{p}. Omitting parameter-independent constants gives
#' \deqn{P(p)=r[\log p+\log(1-p)].}
#' If the conditional weighted log likelihood has the form
#' \deqn{Q(p)=A\log p+B\log(1-p)+C,}
#' where \eqn{A,B\ge0} and \eqn{C} does not depend on \eqn{p}, adding the
#' prior and differentiating gives
#' \deqn{\frac{\partial(Q+P)}{\partial p}
#' =\frac{A+r}{p}-\frac{B+r}{1-p}.}
#' Setting this derivative to zero yields the conditional MAP update
#' \deqn{p^{\mathrm{new}}=\frac{A+r}{A+B+2r}.}
#' For one component and feature, write \eqn{q_i=w_i r_{ik}} and
#' \eqn{W=\sum_i q_i}. Binomial has \eqn{A=\sum_i q_i x_i} and
#' \eqn{B=\sum_i q_i(N_i-x_i)}; Bernoulli sets \eqn{N_i=1}.
#' Geometric has \eqn{A=W} and \eqn{B=\sum_i q_i x_i}.
#' Negative binomial with current size \eqn{s} has \eqn{A=sW} and
#' \eqn{B=\sum_i q_i x_i}. Its Beta conjugacy is conditional on size;
#' estimating size may still require a safeguarded Newton step.
#' Positive \eqn{r} gives an interior probability and, when \eqn{A=B=0},
#' selects the prior mode \eqn{p=1/2}.
#'
#' @section Dirichlet penalties:
#' Multinomial uses \code{prob_penalty} \eqn{r\ge0} to select the symmetric
#' \eqn{\mathrm{Dirichlet}(r+1,\ldots,r+1)} prior on \eqn{m} category
#' probabilities, with \eqn{\sum_{c=1}^{m}p_c=1}. Omitting constants gives
#' \deqn{P(p)=r\sum_{c=1}^{m}\log p_c.}
#' If the conditional weighted log likelihood has the form
#' \deqn{Q(p)=\sum_{c=1}^{m}A_c\log p_c+C,\qquad A_c\ge0,}
#' where \eqn{C} does not depend on \eqn{p}, enforce the sum-to-one constraint
#' with a Lagrange multiplier \eqn{\lambda}:
#' \deqn{\mathcal{L}(p,\lambda)=Q(p)+P(p)
#' +\lambda\left(1-\sum_{c=1}^{m}p_c\right).}
#' Differentiating with respect to each \eqn{p_c} and setting the result to
#' zero gives
#' \deqn{\frac{\partial\mathcal{L}}{\partial p_c}
#' =\frac{A_c+r}{p_c}-\lambda=0.}
#' Summing \eqn{p_c=(A_c+r)/\lambda} over categories determines
#' \eqn{\lambda=\sum_{d=1}^{m}A_d+mr}, hence the conditional MAP update is
#' \deqn{p_c^{\mathrm{new}}=\frac{A_c+r}{\sum_{d=1}^{m}A_d+mr}.}
#' For multinomial observations, \eqn{A_c=\sum_i q_i x_{ic}}.
#' Positive \eqn{r} gives strictly positive category probabilities and,
#' when every \eqn{A_c=0}, selects the uniform prior mode \eqn{p_c=1/m}.
#' With \eqn{m=2}, \eqn{p_1=p}, \eqn{p_2=1-p}, \eqn{A_1=A} and
#' \eqn{A_2=B}, this is exactly the Beta update above.
#' Dirichlet is the multivariate extension of Beta on a probability simplex.
#' It regularizes multinomial probabilities, not Dirichlet concentrations.
#' Both Beta and Dirichlet probability updates are obtained directly without
#' a Newton step. For \eqn{r=0}, the formulas give the unpenalized estimates,
#' including boundary probabilities; if the denominator is zero, the
#' probability is unidentified and the implementation retains its current value.
#'
#' @section Gamma penalties:
#' For a named positive parameter \eqn{\theta}, positive strength \eqn{r}
#' selects \eqn{\theta\sim\mathrm{Gamma}(r+1,\mathrm{rate}=r)}, with mode one.
#' Omitting parameter-independent constants gives
#' \deqn{P(\theta)=r(\log\theta-\theta).}
#' If the conditional weighted likelihood has kernel
#' \eqn{Q(\theta)=A\log\theta-B\theta+C}, adding the prior and differentiating gives
#' \deqn{\frac{\partial(Q+P)}{\partial\theta}=(A+r)/\theta-(B+r),\qquad
#' \theta^{\mathrm{new}}=(A+r)/(B+r).}
#' Apply configured bounds after this conditional maximization. Shape \eqn{r+1}
#' and rate \eqn{r} are linked deliberately: only the strength is configurable.
#' The mode one uses the units of the named parameter; rescaling observations
#' can therefore change the substantive prior. Zero disables the complete
#' term, rather than specifying the improper Gamma distribution with rate zero.
#'
#' The argument name identifies the parameter receiving the Gamma prior;
#' all of the following use the same prior family and strength convention.
#' Supported parameterizations are:
#' \describe{
#' \item{\code{rate_penalty}}{Poisson \eqn{\lambda}; inverse scale in exponential,
#' Gamma (conditional on shape), and Laplace.}
#' \item{\code{prec_penalty}}{Inverse feature variance in independent Gaussian;
#' inverse log variance in lognormal; inverse squared scale in half-normal and Rayleigh.}
#' \item{\code{shape_penalty}}{Wald shape, and Pareto/Power shape conditional on scale.}
#' \item{\code{scale_penalty}}{Inverse-gamma scale conditional on shape.}
#' \item{\code{shape2_penalty}}{Kumaraswamy shape2 conditional on shape1.}
#' }
#' The per-family topics derive the resulting updates and any remaining
#' one-step Newton equations. Priors are defined in the named parameterization;
#' evaluating a rate prior through stored scale does not add a Jacobian.
#' This is MAP in the named rate, not the mode of a transformed scale density.
#'
#' @section Scope:
#' Beta, Dirichlet, beta-binomial and Dirichlet-multinomial concentration
#' parameters have no built-in penalty; negative-binomial size has none either.
#' A Beta/Dirichlet latent probability in a compound model is part of the
#' sampling distribution, not a conjugate hyperprior on its concentration.
#' Configured concentration caps remain constraints on those estimates.
#' This implementation covers the direct parameters and shape-independent
#' inverse-scale/precision transformations above. Shape-dependent rate
#' transformations for Weibull/Frechet and priors introduced only through
#' additional latent-variable augmentation are not provided. Full Gaussian
#' precision matrices would require a Wishart prior, outside this policy.
#'
#' @section Objective, weights, and fixed parameters:
#' For \eqn{q_i=w_i r_{ik}}, maximize
#' \deqn{Q_{\mathrm{pen}}(\theta)=\sum_i q_i\log f(x_i;\theta)+P(\theta).}
#' Add each prior once per component-feature, not once per observation.
#' Normalizing the likelihood by \eqn{W=\sum_i q_i} also divides the prior by
#' \eqn{W}. Scaling all sample weights changes the prior's relative strength.
#' The returned \code{objective} is observed log likelihood plus component
#' and hook penalties, without parameter-independent prior constants.
#' \code{log_likelihood} and the E-step still use the sampling densities.
#' For an empty component, free penalized parameters take their constrained
#' prior modes; retain other unidentified parameters. [fixed()] holds entire
#' parameter blocks and leaves their prior contributions constant in the objective.
#' A fixed zero Poisson rate or a fixed boundary probability is incompatible
#' with a positive corresponding prior strength.
#' Gamma penalties tend to minus infinity at zero and infinity. They do not
#' impose a fixed distance from either limit, and floating-point arithmetic
#' and model constraints still apply. They do not guarantee that every other
#' unpenalized parameter of a mixture stays away from degeneracy.
#'
#' @references R Core Team. The Gamma Distribution.
#' \url{https://stat.ethz.ch/R-manual/R-devel/library/stats/html/GammaDist.html}
#' @seealso [MviPoisson], [MviGamma], [MviGaussian], [MviBinomial],
#'   [MviMultinomial], [MviNegativeBinomial], [fixed()]
#' @name RcppEM-penalties
NULL
