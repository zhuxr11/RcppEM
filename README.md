
<!-- README.md is generated from README.Rmd. Please edit that file -->

# RcppEM

<!-- badges: start -->

[![Lifecycle:
experimental](https://img.shields.io/badge/lifecycle-experimental-orange.svg)](https://lifecycle.r-lib.org/articles/stages.html#experimental)
[![CRAN
status](https://www.r-pkg.org/badges/version/RcppEM)](https://CRAN.R-project.org/package=RcppEM)
[![R-CMD-check](https://github.com/zhuxr11/RcppEM/actions/workflows/R-CMD-check.yaml/badge.svg)](https://github.com/zhuxr11/RcppEM/actions/workflows/R-CMD-check.yaml)
[![Download
stats](https://cranlogs.r-pkg.org/badges/grand-total/RcppEM)](https://CRAN.R-project.org/package=RcppEM)
[![Codecov test
coverage](https://codecov.io/gh/zhuxr11/RcppEM/graph/badge.svg)](https://app.codecov.io/gh/zhuxr11/RcppEM)
<!-- badges: end -->

**Package**: *RcppEM* 0.1.0<br /> **Author**: Xiurui Zhu<br />
**Modified**: 2026-12-06 09:27:04<br /> **Compiled**: 2026-12-06
09:27:56

‘RcppEM’ estimates finite mixture models with weighted
expectation-maximization, implemented in C++ with ‘Rcpp’ and
‘RcppArmadillo’.

It provides:

- Independent-feature Bernoulli, binomial, Poisson, geometric,
  negative-binomial and beta-binomial count components; multinomial and
  Dirichlet-multinomial category-count components.
- Gaussian components with full or diagonal covariance, plus
  independent-feature lognormal, uniform, beta, gamma, exponential,
  chi-squared, Weibull, Student t, Cauchy, logistic and Dirichlet
  components.
- Additional independent-feature Laplace, half-normal, half-t,
  half-Cauchy, Rayleigh, Wald, Pareto, power, Gumbel, Kumaraswamy,
  inverse-gamma, inverse-chi-squared, Frechet and beta-prime components.
- Reusable R component objects with per-component hyperparameters.
- A single-model function, `fit_em()`, and a C++ loop over independent
  models, `fit_em_vec()`.
- Optional clustering initialization, double sample weights, and four
  C++ hooks that modify designated arguments in place.
- Public templated C++ interfaces and virtual component methods for
  extension.

## Build and install

From the project root, use the project’s ‘renv’ environment:

``` r
renv::restore()
renv::install(c("testthat", "roxygen2", "usethis", "pkgbuild",
                "pkgload", "knitr", "rmarkdown"))
Rcpp::compileAttributes()
roxygen2::roxygenise()
renv::install(".", rebuild = TRUE)
```

The minimum supported R version is 4.0.0. Building from source requires
a C++17 compiler and the R development toolchain (Rtools40 for R 4.0/4.1
on Windows, or the matching Rtools release for newer R versions). The
lockfile records runtime dependencies under the project’s explicit
snapshot policy. Development and suggested packages are installed
separately and are not version-pinned by this lockfile. Older R versions
may need compatible releases of development tools. ‘testthat’ is a
suggested dependency with minimum version 3.0.0. Use `renv::status()` to
check the dependencies tracked by the lockfile.

## Component families

Each scalar family assumes independent features within a component. Data
matrices use observation rows and feature columns. A numeric or integer
vector is treated as multiple observations of one feature (a one-column
matrix). Automatic shape conversions emit an R message with the
resulting dimensions; use `suppressMessages()` around a fit to silence
these messages.

| Class | R constructor | Estimated parameters | Update |
|----|----|----|----|
| `MviBinomial` | `mvi_binomial()` | probability | Closed form; explicit `N` required |
| `MvGaussian` / `MviGaussian` | `mv_gaussian()` / `mvi_gaussian()` | mean, full / diagonal covariance | Closed form with eigenvalue constraint |
| `MviPoisson` | `mvi_poisson()` | lambda | Closed form |
| `MviExponential` | `mvi_exponential()` | scale | Closed form |
| `MviGeometric` | `mvi_geometric()` | mean | Closed form, fixed `size = 1` |
| `MviNegativeBinomial` | `mvi_negative_binomial()` | mean, size | Closed mean; one size step unless fixed |
| `MviLogNormal` | `mvi_lognormal()` | meanlog, varlog | Closed form |
| `MviUniform` | `mvi_uniform()` | lower, upper | Weighted-support extrema |
| `MviBeta` | `mvi_beta()` | shape1, shape2 | One joint Newton step |
| `MviGamma` | `mvi_gamma()` | shape, scale | Closed scale; one shape step unless fixed |
| `MviChiSquared` | `mvi_chisquared()` | df | One Newton step |
| `MviWeibull` | `mvi_weibull()` | shape, scale | Closed scale; one shape step unless fixed |
| `MviStudentT` / `MviCauchy` | `mvi_student_t()` / `mvi_cauchy()` | location, scale | Augmented EM; fixed df |
| `MviLogistic` | `mvi_logistic()` | location, scale | Sequential Newton steps |
| `MviDirichlet` | `mvi_dirichlet()` | concentration | One joint Newton step; cube data |
| `MviMultinomial` | `mvi_multinomial()` | probability | Closed form; optional Dirichlet prior; cube data |
| `MviBetaBinomial` | `mvi_beta_binomial()` | shape1, shape2 | Sequential Newton steps; explicit `N` required |
| `MviDirichletMultinomial` | `mvi_dirichlet_multinomial()` | concentration | Sequential coordinate steps; cube data |
| `MviLaplace` | `mvi_laplace()` | location, scale | Weighted median and closed scale |
| `MviHalfNormal` | `mvi_half_normal()` | scale | Closed form; zero location |
| `MviHalfT` / `MviHalfCauchy` | `mvi_half_t()` / `mvi_half_cauchy()` | scale | Augmented EM; fixed df and zero location |
| `MviRayleigh` | `mvi_rayleigh()` | scale | Closed form |
| `MviWald` | `mvi_wald()` | mean, shape | Closed form with bounds |
| `MviPareto` / `MviPower` | `mvi_pareto()` / `mvi_power()` | shape, scale | Weighted-support endpoint and closed shape |
| `MviGumbel` | `mvi_gumbel()` | location, scale | Closed location; one scale step |
| `MviKumaraswamy` | `mvi_kumaraswamy()` | shape1, shape2 | One shape1 step; closed shape2 |
| `MviInverseGamma` | `mvi_inverse_gamma()` | shape, scale | Closed scale; one shape step |
| `MviInverseChiSquared` | `mvi_inverse_chisquared()` | df | One Newton step; unscaled |
| `MviFrechet` | `mvi_frechet()` | shape, scale | Closed scale; one shape step; zero location |
| `MviBetaPrime` | `mvi_beta_prime()` | shape1, shape2 | One joint Newton step; unit scale |

Parameter updates use direct formulas, weighted-support extrema,
augmented EM, or safeguarded Newton steps. Sequential blocks use newly
updated values; beta and Dirichlet concentrations are updated jointly.
There is no inner parameter-convergence loop. ‘RcppEM’ is licensed under
GPL-3; the license text is installed with the package. Scale floors and
shape/concentration caps are fixed model constraints, and their values
matter. See the `RcppEM-distributions` help topic and individual class
help for PDFs, score derivations, update equations, constraints and the
audit of unimplemented R math-library families. Mathematical notation is
kept in R help so this README remains readable without equation
rendering.

## Additional distributions from ‘extraDistr’

The ‘extraDistr’ C++ interface supplies vectorized density functions.
‘RcppEM’ batches these calls by feature and implements the weighted
parameter updates in C++. Runtime and build dependencies include
‘extraDistr’ 1.10.0.5 or newer.

| Class | R constructor | Estimated parameters | Update |
|----|----|----|----|
| `MviBernoulli` | `mvi_bernoulli()` | probability | Closed form; optional beta prior |
| `MviLaplace` | `mvi_laplace()` | location, scale | Weighted median and closed scale |
| `MviHalfNormal` | `mvi_half_normal()` | scale | Closed form; zero location |
| `MviHalfT` / `MviHalfCauchy` | `mvi_half_t()` / `mvi_half_cauchy()` | scale | Augmented EM; fixed df and zero location |
| `MviRayleigh` | `mvi_rayleigh()` | scale | Closed form |
| `MviWald` | `mvi_wald()` | mean, shape | Closed form with bounds |
| `MviPareto` / `MviPower` | `mvi_pareto()` / `mvi_power()` | shape, scale | Weighted-support endpoint and closed shape |
| `MviGumbel` | `mvi_gumbel()` | location, scale | Closed location; one scale step |
| `MviKumaraswamy` | `mvi_kumaraswamy()` | shape1, shape2 | One shape1 step; closed shape2 |
| `MviInverseGamma` | `mvi_inverse_gamma()` | shape, scale | Closed scale; one shape step |
| `MviInverseChiSquared` | `mvi_inverse_chisquared()` | df | One Newton step; unscaled |
| `MviFrechet` | `mvi_frechet()` | shape, scale | Closed scale; one shape step; zero location |
| `MviBetaPrime` | `mvi_beta_prime()` | shape1, shape2 | One joint Newton step; unit scale |

These components support sample weights, mixed continuous families,
`fit_em_vec()`, and `fixed()` for whole parameter blocks. Half-family
locations are zero; inverse chi-squared uses the unscaled inverse law.
See `help("RcppEM-extraDistr")` for definitions, restrictions and
derivations.

## ‘Rcpp’ module registration

For maintainers extending the R interface, `src/modules.cpp` invokes the
registration functions below. Each file registers the listed ‘Rcpp’
Module classes:

| Source file | Registered classes |
|----|----|
| `src/module_count.cpp` | `MviBernoulli`, `MviBinomial`, `MviPoisson`, `MviGeometric`, `MviNegativeBinomial`, `MviBetaBinomial` |
| `src/module_simplex.cpp` | `MviDirichlet`, `MviMultinomial`, `MviDirichletMultinomial` |
| `src/module_gaussian.cpp` | `MvGaussian`, `MviGaussian`, `MviLogNormal` |
| `src/module_location_scale.cpp` | `MviStudentT`, `MviCauchy`, `MviLogistic`, `MviLaplace`, `MviGumbel` |
| `src/module_gamma.cpp` | `MviExponential`, `MviGamma`, `MviChiSquared`, `MviInverseGamma`, `MviInverseChiSquared` |
| `src/module_positive.cpp` | `MviWeibull`, `MviRayleigh`, `MviWald`, `MviPareto`, `MviFrechet`, `MviBetaPrime` |
| `src/module_bounded.cpp` | `MviUniform`, `MviBeta`, `MviKumaraswamy`, `MviPower` |
| `src/module_half.cpp` | `MviHalfNormal`, `MviHalfT`, `MviHalfCauchy` |
| `src/module_clustering.cpp` | `ClusterRKMeans`, `ArmadilloKMeans` |

## Package usage

``` r
library(RcppEM)
```

### Fitting a mixture model

The following examples use Bernoulli and binomial components; see the
component family tables above for the other available distributions.
Rows are observations; columns are features. For binomial components,
`N` can be a scalar shared by all cells, a vector with one count per
feature shared across observations, or a matrix of the same size as `X`.
Binomial components require `N` explicitly. For binary data, use
`mvi_bernoulli()` without `N`:

``` r
binary_fit <- fit_em(c(0, 1, 1, 0), mvi_bernoulli(prob_penalty = 0.5))
#> Converting data vector to a 4 x 1 matrix (observations x features).
binary_fit$parameters
#> [[1]]
#> [[1]]$probability
#>      [,1]
#> [1,]  0.5
```

``` r
X <- matrix(c(0, 1, 2, 8, 9, 10), ncol = 1)
N <- matrix(10L, nrow(X), ncol(X))
dist <- mvi_binomial(prob_penalty = 0.5)

fit <- fit_em(X, dist, K = 2, N = N,
              weights = c(1, 1, 2, 1, 1, 2))
fit$alpha
#> [1] 0.5 0.5
fit$parameters
#> [[1]]
#> [[1]]$probability
#>        [,1]
#> [1,] 0.1341
#> 
#> 
#> [[2]]
#> [[2]]$probability
#>        [,1]
#> [1,] 0.9146
fit$responsibilities
#>           [,1]      [,2]
#> [1,] 1.000e+00 8.677e-11
#> [2,] 1.000e+00 6.001e-09
#> [3,] 1.000e+00 4.150e-07
#> [4,] 2.203e-05 1.000e+00
#> [5,] 3.186e-07 1.000e+00
#> [6,] 4.607e-09 1.000e+00
binomial_fit <- fit
```

Both Bernoulli and binomial use `prob_penalty` for a symmetric beta
prior coefficient. Zero requests maximum likelihood. A value of 0.5
corresponds to a Beta(1.5, 1.5) prior.

Concrete classes can also be constructed directly through ‘Rcpp’
Modules:

``` r
dist <- methods::new(MviBinomial, 0.5)
dist$prob_penalty
#> [1] 0.5
```

### More distribution families

For example, gamma and negative binomial components can estimate or fix
their shape or size per feature:

``` r
gamma_fit <- fit_em(c(0.2, 0.4, 1, 3, 5), mvi_gamma())
#> Converting data vector to a 5 x 1 matrix (observations x features).
gamma_fit$parameters[[1]]$shape
#>        [,1]
#> [1,] 0.9437
gamma_fit$parameters[[1]]$scale
#>       [,1]
#> [1,] 2.034

fixed_gamma <- mvi_gamma(shape = c(2, 3))  # fixed shapes for two features
fixed_nb <- mvi_negative_binomial(size = 4) # fixed size shared across features
beta_component <- methods::new(MviBeta, 1000) # direct module construction
```

### Covariance and mixed component families

Gaussian components illustrate full and diagonal covariance, as well as
how a list can specify the individual components of one model.

``` r
X <- rbind(c(-3, -2), c(-2, -3), c(2, 3), c(3, 2))

# One object specifies the family of all K components.
fit <- fit_em(X, mv_gaussian(min_eigenvalue = 0.01), K = 2)

# Independent features use a diagonal Gaussian covariance.
independent <- fit_em(X, mvi_gaussian(0.01), K = 2)

# A list specifies individual components within ONE model.
components <- list(mv_gaussian(0.01), mvi_gaussian(0.1))
fit <- fit_em(X, components)
fit$parameters[[1]]$mean
#>      [,1]
#> [1,] -0.5
#> [2,]  0.5
fit$parameters[[1]]$covariance
#>       [,1]  [,2]
#> [1,] 6.255 6.245
#> [2,] 6.245 6.255
```

The covariance constraint clips eigenvalues to the specified minimum. It
is explicitly part of the model’s optimization constraints. Setting the
bound to zero requests unconstrained estimation, which may fail for
singular covariance estimates.

The C++ interface permits different component families in the same model
when they use the same observation space and probability measure. The R
interface also accepts lists of compatible component objects. For
example, a Gaussian and an exponential can describe two groups of
positive observations:

``` r
positive <- matrix(c(0.1, 0.3, 0.7, 1.2, 4.7, 5, 5.2, 5.5), ncol = 1)
mixed <- fit_em(positive, list(mvi_exponential(), mv_gaussian(0.01)))
mixed$component_names
#> [1] "MviExponential" "MvGaussian"
setNames(drop(mixed$alpha), mixed$component_names)
#> MviExponential     MvGaussian 
#>         0.5002         0.4998
lapply(mixed$parameters, names)
#> [[1]]
#> [1] "scale"
#> 
#> [[2]]
#> [1] "covariance" "mean"
```

A user-defined continuous component can likewise be mixed with a
Gaussian. Directly combining a binomial PMF with a Gaussian PDF is
rejected because their probability measures differ.

### Independent models from lists

The outer list represents independent models. Each entry in
`distributions` can itself be a component list for one model.

``` r
binary <- c(0, 0, 1, 1)
continuous <- c(-3, -2, 2, 3)

fits <- fit_em_vec(
  data = list(binary = binary, continuous = continuous),
  distributions = list(
    mvi_bernoulli(0.5),
    list(mv_gaussian(0.01), mv_gaussian(0.1))
  ),
  K = c(2, 2),
  weights = list(NULL, c(1, 2, 1, 2)),
  control = list(list(seed = 10), list(seed = 20))
)
#> Converting data vector to a 4 x 1 matrix (observations x features).
#> Converting data vector to a 4 x 1 matrix (observations x features).
lapply(fits, function(model) setNames(drop(model$alpha), model$component_names))
#> $binary
#> MviBernoulli MviBernoulli 
#>          0.5          0.5 
#> 
#> $continuous
#> MvGaussian MvGaussian 
#>        0.5        0.5
```

Iteration over models occurs serially in C++. Output preserves input
order and names. `NULL` weights mean all ones for that model. Errors
identify the failing model index.

### Simplex and category-count arrays

Dirichlet, multinomial and Dirichlet-multinomial data have three
dimensions: **observation × coordinate/category × feature**. The
corresponding C++ input types are `arma::Cube<double>` and, for counts,
`arma::Cube<std::int64_t>`. Parameters are
coordinate/category-by-feature matrices. A two-dimensional matrix or
array is treated as observations by coordinates/categories for one
feature: a singleton third dimension is added. Existing
three-dimensional arrays keep their feature dimension.

``` r
simplex <- array(c(0.2, 0.3, 0.7, 0.7, 0.6, 0.2, 0.1, 0.1, 0.1),
                 dim = c(3, 3, 1))
fit_em(simplex, mvi_dirichlet())$parameters[[1]]$concentration
#>      [,1]
#> [1,] 3.32
#> [2,] 4.06
#> [3,] 1.27

# A matrix denotes multiple observations of ONE simplex-valued feature.
simplex_matrix <- simplex[, , 1]
fit_em(simplex_matrix, mvi_dirichlet())$parameters[[1]]$concentration
#> Converting 2D data to a 3 x 3 x 1 array (observations x coordinates/categories x features).
#>      [,1]
#> [1,] 3.32
#> [2,] 4.06
#> [3,] 1.27

counts <- array(c(3, 1, 2, 4, 1, 0), dim = c(2, 3, 1))
fit_em(counts, mvi_multinomial())$parameters[[1]]$probability
#>         [,1]
#> [1,] 0.36364
#> [2,] 0.54545
#> [3,] 0.09091
fit_em(counts[, , 1], mvi_multinomial())$parameters[[1]]$probability
#> Converting 2D data to a 2 x 3 x 1 array (observations x coordinates/categories x features).
#>         [,1]
#> [1,] 0.36364
#> [2,] 0.54545
#> [3,] 0.09091

# Different data ranks and families can coexist across independent fits.
array_fits <- fit_em_vec(
  list(poisson = matrix(c(1, 3, 2), ncol = 1),
       dirichlet = simplex, multinomial = counts),
  list(mvi_poisson(), mvi_dirichlet(), mvi_multinomial())
)
cat(paste(names(array_fits),
          vapply(array_fits, function(model) model$component_names[[1]], character(1)),
          sep = ": "), sep = "\n")
#> poisson: MviPoisson
#> dirichlet: MviDirichlet
#> multinomial: MviMultinomial
```

Coordinates of each Dirichlet feature must be positive and sum to one.
Multinomial totals are inferred separately for each observation and
feature; do not supply `N`. Each feature’s coordinates are dependent by
construction.

Full-covariance Gaussian is implemented. Joint lognormal and Student t
are natural future extensions with covariance/scatter matrices.
Dirichlet and multinomial already have structured singular covariance
within each feature. Cauchy has no finite covariance. Other correlated
families need an explicit joint model (for example, a shared latent
variable or copula); adding an unrestricted covariance matrix to an
independent-feature PDF is insufficient.

### Initialization and diagnostics

By default, Armadillo k-means produces initial assignments on
positive-weight observations. Binomial clustering uses observed
proportions; Gaussian clustering uses the raw values. Clustering is
unweighted, while the parameter estimates derived from assignments use
sample weights. Random initialization and supplied starting values are
also supported.

A configurable class passes its iteration and seeding settings to
Armadillo:

``` r
strategy <- armadillo_kmeans(max_iterations = 50, retries = 3,
                             seed_mode = "keep_existing", smoothing = 0.01)
fit <- fit_em(matrix(c(-3, -2, 2, 3), ncol = 1), mv_gaussian(),
              K = 2, clustering = strategy)
fit$initialization
#> $method
#> [1] "kmeans"
#> 
#> $clustering_attempts
#> [1] 1
#> 
#> $message
#> [1] ""
```

For an automatic count, opt into ‘ClusterR’ k-means and give `K` as the
maximum:

``` r
x_select <- matrix(c(-10, -9.9, -9.8, 0, 0.1, 0.2, 10, 10.1, 10.2), ncol = 1)
selected <- fit_em(x_select, mvi_gaussian(), K = 3,
                   clustering = cluster_r_kmeans("BIC"))
length(selected$alpha)
#> [1] 3
```

‘ClusterR’ scores each feasible count using within-cluster squared error
plus `2 * d * k` (AIC) or `log(n) * d * k` (BIC). These are
scale-dependent k-means scores, not mixture-model likelihood AIC or BIC.
Positive-weight rows are clustered without weighting; their weights are
used by EM. For `K > 1`, ‘ClusterR’ requires at least `K + 2`
positive-weight rows. Count selection accepts one distribution object
and no supplied initial parameters. Counts above the number of distinct
rows or failed candidates are skipped with a warning.

Clustering returns soft counts whose rows sum to one, or an explicit
failure status. The EM function checks that status. On success, it
passes soft counts, data, and sample weights to each distribution’s
initializer. On failure, it warns, starts with equal mixing proportions,
and calls each distribution’s blind initializer with the full data and
weights, without cluster assignments.

Blind binomial initialization draws valid feature probabilities. Blind
Gaussian initialization selects positive-weight observations as means
and uses global weighted full covariance or feature variances, as
appropriate. A positive variance bound handles degenerate covariance
estimates. The result records `blind_fallback` when this path is used.

``` r
initial <- list(
  alpha = c(0.5, 0.5),
  parameters = list(
    list(probability = matrix(0.2, 1, 1)),
    list(probability = matrix(0.8, 1, 1))
  )
)
fit <- fit_em(binary, mvi_bernoulli(), K = 2, initial = initial)
#> Converting data vector to a 4 x 1 matrix (observations x features).
fit$converged
#> [1] TRUE
tail(fit$objective_history)
#> [1] -2.773 -2.773
fit$objective_decreases
#> [1] 0
```

Supplying initial values bypasses clustering. Controls include
`max_iterations`, `tolerance`, `initialization`,
`clustering_iterations`, `initialization_smoothing`, and `seed`. Center
selection and explicit random initialization use a local seed. Armadillo
may use R’s RNG for emergency empty-center recovery; `set.seed()`
controls those additional draws.

Responsibilities in the result are posterior probabilities evaluated at
the returned parameters. The separate `m_step_responsibilities` field
records the last E-step after the adjustment hook. Convergence is an
objective-change criterion, not a guarantee of a global maximum.
Arbitrary hooks can violate ordinary EM monotonicity.

## C++ extension

The public header is `inst/include/RcppEM.h`. Downstream packages use
`LinkingTo: RcppEM, Rcpp, RcppArmadillo` and include `RcppEM.h`. The
original `inst/RcppEM.h` location is also provided as a compatibility
forwarding header. Downstream packages also need these settings in
`src/Makevars` (and `src/Makevars.win` on Windows):

``` make
CXX_STD = CXX17
PKG_LIBS = $(LAPACK_LIBS) $(BLAS_LIBS) $(FLIBS)
```

The `sourceCpp` example below obtains its compiler and library settings
through the ‘RcppArmadillo’ dependency annotation.

The typed core supports `arma::Mat<T>` and `arma::Cube<T>`. Observations
occupy the first axis and features the last; the middle cube axis holds
coordinates within a feature. Dirichlet, multinomial and
Dirichlet-multinomial components use cubes; the other built-in families
use matrices. Signed 64-bit count matrices and cubes are supported from
C++. The R wrappers accept integer/numeric matrices and
three-dimensional arrays, converting them to matching double Armadillo
types.

Component objects carry configuration. The EM engine stores each
component’s fitted parameters separately. The abstract `Component` base
has pure virtual operations, and concrete methods remain overridable.

Distribution classes follow a permanent naming convention: `Mvi<Family>`
for conditionally independent features, and `Mv<Family>` for a joint
multivariate family permitting feature dependence. `MviGaussian` derives
from `MvGaussian` in C++. The virtual `initialize_parameters()` receives
data, sample weights, and the clustering result. Its failure branch
calls `blind_initialize_parameters()`, which also receives the full data
and weights.

Custom hooks extend `RcppEM::Hooks<Array>` and can be passed to either
the typed C++ interface or the R fitting functions. See [Adding
hooks](#adding-hooks) below for a complete example.

This executable C++ chunk fits the same weighted binomial mixture as the
R example above, storing counts in `arma::Mat<std::int64_t>`. The
dependency and C++17 annotations also work when the code is saved to a
file and compiled with `Rcpp::sourceCpp()`. All matrix types are
explicitly qualified.

``` cpp
// [[Rcpp::depends(RcppEM, RcppArmadillo, extraDistr)]]
// [[Rcpp::plugins(cpp17)]]
#include <RcppEM.h>

// [[Rcpp::export]]
Rcpp::List fit_binomial_cpp() {
    using Counts = arma::Mat<std::int64_t>;
    Counts x(6, 1);
    x.col(0) = arma::Col<std::int64_t>{0, 1, 2, 8, 9, 10};
    const Counts trials(1, 1, arma::fill::value(10)); // scalar N
    const RcppEM::Data<Counts> data{x, trials};
    const arma::Col<double> weights{1, 1, 2, 1, 1, 2};
    const auto component =
        std::make_shared<RcppEM::MviBinomial<std::int64_t>>(0.5);
    const RcppEM::Components<Counts> components{component, component};
    const auto fit = RcppEM::fit_em(data, components, weights);
    return Rcpp::List::create(
        Rcpp::Named("alpha") = fit.alpha,
        Rcpp::Named("probability") = Rcpp::List::create(
            RcppEM::matrix_parameter(fit.parameters[0], "probability"),
            RcppEM::matrix_parameter(fit.parameters[1], "probability")));
}
```

The compiled function is immediately available in subsequent R chunks:

``` r
cpp_fit <- fit_binomial_cpp()
cpp_fit
#> $alpha
#>      [,1]
#> [1,]  0.5
#> [2,]  0.5
#> 
#> $probability
#> $probability[[1]]
#>        [,1]
#> [1,] 0.1341
#> 
#> $probability[[2]]
#>        [,1]
#> [1,] 0.9146
isTRUE(all.equal(drop(cpp_fit$alpha), drop(binomial_fit$alpha)))
#> [1] TRUE
isTRUE(all.equal(cpp_fit$probability,
                 lapply(binomial_fit$parameters, function(p) p$probability)))
#> [1] TRUE
```

See the installed extension example for subclassing, hooks and
vectorized fits:

``` r
example_file <- system.file("examples", "extensions.cpp", package = "RcppEM")
standalone <- tempfile(fileext = ".cpp")
file.copy(example_file, standalone)
Rcpp::sourceCpp(standalone)
extension_checks()
```

It demonstrates an inherited Gaussian class, in-place hooks, exact
integer storage, cube-valued observations, and calls to both generated
C++ interfaces. New R-exposed components can provide an owning
`pointer()` method through `component_handle()`; no built-in family
registry needs modification.

## Conjugate-prior penalties

Bernoulli, binomial, geometric and negative binomial use symmetric Beta
priors; multinomial uses a symmetric Dirichlet prior.

| Argument | Families | Penalized parameter |
|----|----|----|
| `prob_penalty` | Bernoulli, binomial, geometric | Success probability |
| `prob_penalty` | Negative binomial | Success probability, conditional on size |
| `prob_penalty` | Multinomial | Category probabilities |

For strength `r` supplied as `prob_penalty`, the Beta prior has both
shapes `r+1`; the Dirichlet prior has concentration `r+1` for each
category. A strength of 0.5 therefore gives shape/concentration 1.5,
while zero disables the penalty. The negative binomial stores mean and
size; its success probability is `size / (size + mean)`.

Gamma penalties use one nonnegative strength `r`: the prior has shape
`1 + r`, rate `r`, and mode 1 in the named parameter. For Poisson, the
update is `lambda = (weighted count sum + r) / (total weight + r)`. Thus
all-zero counts still give a positive rate when `0 < r`. The prior mode
has units, so consider the data’s scale when choosing a strength.

| Argument | Families | Penalized parameter |
|----|----|----|
| `rate_penalty` | Poisson | `lambda` |
| `rate_penalty` | Exponential, Gamma, Laplace | Inverse scale |
| `prec_penalty` | `MviGaussian`, lognormal | Inverse feature variance / log variance |
| `prec_penalty` | Half-normal, Rayleigh | Inverse squared scale |
| `shape_penalty` | Wald, Pareto, Power | Shape |
| `scale_penalty` | Inverse-gamma | Scale |
| `shape2_penalty` | Kumaraswamy | Second shape |

Conjugacy can be conditional on another parameter. Gamma and
inverse-gamma shape estimation still takes one safeguarded Newton step
per EM iteration, followed by the exact conditional update using the
accepted new shape.

Beta, Dirichlet, beta-binomial and Dirichlet-multinomial concentrations
have no built-in penalties; negative-binomial size has none either. A
compound model’s latent Beta/Dirichlet distribution is part of its
sampling model, not a prior on its own concentration parameters.
Existing concentration bounds still apply. Full Gaussian covariance
would need a Wishart prior, which is not included. Shape-dependent rate
transformations for Weibull/Frechet and priors requiring additional
latent-variable augmentation are also outside this implementation.

``` r
regularized_poisson <- fit_em(
  matrix(0, nrow = 3, ncol = 1), mvi_poisson(rate_penalty = 0.5)
)
regularized_poisson$parameters[[1]]$lambda # 0.5 / 3.5
#>        [,1]
#> [1,] 0.1429

regularized_multinomial <- fit_em(
  matrix(c(5, 3, 0, 0, 0, 0), nrow = 2),
  mvi_multinomial(prob_penalty = 0.5)
)
#> Converting 2D data to a 2 x 3 x 1 array (observations x coordinates/categories x features).
regularized_multinomial$parameters[[1]]$probability
#>         [,1]
#> [1,] 0.89474
#> [2,] 0.05263
#> [3,] 0.05263

regularized_gamma <- fit_em(
  matrix(c(0.5, 1, 2, 4), ncol = 1),
  fixed(mvi_gamma(rate_penalty = 0.5), shape = 2)
)
regularized_gamma$parameters[[1]]
#> $scale
#>        [,1]
#> [1,] 0.9412
#> 
#> $shape
#>      [,1]
#> [1,]    2

beta_binomial_fit <- fit_em(
  matrix(c(0, 1, 3, 8, 10), ncol = 1), mvi_beta_binomial(), N = 10
)
beta_binomial_fit$parameters[[1]]
#> $shape1
#>        [,1]
#> [1,] 0.3732
#> 
#> $shape2
#>        [,1]
#> [1,] 0.4347
```

C++ constructors expose the same options, with each new strength last:

``` cpp
RcppEM::MviPoisson<std::int64_t> poisson(0.5);
RcppEM::MviGamma<double> gamma(arma::Col<double>{}, 1e6, 1e-8, 0.5);
RcppEM::MviGaussian<double> gaussian(1e-6, 0.5);
RcppEM::MviMultinomial<std::int64_t> counts(0.5);
RcppEM::MviBetaBinomial<std::int64_t> beta_counts(1e6);
double strength = poisson.rate_penalty();
```

Penalties enter both the M-step and `objective`; `log_likelihood`
reports the sampling likelihood. They are added once per
component-feature, so scaling sample weights changes their relative
strength. `fixed()` holds parameters unchanged and updates the others
conditionally. Empty components take the constrained prior mode for free
penalized parameters and retain unidentified parameters. The prior is
defined on the named rate, precision, or shape; storing its inverse as
scale does not introduce a Jacobian into this objective. See
`?RcppEM-penalties` and the family help pages for equations and
derivations.

## Fixing distribution parameters

Use `fixed()` to hold whole named parameter blocks constant while
estimating all remaining parameters and mixing weights. A scalar
broadcasts across a block, a vector becomes a column, and matrices or
cubes must match the parameter shape. Values are copied, so changing the
original R variable does not change the component.

``` r
fixed_x <- matrix(c(1, 2, 4), ncol = 1)
fixed_fit <- fit_em(fixed_x, fixed(mv_gaussian(), mean = 0))
fixed_fit$parameters[[1]]
#> $covariance
#>      [,1]
#> [1,]    7
#> 
#> $mean
#>      [,1]
#> [1,]    0
```

The covariance is estimated around the fixed mean. Fixing the covariance
instead leaves the mean free. For independent Gaussian components,
supply a diagonal covariance matrix.

A single decorated object with `K > 1` uses the same constraints for
each component. A list can give components different fixed values:

``` r
fixed_components <- list(
  fixed(mv_gaussian(), mean = 0),
  fixed(mv_gaussian(), mean = 4)
)
fixed_mixture <- fit_em(fixed_x, fixed_components)
fixed_mixture$alpha
#> [1] 0.3788 0.6212

fixed_models <- fit_em_vec(
  list(fixed_x, fixed_x),
  list(fixed(mvi_gamma(), shape = 2), fixed(mvi_weibull(), scale = 2))
)
vapply(fixed_models, function(fit) fit$log_likelihood, numeric(1))
#> [1] -4.845 -5.031
```

Named blocks follow the fitted parameter names in `fit$parameters`: for
example, `shape1` / `shape2` for Beta, `shape` / `scale` for Gamma and
Weibull, `mean` / `size` for negative binomial, and `location` / `scale`
for Student t, Cauchy and logistic. Dirichlet’s `concentration` and
multinomial’s `probability` are coordinates-by-features matrices, even
though their observations use cubes. See `?fixed` for all names and the
conditional update equations.

Fixed parameters remain subject to the distribution’s validity checks
and hyperparameter constraints. Explicit initial parameters must include
the fixed values. Hooks may change free parameters, but changing a fixed
value raises an error. Reapplying `fixed()` merges constraints; the
outermost value wins. Fixing individual entries within a block or mixing
weights is not part of this interface.

C++ uses an owning STL map and variant, with ordinary copy/move
semantics for non-trivial values such as `arma::Mat<double>` and
`arma::Cube<double>`:

``` cpp
// [[Rcpp::depends(RcppEM, RcppArmadillo, extraDistr)]]
// [[Rcpp::plugins(cpp17)]]
#include <RcppEM.h>

// [[Rcpp::export]]
arma::Mat<double> fixed_mean_covariance(arma::Mat<double> x,
                                      arma::Mat<double> mean) {
    auto component = RcppEM::fixed(
        RcppEM::MvGaussian<double>(),
        RcppEM::Parameters{{"mean", std::move(mean)}});
    RcppEM::Data<arma::Mat<double>> data{std::move(x), {}};
    RcppEM::Components<arma::Mat<double>> components{component};
    const auto fit = RcppEM::fit_em(data, components);
    return RcppEM::matrix_parameter(fit.parameters[0], "covariance");
}
```

``` r
fixed_mean_covariance(fixed_x, matrix(0, 1, 1))
#>      [,1]
#> [1,]    7
```

The C++ overload also accepts a shared pointer, preserving an extension
component’s dynamic type. Custom components using `RcppEM::Parameters`
support fixing every block automatically. Partial fixing requires a
virtual `update_free_parameters()` implementation (or
`update_free_feature()` for an `IndependentMatrix` subclass). The
default rejects unsupported partial updates. A subclass changing its
parent’s estimation equations must also specialize the conditional
update. Other custom parameter-container types remain usable by the EM
engine but are not supported by this decorator.

## Adding hooks

Implement hooks in a C++ class derived from
`RcppEM::Hooks<arma::Mat<double>>` for the R matrix interface. Override
only the methods you need; the others do nothing by default. Mutable
arguments are passed by non-const reference, so assign to them directly.
Data, sample weights, and the remaining arguments are read-only.

| Method | When it runs | Arguments you can modify |
|----|----|----|
| `after_clustering` | After distribution-specific initialization | `alpha`, component parameters |
| `adjust_responsibilities` | After each E-step | Responsibility matrix |
| `before_m_step` | Immediately before parameter updates | `alpha`, component parameters |
| `after_m_step` | Immediately after parameter updates | `alpha`, component parameters |

Responsibility rows must remain nonnegative and sum to one. Sample
weights are supplied separately; do not multiply them into the
responsibility matrix. Iterations start at one. Supplied `initial`
values bypass `after_clustering`; after clustering failure, its
assignments matrix is empty and the component parameters have already
been initialized blindly using the data.

The following hook adds a symmetric Dirichlet prior on the mixing
proportions. A pseudocount of 0.5 means a Dirichlet concentration of 1.5
for every component. After each M-step it adds the pseudocount to each
component’s weighted count and normalizes the result. Its
`log_penalty()` method adds the corresponding prior contribution to the
objective used for convergence, omitting the constant normalizing term.
The component parameter updates remain those of their families.

Save this C++ code as `mixing_prior_hooks.cpp` and compile it with
`Rcpp::sourceCpp("mixing_prior_hooks.cpp")` after loading ‘RcppEM’. Here
the Rmd C++ engine compiles it directly.

``` cpp
// [[Rcpp::depends(RcppEM, RcppArmadillo, extraDistr)]]
// [[Rcpp::plugins(cpp17)]]
#include <RcppEM.h>

class DirichletMixingHooks : public RcppEM::Hooks<arma::Mat<double>> {
private:
    double pseudocount_;

public:
    explicit DirichletMixingHooks(double pseudocount)
        : pseudocount_(pseudocount) {
        RcppEM::require(std::isfinite(pseudocount_) && pseudocount_ > 0,
                        "pseudocount must be finite and positive.");
    }

    void after_m_step(arma::Col<double>& alpha,
            std::vector<RcppEM::Parameters>&,
            const RcppEM::Data<arma::Mat<double>>&,
            const arma::Col<double>& weights,
            const arma::Mat<double>& responsibilities,
            std::size_t) const override {
        alpha = responsibilities.t() * weights;
        alpha += pseudocount_;
        alpha /= arma::accu(alpha);
    }

    double log_penalty(const arma::Col<double>& alpha,
            const std::vector<RcppEM::Parameters>&) const override {
        return pseudocount_ * arma::accu(arma::log(alpha));
    }
};

// [[Rcpp::export]]
Rcpp::RObject make_mixing_prior_hooks(double pseudocount = 0.5) {
    return RcppEM::hooks_handle(
        std::make_shared<DirichletMixingHooks>(pseudocount));
}
```

The exported factory returns an owning external pointer. Pass that
pointer to `hooks`; the callbacks then execute in C++ without calling R
functions at each iteration. This hook changes only mixing proportions,
so it can be used with any of the matrix-based component families.

``` r
hook_data <- matrix(c(-3.2, -3, -2.8, 2.9, 3.1), ncol = 1)
hook_weights <- c(1, 1, 2, 1, 1)
prior_hooks <- make_mixing_prior_hooks(pseudocount = 0.5)
prior_fit <- fit_em(hook_data, mv_gaussian(0.01), K = 2,
                    weights = hook_weights, hooks = prior_hooks)
drop(prior_fit$alpha)
#> [1] 0.3571 0.6429
```

For independent fits, pass a list with one hook handle or `NULL` per
model:

``` r
hook_fits <- fit_em_vec(
  data = list(with_prior = hook_data, without_prior = hook_data),
  distributions = list(mv_gaussian(0.01), mv_gaussian(0.01)),
  K = c(2, 2),
  weights = list(hook_weights, hook_weights),
  hooks = list(prior_hooks, NULL)
)
lapply(hook_fits, function(model) drop(model$alpha))
#> $with_prior
#> [1] 0.3571 0.6429
#> 
#> $without_prior
#> [1] 0.3333 0.6667
```

Typed C++ callers pass a hook object as the sixth argument to
`RcppEM::fit_em(data, components, weights, control, initial, hooks)`.
For `RcppEM::fit_em_vec()`, set each `RcppEM::FitInput<Array>::hooks` to
a shared pointer to the desired hook object. The hook’s `Array` type
must match the data: use `arma::Mat<std::int64_t>` for typed integer
matrices or `arma::Cube<double>` for the R
Dirichlet/multinomial/Dirichlet-multinomial interface.

The M-step receives changes made by `before_m_step` as its new starting
(“old”) parameter values. Newton updates and other updates that depend
on previous parameters use those modified values. A closed-form update
based only on data and responsibilities does not use the old parameter
value. The E-step has already run, so changing parameters here does not
recalculate responsibilities. In particular, the standard
mixing-proportion update replaces `alpha` using weighted responsibility
counts.

If a pre-M-step hook changes component parameters that the
distribution’s update does not use, that component warns once per fit.
The warning names the distribution and component number. It is limited
to updates independent of old parameter values; Newton and other updates
that use old values remain silent. Empty or unidentified components that
retain old values also remain silent. The check detects actual changes,
so a no-op hook does not warn.

Extension authors can override `uses_previous_parameters(data, q)`
alongside `update_parameters()` when changing this behavior. Here `q`
contains sample weights multiplied by responsibilities. The virtual
distribution method `warn_ignored_before_m_step()` owns the warning; see
the extension help for custom parameter types.

Use a distribution’s `update_parameters()` override or an `after_m_step`
hook for changes that must persist after the update. Adding an objective
term via `log_penalty()` also requires a matching update, as in the
example above; arbitrary modifications need not preserve EM
monotonicity. The returned `responsibilities` are posteriors at the
final parameters; `m_step_responsibilities` records the last E-step
after any responsibility adjustment. See `help("RcppEM-extension")` for
the full signatures and `inst/examples/extensions.cpp` for further hook
examples.

## Mathematical reference

The mathematical deductions belong in the package help pages, where
equations can be rendered. The README intentionally uses ordinary
Markdown prose and code examples.

``` r
?fit_em             # Complete-data likelihood, E-step, weighted M-step
?MviBernoulli      # Binary observations and the weighted probability update
?MviBinomial       # PMF, parameters, and beta-prior update derivation
?MvGaussian        # PDF, full covariance, and constrained update derivation
?MviGaussian       # Product density, weighted mean and variance derivation
?ArmadilloKMeans   # Soft counts, failure status, and initialization flow
help("RcppEM-distributions") # All families and update derivations
help("RcppEM-extension")
```

The general introduction references:

Caggiano C, Celona B, Garton F, Mefford J, Black BL, Henderson R,
Lomen-Hoerth C, Dahl A, Zaitlen N (2021). [Comprehensive cell type
decomposition of circulating cell-free DNA with
CelFiE](https://doi.org/10.1038/s41467-021-22901-x). Nature
Communications 12, 2717.

‘RcppEM’ generalizes the latent-component EM formulation; it is not an
implementation of CelFiE’s full reference-panel model.

## Development checks

``` r
testthat::test_local()
source("tools/check-extensions.R")
```

The family-specific help pages derive the densities and weighted
parameter updates. Run `tools/check-package.R` for the complete package
check.

Edit `README.Rmd` and regenerate `README.md` from the project root:

``` r
rmarkdown::render("README.Rmd")
```

Rendering executes the R examples and compiles the C++ chunk, so it
requires a built or buildable package checkout, ‘knitr’, ‘rmarkdown’,
Pandoc (included with RStudio), and the C++17 toolchain described above.
The hidden loading chunk uses `pkgload::load_all()` to load the current
source tree. Installation commands, interactive help calls, and the
separate development checks are shown without being executed during
README rendering.
