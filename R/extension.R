#' Extend 'RcppEM' from C++
#'
#' Public templates, abstract interfaces, concrete components, and hooks are
#' available in \code{<RcppEM.h>}. Downstream packages should declare
#' \code{LinkingTo: RcppEM, Rcpp, RcppArmadillo, extraDistr}, import 'RcppEM' so its DLL is
#' loaded for generated callable wrappers, and compile with C++17. Standalone
#' sourceCpp files can use \code{// [[Rcpp::depends(RcppEM, RcppArmadillo, extraDistr)]]}.
#'
#' @section Typed core:
#' \code{Component<Array, Param>} is abstract: its name(), measure(),
#' validate_data(), initial_parameters(), validate_parameters(), log_density(),
#' and update_parameters() operations are pure virtual. There is no R
#' constructor for the base. Concrete methods remain virtual for further
#' inheritance. Component objects hold configuration; mutable parameters are
#' passed separately, so a single object can be reused safely across fits.
#'
#' \code{Array} may be \code{arma::Mat<T>} or \code{arma::Cube<T>}. The first
#' axis is observations and the last is features. For cubes, the middle axis
#' contains coordinates within a feature. The default parameter type is an STL
#' map of names to a variant of double, double matrix, or double cube.
#' A different parameter type can be supplied to the templates.
#'
#' A model uses \code{Components<Array, Param>}, a vector of shared pointers to
#' const components. \code{fit_em()} returns \code{Result<Param>};
#' \code{fit_em_vec()} takes a vector of \code{FitInput<Array, Param>}.
#' Components can have different classes while sharing the observation and
#' parameter types. For example, new continuous component families can be mixed
#' with Gaussian components using the default parameter map.
#'
#' @section Distribution naming and inheritance:
#' Distribution-specific classes use \code{Mvi<Family>} when features are
#' conditionally independent, and \code{Mv<Family>} for a joint multivariate
#' distribution that permits feature dependence. This convention also applies
#' to future distribution classes and their R module names.
#' Built-in matrix classes cover the scalar families listed in
#' [RcppEM-distributions], plus full and independent Gaussian components.
#' \code{MviGaussian<T>} derives from \code{MvGaussian<T>}.
#' \code{MviGeometric<T>} fixes the negative-binomial size to one, and
#' \code{MviCauchy<T>} fixes Student t degrees of freedom to one.
#' \code{MviDirichlet<T>} and \code{MviMultinomial<T>} use
#' \code{arma::Cube<T>} with observations, coordinates, features as its axes.
#' All concrete distribution methods remain virtual.
#'

#' Additional scalar classes in \link{RcppEM-extraDistr} batch their density calls
#' through virtual native_log_density(). Override that method or log_density()
#' when changing a density; scalar_log_density() is a convenience wrapper.
#' Their headers also require 'extraDistr', and its namespace must be available
#' at runtime for the registered C++ callables.
#'
#' @section Fixed parameter decorators:
#' [fixed()] exposes the owning C++ `RcppEM::fixed(component, Parameters)`
#' decorator in R. It holds whole named scalar, matrix or cube blocks constant.
#' Built-in families perform conditional updates of their free parameters.
#' Extensions using the default `Parameters` map can fix all blocks directly;
#' partial fixing requires `update_free_parameters()` or, for independent matrix
#' families, `update_free_feature()`. These methods remain virtual. See [fixed()]
#' for ownership, initialization, validation and hook semantics.
#'
#' @section Distribution-specific initialization:
#' A clustering strategy returns \code{ClusteringResult}, containing success,
#' probabilities, method, message, and attempts. Success requires an
#' observations-by-components probability matrix whose rows sum to one.
#' Failure requires an empty probability matrix; it does not synthesize counts.
#'
#' The EM function checks the status, issues a warning on failure, and calls
#' \code{initialize_parameters(data, weights, assignments, component, seed)}.
#' All inputs are const, and data includes all observations on both paths.
#' On success, the default implementation creates the component's baseline and
#' calls its update with weights multiplied by the component's soft counts.
#' On failure, it calls the virtual method
#' \code{blind_initialize_parameters(data, weights, component, seed)}.
#' This must be implemented by families supporting blind initialization;
#' otherwise it throws a clear error. The built-in classes implement it.
#' Either initialization method can be overridden independently of the M-step.
#'
#' \code{Control::clustering} accepts a shared pointer to a const \code{Clustering}
#' strategy. The abstract \code{cluster(x, K, seed)} receives only positive-weight
#' rows in the first component's clustering representation.
#' \code{ArmadilloKMeans} takes iteration, retry, seeding, and smoothing settings;
#' it passes the relevant settings to Armadillo. Its virtual \code{run()} can
#' be specialized independently of retry handling. Custom R adapters can return
#' an owning \code{clustering_handle()}.
#'
#' @section In-place hooks:
#' Derive from \code{Hooks<Array, Param>}. All hooks are virtual and default to
#' no-ops. In signatures below, Data is \code{Data<Array>}, Params is
#' \code{std::vector<Param>}, and \code{arma::vec} and \code{arma::mat} are double Armadillo types:
#' \preformatted{
#' void after_clustering(arma::vec& alpha, Params& parameters,
#'   const Data&, const arma::vec& weights, const arma::mat& assignments) const;
#' void adjust_responsibilities(arma::mat& responsibilities,
#'   const Data&, const arma::vec& weights, const arma::vec& alpha,
#'   const Params& parameters, std::size_t iteration) const;
#' void before_m_step(arma::vec& alpha, Params& parameters,
#'   const Data&, const arma::vec& weights, const arma::mat& responsibilities,
#'   std::size_t iteration) const;
#' void after_m_step(arma::vec& alpha, Params& parameters,
#'   const Data&, const arma::vec& weights, const arma::mat& responsibilities,
#'   std::size_t iteration) const;
#' }
#' The after_clustering assignments matrix is empty after clustering failure.
#' Iterations start at one. All observations remain present; weights are not
#' folded into responsibilities. Each row must sum to one after modification.
#' The pre-M-step hook supplies the old parameter values used by the upcoming
#' update. It does not rerun the E-step. Updates depending on previous values
#' use these modifications; data-only updates recompute their parameters.
#' When a hook actually changes a component's parameters and its update does
#' not use any old parameter values, that component issues a warning once per
#' fit. No-op hooks and updates retaining unidentified parameters remain silent.
#' Fixed-shape Gamma/Weibull and fixed-size negative binomial use data-only
#' updates, whereas their estimated-shape/size configurations use old values.
#'
#' Components declare this behavior through the virtual method
#' \code{uses_previous_parameters(const Data<Array>&, const arma::Col<double>&)}.
#' The second argument contains sample-weighted responsibilities. The base
#' defaults to true for user-defined families. Override it alongside
#' \code{update_parameters()} when changing an inherited update rule.
#' The virtual \code{warn_ignored_before_m_step(data, q, previous, parameters,
#' component)} performs the check; component indices are zero-based in C++.
#' Its default comparison supports \code{RcppEM::Parameters}; extensions with
#' another parameter type may override this method too.
#'
#' Hooks may override log_penalty(alpha, parameters) to add an objective term.
#' A matching optimization update remains the implementer's responsibility.
#'
#' @section R adapters and exported functions:
#' 'Rcpp' Modules expose the concrete built-in classes. For a custom matrix- or cube-based
#' component, expose a method named pointer() returning
#' \code{component_handle(std::make_shared<MyComponent>(...))}.
#' This owns the full derived object and preserves virtual dispatch.
#' Use the same pattern with \code{hooks_handle()} for custom hooks.
#' Do not inherit a built-in module adapter's pointer() unchanged when adding
#' new virtual behavior: override it to retain the actual derived type.
#'
#' Generated \code{Rcpp::interfaces(r, cpp)} wrappers expose the concrete
#' R-facing fit_em() and fit_em_vec() signatures through registered callables.
#' Generic C++ callers use the header templates directly and do not need to
#' convert typed data to R lists. The R wrappers accept integer and
#' numeric data as double matrices or three-dimensional arrays. The matching
#' component_handle() and hooks_handle() overloads preserve the data rank.
#' Exact signed 64-bit storage is available through the typed C++ API.
#'
#' @seealso [fit_em()], [fit_em_vec()]
#' @name RcppEM-extension
NULL
