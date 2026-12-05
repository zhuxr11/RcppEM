#' Parameter estimation for finite mixture models
#'
#' Weighted expectation-maximization with extensible C++ component classes,
#' discrete, continuous and simplex components, and independent list-based
#' fitting. See [fit_em()] for the general derivation and [MviBinomial] and
#' [MvGaussian] and [MviGaussian] for distribution-specific equations.
#'
#' @useDynLib RcppEM, .registration = TRUE
#' @importFrom Rcpp evalCpp
#' @importFrom extraDistr dlaplace
#' @rawNamespace export(MviBinomial, MvGaussian, MviGaussian, ArmadilloKMeans, ClusterRKMeans, MviPoisson, MviExponential, MviLogNormal, MviUniform, MviBeta, MviGamma, MviChiSquared, MviWeibull, MviNegativeBinomial, MviGeometric, MviStudentT, MviCauchy, MviLogistic, MviDirichlet, MviMultinomial)
#' @rawNamespace export(MviBernoulli, MviLaplace, MviHalfNormal, MviHalfT, MviHalfCauchy, MviRayleigh, MviWald, MviPareto, MviPower, MviGumbel, MviKumaraswamy, MviInverseGamma, MviInverseChiSquared, MviFrechet, MviBetaPrime)
#' @rawNamespace export(MviBetaBinomial, MviDirichletMultinomial)
#' @keywords internal
"_PACKAGE"

.onLoad <- function(libname, pkgname) {
  # Load after the DLL is available, but before pkgload checks namespace exports.
  Rcpp::loadModule("RcppEM_distributions",
                   TRUE,
                   loadNow = TRUE, env = asNamespace(pkgname))
}
