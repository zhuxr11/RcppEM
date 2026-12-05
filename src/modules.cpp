#include "clusterr_clustering.h"
#include <RcppEM/r_interface.h>

RCPP_MODULE(RcppEM_distributions) {
    using namespace Rcpp;
    using RcppEM::MviBinomialModule;
    using RcppEM::MvGaussianModule;
    using RcppEM::MviGaussianModule;
    using RcppEM::ArmadilloKMeansModule;
    class_<RcppEM::MviBernoulliModule>("MviBernoulli")
        .constructor()
        .constructor<double>()
        .method("pointer", &RcppEM::MviBernoulliModule::pointer)
        .property("prob_penalty", &RcppEM::MviBernoulliModule::prob_penalty);
    class_<MviBinomialModule>("MviBinomial")
        .constructor()
        .constructor<double>()
        .method("pointer", &MviBinomialModule::pointer)
        .property("prob_penalty", &MviBinomialModule::prob_penalty);
    class_<MvGaussianModule>("MvGaussian")
        .constructor()
        .constructor<double>()
        .method("pointer", &MvGaussianModule::pointer)
        .property("min_eigenvalue", &MvGaussianModule::min_eigenvalue);
    class_<RcppEM::MviGaussianModule>("MviGaussian")
        .constructor()
        .constructor<double>()
        .constructor<double, double>()
        .property("prec_penalty", &RcppEM::MviGaussianModule::prec_penalty)
        .property("min_eigenvalue", &RcppEM::MviGaussianModule::min_eigenvalue)
        .method("pointer", &RcppEM::MviGaussianModule::pointer);
    class_<RcppEM::MviPoissonModule>("MviPoisson")
        .constructor()
        .constructor<double>()
        .property("rate_penalty", &RcppEM::MviPoissonModule::rate_penalty)
        .method("pointer", &RcppEM::MviPoissonModule::pointer);
    class_<RcppEM::MviExponentialModule>("MviExponential")
        .constructor()
        .constructor<double>()
        .constructor<double, double>()
        .property("rate_penalty", &RcppEM::MviExponentialModule::rate_penalty)
        .method("pointer", &RcppEM::MviExponentialModule::pointer);
    class_<RcppEM::MviLogNormalModule>("MviLogNormal")
        .constructor()
        .constructor<double>()
        .constructor<double, double>()
        .property("prec_penalty", &RcppEM::MviLogNormalModule::prec_penalty)
        .method("pointer", &RcppEM::MviLogNormalModule::pointer);
    class_<RcppEM::MviUniformModule>("MviUniform")
        .constructor()
        .constructor<double>()
        .method("pointer", &RcppEM::MviUniformModule::pointer);
    class_<RcppEM::MviBetaModule>("MviBeta")
        .constructor()
        .constructor<double>()
        .method("pointer", &RcppEM::MviBetaModule::pointer);
    class_<RcppEM::MviGammaModule>("MviGamma")
        .constructor()
        .constructor<Rcpp::NumericVector, double, double>()
        .constructor<Rcpp::NumericVector, double, double, double>()
        .property("rate_penalty", &RcppEM::MviGammaModule::rate_penalty)
        .method("pointer", &RcppEM::MviGammaModule::pointer);
    class_<RcppEM::MviChiSquaredModule>("MviChiSquared")
        .constructor()
        .constructor<double>()
        .method("pointer", &RcppEM::MviChiSquaredModule::pointer);
    class_<RcppEM::MviWeibullModule>("MviWeibull")
        .constructor()
        .constructor<Rcpp::NumericVector, double, double>()
        .method("pointer", &RcppEM::MviWeibullModule::pointer);
    class_<RcppEM::MviNegativeBinomialModule>("MviNegativeBinomial")
        .constructor()
        .constructor<Rcpp::NumericVector, double>()
        .constructor<Rcpp::NumericVector, double, double>()
        .property("prob_penalty", &RcppEM::MviNegativeBinomialModule::prob_penalty)
        .method("pointer", &RcppEM::MviNegativeBinomialModule::pointer);
    class_<RcppEM::MviGeometricModule>("MviGeometric")
        .constructor()

        .constructor<double>()
        .property("prob_penalty", &RcppEM::MviGeometricModule::prob_penalty)
        .method("pointer", &RcppEM::MviGeometricModule::pointer);
    class_<RcppEM::MviStudentTModule>("MviStudentT")
        .constructor()
        .constructor<Rcpp::NumericVector, double>()
        .method("pointer", &RcppEM::MviStudentTModule::pointer);
    class_<RcppEM::MviCauchyModule>("MviCauchy")
        .constructor()
        .constructor<double>()
        .method("pointer", &RcppEM::MviCauchyModule::pointer);
    class_<RcppEM::MviLogisticModule>("MviLogistic")
        .constructor()
        .constructor<double>()
        .method("pointer", &RcppEM::MviLogisticModule::pointer);
    class_<RcppEM::MviDirichletModule>("MviDirichlet")
        .constructor()
        .constructor<double>()
        .method("pointer", &RcppEM::MviDirichletModule::pointer);
    class_<RcppEM::MviMultinomialModule>("MviMultinomial")
        .constructor()

        .constructor<double>()
        .property("prob_penalty", &RcppEM::MviMultinomialModule::prob_penalty)
        .method("pointer", &RcppEM::MviMultinomialModule::pointer);
    class_<RcppEM::MviBetaBinomialModule>("MviBetaBinomial")
        .constructor()
        .constructor<double>()
        .method("pointer", &RcppEM::MviBetaBinomialModule::pointer);
    class_<RcppEM::MviDirichletMultinomialModule>("MviDirichletMultinomial")
        .constructor()
        .constructor<double>()
        .method("pointer", &RcppEM::MviDirichletMultinomialModule::pointer);
    class_<RcppEM::MviLaplaceModule>("MviLaplace")
        .constructor()
        .constructor<double>()
        .constructor<double, double>()
        .property("rate_penalty", &RcppEM::MviLaplaceModule::rate_penalty)
        .method("pointer", &RcppEM::MviLaplaceModule::pointer);
    class_<RcppEM::MviHalfNormalModule>("MviHalfNormal")
        .constructor()
        .constructor<double>()
        .constructor<double, double>()
        .property("prec_penalty", &RcppEM::MviHalfNormalModule::prec_penalty)
        .method("pointer", &RcppEM::MviHalfNormalModule::pointer);
    class_<RcppEM::MviHalfTModule>("MviHalfT")
        .constructor()
        .constructor<Rcpp::NumericVector, double>()
        .method("pointer", &RcppEM::MviHalfTModule::pointer);
    class_<RcppEM::MviHalfCauchyModule>("MviHalfCauchy")
        .constructor()
        .constructor<double>()
        .method("pointer", &RcppEM::MviHalfCauchyModule::pointer);
    class_<RcppEM::MviRayleighModule>("MviRayleigh")
        .constructor()
        .constructor<double>()
        .constructor<double, double>()
        .property("prec_penalty", &RcppEM::MviRayleighModule::prec_penalty)
        .method("pointer", &RcppEM::MviRayleighModule::pointer);
    class_<RcppEM::MviWaldModule>("MviWald")
        .constructor()
        .constructor<double, double>()
        .constructor<double, double, double>()
        .property("shape_penalty", &RcppEM::MviWaldModule::shape_penalty)
        .method("pointer", &RcppEM::MviWaldModule::pointer);
    class_<RcppEM::MviParetoModule>("MviPareto")
        .constructor()
        .constructor<double>()
        .constructor<double, double>()
        .property("shape_penalty", &RcppEM::MviParetoModule::shape_penalty)
        .method("pointer", &RcppEM::MviParetoModule::pointer);
    class_<RcppEM::MviPowerModule>("MviPower")
        .constructor()
        .constructor<double>()
        .constructor<double, double>()
        .property("shape_penalty", &RcppEM::MviPowerModule::shape_penalty)
        .method("pointer", &RcppEM::MviPowerModule::pointer);
    class_<RcppEM::MviGumbelModule>("MviGumbel")
        .constructor()
        .constructor<double>()
        .method("pointer", &RcppEM::MviGumbelModule::pointer);
    class_<RcppEM::MviKumaraswamyModule>("MviKumaraswamy")
        .constructor()
        .constructor<double>()
        .constructor<double, double>()
        .property("shape2_penalty", &RcppEM::MviKumaraswamyModule::shape2_penalty)
        .method("pointer", &RcppEM::MviKumaraswamyModule::pointer);
    class_<RcppEM::MviInverseGammaModule>("MviInverseGamma")
        .constructor()
        .constructor<double, double>()
        .constructor<double, double, double>()
        .property("scale_penalty", &RcppEM::MviInverseGammaModule::scale_penalty)
        .method("pointer", &RcppEM::MviInverseGammaModule::pointer);
    class_<RcppEM::MviInverseChiSquaredModule>("MviInverseChiSquared")
        .constructor()
        .constructor<double>()
        .method("pointer", &RcppEM::MviInverseChiSquaredModule::pointer);
    class_<RcppEM::MviFrechetModule>("MviFrechet")
        .constructor()
        .constructor<double, double>()
        .method("pointer", &RcppEM::MviFrechetModule::pointer);
    class_<RcppEM::MviBetaPrimeModule>("MviBetaPrime")
        .constructor()
        .constructor<double>()
        .method("pointer", &RcppEM::MviBetaPrimeModule::pointer);
    class_<RcppEM::ClusterRKMeansModule>("ClusterRKMeans")
        .constructor<int, int, std::string, double>()
        .method("pointer", &RcppEM::ClusterRKMeansModule::pointer);
    class_<ArmadilloKMeansModule>("ArmadilloKMeans")
        .constructor()
        .constructor<int, int, std::string, double>()
        .method("pointer", &ArmadilloKMeansModule::pointer);
}
