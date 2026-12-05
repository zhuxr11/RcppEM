// Register a group of classes in the current Rcpp module.
#include "clusterr_clustering.h"

void register_rcppem_classes_2() {
    using namespace Rcpp;
    using RcppEM::MviBinomialModule;
    using RcppEM::MvGaussianModule;
    using RcppEM::ArmadilloKMeansModule;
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
}
