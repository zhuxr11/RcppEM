// Register a group of classes in the current Rcpp module.
#include "clusterr_clustering.h"

void register_rcppem_classes_4() {
    using namespace Rcpp;
    using RcppEM::MviBinomialModule;
    using RcppEM::MvGaussianModule;
    using RcppEM::ArmadilloKMeansModule;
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
}
