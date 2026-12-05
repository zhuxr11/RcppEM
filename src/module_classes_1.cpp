// Register a group of classes in the current Rcpp module.
#include "clusterr_clustering.h"

void register_rcppem_classes_1() {
    using namespace Rcpp;
    using RcppEM::MviBinomialModule;
    using RcppEM::MvGaussianModule;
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
}
