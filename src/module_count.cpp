// Register the count classes in the current Rcpp module.
#include <RcppEM/r_interface.h>

void register_count() {
    using namespace Rcpp;
    using RcppEM::MviBinomialModule;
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
    class_<RcppEM::MviPoissonModule>("MviPoisson")
        .constructor()
        .constructor<double>()
        .property("rate_penalty", &RcppEM::MviPoissonModule::rate_penalty)
        .method("pointer", &RcppEM::MviPoissonModule::pointer);
    class_<RcppEM::MviGeometricModule>("MviGeometric")
        .constructor()

        .constructor<double>()
        .property("prob_penalty", &RcppEM::MviGeometricModule::prob_penalty)
        .method("pointer", &RcppEM::MviGeometricModule::pointer);
    class_<RcppEM::MviNegativeBinomialModule>("MviNegativeBinomial")
        .constructor()
        .constructor<Rcpp::NumericVector, double>()
        .constructor<Rcpp::NumericVector, double, double>()
        .property("prob_penalty", &RcppEM::MviNegativeBinomialModule::prob_penalty)
        .method("pointer", &RcppEM::MviNegativeBinomialModule::pointer);
    class_<RcppEM::MviBetaBinomialModule>("MviBetaBinomial")
        .constructor()
        .constructor<double>()
        .method("pointer", &RcppEM::MviBetaBinomialModule::pointer);
}
