// Register the gamma classes in the current Rcpp module.
#include <RcppEM/r_interface.h>

void register_gamma() {
    using namespace Rcpp;
    class_<RcppEM::MviExponentialModule>("MviExponential")
        .constructor()
        .constructor<double>()
        .constructor<double, double>()
        .property("rate_penalty", &RcppEM::MviExponentialModule::rate_penalty)
        .method("pointer", &RcppEM::MviExponentialModule::pointer);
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
}
