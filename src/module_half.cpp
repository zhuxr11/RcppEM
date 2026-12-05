// Register the half classes in the current Rcpp module.
#include <RcppEM/r_interface.h>

void register_half() {
    using namespace Rcpp;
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
}
