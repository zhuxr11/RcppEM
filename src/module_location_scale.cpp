// Register the location scale classes in the current Rcpp module.
#include <RcppEM/r_interface.h>

void register_location_scale() {
    using namespace Rcpp;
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
    class_<RcppEM::MviLaplaceModule>("MviLaplace")
        .constructor()
        .constructor<double>()
        .constructor<double, double>()
        .property("rate_penalty", &RcppEM::MviLaplaceModule::rate_penalty)
        .method("pointer", &RcppEM::MviLaplaceModule::pointer);
    class_<RcppEM::MviGumbelModule>("MviGumbel")
        .constructor()
        .constructor<double>()
        .method("pointer", &RcppEM::MviGumbelModule::pointer);
}
