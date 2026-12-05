// Register the positive classes in the current Rcpp module.
#include <RcppEM/r_interface.h>

void register_positive() {
    using namespace Rcpp;
    class_<RcppEM::MviWeibullModule>("MviWeibull")
        .constructor()
        .constructor<Rcpp::NumericVector, double, double>()
        .method("pointer", &RcppEM::MviWeibullModule::pointer);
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
    class_<RcppEM::MviFrechetModule>("MviFrechet")
        .constructor()
        .constructor<double, double>()
        .method("pointer", &RcppEM::MviFrechetModule::pointer);
    class_<RcppEM::MviBetaPrimeModule>("MviBetaPrime")
        .constructor()
        .constructor<double>()
        .method("pointer", &RcppEM::MviBetaPrimeModule::pointer);
}
