// Register the bounded classes in the current Rcpp module.
#include <RcppEM/r_interface.h>

void register_bounded() {
    using namespace Rcpp;
    class_<RcppEM::MviUniformModule>("MviUniform")
        .constructor()
        .constructor<double>()
        .method("pointer", &RcppEM::MviUniformModule::pointer);
    class_<RcppEM::MviBetaModule>("MviBeta")
        .constructor()
        .constructor<double>()
        .method("pointer", &RcppEM::MviBetaModule::pointer);
    class_<RcppEM::MviKumaraswamyModule>("MviKumaraswamy")
        .constructor()
        .constructor<double>()
        .constructor<double, double>()
        .property("shape2_penalty", &RcppEM::MviKumaraswamyModule::shape2_penalty)
        .method("pointer", &RcppEM::MviKumaraswamyModule::pointer);
    class_<RcppEM::MviPowerModule>("MviPower")
        .constructor()
        .constructor<double>()
        .constructor<double, double>()
        .property("shape_penalty", &RcppEM::MviPowerModule::shape_penalty)
        .method("pointer", &RcppEM::MviPowerModule::pointer);
}
