// Register a group of classes in the current Rcpp module.
#include "clusterr_clustering.h"

void register_rcppem_classes_5() {
    using namespace Rcpp;
    using RcppEM::MviBinomialModule;
    using RcppEM::MvGaussianModule;
    using RcppEM::ArmadilloKMeansModule;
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
}
