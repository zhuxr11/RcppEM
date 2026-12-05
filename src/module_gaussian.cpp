// Register the gaussian classes in the current Rcpp module.
#include <RcppEM/r_interface.h>

void register_gaussian() {
    using namespace Rcpp;
    using RcppEM::MvGaussianModule;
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
    class_<RcppEM::MviLogNormalModule>("MviLogNormal")
        .constructor()
        .constructor<double>()
        .constructor<double, double>()
        .property("prec_penalty", &RcppEM::MviLogNormalModule::prec_penalty)
        .method("pointer", &RcppEM::MviLogNormalModule::pointer);
}
