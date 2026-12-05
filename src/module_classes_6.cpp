// Register a group of classes in the current Rcpp module.
#include "clusterr_clustering.h"

void register_rcppem_classes_6() {
    using namespace Rcpp;
    using RcppEM::MviBinomialModule;
    using RcppEM::MvGaussianModule;
    using RcppEM::ArmadilloKMeansModule;
    class_<RcppEM::MviKumaraswamyModule>("MviKumaraswamy")
        .constructor()
        .constructor<double>()
        .constructor<double, double>()
        .property("shape2_penalty", &RcppEM::MviKumaraswamyModule::shape2_penalty)
        .method("pointer", &RcppEM::MviKumaraswamyModule::pointer);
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
    class_<RcppEM::MviFrechetModule>("MviFrechet")
        .constructor()
        .constructor<double, double>()
        .method("pointer", &RcppEM::MviFrechetModule::pointer);
    class_<RcppEM::MviBetaPrimeModule>("MviBetaPrime")
        .constructor()
        .constructor<double>()
        .method("pointer", &RcppEM::MviBetaPrimeModule::pointer);
    class_<RcppEM::ClusterRKMeansModule>("ClusterRKMeans")
        .constructor<int, int, std::string, double>()
        .method("pointer", &RcppEM::ClusterRKMeansModule::pointer);
}
