// Register a group of classes in the current Rcpp module.
#include "clusterr_clustering.h"

void register_rcppem_classes_7() {
    using namespace Rcpp;
    using RcppEM::MviBinomialModule;
    using RcppEM::MvGaussianModule;
    using RcppEM::ArmadilloKMeansModule;
    class_<ArmadilloKMeansModule>("ArmadilloKMeans")
        .constructor()
        .constructor<int, int, std::string, double>()
        .method("pointer", &ArmadilloKMeansModule::pointer);
}
