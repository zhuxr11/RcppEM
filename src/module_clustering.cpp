// Register the clustering classes in the current Rcpp module.
#include "clusterr_clustering.h"

void register_clustering() {
    using namespace Rcpp;
    using RcppEM::ArmadilloKMeansModule;
    class_<RcppEM::ClusterRKMeansModule>("ClusterRKMeans")
        .constructor<int, int, std::string, double>()
        .method("pointer", &RcppEM::ClusterRKMeansModule::pointer);
    class_<ArmadilloKMeansModule>("ArmadilloKMeans")
        .constructor()
        .constructor<int, int, std::string, double>()
        .method("pointer", &ArmadilloKMeansModule::pointer);
}
