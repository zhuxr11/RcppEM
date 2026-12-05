// Register a group of classes in the current Rcpp module.
#include "clusterr_clustering.h"

void register_rcppem_classes_3() {
    using namespace Rcpp;
    using RcppEM::MviBinomialModule;
    using RcppEM::MvGaussianModule;
    using RcppEM::ArmadilloKMeansModule;
    class_<RcppEM::MviNegativeBinomialModule>("MviNegativeBinomial")
        .constructor()
        .constructor<Rcpp::NumericVector, double>()
        .constructor<Rcpp::NumericVector, double, double>()
        .property("prob_penalty", &RcppEM::MviNegativeBinomialModule::prob_penalty)
        .method("pointer", &RcppEM::MviNegativeBinomialModule::pointer);
    class_<RcppEM::MviGeometricModule>("MviGeometric")
        .constructor()

        .constructor<double>()
        .property("prob_penalty", &RcppEM::MviGeometricModule::prob_penalty)
        .method("pointer", &RcppEM::MviGeometricModule::pointer);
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
    class_<RcppEM::MviDirichletModule>("MviDirichlet")
        .constructor()
        .constructor<double>()
        .method("pointer", &RcppEM::MviDirichletModule::pointer);
}
