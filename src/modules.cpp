#include <RcppEM/r_interface.h>

RCPP_MODULE(RcppEM_distributions) {
    using namespace Rcpp;
    using RcppEM::MviBinomialModule;
    using RcppEM::MvGaussianModule;
    using RcppEM::MviGaussianModule;
    using RcppEM::ArmadilloKMeansModule;
    class_<MviBinomialModule>("MviBinomial")
        .constructor()
        .constructor<double>()
        .method("pointer", &MviBinomialModule::pointer)
        .property("penalty", &MviBinomialModule::penalty);
    class_<MvGaussianModule>("MvGaussian")
        .constructor()
        .constructor<double>()
        .method("pointer", &MvGaussianModule::pointer)
        .property("min_eigenvalue", &MvGaussianModule::min_eigenvalue);
    class_<MviGaussianModule>("MviGaussian")
        .constructor()
        .constructor<double>()
        .method("pointer", &MviGaussianModule::pointer)
        .property("min_eigenvalue", &MviGaussianModule::min_eigenvalue);
    class_<RcppEM::MviPoissonModule>("MviPoisson")
        .constructor()

        .method("pointer", &RcppEM::MviPoissonModule::pointer);
    class_<RcppEM::MviExponentialModule>("MviExponential")
        .constructor()
        .constructor<double>()
        .method("pointer", &RcppEM::MviExponentialModule::pointer);
    class_<RcppEM::MviLogNormalModule>("MviLogNormal")
        .constructor()
        .constructor<double>()
        .method("pointer", &RcppEM::MviLogNormalModule::pointer);
    class_<RcppEM::MviUniformModule>("MviUniform")
        .constructor()
        .constructor<double>()
        .method("pointer", &RcppEM::MviUniformModule::pointer);
    class_<RcppEM::MviBetaModule>("MviBeta")
        .constructor()
        .constructor<double>()
        .method("pointer", &RcppEM::MviBetaModule::pointer);
    class_<RcppEM::MviGammaModule>("MviGamma")
        .constructor()
        .constructor<Rcpp::NumericVector, double, double>()
        .method("pointer", &RcppEM::MviGammaModule::pointer);
    class_<RcppEM::MviChiSquaredModule>("MviChiSquared")
        .constructor()
        .constructor<double>()
        .method("pointer", &RcppEM::MviChiSquaredModule::pointer);
    class_<RcppEM::MviWeibullModule>("MviWeibull")
        .constructor()
        .constructor<Rcpp::NumericVector, double, double>()
        .method("pointer", &RcppEM::MviWeibullModule::pointer);
    class_<RcppEM::MviNegativeBinomialModule>("MviNegativeBinomial")
        .constructor()
        .constructor<Rcpp::NumericVector, double>()
        .method("pointer", &RcppEM::MviNegativeBinomialModule::pointer);
    class_<RcppEM::MviGeometricModule>("MviGeometric")
        .constructor()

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
    class_<RcppEM::MviMultinomialModule>("MviMultinomial")
        .constructor()

        .method("pointer", &RcppEM::MviMultinomialModule::pointer);
    class_<ArmadilloKMeansModule>("ArmadilloKMeans")
        .constructor()
        .constructor<int, int, std::string, double>()
        .method("pointer", &ArmadilloKMeansModule::pointer);
}
