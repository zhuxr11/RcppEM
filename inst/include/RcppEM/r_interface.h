#ifndef RCPPEM_R_INTERFACE_H
#define RCPPEM_R_INTERFACE_H
#include "cube_families.h"
#include "location_scale.h"
#include "fixed.h"

namespace RcppEM {
using RArray = arma::Mat<double>;
using RComponent = Component<RArray>;
using RComponentPtr = std::shared_ptr<const RComponent>;
using RHooks = Hooks<RArray>;
using RHooksPtr = std::shared_ptr<const RHooks>;

// Owning handles also allow downstream modules to expose custom components.
inline SEXP component_handle(RComponentPtr component) {
    require(static_cast<bool>(component), "Cannot export a null component.");
    return Rcpp::XPtr<RComponentPtr>(new RComponentPtr(std::move(component)), true,
                                     Rf_install("RcppEM_component_v1"));
}

inline SEXP hooks_handle(RHooksPtr hooks) {
    require(static_cast<bool>(hooks), "Cannot export null hooks.");
    return Rcpp::XPtr<RHooksPtr>(new RHooksPtr(std::move(hooks)), true,
                               Rf_install("RcppEM_hooks_v1"));
}

using RCubeArray = arma::Cube<double>;
using RCubeComponentPtr = std::shared_ptr<const Component<RCubeArray>>;
using RCubeHooksPtr = std::shared_ptr<const Hooks<RCubeArray>>;
inline SEXP component_handle(RCubeComponentPtr component) {
    require(static_cast<bool>(component), "Cannot export a null cube component.");
    return Rcpp::XPtr<RCubeComponentPtr>(new RCubeComponentPtr(std::move(component)), true,
                                       Rf_install("RcppEM_cube_component_v1"));
}
inline SEXP hooks_handle(RCubeHooksPtr hooks) {
    require(static_cast<bool>(hooks), "Cannot export null cube hooks.");
    return Rcpp::XPtr<RCubeHooksPtr>(new RCubeHooksPtr(std::move(hooks)), true,
                                   Rf_install("RcppEM_cube_hooks_v1"));
}
// Concrete module adapters expose configuration only. Fit parameters are owned
// by Result, and no fitted state is shared between models or components.
class MviBinomialModule : public MviBinomial<double> {
public:
    MviBinomialModule() : MviBinomial<double>() {}
    explicit MviBinomialModule(double penalty) : MviBinomial<double>(penalty) {}
    virtual double penalty() const override { return MviBinomial<double>::penalty(); }
    virtual SEXP pointer() const {
        return component_handle(std::make_shared<MviBinomialModule>(*this));
    }
};

class MvGaussianModule : public MvGaussian<double> {
public:
    MvGaussianModule() : MvGaussian<double>() {}
    explicit MvGaussianModule(double min_eigenvalue) : MvGaussian<double>(min_eigenvalue) {}
    virtual double min_eigenvalue() const override { return MvGaussian<double>::min_eigenvalue(); }
    virtual SEXP pointer() const {
        return component_handle(std::make_shared<MvGaussianModule>(*this));
    }
};
class MviGaussianModule : public MviGaussian<double> {
public:
    MviGaussianModule() : MviGaussian<double>() {}
    explicit MviGaussianModule(double min_eigenvalue) : MviGaussian<double>(min_eigenvalue) {}
    virtual double min_eigenvalue() const override { return MviGaussian<double>::min_eigenvalue(); }
    virtual SEXP pointer() const {
        return component_handle(std::make_shared<MviGaussianModule>(*this));
    }
};
class MviPoissonModule : public MviPoisson<double> {
public:
    MviPoissonModule() : MviPoisson<double>() {}

    virtual SEXP pointer() const {
        return component_handle(std::make_shared<MviPoissonModule>(*this));
    }
};
class MviExponentialModule : public MviExponential<double> {
public:
    MviExponentialModule() : MviExponential<double>() {}
    MviExponentialModule(double value) : MviExponential<double>(value) {}
    virtual SEXP pointer() const {
        return component_handle(std::make_shared<MviExponentialModule>(*this));
    }
};
class MviLogNormalModule : public MviLogNormal<double> {
public:
    MviLogNormalModule() : MviLogNormal<double>() {}
    MviLogNormalModule(double value) : MviLogNormal<double>(value) {}
    virtual SEXP pointer() const {
        return component_handle(std::make_shared<MviLogNormalModule>(*this));
    }
};
class MviUniformModule : public MviUniform<double> {
public:
    MviUniformModule() : MviUniform<double>() {}
    MviUniformModule(double value) : MviUniform<double>(value) {}
    virtual SEXP pointer() const {
        return component_handle(std::make_shared<MviUniformModule>(*this));
    }
};
class MviBetaModule : public MviBeta<double> {
public:
    MviBetaModule() : MviBeta<double>() {}
    MviBetaModule(double value) : MviBeta<double>(value) {}
    virtual SEXP pointer() const {
        return component_handle(std::make_shared<MviBetaModule>(*this));
    }
};
class MviGammaModule : public MviGamma<double> {
public:
    MviGammaModule() : MviGamma<double>() {}
    MviGammaModule(Rcpp::NumericVector fixed, double maximum, double minimum) : MviGamma<double>(Rcpp::as<arma::vec>(fixed), maximum, minimum) {}
    virtual SEXP pointer() const {
        return component_handle(std::make_shared<MviGammaModule>(*this));
    }
};
class MviChiSquaredModule : public MviChiSquared<double> {
public:
    MviChiSquaredModule() : MviChiSquared<double>() {}
    MviChiSquaredModule(double value) : MviChiSquared<double>(value) {}
    virtual SEXP pointer() const {
        return component_handle(std::make_shared<MviChiSquaredModule>(*this));
    }
};
class MviWeibullModule : public MviWeibull<double> {
public:
    MviWeibullModule() : MviWeibull<double>() {}
    MviWeibullModule(Rcpp::NumericVector fixed, double maximum, double minimum) : MviWeibull<double>(Rcpp::as<arma::vec>(fixed), maximum, minimum) {}
    virtual SEXP pointer() const {
        return component_handle(std::make_shared<MviWeibullModule>(*this));
    }
};
class MviNegativeBinomialModule : public MviNegativeBinomial<double> {
public:
    MviNegativeBinomialModule() : MviNegativeBinomial<double>() {}
    MviNegativeBinomialModule(Rcpp::NumericVector fixed, double maximum) : MviNegativeBinomial<double>(Rcpp::as<arma::vec>(fixed), maximum) {}
    virtual SEXP pointer() const {
        return component_handle(std::make_shared<MviNegativeBinomialModule>(*this));
    }
};
class MviGeometricModule : public MviGeometric<double> {
public:
    MviGeometricModule() : MviGeometric<double>() {}

    virtual SEXP pointer() const {
        return component_handle(std::make_shared<MviGeometricModule>(*this));
    }
};
class MviStudentTModule : public MviStudentT<double> {
public:
    MviStudentTModule() : MviStudentT<double>() {}
    MviStudentTModule(Rcpp::NumericVector fixed, double minimum) : MviStudentT<double>(Rcpp::as<arma::vec>(fixed), minimum) {}
    virtual SEXP pointer() const {
        return component_handle(std::make_shared<MviStudentTModule>(*this));
    }
};
class MviCauchyModule : public MviCauchy<double> {
public:
    MviCauchyModule() : MviCauchy<double>() {}
    MviCauchyModule(double value) : MviCauchy<double>(value) {}
    virtual SEXP pointer() const {
        return component_handle(std::make_shared<MviCauchyModule>(*this));
    }
};
class MviLogisticModule : public MviLogistic<double> {
public:
    MviLogisticModule() : MviLogistic<double>() {}
    MviLogisticModule(double value) : MviLogistic<double>(value) {}
    virtual SEXP pointer() const {
        return component_handle(std::make_shared<MviLogisticModule>(*this));
    }
};
class MviDirichletModule : public MviDirichlet<double> {
public:
    MviDirichletModule() : MviDirichlet<double>() {}
    MviDirichletModule(double value) : MviDirichlet<double>(value) {}
    virtual SEXP pointer() const {
        return component_handle(std::make_shared<MviDirichletModule>(*this));
    }
};
class MviMultinomialModule : public MviMultinomial<double> {
public:
    MviMultinomialModule() : MviMultinomial<double>() {}

    virtual SEXP pointer() const {
        return component_handle(std::make_shared<MviMultinomialModule>(*this));
    }
};
using ClusteringPtr = std::shared_ptr<const Clustering>;
inline SEXP clustering_handle(ClusteringPtr clustering) {
    require(static_cast<bool>(clustering), "Cannot export null clustering.");
    return Rcpp::XPtr<ClusteringPtr>(new ClusteringPtr(std::move(clustering)), true,
                                   Rf_install("RcppEM_clustering_v1"));
}
class ArmadilloKMeansModule : public ArmadilloKMeans {
public:
    ArmadilloKMeansModule() : ArmadilloKMeans() {}
    ArmadilloKMeansModule(int max_iterations, int retries, std::string seed_mode, double smoothing)
        : ArmadilloKMeans(max_iterations, retries, std::move(seed_mode), smoothing) {}
    virtual SEXP pointer() const {
        return clustering_handle(std::make_shared<ArmadilloKMeansModule>(*this));
    }
};
} // namespace RcppEM
#endif
