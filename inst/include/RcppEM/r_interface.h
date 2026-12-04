#ifndef RCPPEM_R_INTERFACE_H
#define RCPPEM_R_INTERFACE_H
#include "compound_counts.h"
#include "location_scale.h"
#include "fixed.h"
#include "extra_families.h"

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
class MviBernoulliModule : public MviBernoulli<double> {
public:
    MviBernoulliModule() : MviBernoulli<double>() {}
    explicit MviBernoulliModule(double prob_penalty) : MviBernoulli<double>(prob_penalty) {}
    virtual double prob_penalty() const override { return MviBernoulli<double>::prob_penalty(); }
    virtual SEXP pointer() const {
        return component_handle(std::make_shared<MviBernoulliModule>(*this));
    }
};
class MviBinomialModule : public MviBinomial<double> {
public:
    MviBinomialModule() : MviBinomial<double>() {}
    explicit MviBinomialModule(double prob_penalty) : MviBinomial<double>(prob_penalty) {}
    virtual double prob_penalty() const override { return MviBinomial<double>::prob_penalty(); }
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
    MviGaussianModule(double min_eigenvalue) : MviGaussian<double>(min_eigenvalue) {}
    MviGaussianModule(double min_eigenvalue, double prec_penalty) : MviGaussian<double>(min_eigenvalue, prec_penalty) {}
    virtual double prec_penalty() const override { return MviGaussian<double>::prec_penalty(); }
    virtual double min_eigenvalue() const override { return MviGaussian<double>::min_eigenvalue(); }
    virtual SEXP pointer() const {
        return component_handle(std::make_shared<MviGaussianModule>(*this));
    }
};
class MviPoissonModule : public MviPoisson<double> {
public:
    MviPoissonModule() : MviPoisson<double>() {}
    MviPoissonModule(double rate_penalty) : MviPoisson<double>(rate_penalty) {}
    virtual double rate_penalty() const override { return MviPoisson<double>::rate_penalty(); }
    virtual SEXP pointer() const {
        return component_handle(std::make_shared<MviPoissonModule>(*this));
    }
};
class MviExponentialModule : public MviExponential<double> {
public:
    MviExponentialModule() : MviExponential<double>() {}
    MviExponentialModule(double min_scale) : MviExponential<double>(min_scale) {}
    MviExponentialModule(double min_scale, double rate_penalty) : MviExponential<double>(min_scale, rate_penalty) {}
    virtual double rate_penalty() const override { return MviExponential<double>::rate_penalty(); }
    virtual SEXP pointer() const {
        return component_handle(std::make_shared<MviExponentialModule>(*this));
    }
};
class MviLogNormalModule : public MviLogNormal<double> {
public:
    MviLogNormalModule() : MviLogNormal<double>() {}
    MviLogNormalModule(double min_variance) : MviLogNormal<double>(min_variance) {}
    MviLogNormalModule(double min_variance, double prec_penalty) : MviLogNormal<double>(min_variance, prec_penalty) {}
    virtual double prec_penalty() const override { return MviLogNormal<double>::prec_penalty(); }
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
    MviBetaModule(double max_conc) : MviBeta<double>(max_conc) {}
    virtual SEXP pointer() const {
        return component_handle(std::make_shared<MviBetaModule>(*this));
    }
};
class MviGammaModule : public MviGamma<double> {
public:
    MviGammaModule() : MviGamma<double>() {}
    MviGammaModule(Rcpp::NumericVector shape, double max_shape, double min_scale) : MviGamma<double>(Rcpp::as<arma::vec>(shape), max_shape, min_scale) {}
    MviGammaModule(Rcpp::NumericVector shape, double max_shape, double min_scale, double rate_penalty) : MviGamma<double>(Rcpp::as<arma::vec>(shape), max_shape, min_scale, rate_penalty) {}
    virtual double rate_penalty() const override { return MviGamma<double>::rate_penalty(); }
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
    MviNegativeBinomialModule(Rcpp::NumericVector size, double max_size) : MviNegativeBinomial<double>(Rcpp::as<arma::vec>(size), max_size) {}
    MviNegativeBinomialModule(Rcpp::NumericVector size, double max_size, double prob_penalty) : MviNegativeBinomial<double>(Rcpp::as<arma::vec>(size), max_size, prob_penalty) {}
    virtual double prob_penalty() const override { return MviNegativeBinomial<double>::prob_penalty(); }
    virtual SEXP pointer() const {
        return component_handle(std::make_shared<MviNegativeBinomialModule>(*this));
    }
};
class MviGeometricModule : public MviGeometric<double> {
public:
    MviGeometricModule() : MviGeometric<double>() {}
    MviGeometricModule(double prob_penalty) : MviGeometric<double>(prob_penalty) {}
    virtual double prob_penalty() const override { return MviGeometric<double>::prob_penalty(); }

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
    MviDirichletModule(double max_conc) : MviDirichlet<double>(max_conc) {}
    virtual SEXP pointer() const {
        return component_handle(std::make_shared<MviDirichletModule>(*this));
    }
};
class MviMultinomialModule : public MviMultinomial<double> {
public:
    MviMultinomialModule() : MviMultinomial<double>() {}
    MviMultinomialModule(double prob_penalty) : MviMultinomial<double>(prob_penalty) {}
    virtual double prob_penalty() const override { return MviMultinomial<double>::prob_penalty(); }

    virtual SEXP pointer() const {
        return component_handle(std::make_shared<MviMultinomialModule>(*this));
    }
};
class MviBetaBinomialModule : public MviBetaBinomial<double> {
public:
    MviBetaBinomialModule() : MviBetaBinomial<double>() {}
    MviBetaBinomialModule(double max_conc) : MviBetaBinomial<double>(max_conc) {}
    virtual SEXP pointer() const {
        return component_handle(std::make_shared<MviBetaBinomialModule>(*this));
    }
};
class MviDirichletMultinomialModule : public MviDirichletMultinomial<double> {
public:
    MviDirichletMultinomialModule() : MviDirichletMultinomial<double>() {}
    MviDirichletMultinomialModule(double max_conc) : MviDirichletMultinomial<double>(max_conc) {}
    virtual SEXP pointer() const {
        return component_handle(std::make_shared<MviDirichletMultinomialModule>(*this));
    }
};
class MviLaplaceModule : public MviLaplace<double> {
public:
    MviLaplaceModule() : MviLaplace<double>() {}
    MviLaplaceModule(double min_scale) : MviLaplace<double>(min_scale) {}
    MviLaplaceModule(double min_scale, double rate_penalty) : MviLaplace<double>(min_scale, rate_penalty) {}
    virtual double rate_penalty() const override { return MviLaplace<double>::rate_penalty(); }
    virtual SEXP pointer() const {
        return component_handle(std::make_shared<MviLaplaceModule>(*this));
    }
};
class MviHalfNormalModule : public MviHalfNormal<double> {
public:
    MviHalfNormalModule() : MviHalfNormal<double>() {}
    MviHalfNormalModule(double min_scale) : MviHalfNormal<double>(min_scale) {}
    MviHalfNormalModule(double min_scale, double prec_penalty) : MviHalfNormal<double>(min_scale, prec_penalty) {}
    virtual double prec_penalty() const override { return MviHalfNormal<double>::prec_penalty(); }
    virtual SEXP pointer() const {
        return component_handle(std::make_shared<MviHalfNormalModule>(*this));
    }
};
class MviHalfTModule : public MviHalfT<double> {
public:
    MviHalfTModule() : MviHalfT<double>() {}
    MviHalfTModule(Rcpp::NumericVector arg0, double arg1) : MviHalfT<double>(Rcpp::as<arma::vec>(arg0), arg1) {}
    virtual SEXP pointer() const {
        return component_handle(std::make_shared<MviHalfTModule>(*this));
    }
};
class MviHalfCauchyModule : public MviHalfCauchy<double> {
public:
    MviHalfCauchyModule() : MviHalfCauchy<double>() {}
    MviHalfCauchyModule(double arg0) : MviHalfCauchy<double>(arg0) {}
    virtual SEXP pointer() const {
        return component_handle(std::make_shared<MviHalfCauchyModule>(*this));
    }
};
class MviRayleighModule : public MviRayleigh<double> {
public:
    MviRayleighModule() : MviRayleigh<double>() {}
    MviRayleighModule(double min_scale) : MviRayleigh<double>(min_scale) {}
    MviRayleighModule(double min_scale, double prec_penalty) : MviRayleigh<double>(min_scale, prec_penalty) {}
    virtual double prec_penalty() const override { return MviRayleigh<double>::prec_penalty(); }
    virtual SEXP pointer() const {
        return component_handle(std::make_shared<MviRayleighModule>(*this));
    }
};
class MviWaldModule : public MviWald<double> {
public:
    MviWaldModule() : MviWald<double>() {}
    MviWaldModule(double max_shape, double min_mean) : MviWald<double>(max_shape, min_mean) {}
    MviWaldModule(double max_shape, double min_mean, double shape_penalty) : MviWald<double>(max_shape, min_mean, shape_penalty) {}
    virtual double shape_penalty() const override { return MviWald<double>::shape_penalty(); }
    virtual SEXP pointer() const {
        return component_handle(std::make_shared<MviWaldModule>(*this));
    }
};
class MviParetoModule : public MviPareto<double> {
public:
    MviParetoModule() : MviPareto<double>() {}
    MviParetoModule(double max_shape) : MviPareto<double>(max_shape) {}
    MviParetoModule(double max_shape, double shape_penalty) : MviPareto<double>(max_shape, shape_penalty) {}
    virtual double shape_penalty() const override { return MviPareto<double>::shape_penalty(); }
    virtual SEXP pointer() const {
        return component_handle(std::make_shared<MviParetoModule>(*this));
    }
};
class MviPowerModule : public MviPower<double> {
public:
    MviPowerModule() : MviPower<double>() {}
    MviPowerModule(double max_shape) : MviPower<double>(max_shape) {}
    MviPowerModule(double max_shape, double shape_penalty) : MviPower<double>(max_shape, shape_penalty) {}
    virtual double shape_penalty() const override { return MviPower<double>::shape_penalty(); }
    virtual SEXP pointer() const {
        return component_handle(std::make_shared<MviPowerModule>(*this));
    }
};
class MviGumbelModule : public MviGumbel<double> {
public:
    MviGumbelModule() : MviGumbel<double>() {}
    MviGumbelModule(double arg0) : MviGumbel<double>(arg0) {}
    virtual SEXP pointer() const {
        return component_handle(std::make_shared<MviGumbelModule>(*this));
    }
};
class MviKumaraswamyModule : public MviKumaraswamy<double> {
public:
    MviKumaraswamyModule() : MviKumaraswamy<double>() {}
    MviKumaraswamyModule(double max_shape) : MviKumaraswamy<double>(max_shape) {}
    MviKumaraswamyModule(double max_shape, double shape2_penalty) : MviKumaraswamy<double>(max_shape, shape2_penalty) {}
    virtual double shape2_penalty() const override { return MviKumaraswamy<double>::shape2_penalty(); }
    virtual SEXP pointer() const {
        return component_handle(std::make_shared<MviKumaraswamyModule>(*this));
    }
};
class MviInverseGammaModule : public MviInverseGamma<double> {
public:
    MviInverseGammaModule() : MviInverseGamma<double>() {}
    MviInverseGammaModule(double max_shape, double min_scale) : MviInverseGamma<double>(max_shape, min_scale) {}
    MviInverseGammaModule(double max_shape, double min_scale, double scale_penalty) : MviInverseGamma<double>(max_shape, min_scale, scale_penalty) {}
    virtual double scale_penalty() const override { return MviInverseGamma<double>::scale_penalty(); }
    virtual SEXP pointer() const {
        return component_handle(std::make_shared<MviInverseGammaModule>(*this));
    }
};
class MviInverseChiSquaredModule : public MviInverseChiSquared<double> {
public:
    MviInverseChiSquaredModule() : MviInverseChiSquared<double>() {}
    MviInverseChiSquaredModule(double arg0) : MviInverseChiSquared<double>(arg0) {}
    virtual SEXP pointer() const {
        return component_handle(std::make_shared<MviInverseChiSquaredModule>(*this));
    }
};
class MviFrechetModule : public MviFrechet<double> {
public:
    MviFrechetModule() : MviFrechet<double>() {}
    MviFrechetModule(double arg0, double arg1) : MviFrechet<double>(arg0, arg1) {}
    virtual SEXP pointer() const {
        return component_handle(std::make_shared<MviFrechetModule>(*this));
    }
};
class MviBetaPrimeModule : public MviBetaPrime<double> {
public:
    MviBetaPrimeModule() : MviBetaPrime<double>() {}
    MviBetaPrimeModule(double arg0) : MviBetaPrime<double>(arg0) {}
    virtual SEXP pointer() const {
        return component_handle(std::make_shared<MviBetaPrimeModule>(*this));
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
