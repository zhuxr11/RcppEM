// [[Rcpp::depends(RcppEM, RcppArmadillo, extraDistr)]]
// [[Rcpp::plugins(cpp17)]]
#include <RcppEM.h>

template<class Array>
class WarningShiftHooks : public RcppEM::Hooks<Array> {
    std::string key_;
    double shift_;
public:
    WarningShiftHooks(std::string key, double shift) : key_(key), shift_(shift) {}
    void before_m_step(arma::Col<double>&, std::vector<RcppEM::Parameters>& parameters,
            const RcppEM::Data<Array>&, const arma::Col<double>&,
            const arma::Mat<double>&, std::size_t) const override {
        for (auto& parameter : parameters) {
            auto found = parameter.find(key_);
            if (found == parameter.end()) continue;
            auto& value = std::get<arma::Mat<double>>(found->second);
            value += shift_;
            if constexpr (std::is_same<Array, arma::Cube<double>>::value)
                if (key_ == "probability")
                    for (arma::uword j = 0; j < value.n_cols; ++j)
                        value.col(j) /= arma::accu(value.col(j));
        }
    }
};

// [[Rcpp::export]]
Rcpp::RObject warning_shift_hooks(std::string parameter, double shift = 0.1, bool cube = false) {
    if (cube) return RcppEM::hooks_handle(
        std::make_shared<WarningShiftHooks<arma::Cube<double>>>(parameter, shift));
    return RcppEM::hooks_handle(
        std::make_shared<WarningShiftHooks<arma::Mat<double>>>(parameter, shift));
}

// Regression fixture: an extension can change the inherited update's dependence.
class MvPreviousMean : public RcppEM::MvGaussian<double> {
public:
    std::string name() const override { return "MvPreviousMean"; }
    bool uses_previous_parameters(const RcppEM::Data<arma::Mat<double>>&,
            const arma::Col<double>&) const override { return true; }
    void update_parameters(const RcppEM::Data<arma::Mat<double>>& data,
            const arma::Col<double>& q, RcppEM::Parameters& parameters) const override {
        const arma::Mat<double> previous = RcppEM::matrix_parameter(parameters, "mean");
        RcppEM::MvGaussian<double>::update_parameters(data, q, parameters);
        parameters["mean"] = previous;
    }
};

// [[Rcpp::export]]
Rcpp::RObject warning_old_gaussian() {
    return RcppEM::component_handle(std::make_shared<MvPreviousMean>());
}