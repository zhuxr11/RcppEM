#ifndef RCPPEM_EXTRA_FAMILIES_H
#define RCPPEM_EXTRA_FAMILIES_H
#include "numerical_families.h"
#include <extraDistr.h>

namespace RcppEM {
namespace detail {
inline Rcpp::NumericVector extra_value(double x) { return Rcpp::NumericVector::create(x); }
inline Rcpp::NumericVector extra_parameter(const Parameters& p, const char* key, arma::uword j) {
    return extra_value(matrix_parameter(p, key)[j]);
}
template<class Scalar>
double weighted_median(const arma::Mat<Scalar>& x, arma::uword j, const arma::vec& q) {
    std::vector<std::pair<double, double>> values;
    long double total = 0, cumulative = 0;
    for (arma::uword i = 0; i < q.n_elem; ++i) if (q[i] > 0) {
        values.emplace_back(static_cast<double>(x(i,j)), q[i]); total += q[i];
    }
    std::sort(values.begin(), values.end());
    for (const auto& value : values) {
        cumulative += value.second;
        if (cumulative >= total / 2) return value.first;
    }
    return values.back().first;
}
template<class Scalar>
double weighted_rms(const arma::Mat<Scalar>& x, arma::uword j, const arma::vec& q) {
    long double total = 0, square = 0;
    for (arma::uword i = 0; i < q.n_elem; ++i) if (q[i] > 0) {
        const long double value = x(i,j);
        square += static_cast<long double>(q[i]) * value * value; total += q[i];
    }
    return static_cast<double>(std::sqrt(square / total));
}
} // namespace detail

// Bernoulli shares the weighted probability/prior update with binomial,
// but has its own binary support and extraDistr likelihood.
template<class Scalar = std::int64_t>
class MviBernoulli : public MviBinomial<Scalar> {
public:
    using MviBinomial<Scalar>::MviBinomial;
    virtual std::string name() const override { return "MviBernoulli"; }
    virtual Scalar trial_count(const Data<arma::Mat<Scalar>>&,
            arma::uword, arma::uword) const override { return Scalar(1); }
    virtual void validate_data(const Data<arma::Mat<Scalar>>& d) const override {
        require(d.x.n_rows > 0 && d.x.n_cols > 0, "Bernoulli data must be a nonempty matrix.");
        require(d.trials.n_elem == 0, "Trial counts N do not apply to a Bernoulli model.");
        for (const auto x : d.x)
            require(x == Scalar(0) || x == Scalar(1), "Bernoulli observations must be 0 or 1.");
    }
    virtual arma::vec log_density(const Data<arma::Mat<Scalar>>& d, const Parameters& p) const override {
        arma::vec answer(d.x.n_rows, arma::fill::zeros);
        Rcpp::NumericVector x(d.x.n_rows);
        for (arma::uword j = 0; j < d.x.n_cols; ++j) {
            for (arma::uword i = 0; i < d.x.n_rows; ++i) x[i] = d.x(i,j);
            const Rcpp::NumericVector values = extraDistr::cpp_dbern(
                x, detail::extra_parameter(p, "probability", j), true);
            for (arma::uword i = 0; i < d.x.n_rows; ++i) answer[i] += values[i];
        }
        return answer;
    }
};

// extraDistr exports vectorized DLL callables, not scalar Rmath entry points.
// Call once per feature during likelihood evaluation, not once per cell.
template<class Scalar, template<class> class Parent = IndependentMatrix>
class ExtraDensity : public Parent<Scalar> {
public:
    using Parent<Scalar>::Parent;
    virtual Rcpp::NumericVector native_log_density(const Rcpp::NumericVector&,
            const Parameters&, arma::uword) const = 0;
    virtual double scalar_log_density(double x, const Parameters& p, arma::uword j) const override {
        if (!this->supported(x)) return -std::numeric_limits<double>::infinity();
        return native_log_density(detail::extra_value(x), p, j)[0];
    }
    virtual arma::vec log_density(const Data<arma::Mat<Scalar>>& d, const Parameters& p) const override {
        arma::vec answer(d.x.n_rows, arma::fill::zeros);
        Rcpp::NumericVector x(d.x.n_rows);
        for (arma::uword j = 0; j < d.x.n_cols; ++j) {
            for (arma::uword i = 0; i < d.x.n_rows; ++i) x[i] = d.x(i,j);
            const Rcpp::NumericVector values = native_log_density(x, p, j);
            for (arma::uword i = 0; i < d.x.n_rows; ++i) answer[i] += values[i];
        }
        for (arma::uword i = 0; i < d.x.n_rows; ++i)
            if (!this->row_supported(d, i)) answer[i] = -std::numeric_limits<double>::infinity();
        return answer;
    }
};

template<class Scalar = double>
class MviLaplace : public ExtraDensity<Scalar> {
    detail::GammaPenalty conjugate_prior_;
    double minimum_;
public:
    explicit MviLaplace(double min_scale = 1e-8, double rate_penalty = 0)
        : conjugate_prior_(rate_penalty), minimum_(detail::positive_bound(min_scale, "min_scale")) {}
    virtual double rate_penalty() const { return conjugate_prior_.strength(); }
    virtual double log_penalty(const Parameters& p) const override {
        return conjugate_prior_.value(matrix_parameter(p, "scale"), -1);
    }
    virtual void update_empty_parameters(const Data<arma::Mat<Scalar>>&,
            Parameters& p, const Parameters& held) const override {
        if (rate_penalty() > 0 && !held.count("scale"))
            std::get<arma::mat>(p["scale"]).fill(std::max(1.0, minimum_));
    }
    virtual std::string name() const override { return "MviLaplace"; }
    virtual bool supported(double) const override { return true; }
    virtual bool uses_previous_parameters(const Data<arma::Mat<Scalar>>&, const arma::vec& q) const override { return arma::accu(q) == 0; }
    virtual std::vector<std::string> parameter_names() const override { return {"location", "scale"}; }
    virtual Parameters initial_parameters(const Data<arma::Mat<Scalar>>& d) const override {
        return {{"location", detail::column(d.x.n_cols, 0)}, {"scale", detail::column(d.x.n_cols, std::max(1.0, minimum_))}};
    }
    virtual void validate_feature(const Parameters& p, arma::uword j) const override {
        require(matrix_parameter(p, "scale")[j] >= minimum_, "Laplace scale violates min_scale.");
    }
    virtual Rcpp::NumericVector native_log_density(const Rcpp::NumericVector& x, const Parameters& p, arma::uword j) const override {
        return extraDistr::cpp_dlaplace(x, detail::extra_parameter(p,"location",j), detail::extra_parameter(p,"scale",j), true);
    }
    virtual void update_feature(const Data<arma::Mat<Scalar>>& d, const arma::vec& q, arma::uword j, Parameters& p) const override {
        update_free_feature(d,q,j,p,{});
    }
    virtual void update_free_feature(const Data<arma::Mat<Scalar>>& d, const arma::vec& q, arma::uword j, Parameters& p, const Parameters& held) const override {
        double& mu = std::get<arma::mat>(p["location"])[j];
        if (!held.count("location")) mu = detail::weighted_median(d.x,j,q);
        if (!held.count("scale")) std::get<arma::mat>(p["scale"])[j] = std::max(minimum_,
            conjugate_prior_.mode(arma::accu(q), detail::weighted_average(d.x,j,q,[&](double x) { return std::abs(x-mu); }), 1));
    }
};

template<class Scalar = double>
class MviHalfNormal : public ExtraDensity<Scalar> {
protected:
    detail::GammaPenalty conjugate_prior_;
protected:
    double minimum_;
public:
    explicit MviHalfNormal(double min_scale = 1e-8, double prec_penalty = 0)
        : conjugate_prior_(prec_penalty, "prec_penalty"), minimum_(detail::positive_bound(min_scale, "min_scale")) {}
    virtual double prec_penalty() const { return conjugate_prior_.strength(); }
    virtual double log_penalty(const Parameters& p) const override {
        return conjugate_prior_.value(matrix_parameter(p, "scale"), -2);
    }
    virtual void update_empty_parameters(const Data<arma::Mat<Scalar>>&,
            Parameters& p, const Parameters& held) const override {
        if (prec_penalty() > 0 && !held.count("scale"))
            std::get<arma::mat>(p["scale"]).fill(std::max(1.0, minimum_));
    }
    virtual std::string name() const override { return "MviHalfNormal"; }
    virtual bool supported(double x) const override { return x >= 0; }
    virtual bool uses_previous_parameters(const Data<arma::Mat<Scalar>>&, const arma::vec& q) const override { return arma::accu(q) == 0 && prec_penalty() == 0; }
    virtual std::vector<std::string> parameter_names() const override { return {"scale"}; }
    virtual Parameters initial_parameters(const Data<arma::Mat<Scalar>>& d) const override {
        return {{"scale", detail::column(d.x.n_cols, std::max(1.0, minimum_))}};
    }
    virtual void validate_feature(const Parameters& p, arma::uword j) const override {
        require(matrix_parameter(p,"scale")[j] >= minimum_, this->name() + " scale violates min_scale.");
    }
    virtual Rcpp::NumericVector native_log_density(const Rcpp::NumericVector& x, const Parameters& p, arma::uword j) const override {
        return extraDistr::cpp_dhnorm(x,detail::extra_parameter(p,"scale",j),true);
    }
    virtual double penalized_scale(const Data<arma::Mat<Scalar>>& d,
            const arma::vec& q, arma::uword j, double log_coefficient) const {
        const double rms = detail::weighted_rms(d.x,j,q);
        if (prec_penalty() == 0) return rms / std::sqrt(2 * log_coefficient);
        const long double weight = arma::accu(q), r = prec_penalty();
        return static_cast<double>(std::sqrt((weight * rms * rms / 2 + r) /
                                            (weight * log_coefficient + r)));
    }
    virtual void update_feature(const Data<arma::Mat<Scalar>>& d, const arma::vec& q, arma::uword j, Parameters& p) const override {
        std::get<arma::mat>(p["scale"])[j] = std::max(minimum_, penalized_scale(d, q, j, 0.5));
    }
};

template<class Scalar = double>
class MviRayleigh : public MviHalfNormal<Scalar> {
public:
    using MviHalfNormal<Scalar>::MviHalfNormal;
    virtual std::string name() const override { return "MviRayleigh"; }
    virtual bool supported(double x) const override { return x > 0; }
    virtual Rcpp::NumericVector native_log_density(const Rcpp::NumericVector& x, const Parameters& p, arma::uword j) const override {
        return extraDistr::cpp_drayleigh(x,detail::extra_parameter(p,"scale",j),true);
    }
    virtual void update_feature(const Data<arma::Mat<Scalar>>& d, const arma::vec& q, arma::uword j, Parameters& p) const override {
        std::get<arma::mat>(p["scale"])[j] = std::max(this->minimum_,this->penalized_scale(d,q,j,1));
    }
};

template<class Scalar = double>
class MviHalfT : public MviHalfNormal<Scalar> {
    arma::vec df_;
public:
    explicit MviHalfT(arma::vec df = arma::vec{4}, double min_scale = 1e-8)
        : MviHalfNormal<Scalar>(min_scale), df_(std::move(df)) {
        detail::fixed_positive(df_, "df"); require(df_.n_elem > 0, "df must not be empty.");
    }
    virtual std::string name() const override { return "MviHalfT"; }
    virtual bool uses_previous_parameters(const Data<arma::Mat<Scalar>>&, const arma::vec&) const override { return true; }
    virtual void validate_data(const Data<arma::Mat<Scalar>>& d) const override {
        MviHalfNormal<Scalar>::validate_data(d); detail::feature_shape(df_, d.x.n_cols, "df");
    }
    virtual Rcpp::NumericVector native_log_density(const Rcpp::NumericVector& x, const Parameters& p, arma::uword j) const override {
        return extraDistr::cpp_dht(x,detail::extra_value(detail::feature_value(df_,j)),detail::extra_parameter(p,"scale",j),true);
    }
    virtual void update_feature(const Data<arma::Mat<Scalar>>& d, const arma::vec& q, arma::uword j, Parameters& p) const override {
        const long double s = matrix_parameter(p,"scale")[j], nu = detail::feature_value(df_,j);
        long double sum = 0, total = 0;
        for (arma::uword i=0; i<q.n_elem; ++i) if (q[i] > 0) {
            const long double x = d.x(i,j), z = x/s;
            sum += q[i] * (nu+1) * x*x / (nu+z*z); total += q[i];
        }
        std::get<arma::mat>(p["scale"])[j] = std::max(this->minimum_,static_cast<double>(std::sqrt(sum/total)));
    }
};
template<class Scalar = double>
class MviHalfCauchy : public MviHalfT<Scalar> {
public:
    explicit MviHalfCauchy(double min_scale=1e-8) : MviHalfT<Scalar>(arma::vec{1},min_scale) {}
    virtual std::string name() const override { return "MviHalfCauchy"; }
    virtual Rcpp::NumericVector native_log_density(const Rcpp::NumericVector& x, const Parameters& p, arma::uword j) const override {
        return extraDistr::cpp_dhcauchy(x,detail::extra_parameter(p,"scale",j),true);
    }
};

template<class Scalar = double>
class MviWald : public ExtraDensity<Scalar> {
    detail::GammaPenalty conjugate_prior_;
    double maximum_, minimum_;
public:
    explicit MviWald(double max_shape=1e6, double min_mean=1e-8, double shape_penalty=0)
        : conjugate_prior_(shape_penalty, "shape_penalty"), maximum_(max_shape), minimum_(detail::positive_bound(min_mean,"min_mean")) { detail::check_upper(max_shape,"max_shape"); }
    virtual double shape_penalty() const { return conjugate_prior_.strength(); }
    virtual double log_penalty(const Parameters& p) const override {
        return conjugate_prior_.value(matrix_parameter(p, "shape"), 1);
    }
    virtual void update_empty_parameters(const Data<arma::Mat<Scalar>>&,
            Parameters& p, const Parameters& held) const override {
        if (shape_penalty() > 0 && !held.count("shape"))
            std::get<arma::mat>(p["shape"]).fill(1.0);
    }
    virtual std::string name() const override { return "MviWald"; }
    virtual bool supported(double x) const override { return x > 0; }
    virtual bool uses_previous_parameters(const Data<arma::Mat<Scalar>>&, const arma::vec& q) const override { return arma::accu(q) == 0; }
    virtual std::vector<std::string> parameter_names() const override { return {"mean","shape"}; }
    virtual Parameters initial_parameters(const Data<arma::Mat<Scalar>>& d) const override {
        return {{"mean",detail::column(d.x.n_cols,std::max(1.0,minimum_))},{"shape",detail::column(d.x.n_cols,1)}};
    }
    virtual void validate_feature(const Parameters& p, arma::uword j) const override {
        require(matrix_parameter(p,"mean")[j]>=minimum_,"Wald mean violates min_mean.");
        const double a=matrix_parameter(p,"shape")[j];
        require(a>0 && a<=maximum_,"Wald shape must be positive and at most max_shape.");
    }
    virtual Rcpp::NumericVector native_log_density(const Rcpp::NumericVector& x, const Parameters& p, arma::uword j) const override {
        return extraDistr::cpp_dwald(x,detail::extra_parameter(p,"mean",j),detail::extra_parameter(p,"shape",j),true);
    }
    virtual void update_feature(const Data<arma::Mat<Scalar>>& d, const arma::vec& q, arma::uword j, Parameters& p) const override { update_free_feature(d,q,j,p,{}); }
    virtual void update_free_feature(const Data<arma::Mat<Scalar>>& d, const arma::vec& q, arma::uword j, Parameters& p, const Parameters& held) const override {
        double& mu=std::get<arma::mat>(p["mean"])[j];
        if(!held.count("mean")) mu=std::max(minimum_,detail::weighted_mean(d.x,j,q));
        if(!held.count("shape")) {
            const double v=detail::weighted_average(d.x,j,q,[&](double x) { const double z=(x-mu)/mu; return z*z/x; });
            std::get<arma::mat>(p["shape"])[j]=v==0 && shape_penalty()==0 ? maximum_ : std::min(maximum_,conjugate_prior_.mode(arma::accu(q),0.5,v/2));
        }
    }
};

template<class Scalar = double>
class MviPareto : public ExtraDensity<Scalar> {
    detail::GammaPenalty conjugate_prior_;
    double maximum_;
protected:
    virtual bool upper_support() const { return false; }
public:
    explicit MviPareto(double max_shape=1e6, double shape_penalty=0) : conjugate_prior_(shape_penalty, "shape_penalty"), maximum_(max_shape) { detail::check_upper(max_shape,"max_shape"); }
    virtual double shape_penalty() const { return conjugate_prior_.strength(); }
    virtual double log_penalty(const Parameters& p) const override {
        return conjugate_prior_.value(matrix_parameter(p, "shape"), 1);
    }
    virtual void update_empty_parameters(const Data<arma::Mat<Scalar>>&,
            Parameters& p, const Parameters& held) const override {
        if (shape_penalty() > 0 && !held.count("shape"))
            std::get<arma::mat>(p["shape"]).fill(1.0);
    }
    virtual std::string name() const override { return "MviPareto"; }
    virtual bool supported(double x) const override { return x > 0; }
    virtual bool uses_previous_parameters(const Data<arma::Mat<Scalar>>&,const arma::vec& q) const override { return arma::accu(q)==0; }
    virtual std::vector<std::string> parameter_names() const override { return {"shape","scale"}; }
    virtual Parameters initial_parameters(const Data<arma::Mat<Scalar>>& d) const override {
        return {{"shape",detail::column(d.x.n_cols,1)},{"scale",detail::column(d.x.n_cols,1)}};
    }
    virtual void validate_feature(const Parameters& p, arma::uword j) const override {
        require(matrix_parameter(p,"shape")[j]>0 && matrix_parameter(p,"shape")[j]<=maximum_, this->name()+" shape must be positive and at most max_shape.");
        require(matrix_parameter(p,"scale")[j]>0, this->name()+" scale must be positive.");
    }
    virtual Rcpp::NumericVector native_log_density(const Rcpp::NumericVector& x, const Parameters& p, arma::uword j) const override {
        return extraDistr::cpp_dpareto(x,detail::extra_parameter(p,"shape",j),detail::extra_parameter(p,"scale",j),true);
    }
    virtual arma::vec fixed_initialization_weights(const Data<arma::Mat<Scalar>>& d, arma::vec q, const Parameters& held) const override {
        q=ExtraDensity<Scalar>::fixed_initialization_weights(d,std::move(q),held);
        if(held.count("scale")) for(arma::uword i=0;i<q.n_elem;++i) for(arma::uword j=0;j<d.x.n_cols;++j) {
            const double s=matrix_parameter(held,"scale")[j];
            if(upper_support() ? d.x(i,j)>s : d.x(i,j)<s) q[i]=0;
        }
        return q;
    }
    virtual void update_feature(const Data<arma::Mat<Scalar>>& d,const arma::vec& q,arma::uword j,Parameters& p) const override { update_free_feature(d,q,j,p,{}); }
    virtual void update_free_feature(const Data<arma::Mat<Scalar>>& d,const arma::vec& q,arma::uword j,Parameters& p,const Parameters& held) const override {
        double endpoint=upper_support() ? 0 : std::numeric_limits<double>::infinity();
        for(arma::uword i=0;i<q.n_elem;++i) if(q[i]>0) endpoint=upper_support() ? std::max(endpoint,static_cast<double>(d.x(i,j))) : std::min(endpoint,static_cast<double>(d.x(i,j)));
        double& s=std::get<arma::mat>(p["scale"])[j];
        if(!held.count("scale")) s=endpoint;
        require(upper_support() ? endpoint<=s : endpoint>=s, "Positive responsibility outside fixed support bound.");
        if(!held.count("shape")) {
            const double meanlog=detail::weighted_average(d.x,j,q,[&](double x) {
                return std::max(0.0,upper_support() ? std::log(s)-std::log(x) : std::log(x)-std::log(s)); });
            std::get<arma::mat>(p["shape"])[j]=meanlog==0 && shape_penalty()==0 ? maximum_ : std::min(maximum_,conjugate_prior_.mode(arma::accu(q),1,meanlog));
        }
    }
};
template<class Scalar = double>
class MviPower : public MviPareto<Scalar> {
protected:
    virtual bool upper_support() const override { return true; }
public:
    using MviPareto<Scalar>::MviPareto;
    virtual std::string name() const override { return "MviPower"; }
    virtual Rcpp::NumericVector native_log_density(const Rcpp::NumericVector& x,const Parameters& p,arma::uword j) const override {
        Rcpp::NumericVector out = extraDistr::cpp_dpower(x,detail::extra_parameter(p,"scale",j),detail::extra_parameter(p,"shape",j),true);
        // Include the support endpoint by its continuous limit for the scale MLE.
        const double scale=matrix_parameter(p,"scale")[j], shape=matrix_parameter(p,"shape")[j];
        for (R_xlen_t i=0; i<x.size(); ++i) if (x[i]==scale) out[i]=std::log(shape)-std::log(scale);
        return out;
    }
};

template<class Scalar = double>
class MviInverseGamma : public ExtraDensity<Scalar> {
    detail::GammaPenalty conjugate_prior_;
    double maximum_, minimum_;
public:
    explicit MviInverseGamma(double max_shape=1e6,double min_scale=1e-8, double scale_penalty=0)
        : conjugate_prior_(scale_penalty, "scale_penalty"), maximum_(max_shape),minimum_(detail::positive_bound(min_scale,"min_scale")) { detail::check_upper(max_shape,"max_shape"); }
    virtual double scale_penalty() const { return conjugate_prior_.strength(); }
    virtual double log_penalty(const Parameters& p) const override {
        return conjugate_prior_.value(matrix_parameter(p, "scale"), 1);
    }
    virtual void update_empty_parameters(const Data<arma::Mat<Scalar>>&,
            Parameters& p, const Parameters& held) const override {
        if (scale_penalty() > 0 && !held.count("scale"))
            std::get<arma::mat>(p["scale"]).fill(std::max(1.0, minimum_));
    }
    virtual std::string name() const override { return "MviInverseGamma"; }
    virtual bool uses_previous_free_parameters(const Data<arma::Mat<Scalar>>&,const arma::vec& q,const Parameters& held) const override { return arma::accu(q)==0 || !held.count("shape"); }
    virtual bool supported(double x) const override { return x>0; }
    virtual std::vector<std::string> parameter_names() const override { return {"shape","scale"}; }
    virtual Parameters initial_parameters(const Data<arma::Mat<Scalar>>& d) const override {
        return {{"shape",detail::column(d.x.n_cols,1)},{"scale",detail::column(d.x.n_cols,std::max(1.0,minimum_))}};
    }
    virtual void validate_feature(const Parameters& p,arma::uword j) const override {
        const double a=matrix_parameter(p,"shape")[j];
        require(a>=1e-8 && a<=maximum_,"Inverse-gamma shape violates [1e-8, max_shape].");
        require(matrix_parameter(p,"scale")[j]>=minimum_,"Inverse-gamma scale violates min_scale.");
    }
    virtual Rcpp::NumericVector native_log_density(const Rcpp::NumericVector& x,const Parameters& p,arma::uword j) const override {
        // Like extraDistr::dinvgamma in R, convert inverse-gamma scale to Gamma scale.
        return extraDistr::cpp_dinvgamma(x,detail::extra_parameter(p,"shape",j),detail::extra_value(1/matrix_parameter(p,"scale")[j]),true);
    }
    virtual void update_feature(const Data<arma::Mat<Scalar>>& d,const arma::vec& q,arma::uword j,Parameters& p) const override { update_free_feature(d,q,j,p,{}); }
    virtual void update_free_feature(const Data<arma::Mat<Scalar>>& d,const arma::vec& q,arma::uword j,Parameters& p,const Parameters& held) const override {
        const double m=detail::weighted_average(d.x,j,q,[](double x){return 1/x;});
        const double l=detail::weighted_average(d.x,j,q,[](double x){return std::log(x);});
        double& a=std::get<arma::mat>(p["shape"])[j]; double& b=std::get<arma::mat>(p["scale"])[j];
        const double weight=arma::accu(q), t=scale_penalty()/weight;
        auto scale_mode=[&](double shape){return conjugate_prior_.mode(weight,shape,m);};
        auto scale=[&](double shape){return held.count("scale") ? b : std::max(minimum_,scale_mode(shape));};
        if(!held.count("shape")) a=detail::newton_maximize(a,1e-8,maximum_,[&](double shape){
            const double s=scale(shape);
            const double h=(!held.count("scale") && scale_mode(shape)>minimum_ ? 1/(shape+t) : 0)-R::trigamma(shape);
            return arma::vec{shape*std::log(s)-R::lgammafn(shape)-(shape+1)*l-s*m+t*(std::log(s)-s),std::log(s)-R::digamma(shape)-l,h};
        });
        if(!held.count("scale")) b=scale(a);
    }
};

template<class Scalar = double>
class MviInverseChiSquared : public ExtraDensity<Scalar> {
    double maximum_;
public:
    explicit MviInverseChiSquared(double max_df=1e6) : maximum_(max_df) { detail::check_upper(max_df,"max_df"); }
    virtual std::string name() const override { return "MviInverseChiSquared"; }
    virtual bool supported(double x) const override { return x>0; }
    virtual std::vector<std::string> parameter_names() const override { return {"df"}; }
    virtual Parameters initial_parameters(const Data<arma::Mat<Scalar>>& d) const override { return {{"df",detail::column(d.x.n_cols,1)}}; }
    virtual void validate_feature(const Parameters& p,arma::uword j) const override {
        const double df=matrix_parameter(p,"df")[j];
        require(df>=1e-8 && df<=maximum_,"Inverse-chi-squared df violates [1e-8, max_df].");
    }
    virtual Rcpp::NumericVector native_log_density(const Rcpp::NumericVector& x,const Parameters& p,arma::uword j) const override {
        return extraDistr::cpp_dinvgamma(x,detail::extra_value(matrix_parameter(p,"df")[j]/2),detail::extra_value(2),true);
    }
    virtual void update_feature(const Data<arma::Mat<Scalar>>& d,const arma::vec& q,arma::uword j,Parameters& p) const override {
        const double y=-detail::weighted_average(d.x,j,q,[](double x){return std::log(x);})-std::log(2.0);
        double& df=std::get<arma::mat>(p["df"])[j];
        df=detail::newton_maximize(df,1e-8,maximum_,[&](double v){
            return arma::vec{v*y/2-R::lgammafn(v/2),(y-R::digamma(v/2))/2,-R::trigamma(v/2)/4};
        });
    }
};

template<class Scalar = double>
class MviKumaraswamy : public ExtraDensity<Scalar> {
    detail::GammaPenalty conjugate_prior_;
    double maximum_;
public:
    explicit MviKumaraswamy(double max_shape=1e6, double shape2_penalty=0) : conjugate_prior_(shape2_penalty, "shape2_penalty"), maximum_(max_shape) { detail::check_upper(max_shape,"max_shape"); }
    virtual double shape2_penalty() const { return conjugate_prior_.strength(); }
    virtual double log_penalty(const Parameters& p) const override {
        return conjugate_prior_.value(matrix_parameter(p, "shape2"), 1);
    }
    virtual void update_empty_parameters(const Data<arma::Mat<Scalar>>&,
            Parameters& p, const Parameters& held) const override {
        if (shape2_penalty() > 0 && !held.count("shape2"))
            std::get<arma::mat>(p["shape2"]).fill(1.0);
    }
    virtual std::string name() const override { return "MviKumaraswamy"; }
    virtual bool uses_previous_free_parameters(const Data<arma::Mat<Scalar>>&,const arma::vec& q,const Parameters& held) const override { return arma::accu(q)==0 || !held.count("shape1"); }
    virtual bool supported(double x) const override { return x>0 && x<1; }
    virtual std::vector<std::string> parameter_names() const override { return {"shape1","shape2"}; }
    virtual Parameters initial_parameters(const Data<arma::Mat<Scalar>>& d) const override {
        return {{"shape1",detail::column(d.x.n_cols,1)},{"shape2",detail::column(d.x.n_cols,1)}};
    }
    virtual void validate_feature(const Parameters& p,arma::uword j) const override {
        for(const auto key: {"shape1","shape2"}) {
            const double a=matrix_parameter(p,key)[j];
            require(a>=1e-8 && a<=maximum_,"Kumaraswamy shapes violate [1e-8, max_shape].");
        }
    }
    virtual Rcpp::NumericVector native_log_density(const Rcpp::NumericVector& x,const Parameters& p,arma::uword j) const override {
        return extraDistr::cpp_dkumar(x,detail::extra_parameter(p,"shape1",j),detail::extra_parameter(p,"shape2",j),true);
    }
    virtual void update_feature(const Data<arma::Mat<Scalar>>& d,const arma::vec& q,arma::uword j,Parameters& p) const override { update_free_feature(d,q,j,p,{}); }
    virtual void update_free_feature(const Data<arma::Mat<Scalar>>& d,const arma::vec& q,arma::uword j,Parameters& p,const Parameters& held) const override {
        double& a=std::get<arma::mat>(p["shape1"])[j]; double& b=std::get<arma::mat>(p["shape2"])[j];
        const double l=detail::weighted_average(d.x,j,q,[](double x){return std::log(x);});
        auto logs=[&](double shape) { return detail::weighted_average(d.x,j,q,[&](double x){return std::log(-std::expm1(shape*std::log(x)));}); };
        if(!held.count("shape1")) a=detail::newton_maximize(a,1e-8,maximum_,[&](double shape){
            const double g=detail::weighted_average(d.x,j,q,[&](double x) { const double z=std::log(x), v=std::exp(shape*z); return v*z/(-std::expm1(shape*z)); });
            const double h=detail::weighted_average(d.x,j,q,[&](double x) { const double z=std::log(x), v=std::exp(shape*z), den=-std::expm1(shape*z); return v*z*z/(den*den); });
            return arma::vec{std::log(shape)+(shape-1)*l+(b-1)*logs(shape),1/shape+l-(b-1)*g,-1/(shape*shape)-(b-1)*h};
        });
        if(!held.count("shape2")) b=std::max(1e-8,std::min(maximum_,conjugate_prior_.mode(arma::accu(q),1,-logs(a))));
    }
};

template<class Scalar = double>
class MviBetaPrime : public ExtraDensity<Scalar,MviBeta> {
public:
    explicit MviBetaPrime(double max_conc=1e6) : ExtraDensity<Scalar,MviBeta>(max_conc) {}
    virtual std::string name() const override { return "MviBetaPrime"; }
    virtual bool supported(double x) const override { return x>0; }
    virtual Rcpp::NumericVector native_log_density(const Rcpp::NumericVector& x,const Parameters& p,arma::uword j) const override {
        return extraDistr::cpp_dbetapr(x,detail::extra_parameter(p,"shape1",j),detail::extra_parameter(p,"shape2",j),detail::extra_value(1),true);
    }
    virtual void update_feature(const Data<arma::Mat<Scalar>>& d,const arma::vec& q,arma::uword j,Parameters& p) const override { update_free_feature(d,q,j,p,{}); }
    virtual void update_free_feature(const Data<arma::Mat<Scalar>>& d,const arma::vec& q,arma::uword j,Parameters& p,const Parameters& held) const override {
        // Work with logs directly: x/(1+x) would round to one in the upper tail.
        const arma::vec logs{detail::weighted_average(d.x,j,q,[](double x){return x>1 ? -std::log1p(1/x) : std::log(x)-std::log1p(x);}),
                             detail::weighted_average(d.x,j,q,[](double x){return -std::log1p(x);})};
        if(!held.empty()) {
            const bool first=held.count("shape1"); const char* key=first ? "shape2" : "shape1";
            const double constant=matrix_parameter(p,first ? "shape1" : "shape2")[j], l=logs[first ? 1 : 0];
            double& a=std::get<arma::mat>(p[key])[j];
            a=detail::newton_maximize(a,std::numeric_limits<double>::denorm_min(),this->max_conc()-constant,[&](double v){
                return arma::vec{R::lgammafn(v+constant)-R::lgammafn(v)+(v-1)*l,
                    R::digamma(v+constant)-R::digamma(v)+l,R::trigamma(v+constant)-R::trigamma(v)};
            });
        } else {
            const arma::vec a=detail::dirichlet_estimate(logs,this->max_conc(),arma::vec{matrix_parameter(p,"shape1")[j],matrix_parameter(p,"shape2")[j]});
            std::get<arma::mat>(p["shape1"])[j]=a[0]; std::get<arma::mat>(p["shape2"])[j]=a[1];
        }
    }
};

template<class Scalar = double>
class MviGumbel : public MviLaplace<Scalar> {
    double minimum_;
public:
    explicit MviGumbel(double min_scale=1e-8) : MviLaplace<Scalar>(min_scale), minimum_(min_scale) {}
    virtual std::string name() const override { return "MviGumbel"; }
    virtual bool uses_previous_free_parameters(const Data<arma::Mat<Scalar>>&,const arma::vec& q,const Parameters& held) const override { return arma::accu(q)==0 || !held.count("scale"); }
    virtual bool uses_previous_parameters(const Data<arma::Mat<Scalar>>&,const arma::vec&) const override { return true; }
    virtual Rcpp::NumericVector native_log_density(const Rcpp::NumericVector& x,const Parameters& p,arma::uword j) const override {
        return extraDistr::cpp_dgumbel(x,detail::extra_parameter(p,"location",j),detail::extra_parameter(p,"scale",j),true);
    }
    virtual void update_free_feature(const Data<arma::Mat<Scalar>>& d,const arma::vec& q,arma::uword j,Parameters& p,const Parameters& held) const override {
        double& mu=std::get<arma::mat>(p["location"])[j]; double& s=std::get<arma::mat>(p["scale"])[j];
        double lo=std::numeric_limits<double>::infinity(),hi=-lo;
        for(arma::uword i=0;i<q.n_elem;++i) if(q[i]>0) {lo=std::min(lo,static_cast<double>(d.x(i,j))); hi=std::max(hi,static_cast<double>(d.x(i,j)));}
        const double mean=detail::weighted_mean(d.x,j,q), total=arma::accu(q);
        auto evaluate=[&](double v) {
            const double scale=std::exp(v);
            if(held.count("location")) {
                double value=0,g=0,h=0;
                for(arma::uword i=0;i<q.n_elem;++i) if(q[i]>0) {
                    const double z=(d.x(i,j)-mu)/scale,e=std::exp(-z),w=q[i]/total;
                    value+=w*(-v-z-e); g+=w*(-1+z*(1-e)); h+=w*(-z+z*(1-z)*e);
                }
                return arma::vec{value,g,h,mu};
            }
            long double weight=0,first=0,second=0;
            for(arma::uword i=0;i<q.n_elem;++i) if(q[i]>0) {
                const long double z=static_cast<double>(d.x(i,j))-lo, w=q[i]*std::exp(-z/scale);
                weight+=w; first+=w*z; second+=w*z*z;
            }
            const double loc=lo-scale*std::log(static_cast<double>(weight/total));
            const double tilted=static_cast<double>(first/weight), variance=std::max(0.0,static_cast<double>(second/weight)-tilted*tilted);
            const double diff=(mean-lo-tilted)/scale;
            return arma::vec{-v-(mean-loc)/scale-1,-1+diff,-diff-variance/(scale*scale),loc};
        };
        if(!held.count("scale")) {
            const double range=held.count("location") ? 2*std::max(std::abs(hi-mu),std::abs(lo-mu)) : hi-lo;
            const double upper=std::max({minimum_,s,range});
            s=std::max(minimum_,std::exp(detail::newton_maximize(std::log(s),std::log(minimum_),std::log(upper),evaluate)));
        }
        if(!held.count("location")) mu=evaluate(std::log(s))[3];
    }
};

template<class Scalar = double>
class MviFrechet : public ExtraDensity<Scalar> {
    double maximum_,minimum_;
public:
    explicit MviFrechet(double max_shape=1e6,double min_scale=1e-8)
        : maximum_(max_shape),minimum_(detail::positive_bound(min_scale,"min_scale")) { detail::check_upper(max_shape,"max_shape"); }
    virtual std::string name() const override { return "MviFrechet"; }
    virtual bool uses_previous_free_parameters(const Data<arma::Mat<Scalar>>&,const arma::vec& q,const Parameters& held) const override { return arma::accu(q)==0 || !held.count("shape"); }
    virtual bool supported(double x) const override { return x>0; }
    virtual std::vector<std::string> parameter_names() const override { return {"shape","scale"}; }
    virtual Parameters initial_parameters(const Data<arma::Mat<Scalar>>& d) const override {
        return {{"shape",detail::column(d.x.n_cols,1)},{"scale",detail::column(d.x.n_cols,std::max(1.0,minimum_))}};
    }
    virtual void validate_feature(const Parameters& p,arma::uword j) const override {
        const double a=matrix_parameter(p,"shape")[j];
        require(a>=1e-8 && a<=maximum_,"Frechet shape violates [1e-8, max_shape].");
        require(matrix_parameter(p,"scale")[j]>=minimum_,"Frechet scale violates min_scale.");
    }
    virtual Rcpp::NumericVector native_log_density(const Rcpp::NumericVector& x,const Parameters& p,arma::uword j) const override {
        return extraDistr::cpp_dfrechet(x,detail::extra_parameter(p,"shape",j),detail::extra_value(0),detail::extra_parameter(p,"scale",j),true);
    }
    virtual void update_feature(const Data<arma::Mat<Scalar>>& d,const arma::vec& q,arma::uword j,Parameters& p) const override { update_free_feature(d,q,j,p,{}); }
    virtual void update_free_feature(const Data<arma::Mat<Scalar>>& d,const arma::vec& q,arma::uword j,Parameters& p,const Parameters& held) const override {
        double& a=std::get<arma::mat>(p["shape"])[j]; double& s=std::get<arma::mat>(p["scale"])[j];
        const double l=detail::weighted_average(d.x,j,q,[](double x){return std::log(x);}), total=arma::accu(q);
        double maximum_log=-std::numeric_limits<double>::infinity();
        for(arma::uword i=0;i<q.n_elem;++i) if(q[i]>0) maximum_log=std::max(maximum_log,-std::log(static_cast<double>(d.x(i,j))));
        auto evaluate=[&](double shape) {
            long double weight=0,first=0,second=0;
            for(arma::uword i=0;i<q.n_elem;++i) if(q[i]>0) {
                const double u=-std::log(static_cast<double>(d.x(i,j)))-maximum_log;
                const long double w=q[i]*std::exp(shape*u);
                weight+=w; first+=w*u; second+=w*u*u;
            }
            const double centered=static_cast<double>(first/weight), u=maximum_log+centered;
            const double variance=std::max(0.0,static_cast<double>(second/weight)-centered*centered);
            const double logmoment=shape*maximum_log+std::log(static_cast<double>(weight/total));
            const double b=held.count("scale") ? std::log(s) : std::max(std::log(minimum_),-logmoment/shape);
            const double rho=std::exp(logmoment+shape*b), residual=b+u;
            const bool profile=!held.count("scale") && -logmoment/shape>std::log(minimum_);
            return arma::vec{std::log(shape)+shape*b-(shape+1)*l-rho,
                1/shape+b-l-rho*residual,-1/(shape*shape)-(profile ? variance : rho*(variance+residual*residual)),b};
        };
        if(!held.count("shape")) a=detail::newton_maximize(a,1e-8,maximum_,evaluate);
        if(!held.count("scale")) s=std::max(minimum_,std::exp(evaluate(a)[3]));
    }
};

} // namespace RcppEM
#endif
