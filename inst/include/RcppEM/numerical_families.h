#ifndef RCPPEM_NUMERICAL_FAMILIES_H
#define RCPPEM_NUMERICAL_FAMILIES_H
#include "independent.h"

namespace RcppEM {
template<class Scalar = double>
class MviGamma : public IndependentMatrix<Scalar> {
    detail::GammaPenalty conjugate_prior_;
    arma::vec fixed_shape_;
    double max_shape_, min_scale_;
public:
    explicit MviGamma(arma::vec shape = arma::vec(), double max_shape = 1e6, double min_scale = 1e-8, double rate_penalty = 0)
        : conjugate_prior_(rate_penalty), fixed_shape_(std::move(shape)), max_shape_(max_shape),
          min_scale_(detail::positive_bound(min_scale, "min_scale")) {
        detail::fixed_positive(fixed_shape_, "shape");
        detail::check_upper(max_shape, "max_shape");
    }
    virtual arma::vec fixed_shape() const { return fixed_shape_; }
    virtual double max_shape() const { return max_shape_; }
    virtual double min_scale() const { return min_scale_; }
    virtual double rate_penalty() const { return conjugate_prior_.strength(); }
    virtual double log_penalty(const Parameters& p) const override {
        return conjugate_prior_.value(matrix_parameter(p, "scale"), -1);
    }
    virtual void update_empty_parameters(const Data<arma::Mat<Scalar>>&,
            Parameters& p, const Parameters& held) const override {
        if (rate_penalty() > 0 && !held.count("scale"))
            std::get<arma::mat>(p["scale"]).fill(std::max(1.0, min_scale_));
    }
    virtual std::string name() const override { return "MviGamma"; }
    virtual bool uses_previous_parameters(const Data<arma::Mat<Scalar>>&,
            const arma::Col<double>& q) const override {
        return fixed_shape_.n_elem == 0 || (arma::accu(q) == 0 && rate_penalty() == 0);
    }
    virtual bool uses_previous_free_parameters(const Data<arma::Mat<Scalar>>& d,
            const arma::vec& q, const Parameters& held) const override {
        return held.count("shape") ? (arma::accu(q) == 0 && rate_penalty() == 0) : uses_previous_parameters(d, q);
    }
    virtual bool supported(double x) const override { return x > 0; }
    virtual std::vector<std::string> parameter_names() const override { return {"shape", "scale"}; }
    virtual void validate_data(const Data<arma::Mat<Scalar>>& d) const override {
        IndependentMatrix<Scalar>::validate_data(d);
        detail::feature_shape(fixed_shape_, d.x.n_cols, "shape");
    }
    virtual Parameters initial_parameters(const Data<arma::Mat<Scalar>>& d) const override {
        arma::mat a = detail::column(d.x.n_cols, 1);
        if (fixed_shape_.n_elem) for (arma::uword j = 0; j < a.n_elem; ++j)
            a[j] = detail::feature_value(fixed_shape_, j);
        return {{"shape", a}, {"scale", detail::column(d.x.n_cols, std::max(1.0, min_scale_))}};
    }
    virtual void validate_feature(const Parameters& p, arma::uword j) const override {
        const double a = matrix_parameter(p, "shape")[j];
        require(a > 0 && matrix_parameter(p, "scale")[j] >= min_scale_, "Invalid Gamma shape or scale.");
        if (fixed_shape_.n_elem)
            require(a == detail::feature_value(fixed_shape_, j), "Gamma shape differs from fixed_shape.");
        else require(a >= 1e-8 && a <= max_shape_ * (1 + 1e-8), "Gamma shape violates estimation bounds.");
    }
    virtual double scalar_log_density(double x, const Parameters& p, arma::uword j) const override {
        return R::dgamma(x, matrix_parameter(p, "shape")[j], matrix_parameter(p, "scale")[j], true);
    }
    virtual void update_feature(const Data<arma::Mat<Scalar>>& d, const arma::vec& q,
                               arma::uword j, Parameters& p) const override {
        update_free_feature(d, q, j, p, {});
    }
    virtual void update_free_feature(const Data<arma::Mat<Scalar>>& d, const arma::vec& q,
            arma::uword j, Parameters& p, const Parameters& held) const override {
        const double mean = detail::weighted_mean(d.x, j, q);
        const double mean_log = detail::weighted_average(d.x, j, q, [](double x) { return std::log(x); });
        const double weight = arma::accu(q), t = rate_penalty() / weight;
        auto scale_mode = [&](double shape) { return conjugate_prior_.mode(weight, mean, shape); };
        double a;
        if (held.count("shape")) a = matrix_parameter(p, "shape")[j];
        else if (fixed_shape_.n_elem) a = detail::feature_value(fixed_shape_, j);
        else {
            a = detail::newton_maximize(matrix_parameter(p, "shape")[j], 1e-8, max_shape_,
                [&](double shape) {
                    const double scale = held.count("scale") ? matrix_parameter(p, "scale")[j] : std::max(min_scale_, scale_mode(shape));
                    const bool floor_active = held.count("scale") || scale_mode(shape) < min_scale_;
                    return arma::vec{
                        (shape - 1) * mean_log - mean / scale - R::lgammafn(shape) - shape * std::log(scale) - t * (std::log(scale) + 1 / scale),
                        mean_log - std::log(scale) - R::digamma(shape),
                        (floor_active ? 0.0 : 1 / (shape + t)) - R::trigamma(shape)};
                });
        }

        std::get<arma::mat>(p["shape"])[j] = a;
        if (!held.count("scale")) std::get<arma::mat>(p["scale"])[j] = std::max(min_scale_, scale_mode(a));
    }
};

template<class Scalar = double>
class MviChiSquared : public IndependentMatrix<Scalar> {
    double max_df_;
public:
    explicit MviChiSquared(double max_df = 1e6) : max_df_(max_df) {
        detail::check_upper(max_df, "max_df");
    }
    virtual double max_df() const { return max_df_; }
    virtual std::string name() const override { return "MviChiSquared"; }
    virtual bool supported(double x) const override { return x > 0; }
    virtual std::vector<std::string> parameter_names() const override { return {"df"}; }
    virtual Parameters initial_parameters(const Data<arma::Mat<Scalar>>& d) const override {
        return {{"df", detail::column(d.x.n_cols, std::min(2.0, max_df_))}};
    }
    virtual void validate_feature(const Parameters& p, arma::uword j) const override {
        const double df = matrix_parameter(p, "df")[j];
        require(df > 0 && df <= max_df_ * (1 + 1e-8), "Chi-squared df must be positive and at most max_df.");
    }
    virtual double scalar_log_density(double x, const Parameters& p, arma::uword j) const override {
        return R::dchisq(x, matrix_parameter(p, "df")[j], true);
    }
    virtual void update_feature(const Data<arma::Mat<Scalar>>& d, const arma::vec& q,
                               arma::uword j, Parameters& p) const override {
        const double target = detail::weighted_average(d.x, j, q,
            [](double x) { return std::log(x); }) - std::log(2.0);
        std::get<arma::mat>(p["df"])[j] = detail::newton_maximize(
            matrix_parameter(p,"df")[j], std::numeric_limits<double>::min(), max_df_,
            [&](double df) {return arma::vec{df*target/2-R::lgammafn(df/2),
                (target-R::digamma(df/2))/2, -R::trigamma(df/2)/4};});
    }
};

template<class Scalar = double>
class MviWeibull : public IndependentMatrix<Scalar> {
    arma::vec fixed_shape_;
    double max_shape_, min_scale_;
public:
    explicit MviWeibull(arma::vec shape = arma::vec(), double max_shape = 1e6, double min_scale = 1e-8)
        : fixed_shape_(std::move(shape)), max_shape_(max_shape),
          min_scale_(detail::positive_bound(min_scale, "min_scale")) {
        detail::fixed_positive(fixed_shape_, "shape"); detail::check_upper(max_shape, "max_shape");
    }
    virtual arma::vec fixed_shape() const { return fixed_shape_; }
    virtual double max_shape() const { return max_shape_; }
    virtual double min_scale() const { return min_scale_; }
    virtual std::string name() const override { return "MviWeibull"; }
    virtual bool uses_previous_parameters(const Data<arma::Mat<Scalar>>&,
            const arma::Col<double>& q) const override {
        return fixed_shape_.n_elem == 0 || arma::accu(q) == 0;
    }
    virtual bool uses_previous_free_parameters(const Data<arma::Mat<Scalar>>& d,
            const arma::vec& q, const Parameters& held) const override {
        return held.count("shape") ? arma::accu(q) == 0 : uses_previous_parameters(d, q);
    }
    virtual bool supported(double x) const override { return x > 0; }
    virtual std::vector<std::string> parameter_names() const override { return {"shape", "scale"}; }
    virtual void validate_data(const Data<arma::Mat<Scalar>>& d) const override {
        IndependentMatrix<Scalar>::validate_data(d);
        detail::feature_shape(fixed_shape_, d.x.n_cols, "shape");
    }
    virtual Parameters initial_parameters(const Data<arma::Mat<Scalar>>& d) const override {
        arma::mat a = detail::column(d.x.n_cols, 1);
        if (fixed_shape_.n_elem) for (arma::uword j = 0; j < a.n_elem; ++j)
            a[j] = detail::feature_value(fixed_shape_, j);
        return {{"shape", a}, {"scale", detail::column(d.x.n_cols, std::max(1.0, min_scale_))}};
    }
    virtual void validate_feature(const Parameters& p, arma::uword j) const override {
        const double a = matrix_parameter(p, "shape")[j];
        require(a > 0 && matrix_parameter(p, "scale")[j] >= min_scale_, "Invalid Weibull shape or scale.");
        if (fixed_shape_.n_elem)
            require(a == detail::feature_value(fixed_shape_, j), "Weibull shape differs from fixed_shape.");
        else require(a >= 1e-8 && a <= max_shape_ * (1 + 1e-8), "Weibull shape violates estimation bounds.");
    }
    virtual double scalar_log_density(double x, const Parameters& p, arma::uword j) const override {
        return R::dweibull(x, matrix_parameter(p, "shape")[j], matrix_parameter(p, "scale")[j], true);
    }
    virtual void update_feature(const Data<arma::Mat<Scalar>>& d, const arma::vec& q,
                               arma::uword j, Parameters& p) const override {
        update_free_feature(d, q, j, p, {});
    }
    virtual void update_free_feature(const Data<arma::Mat<Scalar>>& d, const arma::vec& q,
            arma::uword j, Parameters& p, const Parameters& held) const override {
        const arma::vec w = detail::weights_normalized(q);
        const double mean_log = detail::weighted_average(d.x, j, q, [](double x) { return std::log(x); });
        double max_log = -std::numeric_limits<double>::infinity();
        for (arma::uword i = 0; i < d.x.n_rows; ++i) if (w[i] > 0)
            max_log = std::max(max_log, std::log(static_cast<double>(d.x(i, j))));
        auto moments = [&](double a) {
            long double sum = 0, moment = 0, second = 0;
            for (arma::uword i = 0; i < d.x.n_rows; ++i) if (w[i] > 0) {
                const double lx = std::log(static_cast<double>(d.x(i, j)));
                const long double term = w[i] * std::exp(static_cast<long double>(a) * (lx - max_log));
                sum += term; moment += term * lx; second += term * lx * lx;
            }
            return arma::vec{max_log + static_cast<double>(std::log(sum)) / a,
                static_cast<double>(moment / sum), std::max(0.0, static_cast<double>(second / sum - (moment / sum) * (moment / sum)))};
        };
        auto evaluate = [&](double a) {
            const auto stats = moments(a);
            const double log_scale = held.count("scale") ? std::log(matrix_parameter(p, "scale")[j]) : std::max(std::log(min_scale_), stats[0]);
            const double ratio = std::exp(held.count("scale") ? a * (stats[0] - log_scale) : std::min(0.0, a * (stats[0] - log_scale)));
            const double offset = stats[1] - log_scale;
            const double value = std::log(a) - a * log_scale + (a - 1) * mean_log - ratio;
            const double score = 1 / a + mean_log - log_scale - ratio * offset;
            const double curvature = -1 / (a * a) -
                (!held.count("scale") && stats[0] >= std::log(min_scale_) ? stats[2] : ratio * (stats[2] + offset * offset));
            return arma::vec{value, score, curvature};
        };
        double a = held.count("shape") ? matrix_parameter(p, "shape")[j] : fixed_shape_.n_elem ? detail::feature_value(fixed_shape_, j) :
            detail::newton_maximize(matrix_parameter(p, "shape")[j], 1e-8, max_shape_, evaluate);

        std::get<arma::mat>(p["shape"])[j] = a;
        if (!held.count("scale")) std::get<arma::mat>(p["scale"])[j] = std::max(min_scale_, std::exp(moments(a)[0]));
    }
};

template<class Scalar = std::int64_t>
class MviNegativeBinomial : public IndependentMatrix<Scalar> {
    arma::vec fixed_size_;
    double max_size_;
    double prob_penalty_;
public:
    explicit MviNegativeBinomial(arma::vec size = arma::vec(), double max_size = 1e6,
            double prob_penalty = 0)
        : fixed_size_(std::move(size)), max_size_(max_size), prob_penalty_(prob_penalty) {
        require(std::isfinite(prob_penalty) && prob_penalty >= 0, "prob_penalty must be finite and nonnegative.");
        detail::fixed_positive(fixed_size_, "size"); detail::check_upper(max_size, "max_size");
    }
    virtual arma::vec fixed_size() const { return fixed_size_; }
    virtual double max_size() const { return max_size_; }
    virtual double prob_penalty() const { return prob_penalty_; }
    virtual double log_penalty(const Parameters& p) const override {
        const auto& size = matrix_parameter(p, "size");
        const auto& mean = matrix_parameter(p, "mean");
        double out = 0;
        if (prob_penalty_ > 0) for (arma::uword j=0;j<size.n_elem;++j)
            out += prob_penalty_ * (-std::log1p(mean[j]/size[j]) - std::log1p(size[j]/mean[j]));
        return out;
    }
    virtual void update_parameters(const Data<arma::Mat<Scalar>>& d,
            const arma::vec& q, Parameters& p) const override { update_free_parameters(d,q,p,{}); }
    virtual void update_free_parameters(const Data<arma::Mat<Scalar>>& d,
            const arma::vec& q, Parameters& p, const Parameters& held) const override {
        if (arma::accu(q) == 0 && prob_penalty_ == 0) return;
        for (arma::uword i=0;i<q.n_elem;++i)
            require(q[i] == 0 || this->row_supported(d,i), "Negative-binomial responsibility outside support.");
        for (arma::uword j=0;j<d.x.n_cols;++j) update_free_feature(d,q,j,p,held);
    }
    virtual std::string name() const override { return "MviNegativeBinomial"; }
    virtual bool uses_previous_parameters(const Data<arma::Mat<Scalar>>&,
            const arma::Col<double>& q) const override {
        return fixed_size_.n_elem == 0 || (arma::accu(q) == 0 && prob_penalty_ == 0);
    }
    virtual std::string measure() const override { return "counting"; }
    virtual bool uses_previous_free_parameters(const Data<arma::Mat<Scalar>>& d,
            const arma::vec& q, const Parameters& held) const override {
        return held.count("size") ? (arma::accu(q) == 0 && prob_penalty_ == 0) : uses_previous_parameters(d, q);
    }
    virtual bool supported(double x) const override { return x >= 0 && std::floor(x) == x; }
    virtual std::vector<std::string> parameter_names() const override { return {"mean", "size"}; }
    virtual void validate_data(const Data<arma::Mat<Scalar>>& d) const override {
        IndependentMatrix<Scalar>::validate_data(d);
        detail::feature_shape(fixed_size_, d.x.n_cols, "size");
    }
    virtual Parameters initial_parameters(const Data<arma::Mat<Scalar>>& d) const override {
        arma::mat size = detail::column(d.x.n_cols, 1);
        if (fixed_size_.n_elem) for (arma::uword j = 0; j < size.n_elem; ++j)
            size[j] = detail::feature_value(fixed_size_, j);
        return {{"mean", detail::column(d.x.n_cols, 1)}, {"size", size}};
    }
    virtual void validate_feature(const Parameters& p, arma::uword j) const override {
        const double size = matrix_parameter(p, "size")[j];
        require(size > 0 && matrix_parameter(p, "mean")[j] >= 0, "Invalid negative-binomial mean or size.");
        if (prob_penalty_ > 0) require(matrix_parameter(p,"mean")[j] > 0,
                "A positive prob_penalty requires a strictly positive negative-binomial mean.");
        if (fixed_size_.n_elem)
            require(size == detail::feature_value(fixed_size_, j), "Negative-binomial size differs from fixed_size.");
        else require(size >= 1e-8 && size <= max_size_ * (1 + 1e-8), "Negative-binomial size violates estimation bounds.");
    }
    virtual double scalar_log_density(double x, const Parameters& p, arma::uword j) const override {
        return R::dnbinom_mu(x, matrix_parameter(p, "size")[j], matrix_parameter(p, "mean")[j], true);
    }
    virtual void update_penalized_feature(const Data<arma::Mat<Scalar>>& d,
            const arma::vec& q, arma::uword j, Parameters& p, const Parameters& held) const {
        const double weight = arma::accu(q), normalization = weight > 0 ? weight : 1;
        const double sample_mean = weight > 0 ? detail::weighted_mean(d.x,j,q) : 0;
        double& mean = std::get<arma::mat>(p["mean"])[j];
        double& size = std::get<arma::mat>(p["size"])[j];
        const bool size_fixed = held.count("size") || fixed_size_.n_elem;
        // With no data, retain size and set the probability to its prior mode.
        if (weight == 0 && !held.count("mean")) {
            if (prob_penalty_ > 0) mean = size;
            return;
        }
        if (!held.count("mean")) {
            if (prob_penalty_ > 0)
                mean = static_cast<double>(static_cast<long double>(size) *
                    (static_cast<long double>(weight)*sample_mean + prob_penalty_) /
                    (static_cast<long double>(weight)*size + prob_penalty_));
            else if (weight > 0) mean = sample_mean;
        }
        if (size_fixed) return;
        if (mean == 0) {
            return;
        }
        size = detail::newton_maximize(size,1e-8,max_size_,[&](double r) {
            arma::vec terms(3, arma::fill::zeros);
            if (prob_penalty_ > 0) {
                const double strength = prob_penalty_ / normalization;
                terms[0] += strength * (-std::log1p(mean/r)-std::log1p(r/mean));
                terms[1] += strength * (1/r-2/(r+mean));
                terms[2] += strength * (-1/(r*r)+2/((r+mean)*(r+mean)));
            }
            if (weight > 0) {
                terms[1] += -std::log1p(mean/r)+(mean-sample_mean)/(r+mean);
                terms[2] += mean/(r*(r+mean))-(mean-sample_mean)/((r+mean)*(r+mean));
                for (arma::uword i=0;i<d.x.n_rows;++i) if (q[i]>0) {
                    const double x=d.x(i,j), w=q[i]/weight;
                    terms[0] += w*R::dnbinom_mu(x,r,mean,true);
                    terms[1] += w*(R::digamma(r+x)-R::digamma(r));
                    terms[2] += w*(R::trigamma(r+x)-R::trigamma(r));
                }
            }
            return terms;
        });
    }
    virtual void update_feature(const Data<arma::Mat<Scalar>>& d, const arma::vec& q,
                               arma::uword j, Parameters& p) const override {
        update_free_feature(d, q, j, p, {});
    }
    virtual void update_free_feature(const Data<arma::Mat<Scalar>>& d, const arma::vec& q,
            arma::uword j, Parameters& p, const Parameters& held) const override {
        if (prob_penalty_ > 0) {
            update_penalized_feature(d,q,j,p,held);
            return;
        }
        const double sample_mean = detail::weighted_mean(d.x, j, q);
        const double mean = held.count("mean") ? matrix_parameter(p, "mean")[j] : sample_mean;
        double size = matrix_parameter(p, "size")[j];
        if (held.count("size")) { /* retain the constrained size */ }
        else if (fixed_size_.n_elem) size = detail::feature_value(fixed_size_, j);
        else if (mean > 0) {
            size = detail::newton_maximize(size, 1e-8, max_size_, [&](double r) {
                long double value=0, gradient=-std::log1p(mean/r) + (mean - sample_mean)/(r + mean);
                long double curvature=mean/(r*(r+mean)) - (mean - sample_mean)/((r + mean)*(r + mean));
                const arma::vec w=detail::weights_normalized(q);
                for(arma::uword i=0;i<d.x.n_rows;++i) if(w[i]>0) {
                    const double count=static_cast<double>(d.x(i,j));
                    double first=0, second=0;
                    if(count<=128) {
                        for(int t=0;t<static_cast<int>(count);++t) {
                            first+=1/(r+t); second-=1/((r+t)*(r+t));
                        }
                    } else {
                        first=R::digamma(r+count)-R::digamma(r);
                        second=R::trigamma(r+count)-R::trigamma(r);
                    }
                    value+=w[i]*R::dnbinom_mu(count,r,mean,true);
                    gradient+=w[i]*first; curvature+=w[i]*second;
                }
                return arma::vec{static_cast<double>(value),static_cast<double>(gradient),
                                 static_cast<double>(curvature)};
            });

        }
        std::get<arma::mat>(p["mean"])[j] = mean;
        std::get<arma::mat>(p["size"])[j] = size;
    }
};

template<class Scalar = std::int64_t>
class MviGeometric : public MviNegativeBinomial<Scalar> {
public:
    explicit MviGeometric(double prob_penalty = 0) : MviNegativeBinomial<Scalar>(arma::vec{1.0}, 1e6, prob_penalty) {}
    virtual std::string name() const override { return "MviGeometric"; }
    virtual double scalar_log_density(double x, const Parameters& p, arma::uword j) const override {
        return R::dgeom(x, 1 / (1 + matrix_parameter(p, "mean")[j]), true);
    }
};
} // namespace RcppEM
#endif
