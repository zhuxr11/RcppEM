#ifndef RCPPEM_INDEPENDENT_H
#define RCPPEM_INDEPENDENT_H
#include "distributions.h"
#include "numerics.h"

namespace RcppEM {
// Common mechanics only; probability and parameter updates dispatch virtually.
template<class Scalar = double>
class IndependentMatrix : public Component<arma::Mat<Scalar>> {
public:
    virtual bool supported(double x) const = 0;
    virtual std::vector<std::string> parameter_names() const = 0;
    virtual double scalar_log_density(double x, const Parameters&, arma::uword feature) const = 0;
    virtual void update_feature(const Data<arma::Mat<Scalar>>&, const arma::vec&,
                                arma::uword feature, Parameters&) const = 0;
    virtual void validate_feature(const Parameters&, arma::uword feature) const = 0;
    virtual void update_free_feature(const Data<arma::Mat<Scalar>>&,
            const arma::vec&, arma::uword, Parameters&, const Parameters&) const {
        throw std::invalid_argument(this->name() + " requires an override of update_free_feature() for partial fixed parameters.");
    }
    // A zero-weight component can still have an identified prior mode.
    virtual void update_empty_parameters(const Data<arma::Mat<Scalar>>&,
            Parameters&, const Parameters&) const {}
    virtual void update_free_parameters(const Data<arma::Mat<Scalar>>& data,
            const arma::vec& q, Parameters& p, const Parameters& held) const override {
        if (arma::accu(q) == 0) { update_empty_parameters(data, p, held); return; }
        for (arma::uword i = 0; i < q.n_elem; ++i)
            require(q[i] == 0 || row_supported(data, i), this->name() + " received positive responsibility outside its support.");
        for (arma::uword j = 0; j < data.x.n_cols; ++j)
            update_free_feature(data, q, j, p, held);
    }
    virtual arma::vec fixed_initialization_weights(const Data<arma::Mat<Scalar>>& d,
            arma::vec q, const Parameters&) const override {
        for (arma::uword i = 0; i < q.n_elem; ++i) if (!row_supported(d, i)) q[i] = 0;
        return q;
    }
    virtual std::string measure() const override { return "Lebesgue"; }
    virtual void validate_data(const Data<arma::Mat<Scalar>>& data) const override {
        require(data.x.n_rows > 0 && data.x.n_cols > 0 && data.x.is_finite(),
                this->name() + " requires a nonempty finite matrix.");
        require(data.trials.n_elem == 0, "N only applies to binomial components.");
        if (measure() == "counting") {
            for (const auto x : data.x)
                require(x >= 0 && std::floor(static_cast<long double>(x)) == x &&
                        static_cast<long double>(x) <= 9007199254740991.0L,
                        "Count observations must be nonnegative integers no larger than 2^53 - 1.");
        }
    }
    virtual void validate_parameters(const Data<arma::Mat<Scalar>>& data,
                                     const Parameters& parameters) const override {
        for (const auto& key : parameter_names()) {
            const arma::mat& value = matrix_parameter(parameters, key.c_str());
            require(value.n_rows == data.x.n_cols && value.n_cols == 1 && value.is_finite(),
                    key + " must be a finite features-by-1 matrix.");
        }
        for (arma::uword j = 0; j < data.x.n_cols; ++j) validate_feature(parameters, j);
    }
    virtual bool row_supported(const Data<arma::Mat<Scalar>>& data, arma::uword i) const {
        for (arma::uword j = 0; j < data.x.n_cols; ++j)
            if (!supported(static_cast<double>(data.x(i, j)))) return false;
        return true;
    }
    virtual arma::vec log_density(const Data<arma::Mat<Scalar>>& data,
                                 const Parameters& parameters) const override {
        arma::vec answer(data.x.n_rows, arma::fill::zeros);
        for (arma::uword i = 0; i < data.x.n_rows; ++i) {
            if (!row_supported(data, i)) {
                answer[i] = -std::numeric_limits<double>::infinity();
                continue;
            }
            for (arma::uword j = 0; j < data.x.n_cols; ++j)
                answer[i] += scalar_log_density(static_cast<double>(data.x(i, j)), parameters, j);
        }
        return answer;
    }
    virtual void update_parameters(const Data<arma::Mat<Scalar>>& data,
                                   const arma::vec& q, Parameters& parameters) const override {
        if (arma::accu(q) == 0) { update_empty_parameters(data, parameters, {}); return; }
        for (arma::uword i = 0; i < data.x.n_rows; ++i)
            require(q[i] == 0 || row_supported(data, i),
                    this->name() + " cannot give positive responsibility to an observation outside its support.");
        for (arma::uword j = 0; j < data.x.n_cols; ++j) update_feature(data, q, j, parameters);
    }
    virtual Parameters initialize_parameters(const Data<arma::Mat<Scalar>>& data,
            const arma::vec& weights, const ClusteringResult& assignments,
            std::size_t component, std::uint64_t seed) const override {
        if (!assignments.success)
            return blind_initialize_parameters(data, weights, component, seed);
        arma::vec q = weights % assignments.probabilities.col(component);
        for (arma::uword i = 0; i < q.n_elem; ++i) if (!row_supported(data, i)) q[i] = 0;
        Parameters parameters = this->initial_parameters(data);
        update_parameters(data, q, parameters);
        return parameters;
    }
    virtual Parameters blind_initialize_parameters(const Data<arma::Mat<Scalar>>& data,
            const arma::vec& weights, std::size_t component, std::uint64_t seed) const override {
        arma::vec q = weights;
        std::mt19937_64 rng(seed + UINT64_C(0x9e3779b97f4a7c15) * (component + 1));
        std::uniform_real_distribution<double> perturb(0.25, 1.75);
        for (arma::uword i = 0; i < q.n_elem; ++i)
            q[i] = row_supported(data, i) ? q[i] * perturb(rng) : 0;
        Parameters parameters = this->initial_parameters(data);
        update_parameters(data, q, parameters);
        return parameters;
    }
    virtual arma::mat clustering_data(const Data<arma::Mat<Scalar>>& data) const override {
        return arma::conv_to<arma::mat>::from(data.x);
    }
};

template<class Scalar = std::int64_t>
class MviPoisson : public IndependentMatrix<Scalar> {
    detail::GammaPenalty conjugate_prior_;
public:
    explicit MviPoisson(double rate_penalty = 0) : conjugate_prior_(rate_penalty) {}
    virtual double rate_penalty() const { return conjugate_prior_.strength(); }
    virtual double log_penalty(const Parameters& p) const override {
        return conjugate_prior_.value(matrix_parameter(p, "lambda"), 1);
    }
    virtual void update_empty_parameters(const Data<arma::Mat<Scalar>>&,
            Parameters& p, const Parameters& held) const override {
        if (rate_penalty() > 0 && !held.count("lambda"))
            std::get<arma::mat>(p["lambda"]).fill(1.0);
    }
    virtual std::string name() const override { return "MviPoisson"; }
    virtual bool uses_previous_parameters(const Data<arma::Mat<Scalar>>&,
            const arma::Col<double>& q) const override {
        return arma::accu(q) == 0 && rate_penalty() == 0;
    }
    virtual std::string measure() const override { return "counting"; }
    virtual bool supported(double x) const override { return x >= 0 && std::floor(x) == x; }
    virtual std::vector<std::string> parameter_names() const override { return {"lambda"}; }
    virtual Parameters initial_parameters(const Data<arma::Mat<Scalar>>& d) const override {
        return {{"lambda", detail::column(d.x.n_cols, 1)}};
    }
    virtual void validate_feature(const Parameters& p, arma::uword j) const override {
        require(matrix_parameter(p, "lambda")[j] >= 0 && (rate_penalty() == 0 || matrix_parameter(p, "lambda")[j] > 0),
                "Poisson lambda must be nonnegative, and positive when rate_penalty is positive.");
    }
    virtual double scalar_log_density(double x, const Parameters& p, arma::uword j) const override {
        return R::dpois(x, matrix_parameter(p, "lambda")[j], true);
    }
    virtual void update_feature(const Data<arma::Mat<Scalar>>& d, const arma::vec& q,
                               arma::uword j, Parameters& p) const override {
        std::get<arma::mat>(p["lambda"])[j] = conjugate_prior_.mode(arma::accu(q), detail::weighted_mean(d.x, j, q), 1);
    }
};

template<class Scalar = double>
class MviExponential : public IndependentMatrix<Scalar> {
    detail::GammaPenalty conjugate_prior_;
    double min_scale_;
public:
    explicit MviExponential(double min_scale = 1e-8, double rate_penalty = 0)
        : conjugate_prior_(rate_penalty), min_scale_(detail::positive_bound(min_scale, "min_scale")) {}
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
    virtual std::string name() const override { return "MviExponential"; }
    virtual bool uses_previous_parameters(const Data<arma::Mat<Scalar>>&,
            const arma::Col<double>& q) const override {
        return arma::accu(q) == 0 && rate_penalty() == 0;
    }
    virtual bool supported(double x) const override { return x >= 0; }
    virtual std::vector<std::string> parameter_names() const override { return {"scale"}; }
    virtual Parameters initial_parameters(const Data<arma::Mat<Scalar>>& d) const override {
        return {{"scale", detail::column(d.x.n_cols, std::max(1.0, min_scale_))}};
    }
    virtual void validate_feature(const Parameters& p, arma::uword j) const override {
        require(matrix_parameter(p, "scale")[j] >= min_scale_, "Exponential scale violates min_scale.");
    }
    virtual double scalar_log_density(double x, const Parameters& p, arma::uword j) const override {
        return R::dexp(x, matrix_parameter(p, "scale")[j], true);
    }
    virtual void update_feature(const Data<arma::Mat<Scalar>>& d, const arma::vec& q,
                               arma::uword j, Parameters& p) const override {
        std::get<arma::mat>(p["scale"])[j] = std::max(min_scale_, conjugate_prior_.mode(arma::accu(q), detail::weighted_mean(d.x, j, q), 1));
    }
};

template<class Scalar = double>
class MviLogNormal : public IndependentMatrix<Scalar> {
    detail::GammaPenalty conjugate_prior_;
    double min_variance_;
public:
    explicit MviLogNormal(double min_variance = 1e-6, double prec_penalty = 0)
        : conjugate_prior_(prec_penalty, "prec_penalty"), min_variance_(detail::positive_bound(min_variance, "min_variance")) {}
    virtual double min_variance() const { return min_variance_; }
    virtual double prec_penalty() const { return conjugate_prior_.strength(); }
    virtual double log_penalty(const Parameters& p) const override {
        return conjugate_prior_.value(matrix_parameter(p, "varlog"), -1);
    }
    virtual void update_empty_parameters(const Data<arma::Mat<Scalar>>&,
            Parameters& p, const Parameters& held) const override {
        if (prec_penalty() > 0 && !held.count("varlog"))
            std::get<arma::mat>(p["varlog"]).fill(std::max(1.0, min_variance_));
    }
    virtual std::string name() const override { return "MviLogNormal"; }
    virtual bool uses_previous_parameters(const Data<arma::Mat<Scalar>>&,
            const arma::Col<double>& q) const override {
        return arma::accu(q) == 0;
    }
    virtual bool supported(double x) const override { return x > 0; }
    virtual std::vector<std::string> parameter_names() const override { return {"meanlog", "varlog"}; }
    virtual Parameters initial_parameters(const Data<arma::Mat<Scalar>>& d) const override {
        return {{"meanlog", detail::column(d.x.n_cols, 0)},
                {"varlog", detail::column(d.x.n_cols, std::max(1.0, min_variance_))}};
    }
    virtual void validate_feature(const Parameters& p, arma::uword j) const override {
        require(matrix_parameter(p, "varlog")[j] >= min_variance_, "Log-normal variance violates min_variance.");
    }
    virtual double scalar_log_density(double x, const Parameters& p, arma::uword j) const override {
        return R::dlnorm(x, matrix_parameter(p, "meanlog")[j],
                        std::sqrt(matrix_parameter(p, "varlog")[j]), true);
    }
    virtual void update_feature(const Data<arma::Mat<Scalar>>& d, const arma::vec& q,
                               arma::uword j, Parameters& p) const override {
        update_free_feature(d, q, j, p, {});
    }
    virtual void update_free_feature(const Data<arma::Mat<Scalar>>& d, const arma::vec& q,
            arma::uword j, Parameters& p, const Parameters& held) const override {
        const double mu = held.count("meanlog") ? matrix_parameter(p, "meanlog")[j] : detail::weighted_average(d.x, j, q, [](double x) { return std::log(x); });
        const double variance = detail::weighted_average(d.x, j, q, [&](double x) {
            const double delta = std::log(x) - mu; return delta * delta;
        });
        std::get<arma::mat>(p["meanlog"])[j] = mu;
        if (!held.count("varlog")) std::get<arma::mat>(p["varlog"])[j] = std::max(min_variance_, conjugate_prior_.mode(arma::accu(q), variance / 2, 0.5));
    }
    virtual arma::mat clustering_data(const Data<arma::Mat<Scalar>>& d) const override {
        arma::mat x = arma::conv_to<arma::mat>::from(d.x);
        x.transform([](double value) { return value > 0 ? std::log(value) : 0; });
        return x;
    }
};

template<class Scalar = double>
class MviUniform : public IndependentMatrix<Scalar> {
    double min_width_;
public:
    explicit MviUniform(double min_width = 1e-6)
        : min_width_(detail::positive_bound(min_width, "min_width")) {}
    virtual double min_width() const { return min_width_; }
    virtual std::string name() const override { return "MviUniform"; }
    virtual bool uses_previous_parameters(const Data<arma::Mat<Scalar>>&,
            const arma::Col<double>& q) const override {
        return arma::accu(q) == 0;
    }
    virtual bool supported(double) const override { return true; }
    virtual void prepare_fixed_parameters(const Data<arma::Mat<Scalar>>& d,
            Parameters& p, const Parameters& held) const override {
        for (arma::uword j = 0; j < d.x.n_cols; ++j) {
            double& lo = std::get<arma::mat>(p["lower"])[j];
            double& hi = std::get<arma::mat>(p["upper"])[j];
            if (held.count("lower") && !held.count("upper")) hi = std::max(hi, lo + min_width_);
            if (held.count("upper") && !held.count("lower")) lo = std::min(lo, hi - min_width_);
        }
    }
    virtual arma::vec fixed_initialization_weights(const Data<arma::Mat<Scalar>>& d,
            arma::vec q, const Parameters& held) const override {
        for (arma::uword i = 0; i < q.n_elem; ++i)
            for (arma::uword j = 0; j < d.x.n_cols; ++j) {
                if (held.count("lower") && d.x(i,j) < matrix_parameter(held, "lower")[j]) q[i] = 0;
                if (held.count("upper") && d.x(i,j) > matrix_parameter(held, "upper")[j]) q[i] = 0;
            }
        return q;
    }
    virtual std::vector<std::string> parameter_names() const override { return {"lower", "upper"}; }
    virtual Parameters initial_parameters(const Data<arma::Mat<Scalar>>& d) const override {
        return {{"lower", detail::column(d.x.n_cols, 0)},
                {"upper", detail::column(d.x.n_cols, std::max(1.0, min_width_))}};
    }
    virtual void validate_feature(const Parameters& p, arma::uword j) const override {
        const double width = matrix_parameter(p, "upper")[j] - matrix_parameter(p, "lower")[j];
        require(std::isfinite(width) && width >= min_width_ * (1 - 1e-8),
                "Uniform interval violates min_width or is not representable.");
    }
    virtual double scalar_log_density(double x, const Parameters& p, arma::uword j) const override {
        return R::dunif(x, matrix_parameter(p, "lower")[j], matrix_parameter(p, "upper")[j], true);
    }
    virtual void update_feature(const Data<arma::Mat<Scalar>>& d, const arma::vec& q,
                               arma::uword j, Parameters& p) const override {
        update_free_feature(d, q, j, p, {});
    }
    virtual void update_free_feature(const Data<arma::Mat<Scalar>>& d, const arma::vec& q,
            arma::uword j, Parameters& p, const Parameters& held) const override {
        double lo = std::numeric_limits<double>::infinity(), hi = -lo;
        for (arma::uword i = 0; i < d.x.n_rows; ++i) if (q[i] > 0) {
            lo = std::min(lo, static_cast<double>(d.x(i, j)));
            hi = std::max(hi, static_cast<double>(d.x(i, j)));
        }
        if (held.count("lower")) {
            const double fixed_lo = matrix_parameter(p, "lower")[j];
            require(lo >= fixed_lo, "Positive responsibility below fixed uniform lower bound.");
            lo = fixed_lo;
            hi = std::max(hi, lo + min_width_);
        } else if (held.count("upper")) {
            const double fixed_hi = matrix_parameter(p, "upper")[j];
            require(hi <= fixed_hi, "Positive responsibility above fixed uniform upper bound.");
            hi = fixed_hi;
            lo = std::min(lo, hi - min_width_);
        } else if (hi - lo < min_width_) {
            const double midpoint = lo / 2 + hi / 2;
            lo = midpoint - min_width_ / 2;
            hi = midpoint + min_width_ / 2;
        }
        std::get<arma::mat>(p["lower"])[j] = lo;
        std::get<arma::mat>(p["upper"])[j] = hi;
    }
};

template<class Scalar = double>
class MviBeta : public IndependentMatrix<Scalar> {
    double max_conc_;
public:
    explicit MviBeta(double max_conc = 1e6)
        : max_conc_(max_conc) {
        detail::check_upper(max_conc, "max_conc");
    }
    virtual double max_conc() const { return max_conc_; }
    virtual std::string name() const override { return "MviBeta"; }
    virtual bool supported(double x) const override { return x > 0 && x < 1; }
    virtual void prepare_fixed_parameters(const Data<arma::Mat<Scalar>>& d,
            Parameters& p, const Parameters& held) const override {
        if (held.size() != 1) return;
        const bool first_fixed = held.count("shape1");
        const char* free_name = first_fixed ? "shape2" : "shape1";
        for (arma::uword j = 0; j < d.x.n_cols; ++j) {
            const double constant = matrix_parameter(p, first_fixed ? "shape1" : "shape2")[j];
            require(constant > 0 && constant < max_conc_, "Fixed Beta shape leaves no positive concentration for the free shape.");
            double& free = std::get<arma::mat>(p[free_name])[j];
            free = std::min(free, (max_conc_ - constant) / 2);
        }
    }
    virtual std::vector<std::string> parameter_names() const override { return {"shape1", "shape2"}; }
    virtual Parameters initial_parameters(const Data<arma::Mat<Scalar>>& d) const override {
        return {{"shape1", detail::column(d.x.n_cols, std::min(1.0, max_conc_ / 2))},
                {"shape2", detail::column(d.x.n_cols, std::min(1.0, max_conc_ / 2))}};
    }
    virtual void validate_feature(const Parameters& p, arma::uword j) const override {
        const double a = matrix_parameter(p, "shape1")[j], b = matrix_parameter(p, "shape2")[j];
        require(a > 0 && b > 0 && a + b <= max_conc_ * (1 + 1e-8),
                "Beta shapes must be positive and their sum must not exceed max_conc.");
    }
    virtual double scalar_log_density(double x, const Parameters& p, arma::uword j) const override {
        return R::dbeta(x, matrix_parameter(p, "shape1")[j], matrix_parameter(p, "shape2")[j], true);
    }
    virtual void update_feature(const Data<arma::Mat<Scalar>>& d, const arma::vec& q,
                               arma::uword j, Parameters& p) const override {
        update_free_feature(d, q, j, p, {});
    }
    virtual void update_free_feature(const Data<arma::Mat<Scalar>>& d, const arma::vec& q,
            arma::uword j, Parameters& p, const Parameters& held) const override {
        arma::vec logs{detail::weighted_average(d.x, j, q, [](double x) { return std::log(x); }),
                       detail::weighted_average(d.x, j, q, [](double x) { return std::log1p(-x); })};
        if (!held.empty()) {
            const bool first_fixed = held.count("shape1");
            const char* free_name = first_fixed ? "shape2" : "shape1";
            const double constant = matrix_parameter(p, first_fixed ? "shape1" : "shape2")[j];
            const double upper = max_conc_ - constant;
            const double mean_log = logs[first_fixed ? 1 : 0];
            std::get<arma::mat>(p[free_name])[j] = detail::newton_maximize(
                matrix_parameter(p, free_name)[j], std::numeric_limits<double>::denorm_min(), upper,
                [&](double free) { return arma::vec(arma::vec{
                    R::lgammafn(free + constant) - R::lgammafn(free) + (free - 1) * mean_log,
                    R::digamma(free + constant) - R::digamma(free) + mean_log,
                    R::trigamma(free + constant) - R::trigamma(free)}); });
            return;
        }
        const arma::vec shapes = detail::dirichlet_estimate(logs, max_conc_, arma::vec{matrix_parameter(p, "shape1")[j], matrix_parameter(p, "shape2")[j]});
        std::get<arma::mat>(p["shape1"])[j] = shapes[0];
        std::get<arma::mat>(p["shape2"])[j] = shapes[1];
    }
};

} // namespace RcppEM
#endif
