#ifndef RCPPEM_DISTRIBUTIONS_H
#define RCPPEM_DISTRIBUTIONS_H
#include "core.h"
#include "priors.h"
#include <type_traits>

namespace RcppEM {

inline const arma::mat& matrix_parameter(const Parameters& parameters, const char* name) {
    auto it = parameters.find(name);
    require(it != parameters.end(), std::string("Missing parameter: ") + name);
    const auto* value = std::get_if<arma::mat>(&it->second);
    require(value != nullptr, std::string("Parameter must be a double matrix: ") + name);
    return *value;
}

namespace detail {

// The wide-count path keeps integer successes and failures separate until
// conversion. Avoid subtracting three enormous log-gamma values.
inline long double binomial_stirling_error(long double value) {
    const long double log_two_pi = std::log(2 * std::acos(-1.0L));
    if (value < 32)
        return std::lgamma(value + 1) - (value + 0.5L) * std::log(value) +
            value - log_two_pi / 2;
    const long double reciprocal = 1 / value;
    const long double squared = reciprocal * reciprocal;
    return reciprocal * (1.0L / 12 + squared * (-1.0L / 360 +
        squared * (1.0L / 1260 + squared * (-1.0L / 1680 +
        squared * (1.0L / 1188 - squared * 691.0L / 360360)))));
}

// x log(x / mean) - x + mean, evaluated by a Taylor series near x = mean.
inline long double binomial_deviance(long double x, long double mean) {
    const long double relative = (x - mean) / mean;
    if (std::abs(relative) <= 0.125L) {
        long double power = relative * relative, sum = 0;
        for (unsigned j = 2; j < 200; ++j) {
            const long double term = power / (static_cast<long double>(j) * (j - 1));
            sum += term;
            if (std::abs(term) <= std::numeric_limits<long double>::epsilon() * std::abs(sum))
                break;
            power *= -relative;
        }
        return mean * sum;
    }
    return x * (std::log(x) - std::log(mean)) - (x - mean);
}

inline double wide_binomial_log_mass(long double successes,
        long double failures, double probability) {
    const long double n = successes + failures;
    const long double p = probability;
    if (successes == 0) return static_cast<double>(n * std::log1p(-p));
    if (failures == 0) return static_cast<double>(n * std::log(p));
    const long double smaller = std::min(successes, failures);
    const long double correction = binomial_stirling_error(n) -
        binomial_stirling_error(successes) - binomial_stirling_error(failures);
    const long double deviance = binomial_deviance(successes, n * p) +
        binomial_deviance(failures, n * (1 - p));
    const long double log_scale = std::log(2 * std::acos(-1.0L)) +
        std::log(smaller) + std::log1p(-smaller / n);
    return static_cast<double>(correction - deviance - log_scale / 2);
}

} // namespace detail

template<class Scalar = std::int64_t>
class MviBinomial : public Component<arma::Mat<Scalar>> {
    double prob_penalty_;
public:
    explicit MviBinomial(double prob_penalty = 0) : prob_penalty_(prob_penalty) {
        require(std::isfinite(prob_penalty) && prob_penalty >= 0, "prob_penalty must be finite and nonnegative.");
    }
    virtual double prob_penalty() const { return prob_penalty_; }
    virtual std::string name() const override { return "MviBinomial"; }
    virtual bool uses_previous_parameters(const Data<arma::Mat<Scalar>>& data,
            const arma::Col<double>& q) const override {
        if (prob_penalty_ > 0) return false;
        for (arma::uword j = 0; j < data.x.n_cols; ++j) {
            bool informative = false;
            for (arma::uword i = 0; i < data.x.n_rows; ++i)
                if (q[i] > 0 && trial_count(data, i, j) > 0) {
                    informative = true;
                    break;
                }
            if (!informative) return true; // unidentified probabilities are retained
        }
        return false;
    }
    virtual std::string measure() const override { return "counting"; }
    // Trials are required and remain compact: one element = scalar,
    // a row/column vector = per feature, or an observations-by-features matrix.
    virtual Scalar trial_count(const Data<arma::Mat<Scalar>>& data,
            arma::uword observation, arma::uword feature) const {
        const auto& trials = data.trials;
        require(trials.n_elem > 0, "Binomial models require explicit trial counts N; use MviBernoulli for binary data.");
        if (trials.n_elem == 1) return trials[0];
        if (trials.n_rows == data.x.n_rows && trials.n_cols == data.x.n_cols)
            return trials(observation, feature);
        return trials[feature];
    }
    virtual void validate_data(const Data<arma::Mat<Scalar>>& data) const override {
        require(data.x.n_rows > 0 && data.x.n_cols > 0, "Binomial data must be a nonempty matrix.");
        const auto& trials = data.trials;
        const bool feature_vector = (trials.n_rows == 1 || trials.n_cols == 1) &&
            trials.n_elem == data.x.n_cols;
        const bool full_matrix = trials.n_rows == data.x.n_rows && trials.n_cols == data.x.n_cols;
        require(trials.n_elem > 0, "Binomial models require explicit trial counts N; use MviBernoulli for binary data.");
        require(trials.n_elem == 1 || feature_vector || full_matrix,
                "N must be a scalar, a vector with one count per feature, or a matrix with the same dimensions as the binomial observations.");
        for (arma::uword i = 0; i < data.x.n_elem; ++i) {
            const long double x = static_cast<long double>(data.x[i]);
            const long double n = static_cast<long double>(trial_count(data, i % data.x.n_rows, i / data.x.n_rows));
            require(std::isfinite(x) && std::isfinite(n) && x >= 0 && n >= 0 && x <= n &&
                    std::floor(x) == x && std::floor(n) == n, "Binomial counts must be integers satisfying 0 <= X <= N.");
            if constexpr (std::is_floating_point<Scalar>::value)
                require(n <= 9007199254740991.0L, "Double-valued trial counts must not exceed 2^53 - 1; use integer C++ matrices for larger counts.");
        }
    }
    virtual Parameters initial_parameters(const Data<arma::Mat<Scalar>>& data) const override {
        arma::mat probability(data.x.n_cols, 1);
        probability.fill(0.5);
        return {{"probability", probability}};
    }
    virtual void validate_parameters(const Data<arma::Mat<Scalar>>& data, const Parameters& parameters) const override {
        const arma::mat& p = matrix_parameter(parameters, "probability");
        require(p.n_rows == data.x.n_cols && p.n_cols == 1 && p.is_finite() &&
                arma::all(arma::vectorise(p) >= 0) && arma::all(arma::vectorise(p) <= 1),
                name() + " probability must be a features-by-1 matrix with values in [0, 1].");
        if (prob_penalty_ > 0)
            require(arma::all(arma::vectorise(p) > 0) && arma::all(arma::vectorise(p) < 1),
                    name() + ": a positive prob_penalty requires probabilities strictly between zero and one.");
    }
    virtual arma::vec log_density(const Data<arma::Mat<Scalar>>& data, const Parameters& parameters) const override {
        const arma::mat& p = matrix_parameter(parameters, "probability");
        arma::vec out(data.x.n_rows, arma::fill::zeros);
        for (arma::uword j = 0; j < data.x.n_cols; ++j) {
            for (arma::uword i = 0; i < data.x.n_rows; ++i) {
                const Scalar x = data.x(i, j);
                const Scalar n = trial_count(data, i, j);
                // Test support before converting integer counts to floating point.
                if ((p[j] == 0 && x > 0) || (p[j] == 1 && x < n)) {
                    out[i] = -std::numeric_limits<double>::infinity();
                    continue;
                }
                if (n == 0 || p[j] == 0 || p[j] == 1) continue;
                if (static_cast<long double>(n) <= 9007199254740991.0L) {
                    out[i] += R::dbinom(static_cast<double>(x), static_cast<double>(n), p[j], true);
                } else {
                    // R's scalar math API takes doubles. Preserve n - x exactly
                    // before conversion when the typed C++ input exceeds 2^53 - 1.
                    out[i] += detail::wide_binomial_log_mass(
                        static_cast<long double>(x), static_cast<long double>(n - x), p[j]);
                }
            }
        }
        return out;
    }
    virtual void update_parameters(const Data<arma::Mat<Scalar>>& data,
            const arma::vec& q, Parameters& parameters) const override {
        arma::mat p = matrix_parameter(parameters, "probability");
        for (arma::uword j = 0; j < data.x.n_cols; ++j) {
            long double successes = prob_penalty_, total = 2 * static_cast<long double>(prob_penalty_);
            for (arma::uword i = 0; i < data.x.n_rows; ++i) {
                successes += static_cast<long double>(q[i]) * static_cast<long double>(data.x(i, j));
                total += static_cast<long double>(q[i]) * static_cast<long double>(trial_count(data, i, j));
            }
            if (total > 0) p[j] = static_cast<double>(successes / total);
            // No trials and no prior: the parameter is unidentified, so retain it.
        }
        parameters["probability"] = p;
    }
    virtual Parameters blind_initialize_parameters(const Data<arma::Mat<Scalar>>& data,
            const arma::vec&, std::size_t component, std::uint64_t seed) const override {
        Parameters parameters = initial_parameters(data);
        arma::mat p = matrix_parameter(parameters, "probability");
        std::mt19937_64 rng(seed + UINT64_C(0x9e3779b97f4a7c15) * (component + 1));
        std::uniform_real_distribution<double> uniform(0.1, 0.9);
        for (double& value : p) value = uniform(rng);
        parameters["probability"] = p;
        return parameters;
    }
    virtual double log_penalty(const Parameters& parameters) const override {
        if (prob_penalty_ == 0) return 0;
        const arma::mat& p = matrix_parameter(parameters, "probability");
        return prob_penalty_ * arma::accu(arma::log(p) + arma::log(1 - p));
    }
    virtual arma::mat clustering_data(const Data<arma::Mat<Scalar>>& data) const override {
        arma::mat x = arma::conv_to<arma::mat>::from(data.x);
        for (arma::uword j = 0; j < x.n_cols; ++j)
            for (arma::uword i = 0; i < x.n_rows; ++i) {
                const Scalar trials = trial_count(data, i, j);
                x(i, j) = trials > 0 ? x(i, j) / static_cast<double>(trials) : 0.5;
            }
        return x;
    }
};

template<class Scalar = double>
class MvGaussian : public Component<arma::Mat<Scalar>> {
    static_assert(std::is_floating_point<Scalar>::value, "Gaussian observations require a floating-point element type.");
    double min_eigenvalue_;
public:
    explicit MvGaussian(double min_eigenvalue = 1e-6) : min_eigenvalue_(min_eigenvalue) {
        require(std::isfinite(min_eigenvalue) && min_eigenvalue >= 0,
                "min_eigenvalue must be finite and nonnegative.");
    }
    virtual double min_eigenvalue() const { return min_eigenvalue_; }
    virtual std::string name() const override { return "MvGaussian"; }
    virtual bool uses_previous_parameters(const Data<arma::Mat<Scalar>>&,
            const arma::Col<double>& q) const override {
        return arma::accu(q) == 0;
    }
    virtual std::string measure() const override { return "Lebesgue"; }
    virtual void validate_data(const Data<arma::Mat<Scalar>>& data) const override {
        require(data.x.n_rows > 0 && data.x.n_cols > 0 && data.x.is_finite(),
                "Gaussian data must be a nonempty finite matrix.");
        require(data.trials.n_elem == 0, "Trial counts N do not apply to a Gaussian model.");
    }
    virtual Parameters initial_parameters(const Data<arma::Mat<Scalar>>& data) const override {
        arma::mat mean(data.x.n_cols, 1, arma::fill::zeros);
        arma::mat covariance(data.x.n_cols, data.x.n_cols, arma::fill::eye);
        covariance *= std::max(1.0, min_eigenvalue_);
        return {{"mean", mean}, {"covariance", covariance}};
    }
    virtual void validate_parameters(const Data<arma::Mat<Scalar>>& data, const Parameters& parameters) const override {
        const arma::mat& mean = matrix_parameter(parameters, "mean");
        const arma::mat& covariance = matrix_parameter(parameters, "covariance");
        const arma::uword p = data.x.n_cols;
        require(mean.n_rows == p && mean.n_cols == 1 && mean.is_finite(),
                "Gaussian mean must be a finite features-by-1 matrix.");
        require(covariance.n_rows == p && covariance.n_cols == p && covariance.is_finite() &&
                arma::approx_equal(covariance, covariance.t(), "absdiff", 1e-10),
                "Gaussian covariance must be a finite symmetric features-by-features matrix.");
        arma::mat chol;
        require(arma::chol(chol, covariance), "Gaussian covariance is not positive definite; increase min_eigenvalue or change initialization.");
        if (min_eigenvalue_ > 0) {
            arma::vec eigenvalues;
            require(arma::eig_sym(eigenvalues, covariance) && eigenvalues.min() >= min_eigenvalue_ * (1 - 1e-6),
                    "Gaussian covariance violates min_eigenvalue.");
        }
    }
    virtual arma::vec log_density(const Data<arma::Mat<Scalar>>& data, const Parameters& parameters) const override {
        const arma::mat& mean = matrix_parameter(parameters, "mean");
        const arma::mat& covariance = matrix_parameter(parameters, "covariance");
        arma::mat lower;
        require(arma::chol(lower, covariance, "lower"), "Gaussian covariance is not positive definite.");
        arma::mat centered = arma::conv_to<arma::mat>::from(data.x).t();
        centered.each_col() -= mean.col(0);
        const arma::mat standardized = arma::solve(arma::trimatl(lower), centered);
        const double constant = data.x.n_cols * std::log(2 * arma::datum::pi) + 2 * arma::accu(arma::log(lower.diag()));
        return (-0.5 * (arma::sum(arma::square(standardized), 0) + constant)).t();
    }
    virtual void update_parameters(const Data<arma::Mat<Scalar>>& data,
            const arma::vec& q, Parameters& parameters) const override {
        update_free_parameters(data, q, parameters, {});
    }
    virtual void update_free_parameters(const Data<arma::Mat<Scalar>>& data,
            const arma::vec& q, Parameters& parameters, const Parameters& held) const override {
        const double total = arma::accu(q);
        if (total == 0) return; // empty component: retain parameters, alpha becomes zero
        const arma::mat x = arma::conv_to<arma::mat>::from(data.x);
        const arma::rowvec anchor = x.row(q.index_max());
        arma::mat centered = x;
        centered.each_row() -= anchor;
        const arma::vec offset = centered.t() * (q / total);
        const arma::mat mean = held.count("mean") ? matrix_parameter(parameters, "mean") : arma::mat(anchor.t() + offset);
        parameters["mean"] = mean;
        if (held.count("covariance")) return;
        // Center at the held mean when constrained, otherwise at the stable
        // weighted offset computed above.
        if (held.count("mean")) {
            centered = x;
            centered.each_row() -= mean.col(0).t();
        } else centered.each_row() -= offset.t();
        arma::mat scaled = centered;
        scaled.each_col() %= arma::sqrt(q / total);
        arma::mat covariance = arma::symmatu(scaled.t() * scaled);
        if (min_eigenvalue_ > 0) {
            arma::vec values;
            arma::mat vectors;
            require(arma::eig_sym(values, vectors, covariance), "Covariance eigendecomposition failed.");
            values.transform([&](double value) { return std::max(value, min_eigenvalue_); });
            covariance = arma::symmatu(vectors * arma::diagmat(values) * vectors.t());
        }
        parameters["mean"] = mean;
        parameters["covariance"] = covariance;
    }
    virtual Parameters blind_initialize_parameters(const Data<arma::Mat<Scalar>>& data,
            const arma::vec& weights, std::size_t component, std::uint64_t seed) const override {
        Parameters parameters = initial_parameters(data);
        // The covariance estimator dispatches virtually: MviGaussian gets
        // feature variances, whereas MvGaussian gets the full covariance.
        update_parameters(data, weights, parameters);
        const arma::uvec positive = arma::find(weights > 0);
        std::vector<arma::uword> order(positive.begin(), positive.end());
        std::mt19937_64 rng(seed);
        std::shuffle(order.begin(), order.end(), rng);
        const arma::mat x = arma::conv_to<arma::mat>::from(data.x);
        parameters["mean"] = arma::mat(x.row(order[component % order.size()]).t());
        return parameters;
    }
    virtual arma::mat clustering_data(const Data<arma::Mat<Scalar>>& data) const override {
        return arma::conv_to<arma::mat>::from(data.x);
    }
};

// Independent features are a diagonal-covariance specialization of MvGaussian.
// All overrides remain virtual so downstream families can specialize them.
template<class Scalar = double>
class MviGaussian : public MvGaussian<Scalar> {
    detail::GammaPenalty precision_prior_;
public:
    explicit MviGaussian(double min_eigenvalue = 1e-6, double prec_penalty = 0)
        : MvGaussian<Scalar>(min_eigenvalue), precision_prior_(prec_penalty, "prec_penalty") {}
    virtual double prec_penalty() const { return precision_prior_.strength(); }
    virtual double log_penalty(const Parameters& p) const override {
        return precision_prior_.value(arma::mat(matrix_parameter(p, "covariance").diag()), -1);
    }
    virtual std::string name() const override { return "MviGaussian"; }
    virtual void validate_parameters(const Data<arma::Mat<Scalar>>& data,
            const Parameters& parameters) const override {
        const arma::mat& mean = matrix_parameter(parameters, "mean");
        const arma::mat& covariance = matrix_parameter(parameters, "covariance");
        const arma::uword p = data.x.n_cols;
        require(mean.n_rows == p && mean.n_cols == 1 && mean.is_finite(),
                "Gaussian mean must be a finite features-by-1 matrix.");
        require(covariance.n_rows == p && covariance.n_cols == p && covariance.is_finite(),
                "MviGaussian covariance must be a finite features-by-features matrix.");
        require(arma::accu(arma::abs(covariance - arma::diagmat(covariance.diag()))) == 0,
                "MviGaussian covariance must be diagonal.");
        require(arma::all(covariance.diag() > 0),
                "MviGaussian variances must be positive; increase min_eigenvalue or change initialization.");
        require(arma::all(covariance.diag() >= this->min_eigenvalue()),
                "MviGaussian variance violates min_eigenvalue.");
    }
    virtual arma::vec log_density(const Data<arma::Mat<Scalar>>& data,
            const Parameters& parameters) const override {
        const arma::mat& mean = matrix_parameter(parameters, "mean");
        const arma::vec variance = matrix_parameter(parameters, "covariance").diag();
        arma::vec values(data.x.n_rows, arma::fill::zeros);
        for (arma::uword j = 0; j < data.x.n_cols; ++j) {
            const double sd = std::sqrt(variance[j]);
            for (arma::uword i = 0; i < data.x.n_rows; ++i)
                values[i] += R::dnorm(static_cast<double>(data.x(i, j)), mean[j], sd, true);
        }
        return values;
    }
    virtual void update_parameters(const Data<arma::Mat<Scalar>>& data,
            const arma::vec& q, Parameters& parameters) const override {
        update_free_parameters(data, q, parameters, {});
    }
    virtual void update_free_parameters(const Data<arma::Mat<Scalar>>& data,
            const arma::vec& q, Parameters& parameters, const Parameters& held) const override {
        const double total = arma::accu(q);
        if (total == 0) {
            if (prec_penalty() > 0 && !held.count("covariance"))
                parameters["covariance"] = arma::mat(arma::eye<arma::mat>(data.x.n_cols, data.x.n_cols) * std::max(1.0, this->min_eigenvalue()));
            return;
        }
        const arma::mat x = arma::conv_to<arma::mat>::from(data.x);
        const arma::vec normalized = q / total;
        const arma::rowvec anchor = x.row(q.index_max());
        arma::mat centered = x;
        centered.each_row() -= anchor;
        const arma::vec offset = centered.t() * normalized;
        const arma::mat mean = held.count("mean") ? matrix_parameter(parameters, "mean") : arma::mat(anchor.t() + offset);
        parameters["mean"] = mean;
        if (held.count("covariance")) return;
        // Center at the held mean when constrained, otherwise at the stable
        // weighted offset computed above.
        if (held.count("mean")) {
            centered = x;
            centered.each_row() -= mean.col(0).t();
        } else centered.each_row() -= offset.t();
        arma::vec variance = arma::square(centered).t() * normalized;
        variance.transform([&](double value) { return std::max(precision_prior_.mode(total, value / 2, 0.5), this->min_eigenvalue()); });
        parameters["mean"] = mean;
        parameters["covariance"] = arma::mat(arma::diagmat(variance));
    }
};

} // namespace RcppEM
#endif
