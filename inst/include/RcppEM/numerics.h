#ifndef RCPPEM_NUMERICS_H
#define RCPPEM_NUMERICS_H
#include "uniroot.h"
namespace RcppEM {
namespace detail {
// EM callers select strict convergence and their own accuracy explicitly;
// the public uniroot defaults and behavior remain those of stats::uniroot.
template<class Function>
inline double solve_root(const Function& f, double lower, double upper,
                         double tolerance = 1e-10, int iterations = 200) {
    UnirootOptions options;
    options.check_convergence = true;
    options.tolerance = tolerance;
    options.max_iterations = iterations;
    return uniroot_result(f, lower, upper, options).root;
}

// Evaluate returns objective, first derivative, and second derivative.
// This is an explicit theta_new = theta_old - Q'/Q'' update with line search.
template<class Evaluate>
inline double newton_maximize(double current, double lower, double upper, const Evaluate& evaluate) {
    current = std::max(lower, std::min(upper, current));
    for (int iteration = 0; iteration < 1; ++iteration) {
        const arma::vec old = evaluate(current);
        if (std::abs(old[1]) <= 1e-11 || (current == lower && old[1] <= 0) ||
            (current == upper && old[1] >= 0)) return current;
        if (!old.is_finite()) return current;
        const double target = std::max(lower, std::min(upper, current + (old[2] < 0 ? -old[1] / old[2] : std::copysign(std::max(1.0, std::abs(current)), old[1]))));
        double fraction = 1, candidate = current;
        bool accepted = false;
        for (int backtrack = 0; backtrack < 60; ++backtrack) {
            // At a bound, subtracting and adding current can erase a tiny
            // positive target. Preserve the target and clamp rounded proposals.
            candidate = fraction == 1 ? target : current + fraction * (target - current);
            candidate = std::max(lower, std::min(upper, candidate));
            const double value = evaluate(candidate)[0];
            if (std::isfinite(value) && value >= old[0] - 1e-12 * std::max(1.0, std::abs(old[0]))) {
                accepted = true; break;
            }
            fraction /= 2;
        }
        if (!accepted) return current;
        if (std::abs(candidate - current) <= 1e-11 * (1 + current)) return candidate;
        current = candidate;
    }
    return current;
}

inline double log_minus_digamma(double x) {
    if (x < 1e4) return std::log(x) - R::digamma(x);
    const double u = 1 / x, u2 = u * u;
    return u / 2 + u2 * (1.0 / 12 + u2 * (-1.0 / 120 + u2 / 252));
}

inline void check_upper(double upper, const char* name) {
    require(std::isfinite(upper) && upper >= 1 && upper <= 1e10,
            std::string(name) + " must be in [1, 1e10].");
}

// Explicit damped Newton updates. All scores and curvatures on the right
// are evaluated at the previous iterate; no scalar root solver is needed.
inline arma::vec dirichlet_estimate(const arma::vec& mean_log, double maximum,
                                   arma::vec current = arma::vec()) {
    require(mean_log.n_elem >= 2 && mean_log.is_finite() && arma::all(mean_log < 0),
            "Dirichlet log sufficient statistics must be strictly negative.");
    if (current.n_elem != mean_log.n_elem)
        current = arma::vec(mean_log.n_elem, arma::fill::value(std::min(1.0, maximum / mean_log.n_elem)));
    auto objective = [&](const arma::vec& a) {
        double value = R::lgammafn(arma::accu(a));
        for (arma::uword j = 0; j < a.n_elem; ++j)
            value += (a[j] - 1) * mean_log[j] - R::lgammafn(a[j]);
        return value;
    };
    double value = objective(current);
    for (int iteration = 0; iteration < 1; ++iteration) {
        const double total = arma::accu(current), common = R::digamma(total);
        arma::vec gradient(current.n_elem), diagonal(current.n_elem);
        for (arma::uword j = 0; j < current.n_elem; ++j) {
            gradient[j] = common - R::digamma(current[j]) + mean_log[j];
            diagonal[j] = -R::trigamma(current[j]);
        }
        const double reciprocal_sum = arma::accu(1 / diagonal);
        const double weighted_gradient = arma::accu(gradient / diagonal);
        double correction = weighted_gradient / (1 / R::trigamma(total) + reciprocal_sum);
        arma::vec step = -(gradient - correction) / diagonal;
        if (total + arma::accu(step) > maximum) {
            // Equality-constrained Newton step on sum(a)=maximum.
            correction = (maximum - total + weighted_gradient) / reciprocal_sum;
            step = -(gradient - correction) / diagonal;
        }
        if (!step.is_finite()) break;
        double fraction = 1;
        for (arma::uword j = 0; j < current.n_elem; ++j)
            if (step[j] < 0) fraction = std::min(fraction, -0.99 * current[j] / step[j]);
        bool accepted = false;
        arma::vec candidate;
        double next_value = value;
        for (int backtrack = 0; backtrack < 60; ++backtrack) {
            candidate = current + fraction * step;
            if (candidate.is_finite() && arma::all(candidate > 0) &&
                arma::accu(candidate) <= maximum * (1 + 1e-12)) {
                next_value = objective(candidate);
                if (std::isfinite(next_value) && next_value >= value -
                    1e-12 * std::max(1.0, std::abs(value))) {accepted = true; break;}
            }
            fraction /= 2;
        }
        if (!accepted) break; // Retain the valid previous iterate (generalized EM).
        const double change = arma::max(arma::abs(candidate - current) / (1 + current));
        current = std::move(candidate);
        value = next_value;
        if (change <= 1e-10) break;
    }
    return current;
}

inline double positive_bound(double value, const char* name) {
    require(std::isfinite(value) && value > 0,
            std::string(name) + " must be finite and strictly positive.");
    return value;
}

inline void fixed_positive(const arma::vec& values, const char* name) {
    require(values.is_finite() && (values.n_elem == 0 || arma::all(values > 0)),
            std::string(name) + " must contain finite positive values.");
}
inline double feature_value(const arma::vec& values, arma::uword feature) {
    return values[values.n_elem == 1 ? 0 : feature];
}
inline void feature_shape(const arma::vec& values, arma::uword features, const char* name) {
    require(values.n_elem == 0 || values.n_elem == 1 || values.n_elem == features,
            std::string(name) + " must be scalar or have one value per feature.");
}
inline arma::vec weights_normalized(const arma::vec& q) {
    const double sum = arma::accu(q);
    require(sum > 0 && std::isfinite(sum), "Parameter update requires positive total weight.");
    return q / sum;
}
template<class Scalar, class Transform>
inline double weighted_average(const arma::Mat<Scalar>& x, arma::uword feature,
                               const arma::vec& q, const Transform& transform) {
    long double value = 0, total = 0;
    for (arma::uword i = 0; i < x.n_rows; ++i) if (q[i] > 0) {
        value += static_cast<long double>(q[i]) * transform(static_cast<double>(x(i, feature)));
        total += q[i];
    }
    return static_cast<double>(value / total);
}
template<class Scalar>
inline double weighted_mean(const arma::Mat<Scalar>& x, arma::uword feature,
                            const arma::vec& q) {
    return weighted_average(x, feature, q, [](double value) { return value; });
}
inline arma::mat column(arma::uword n, double value) {
    return arma::mat(n, 1, arma::fill::value(value));
}
} // namespace detail
} // namespace RcppEM
#endif
