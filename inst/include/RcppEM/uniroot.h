#ifndef RCPPEM_UNIROOT_H
#define RCPPEM_UNIROOT_H
#include "core.h"
#include "r_zeroin.h"

namespace RcppEM {
// Native C++ port of stats::uniroot from R 4.6.0 (R Core Team), GPL >= 2.
// Original R wrapper: src/library/stats/R/nlm.R; native evaluator: optimize.c.
// C++ adaptation dated 2026-11-30. Numerical zeroin body is copied unchanged.
// Numerical contract tested against R 4.6.0, including its zeroin iteration
// order, interval extension, non-finite evaluations and convergence reporting.
// Function evaluation is a C++ callable: no R functions or callbacks are used.
struct UnirootOptions {
    std::string extend_int = "no";
    bool check_convergence = false;
    double tolerance = std::pow(std::numeric_limits<double>::epsilon(), 0.25);
    int max_iterations = 1000;
    int trace = 0;
    std::optional<double> f_lower, f_upper;
};
struct UnirootResult {
    double root, f_root;
    int iterations;
    std::optional<int> initial_iterations;
    double estimated_precision;
};
namespace detail {
inline double root_sign(double x) {
    return std::isnan(x) ? x : (x > 0 ? 1.0 : (x < 0 ? -1.0 : 0.0));
}
inline double root_truncate(double x) {
    return std::min(std::max(x, -std::numeric_limits<double>::max()),
                    std::numeric_limits<double>::max());
}
inline void root_warning(const std::string& message, bool error) {
    if (error) throw std::runtime_error(message);
    Rcpp::warning("%s", message.c_str());
}
struct RootIteration { double x, precision; int iterations; };
template<class Function>
inline RootIteration zeroin(const Function& evaluate, double lower, double upper,
                            double f_lower, double f_upper, double tolerance, int limit) {
    struct Callback {
        static double run(double x, void* context) {
            return (*static_cast<const Function*>(context))(x);
        }
    };
    double root = R_zeroin2(lower, upper, f_lower, f_upper, &Callback::run,
        const_cast<Function*>(&evaluate), &tolerance, &limit);
    return {root, tolerance, limit};
}
} // namespace detail

template<class Function>
inline UnirootResult uniroot_result(const Function& function, double lower, double upper,
                                   const UnirootOptions& options = UnirootOptions()) {
    require(!std::isnan(lower) && !std::isnan(upper) && lower < upper,
            "lower < upper  is not fulfilled");
    double left = options.f_lower ? *options.f_lower : function(lower);
    require(!std::isnan(left), "f.lower = f(lower) is NA");
    double right = options.f_upper ? *options.f_upper : function(upper);
    require(!std::isnan(right), "f.upper = f(upper) is NA");
    std::string mode;
    for (const auto& choice : {"no", "yes", "downX", "upX"}) {
        if (std::string(choice).compare(0, options.extend_int.size(), options.extend_int) == 0) {
            require(mode.empty(), "extend_int must match exactly one of no, yes, downX, upX");
            mode = choice;
        }
    }
    require(!mode.empty(), "extend_int must match one of no, yes, downX, upX");
    const double direction = mode == "upX" ? 1 : (mode == "downX" ? -1 : 0);
    double clipped_left = detail::root_truncate(left), clipped_right = detail::root_truncate(right);
    const bool extend = mode == "yes" ? clipped_left * clipped_right > 0 :
        direction * clipped_left > 0 || direction * clipped_right < 0;
    int extensions = 0;
    auto count_extension = [&]() {
        ++extensions;
        require(extensions <= options.max_iterations,
                "no sign change found in " + std::to_string(extensions - 1) + " iterations");
    };
    auto delta = [](double x) { return 0.01 * std::max(1e-4, std::abs(x)); };
    if (extend) {
        if (options.trace)
            Rprintf("search in [%g,%g]%s", lower, upper, options.trace >= 2 ? "\n" : " ... ");
        if (mode == "yes") {
            double dl = delta(lower), du = delta(upper);
            while (left * right > 0 && (std::isfinite(lower) || std::isfinite(upper))) {
                count_extension();
                if (std::isfinite(lower)) {
                    const double saved = lower, value = left;
                    lower -= dl;
                    left = function(lower);
                    if (std::isnan(left)) {lower = saved; left = value; dl /= 4;}
                }
                if (std::isfinite(upper)) {
                    const double saved = upper, value = right;
                    upper += du;
                    right = function(upper);
                    if (std::isnan(right)) {upper = saved; right = value; du /= 4;}
                }
                if (options.trace >= 2)
                    Rprintf(" .. modified lower,upper: (%15g,%15g)\n", lower, upper);
                dl *= 2; du *= 2;
            }
        } else {
            double increment = delta(lower);
            while (direction * left > 0) {
                count_extension();
                lower -= increment; left = function(lower);
                if (options.trace >= 2) Rprintf(" .. modified lower: %g\n", lower);
                increment *= 2;
            }
            increment = delta(upper);
            while (direction * right < 0) {
                count_extension();
                upper += increment; right = function(upper);
                if (options.trace >= 2) Rprintf(" .. modified upper: %g\n", upper);
                increment *= 2;
            }
        }
        if (options.trace && options.trace < 2)
            Rprintf("extended to [%g, %g] in %d steps\n", lower, upper, extensions);
    }
    require(detail::root_sign(left) * detail::root_sign(right) <= 0,
        extend ? "did not succeed extending the interval endpoints for f(lower) * f(upper) <= 0" :
                 "f() values at end points not of opposite sign");
    if (extend && extensions) {
        clipped_left = detail::root_truncate(left);
        clipped_right = detail::root_truncate(right);
    }
    require(std::isfinite(lower), "invalid 'xmin' value");
    require(std::isfinite(upper), "invalid 'xmax' value");
    require(lower < upper, "'xmin' not less than 'xmax'");
    require(std::isfinite(options.tolerance) && options.tolerance > 0, "invalid 'tol' value");
    require(options.max_iterations > 0, "'maxiter' must be positive");
    auto evaluate = [&](double x) {
        double value = function(x);
        if (!std::isfinite(value)) {
            std::string warning;
            if (value == -std::numeric_limits<double>::infinity())
                warning = "-Inf replaced by maximally negative value";
            else warning = std::string(std::isnan(value) ? "NA/NaN" : "Inf") +
                " replaced by maximum positive value";
            detail::root_warning(options.check_convergence ?
                "convergence problem in zero finding: " + warning : warning, options.check_convergence);
            value = value == -std::numeric_limits<double>::infinity() ?
                -std::numeric_limits<double>::max() : std::numeric_limits<double>::max();
        }
        return value;
    };
    const auto result = detail::zeroin(evaluate, lower, upper, clipped_left, clipped_right,
                                      options.tolerance, options.max_iterations);
    int iterations = result.iterations;
    if (iterations < 0) {
        detail::root_warning("_NOT_ converged in " + std::to_string(options.max_iterations) +
            (options.max_iterations == 1 ? " iteration" : " iterations"), options.check_convergence);
        iterations = options.max_iterations;
    }
    return {result.x, function(result.x), iterations + (extend ? extensions : 0),
            extend ? std::optional<int>(extensions) : std::nullopt, result.precision};
}

template<class Function>
inline double uniroot(const Function& function, double lower, double upper,
        double tolerance = std::pow(std::numeric_limits<double>::epsilon(), 0.25),
        int max_iterations = 1000) {
    UnirootOptions options;
    options.tolerance = tolerance;
    options.max_iterations = max_iterations;
    return uniroot_result(function, lower, upper, options).root;
}
} // namespace RcppEM
#endif
