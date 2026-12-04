#ifndef RCPPEM_PRIORS_H
#define RCPPEM_PRIORS_H
#include "core.h"
namespace RcppEM {
namespace detail {
// Gamma(r + 1, rate = r), with mode one in the explicitly named parameter.
// r == 0 disables the prior, including at boundary parameter values.
class GammaPenalty {
    double strength_;
public:
    explicit GammaPenalty(double strength = 0, const char* name = "rate_penalty")
        : strength_(strength) {
        require(std::isfinite(strength) && strength >= 0,
                std::string(name) + " must be finite and nonnegative.");
    }
    double strength() const { return strength_; }
    double value(const arma::mat& values, double power = 1) const {
        if (strength_ == 0) return 0;
        long double out = 0;
        for (const double x : values) {
            const long double log_parameter = power * std::log(static_cast<long double>(x));
            out += strength_ * (log_parameter - std::exp(log_parameter));
        }
        return static_cast<double>(out);
    }
    // Likelihood kernel: W * (a * log(theta) - b * theta).
    double mode(double weight, double a, double b) const {
        return static_cast<double>((static_cast<long double>(weight) * a + strength_) /
                                   (static_cast<long double>(weight) * b + strength_));
    }
};
} // namespace detail
} // namespace RcppEM
#endif
