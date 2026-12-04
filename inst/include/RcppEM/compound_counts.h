#ifndef RCPPEM_COMPOUND_COUNTS_H
#define RCPPEM_COMPOUND_COUNTS_H
#include "cube_families.h"

namespace RcppEM {
namespace detail {
// Algebraically identical to lchoose(n,x) + lbeta(x+a,n-x+b) - lbeta(a,b).
// This form avoids subtracting terms of order n when counts are large.
inline double beta_binomial_log_mass(double x, double n, double a, double b) {
    if (n == 0) return 0;
    const double f = n - x, total = a + b;
    return R::lbeta(n + 1, total) - R::lbeta(x + 1, a) - R::lbeta(f + 1, b) +
           std::log(n + total) - std::log(x + a) - std::log(f + b);
}
inline double compound_log_mass(const arma::vec& x, const arma::vec& a) {
    double n = arma::accu(x), out = 0;
    for (arma::uword c = 0; c + 1 < x.n_elem; ++c) {
        const double rest = arma::accu(a.tail(a.n_elem - c - 1));
        out += beta_binomial_log_mass(x[c], n, a[c], rest);
        n -= x[c];
    }
    return out;
}
// At the total-concentration cap, increasing one coordinate may require
// decreasing another. A coordinate-only sweep can otherwise stop at a point
// that is not stationary under the constraint.
struct CompoundScore {
    double value = 0;
    arma::vec gradient, diagonal;
};
inline CompoundScore compound_score(const arma::mat& x, const arma::vec& a,
        const arma::vec& q) {
    const double weight = arma::accu(q), total = arma::accu(a);
    CompoundScore score;
    score.gradient.zeros(a.n_elem); score.diagonal.zeros(a.n_elem);
    for (arma::uword i=0;i<x.n_rows;++i) if (q[i] > 0) {
        const double n=arma::accu(x.row(i)), w=q[i]/weight;
        if (n == 0) continue;
        score.value += w*compound_log_mass(x.row(i).t(),a);
        const double common=R::digamma(total)-R::digamma(total+n);
        for (arma::uword c=0;c<a.n_elem;++c) {
            score.gradient[c] += w*(R::digamma(a[c]+x(i,c))-R::digamma(a[c])+common);
            // The common rank-one curvature cancels in a sum-preserving transfer.
            score.diagonal[c] += w*(R::trigamma(a[c]+x(i,c))-R::trigamma(a[c]));
        }
    }
    return score;
}
inline bool compound_cap_step(const arma::mat& x, arma::vec& a,
        const arma::vec& q, double maximum) {
    if (arma::accu(a) < maximum*(1-1e-12)) return false;
    const CompoundScore old=compound_score(x,a,q);
    if (!old.gradient.is_finite() || arma::any(old.gradient < 0)) return false;
    const arma::uword increase=old.gradient.index_max(), decrease=old.gradient.index_min();
    if (increase == decrease) return true; // equal nonnegative scores: constrained stationary point
    const double transfer=newton_maximize(0,0,.99*a[decrease],[&](double amount) {
        arma::vec candidate=a;
        candidate[increase]+=amount; candidate[decrease]-=amount;
        const CompoundScore next=compound_score(x,candidate,q);
        return arma::vec{next.value,next.gradient[increase]-next.gradient[decrease],
                         next.diagonal[increase]+next.diagonal[decrease]};
    });
    a[increase]+=transfer; a[decrease]-=transfer;
    return true;
}
} // namespace detail

// Features are independent; each feature integrates a latent Beta probability.
template<class Scalar = std::int64_t>
class MviBetaBinomial : public MviBinomial<Scalar> {
    double max_conc_;
public:
    explicit MviBetaBinomial(double max_conc = 1e6)
        : MviBinomial<Scalar>(0), max_conc_(max_conc) {
        detail::check_upper(max_conc, "max_conc");
    }
    virtual std::string name() const override { return "MviBetaBinomial"; }
    virtual double max_conc() const { return max_conc_; }
    virtual bool uses_previous_parameters(const Data<arma::Mat<Scalar>>&,
            const arma::Col<double>&) const override { return true; }
    virtual void validate_data(const Data<arma::Mat<Scalar>>& d) const override {
        MviBinomial<Scalar>::validate_data(d);
        for (const auto n : d.trials)
            require(static_cast<long double>(n) <= 9007199254740991.0L,
                    "Beta-binomial trial counts must not exceed 2^53 - 1.");
    }
    virtual Parameters initial_parameters(const Data<arma::Mat<Scalar>>& d) const override {
        const double a = std::min(1.0, max_conc_ / 2);
        return {{"shape1", detail::column(d.x.n_cols, a)}, {"shape2", detail::column(d.x.n_cols, a)}};
    }
    virtual void validate_parameters(const Data<arma::Mat<Scalar>>& d, const Parameters& p) const override {
        for (const auto key : {"shape1", "shape2"}) {
            const auto& a = matrix_parameter(p, key);
            require(a.n_rows == d.x.n_cols && a.n_cols == 1 && a.is_finite() && arma::all(arma::vectorise(a) > 0),
                    std::string(key) + " must be a positive finite features-by-1 matrix.");
        }
        require(arma::all(arma::vectorise(matrix_parameter(p,"shape1") + matrix_parameter(p,"shape2")) <= max_conc_ * (1 + 1e-8)),
                "Beta-binomial shape sums must not exceed max_conc.");
    }
    virtual void prepare_fixed_parameters(const Data<arma::Mat<Scalar>>& d,
            Parameters& p, const Parameters& held) const override {
        if (held.size() != 1) return;
        const bool first_fixed = held.count("shape1");
        const char* free_name = first_fixed ? "shape2" : "shape1";
        for (arma::uword j = 0; j < d.x.n_cols; ++j) {
            const double constant = matrix_parameter(p, first_fixed ? "shape1" : "shape2")[j];
            require(constant > 0 && constant < max_conc_,
                    "Fixed beta-binomial shape leaves no positive concentration for the free shape.");
            double& free = std::get<arma::mat>(p[free_name])[j];
            free = std::min(free, (max_conc_ - constant) / 2);
        }
    }
    virtual double log_penalty(const Parameters&) const override { return 0; }
    virtual arma::vec log_density(const Data<arma::Mat<Scalar>>& d, const Parameters& p) const override {
        const auto& a = matrix_parameter(p,"shape1");
        const auto& b = matrix_parameter(p,"shape2");
        arma::vec out(d.x.n_rows, arma::fill::zeros);
        for (arma::uword j = 0; j < d.x.n_cols; ++j)
            for (arma::uword i = 0; i < d.x.n_rows; ++i)
                out[i] += detail::beta_binomial_log_mass(d.x(i,j), this->trial_count(d,i,j), a[j], b[j]);
        return out;
    }
    virtual void update_parameters(const Data<arma::Mat<Scalar>>& d,
            const arma::vec& q, Parameters& p) const override { update_free_parameters(d,q,p,{}); }
    virtual void update_free_parameters(const Data<arma::Mat<Scalar>>& d,
            const arma::vec& q, Parameters& p, const Parameters& held) const override {
        const double weight = arma::accu(q);
        auto& a = std::get<arma::mat>(p["shape1"]);
        auto& b = std::get<arma::mat>(p["shape2"]);
        for (arma::uword j = 0; j < d.x.n_cols; ++j) {
            bool informative = false;
            for (arma::uword i = 0; i < d.x.n_rows; ++i)
                if (q[i] > 0 && this->trial_count(d,i,j) > 0) { informative = true; break; }
            if (!informative) continue;
            if (held.empty() && a[j]+b[j] >= max_conc_*(1-1e-12)) {
                arma::mat x(d.x.n_rows,2);
                for (arma::uword i=0;i<d.x.n_rows;++i) {
                    x(i,0)=d.x(i,j); x(i,1)=this->trial_count(d,i,j)-d.x(i,j);
                }
                arma::vec shapes{a[j],b[j]};
                if (detail::compound_cap_step(x,shapes,q,max_conc_)) {
                    a[j]=shapes[0]; b[j]=shapes[1]; continue;
                }
            }
            // One coordinate step each; shape2 sees the accepted NEW shape1.
            for (int which = 0; which < 2; ++which) {
                if (held.count(which == 0 ? "shape1" : "shape2")) continue;
                double& current = which == 0 ? a[j] : b[j];
                const double other = which == 0 ? b[j] : a[j];
                current = detail::newton_maximize(current, std::numeric_limits<double>::denorm_min(),
                    max_conc_ - other, [&](double value) {
                        arma::vec terms(3, arma::fill::zeros);
                        const double total = value + other;
                        for (arma::uword i = 0; i < d.x.n_rows; ++i) if (q[i] > 0) {
                            const double n = this->trial_count(d,i,j);
                            if (n == 0) continue;
                            const double x = which == 0 ? static_cast<double>(d.x(i,j)) : n - d.x(i,j);
                            const double w = q[i] / weight;
                            terms[0] += w * detail::beta_binomial_log_mass(x,n,value,other);
                            terms[1] += w * (R::digamma(x+value)-R::digamma(value)+R::digamma(total)-R::digamma(n+total));
                            terms[2] += w * (R::trigamma(x+value)-R::trigamma(value)+R::trigamma(total)-R::trigamma(n+total));
                        }
                        return terms;
                    });
            }
        }
    }
    virtual Parameters blind_initialize_parameters(const Data<arma::Mat<Scalar>>& d,
            const arma::vec& weights, std::size_t component, std::uint64_t seed) const override {
        arma::vec q = weights;
        std::mt19937_64 rng(seed + UINT64_C(0x9e3779b97f4a7c15) * (component + 1));
        std::uniform_real_distribution<double> perturb(0.25,1.75);
        for (double& w : q) w *= perturb(rng);
        Parameters p = initial_parameters(d);
        update_parameters(d,q,p);
        return p;
    }
};

// Within-feature categories share a Dirichlet probability vector.
template<class Scalar = std::int64_t>
class MviDirichletMultinomial : public MviMultinomial<Scalar> {
    double max_conc_;
public:
    explicit MviDirichletMultinomial(double max_conc = 1e6)
        : MviMultinomial<Scalar>(0), max_conc_(max_conc) {
        detail::check_upper(max_conc, "max_conc");
    }
    virtual std::string name() const override { return "MviDirichletMultinomial"; }
    virtual std::string parameter_key() const override { return "concentration"; }
    virtual double max_conc() const { return max_conc_; }
    virtual bool uses_previous_parameters(const Data<arma::Cube<Scalar>>&,
            const arma::Col<double>&) const override { return true; }
    virtual Parameters initial_parameters(const Data<arma::Cube<Scalar>>& d) const override {
        return {{"concentration", arma::mat(d.x.n_cols, d.x.n_slices,
            arma::fill::value(std::min(1.0, max_conc_ / d.x.n_cols)))}};
    }
    virtual void validate_parameters(const Data<arma::Cube<Scalar>>& d, const Parameters& p) const override {
        IndependentCube<Scalar>::validate_parameters(d,p);
        const auto& a = matrix_parameter(p,"concentration");
        require(arma::all(arma::vectorise(a) > 0) && arma::all(arma::sum(a,0) <= max_conc_ * (1+1e-8)),
                "Dirichlet-multinomial concentrations must be positive with feature sums within max_conc.");
    }
    virtual double log_penalty(const Parameters&) const override { return 0; }
    virtual arma::vec log_density(const Data<arma::Cube<Scalar>>& d, const Parameters& p) const override {
        const auto& a = matrix_parameter(p,"concentration");
        arma::vec out(d.x.n_rows,arma::fill::zeros);
        for (arma::uword j=0;j<d.x.n_slices;++j)
            for (arma::uword i=0;i<d.x.n_rows;++i)
                out[i] += detail::compound_log_mass(arma::conv_to<arma::vec>::from(d.x.slice(j).row(i).t()),a.col(j));
        return out;
    }
    virtual void update_parameters(const Data<arma::Cube<Scalar>>& d,
            const arma::vec& q, Parameters& p) const override {
        auto& all = std::get<arma::mat>(p["concentration"]);
        const double weight = arma::accu(q);
        for (arma::uword j=0;j<d.x.n_slices;++j) {
            arma::vec a = all.col(j);
            const arma::mat x = arma::conv_to<arma::mat>::from(d.x.slice(j));
            const arma::vec totals = arma::sum(x,1);
            if (weight == 0 || arma::dot(totals,q) == 0) {
                continue;
            }
            if (detail::compound_cap_step(x,a,q,max_conc_)) {
                all.col(j)=a; continue;
            }
            for (arma::uword c=0;c<a.n_elem;++c) {
                // Sum the other coordinates directly to preserve tiny shapes.
                double other = 0;
                for (arma::uword v=0;v<a.n_elem;++v) if (v != c) other += a[v];
                a[c] = detail::newton_maximize(a[c],std::numeric_limits<double>::denorm_min(),
                    max_conc_-other,[&](double value) {
                        arma::vec candidate = a; candidate[c] = value;
                        arma::vec terms(3, arma::fill::zeros);
                        const double total = other + value;
                        for (arma::uword i=0;i<x.n_rows;++i) if (q[i] > 0 && totals[i] > 0) {
                            const double w=q[i]/weight;
                            terms[0] += w*detail::compound_log_mass(x.row(i).t(),candidate);
                            terms[1] += w*(R::digamma(x(i,c)+value)-R::digamma(value)+R::digamma(total)-R::digamma(totals[i]+total));
                            terms[2] += w*(R::trigamma(x(i,c)+value)-R::trigamma(value)+R::trigamma(total)-R::trigamma(totals[i]+total));
                        }
                        return terms;
                    });
            }
            all.col(j) = a;
        }
    }
};
} // namespace RcppEM
#endif
