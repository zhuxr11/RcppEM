#ifndef RCPPEM_CUBE_FAMILIES_H
#define RCPPEM_CUBE_FAMILIES_H
#include "numerical_families.h"

namespace RcppEM {
// Rows are observations, columns are coordinates, slices are independent features.
template<class Scalar>
class IndependentCube : public Component<arma::Cube<Scalar>> {
public:
    virtual std::string parameter_key() const = 0;
    virtual void validate_data(const Data<arma::Cube<Scalar>>& d) const override {
        require(d.x.n_rows > 0 && d.x.n_cols >= 2 && d.x.n_slices > 0 && d.x.is_finite(),
                this->name() + " requires a finite observations-by-coordinates-by-features array with at least two coordinates.");
        require(d.trials.n_elem == 0, "N is not accepted for cube components.");
    }
    virtual void validate_parameters(const Data<arma::Cube<Scalar>>& d, const Parameters& p) const override {
        const arma::mat& a = matrix_parameter(p, parameter_key().c_str());
        require(a.n_rows == d.x.n_cols && a.n_cols == d.x.n_slices && a.is_finite(),
                parameter_key() + " must be a finite coordinates-by-features matrix.");
    }
    virtual Parameters blind_initialize_parameters(const Data<arma::Cube<Scalar>>& d,
            const arma::vec& weights, std::size_t component, std::uint64_t seed) const override {
        arma::vec q = weights;
        std::mt19937_64 rng(seed + UINT64_C(0x9e3779b97f4a7c15) * (component + 1));
        std::uniform_real_distribution<double> perturb(0.25, 1.75);
        for (double& w : q) w *= perturb(rng);
        Parameters p = this->initial_parameters(d);
        this->update_parameters(d, q, p);
        return p;
    }
    virtual arma::mat clustering_data(const Data<arma::Cube<Scalar>>& d) const override {
        arma::mat out(d.x.n_rows, d.x.n_cols * d.x.n_slices);
        for (arma::uword j = 0; j < d.x.n_slices; ++j)
            out.cols(j * d.x.n_cols, (j + 1) * d.x.n_cols - 1) =
                arma::conv_to<arma::mat>::from(d.x.slice(j));
        return out;
    }
};

template<class Scalar = double>
class MviDirichlet : public IndependentCube<Scalar> {
    double max_conc_;
public:
    explicit MviDirichlet(double max_conc = 1e6)
        : max_conc_(max_conc) { detail::check_upper(max_conc, "max_conc"); }
    virtual double max_conc() const { return max_conc_; }
    virtual std::string name() const override { return "MviDirichlet"; }
    virtual std::string measure() const override { return "simplex"; }
    virtual std::string parameter_key() const override { return "concentration"; }
    virtual void validate_data(const Data<arma::Cube<Scalar>>& d) const override {
        IndependentCube<Scalar>::validate_data(d);
        for (arma::uword j = 0; j < d.x.n_slices; ++j)
            for (arma::uword i = 0; i < d.x.n_rows; ++i) {
                long double total = 0;
                for (arma::uword c = 0; c < d.x.n_cols; ++c) {
                    require(d.x(i,c,j) > 0 && d.x(i,c,j) < 1,
                            "Dirichlet coordinates must lie strictly between zero and one.");
                    total += d.x(i,c,j);
                }
                require(std::abs(total - 1) <= 1e-8, "Dirichlet coordinates must sum to one in each observation and feature.");
            }
    }
    virtual Parameters initial_parameters(const Data<arma::Cube<Scalar>>& d) const override {
        return {{"concentration", arma::mat(d.x.n_cols, d.x.n_slices, arma::fill::value(
            std::min(1.0, max_conc_ / d.x.n_cols)))}};
    }
    virtual void validate_parameters(const Data<arma::Cube<Scalar>>& d, const Parameters& p) const override {
        IndependentCube<Scalar>::validate_parameters(d,p);
        const arma::mat& a = matrix_parameter(p,"concentration");
        require(arma::all(arma::vectorise(a) > 0) &&
                arma::all(arma::sum(a,0) <= max_conc_ * (1 + 1e-8)),
                "Dirichlet concentrations must be positive with each feature sum within max_conc.");
    }
    virtual arma::vec log_density(const Data<arma::Cube<Scalar>>& d, const Parameters& p) const override {
        const arma::mat& a = matrix_parameter(p,"concentration");
        arma::vec out(d.x.n_rows, arma::fill::zeros);
        for (arma::uword j=0;j<d.x.n_slices;++j) {
            double normalizer = R::lgammafn(arma::accu(a.col(j)));
            for (arma::uword c=0;c<d.x.n_cols;++c) normalizer -= R::lgammafn(a(c,j));
            for (arma::uword i=0;i<d.x.n_rows;++i) {
                out[i] += normalizer;
                for (arma::uword c=0;c<d.x.n_cols;++c)
                    out[i] += (a(c,j)-1)*std::log(static_cast<double>(d.x(i,c,j)));
            }
        }
        return out;
    }
    virtual void update_parameters(const Data<arma::Cube<Scalar>>& d,
                                   const arma::vec& q, Parameters& p) const override {
        arma::mat& a=std::get<arma::mat>(p["concentration"]);
        const double weight = arma::accu(q);
        if (weight == 0) return;
        for(arma::uword j=0;j<d.x.n_slices;++j) {
            arma::vec logs(d.x.n_cols);
            for(arma::uword c=0;c<d.x.n_cols;++c)
                logs[c]=detail::weighted_average(d.x.slice(j),c,q,[](double x){return std::log(x);});
            a.col(j)=detail::dirichlet_estimate(logs,max_conc_,a.col(j));
        }
    }
};

template<class Scalar = std::int64_t>
class MviMultinomial : public IndependentCube<Scalar> {
    double prob_penalty_;
public:
    explicit MviMultinomial(double prob_penalty = 0) : prob_penalty_(prob_penalty) {
        require(std::isfinite(prob_penalty) && prob_penalty >= 0, "prob_penalty must be finite and nonnegative.");
    }
    virtual double prob_penalty() const { return prob_penalty_; }
    virtual double log_penalty(const Parameters& p) const override {
        return prob_penalty_ == 0 ? 0 : prob_penalty_ * arma::accu(arma::log(matrix_parameter(p, "probability")));
    }
    virtual std::string name() const override { return "MviMultinomial"; }
    virtual bool uses_previous_parameters(const Data<arma::Cube<Scalar>>& data,
            const arma::Col<double>& q) const override {
        if (prob_penalty_ > 0) return false;
        for (arma::uword j = 0; j < data.x.n_slices; ++j) {
            bool informative = false;
            for (arma::uword i = 0; i < data.x.n_rows && !informative; ++i)
                if (q[i] > 0)
                    for (arma::uword c = 0; c < data.x.n_cols; ++c)
                        if (data.x(i, c, j) > 0) { informative = true; break; }
            if (!informative) return true; // all-zero totals retain old probabilities
        }
        return false;
    }
    virtual std::string measure() const override { return "counting"; }
    virtual std::string parameter_key() const override { return "probability"; }
    virtual void validate_data(const Data<arma::Cube<Scalar>>& d) const override {
        IndependentCube<Scalar>::validate_data(d);
        for(arma::uword j=0;j<d.x.n_slices;++j)
            for(arma::uword i=0;i<d.x.n_rows;++i) {
                long double total=0;
                for(arma::uword c=0;c<d.x.n_cols;++c) {
                    const long double x=d.x(i,c,j);
                    require(x>=0 && std::floor(x)==x,"Multinomial observations must be nonnegative integer counts.");
                    total+=x;
                }
                require(total<=9007199254740991.0L,"Multinomial totals must not exceed 2^53 - 1.");
            }
    }
    virtual Parameters initial_parameters(const Data<arma::Cube<Scalar>>& d) const override {
        return {{"probability",arma::mat(d.x.n_cols,d.x.n_slices,arma::fill::value(1.0/d.x.n_cols))}};
    }
    virtual void validate_parameters(const Data<arma::Cube<Scalar>>& d, const Parameters& p) const override {
        IndependentCube<Scalar>::validate_parameters(d,p);
        const arma::mat& a=matrix_parameter(p,"probability");
        require(arma::all(arma::vectorise(a)>=0) && arma::all(arma::abs(arma::sum(a,0)-1)<=1e-8),
                "Multinomial probabilities must be nonnegative and sum to one in each feature.");
        if (prob_penalty_ > 0) require(arma::all(arma::vectorise(a) > 0),
                "A positive multinomial prob_penalty requires strictly positive probabilities.");
    }
    virtual arma::vec log_density(const Data<arma::Cube<Scalar>>& d, const Parameters& p) const override {
        const arma::mat& a=matrix_parameter(p,"probability");
        arma::vec out(d.x.n_rows,arma::fill::zeros);
        for(arma::uword j=0;j<d.x.n_slices;++j)
            for(arma::uword i=0;i<d.x.n_rows;++i) {
                double remaining=0;
                for(arma::uword c=0;c<d.x.n_cols;++c) remaining+=d.x(i,c,j);
                // Conditional binomial factorization avoids subtracting large log factorials.
                for(arma::uword c=0;c+1<d.x.n_cols;++c) {
                    double mass=arma::accu(a.col(j).rows(c,d.x.n_cols-1));
                    double probability=mass>0 ? a(c,j)/mass : 0;
                    out[i]+=R::dbinom(d.x(i,c,j),remaining,probability,true);
                    remaining-=d.x(i,c,j);
                }
                if(remaining>0 && a(d.x.n_cols-1,j)==0)
                    out[i]=-std::numeric_limits<double>::infinity();
            }
        return out;
    }
    virtual void update_parameters(const Data<arma::Cube<Scalar>>& d,
                                   const arma::vec& q, Parameters& p) const override {
        arma::mat& a=std::get<arma::mat>(p["probability"]);
        for(arma::uword j=0;j<d.x.n_slices;++j) {
            std::vector<long double> counts(d.x.n_cols, prob_penalty_);
            long double total = 0;
            for(arma::uword c=0;c<d.x.n_cols;++c) {
                for (arma::uword i=0;i<d.x.n_rows;++i)
                    counts[c] += static_cast<long double>(q[i]) * d.x(i,c,j);
                total += counts[c];
            }
            if (total > 0) for (arma::uword c=0;c<d.x.n_cols;++c)
                a(c,j) = static_cast<double>(counts[c] / total);
        }
    }
    virtual arma::mat clustering_data(const Data<arma::Cube<Scalar>>& d) const override {
        arma::mat out=IndependentCube<Scalar>::clustering_data(d);
        for(arma::uword j=0;j<d.x.n_slices;++j)
            for(arma::uword i=0;i<d.x.n_rows;++i) {
                auto row=out.submat(i,j*d.x.n_cols,i,(j+1)*d.x.n_cols-1);
                double total=arma::accu(row);
                if(total>0) row/=total; else row.fill(1.0/d.x.n_cols);
            }
        return out;
    }
};
} // namespace RcppEM
#endif
