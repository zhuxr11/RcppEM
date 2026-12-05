#ifndef RCPPEM_CLUSTERR_CLUSTERING_H
#define RCPPEM_CLUSTERR_CLUSTERING_H

#include <RcppEM/r_interface.h>
#include <ClusterRHeader.h>
#include <set>

namespace RcppEM {

// ClusterR's header resets R's seed for every run. Preserve the enclosing
// Rcpp RNG scope, including its internal state, around those calls.
class ClusterRRngGuard {
    Rcpp::Environment global_;
    Rcpp::RObject seed_;
public:
    ClusterRRngGuard() : global_(Rcpp::Environment::global_env()) {
        PutRNGstate();
        seed_ = Rcpp::clone(Rcpp::RObject(global_[".Random.seed"]));
    }
    ~ClusterRRngGuard() {
        global_[".Random.seed"] = seed_;
        GetRNGstate();
    }
};

class ClusterRKMeansModule : public Clustering {
    int iterations_, starts_;
    std::string criterion_;
    double smoothing_;
public:
    ClusterRKMeansModule(int iterations, int starts, std::string criterion, double smoothing)
        : iterations_(iterations), starts_(starts), criterion_(std::move(criterion)), smoothing_(smoothing) {
        if (iterations_ < 1 || starts_ < 1) throw std::invalid_argument("iterations and starts must be positive.");
        if (criterion_ != "AIC" && criterion_ != "BIC") throw std::invalid_argument("criterion must be AIC or BIC.");
        if (!std::isfinite(smoothing_) || smoothing_ < 0 || smoothing_ >= 1)
            throw std::invalid_argument("Clustering smoothing must lie in [0, 1).");
    }
    virtual bool selects_k() const override { return true; }
    virtual SEXP pointer() const { return clustering_handle(std::make_shared<ClusterRKMeansModule>(*this)); }
    virtual ClusteringResult cluster(const arma::mat& x, arma::uword max_k, std::uint64_t seed) const override {
        if (!x.is_finite() || x.n_cols == 0 || max_k == 0 || max_k > x.n_rows)
            throw std::invalid_argument("Invalid clustering data or component count.");
        if (max_k > 1 && (x.n_rows < 4 || max_k > x.n_rows - 2))
            throw std::invalid_argument("ClusterR requires K <= the number of positive-weight observations minus 2.");
        if (x.n_rows > INT_MAX || x.n_cols > INT_MAX || max_k > INT_MAX)
            throw std::invalid_argument("Clustering dimensions exceed ClusterR's integer limit.");
        const double bound = std::sqrt(std::numeric_limits<double>::max() /
                             (8.0 * static_cast<double>(x.n_rows) * static_cast<double>(x.n_cols)));
        if (arma::abs(x).max() > bound) throw std::invalid_argument("Clustering distances would overflow.");
        std::vector<arma::uword> distinct;
        std::set<std::vector<double>> seen;
        for (arma::uword i = 0; i < x.n_rows; ++i) {
            std::vector<double> row(x.n_cols);
            for (arma::uword j = 0; j < x.n_cols; ++j) row[j] = x(i, j);
            if (seen.insert(row).second) distinct.push_back(i);
        }
        const double per_component = x.n_cols * (criterion_ == "AIC" ? 2.0 : std::log(static_cast<double>(x.n_rows)));
        arma::mat centered = x.each_row() - arma::mean(x, 0);
        double best = arma::accu(arma::square(centered)) + per_component;
        arma::uword best_k = 1;
        arma::uvec best_labels(x.n_rows, arma::fill::zeros);
        ClusteringResult out;
        out.method = "ClusterR_" + criterion_;
        std::mt19937_64 rng(seed);
        ClusterRRngGuard guard;
        clustR::ClustHeader engine;
        std::size_t failed_candidates = 0;
        for (arma::uword k = 2; k <= max_k && k <= distinct.size(); ++k) {
            bool candidate_succeeded = false;
            for (int start = 0; start < starts_; ++start) {
                ++out.attempts;
                std::shuffle(distinct.begin(), distinct.end(), rng);
                arma::mat centers(k, x.n_cols);
                for (arma::uword j = 0; j < k; ++j) centers.row(j) = x.row(distinct[j]);
                arma::mat data = x;
                try {
                    Rcpp::NumericMatrix initial = Rcpp::wrap(centers);
                    const Rcpp::List fit = engine.KMEANS_rcpp(data, static_cast<int>(k), 1, iterations_,
                        "kmeans++", false, false, initial, 1e-4, 1e-6, 0.5,
                        static_cast<int>(seed % INT_MAX));
                    const arma::mat result_centers = Rcpp::as<arma::mat>(fit["centers"]);
                    const arma::rowvec labels = Rcpp::as<arma::rowvec>(fit["clusters"]);
                    const arma::rowvec sums = Rcpp::as<arma::rowvec>(fit["WCSS_per_cluster"]);
                    const arma::rowvec counts = Rcpp::as<arma::rowvec>(fit["obs_per_cluster"]);
                    if (!result_centers.is_finite() || result_centers.n_rows != k ||
                        labels.n_elem != x.n_rows || !labels.is_finite() || sums.n_elem != k ||
                        !sums.is_finite() || counts.n_elem != k || arma::any(counts <= 0)) continue;
                    bool valid = true;
                    for (double label : labels) if (label < 0 || label >= k || label != std::floor(label)) valid = false;
                    if (!valid) continue;
                    const double score = arma::accu(sums) + per_component * k;
                    if (!std::isfinite(score)) continue;
                    candidate_succeeded = true;
                    if (score < best) {
                        best = score; best_k = k; best_labels = arma::conv_to<arma::uvec>::from(labels.t());
                    }
                } catch (const std::exception&) {
                    // Try the next initialization. The one-cluster solution always remains available.
                }
            }
            if (!candidate_succeeded) ++failed_candidates;
        }
        if (failed_candidates) {
            out.message = "ClusterR could not evaluate " + std::to_string(failed_candidates) + " candidate cluster counts.";
            Rcpp::warning("%s", out.message.c_str());
        }
        if (distinct.size() < max_k) {
            const std::string warning = "Counts above the number of distinct observations cannot form nonempty k-means clusters.";
            if (!out.message.empty()) out.message += " ";
            out.message += warning;
            Rcpp::warning("%s", warning.c_str());
        }
        out.success = true;
        out.probabilities = soften_assignments(best_labels, best_k, smoothing_);
        return out;
    }
};
} // namespace RcppEM
#endif
