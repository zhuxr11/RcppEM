#ifndef RCPPEM_CLUSTERING_H
#define RCPPEM_CLUSTERING_H
#include <RcppArmadillo.h>
#include <algorithm>
#include <climits>
#include <cstdint>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace RcppEM {
struct ClusteringResult {
    bool success = false;
    arma::mat probabilities; // rows sum to one when success is true; empty on failure
    std::string method = "kmeans";
    std::string message;
    std::size_t attempts = 0;
};

class Clustering {
public:
    virtual ~Clustering() = default;
    // A selecting strategy treats k as an upper bound.
    virtual bool selects_k() const { return false; }
    // Rows are positive-weight observations, columns are clustering coordinates.
    virtual ClusteringResult cluster(const arma::mat& x, arma::uword k,
                                     std::uint64_t seed) const = 0;
};

inline arma::mat soften_assignments(const arma::uvec& labels, arma::uword k, double smoothing) {
    arma::mat probabilities(labels.n_elem, k);
    probabilities.fill(smoothing / k);
    for (arma::uword i = 0; i < labels.n_elem; ++i)
        probabilities(i, labels[i]) += 1 - smoothing;
    return probabilities;
}

inline ClusteringResult random_clusters(arma::uword n, arma::uword k,
        std::uint64_t seed, double smoothing = 0.01) {
    if (k == 0 || k > n) throw std::invalid_argument("Initialization requires at least K positive-weight observations.");
    std::vector<arma::uword> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::mt19937_64 rng(seed);
    std::shuffle(order.begin(), order.end(), rng);
    arma::uvec labels(n);
    for (arma::uword i = 0; i < n; ++i) labels[order[i]] = i % k;
    ClusteringResult out;
    out.success = true;
    out.method = "random";
    out.probabilities = soften_assignments(labels, k, smoothing);
    return out;
}

class ArmadilloKMeans : public Clustering {
    std::size_t max_iterations_, retries_;
    std::string seed_mode_;
    double smoothing_;
protected:
    virtual bool run(arma::mat& centers, const arma::mat& points, arma::uword k) const {
        if (seed_mode_ == "static_subset")
            return arma::kmeans(centers, points, k, arma::static_subset, max_iterations_, false);
        if (seed_mode_ == "static_spread")
            return arma::kmeans(centers, points, k, arma::static_spread, max_iterations_, false);
        return arma::kmeans(centers, points, k, arma::keep_existing, max_iterations_, false);
    }
public:
    explicit ArmadilloKMeans(std::size_t max_iterations = 30, std::size_t retries = 3,
            std::string seed_mode = "keep_existing", double smoothing = 0.01)
        : max_iterations_(max_iterations), retries_(retries),
          seed_mode_(std::move(seed_mode)), smoothing_(smoothing) {
        if (max_iterations_ == 0 || max_iterations_ > INT_MAX || retries_ > INT_MAX)
            throw std::invalid_argument("Clustering iterations must be positive and retries nonnegative, both at most INT_MAX.");
        if (seed_mode_ != "keep_existing" && seed_mode_ != "static_subset" && seed_mode_ != "static_spread")
            throw std::invalid_argument("Unknown Armadillo seed_mode.");
        if (!std::isfinite(smoothing_) || smoothing_ < 0 || smoothing_ >= 1)
            throw std::invalid_argument("Clustering smoothing must lie in [0, 1).");
    }
    virtual std::size_t max_iterations() const { return max_iterations_; }
    virtual std::size_t retries() const { return retries_; }
    virtual std::string seed_mode() const { return seed_mode_; }
    virtual double smoothing() const { return smoothing_; }
    virtual ClusteringResult cluster(const arma::mat& x, arma::uword k,
                                     std::uint64_t seed) const override {
        if (x.n_cols == 0 || !x.is_finite() || k == 0 || k > x.n_rows)
            throw std::invalid_argument("Invalid clustering data or component count.");
        std::mt19937_64 rng(seed);
        std::vector<arma::uword> order(x.n_rows);
        std::iota(order.begin(), order.end(), 0);
        const arma::mat points = x.t();
        ClusteringResult out;
        // Static seeds are deterministic, so repeating a failed run adds nothing.
        const std::size_t limit = seed_mode_ == "keep_existing" ? retries_ + 1 : 1;
        for (std::size_t attempt = 0; attempt < limit; ++attempt) {
            out.attempts = attempt + 1;
            std::shuffle(order.begin(), order.end(), rng);
            arma::mat centers(x.n_cols, k);
            for (arma::uword c = 0; c < k; ++c) centers.col(c) = points.col(order[c]);
            bool ok = false;
            try {
                ok = run(centers, points, k);
            } catch (const std::runtime_error& error) {
                out.message = error.what();
            }
            if (!ok || centers.n_rows != x.n_cols || centers.n_cols != k || !centers.is_finite()) {
                if (out.message.empty()) out.message = "Armadillo k-means did not return valid centers.";
                continue;
            }
            arma::uvec labels(x.n_rows);
            arma::vec distances(x.n_rows);
            for (arma::uword i = 0; i < x.n_rows; ++i) {
                arma::vec d(k);
                for (arma::uword c = 0; c < k; ++c)
                    d[c] = arma::accu(arma::square(points.col(i) - centers.col(c)));
                if (!d.is_finite()) { ok = false; break; }
                labels[i] = d.index_min();
                distances[i] = d[labels[i]];
            }
            if (!ok) { out.message = "Clustering distances overflowed."; continue; }
            // Repair empty groups due to tied distances before softening labels.
            arma::uvec sizes(k, arma::fill::zeros);
            for (auto label : labels) ++sizes[label];
            for (arma::uword c = 0; c < k; ++c) if (sizes[c] == 0) {
                arma::uword donor = 0;
                double best = -1;
                for (arma::uword i = 0; i < labels.n_elem; ++i)
                    if (sizes[labels[i]] > 1 && distances[i] > best) { donor = i; best = distances[i]; }
                if (best < 0) { ok = false; break; }
                --sizes[labels[donor]];
                labels[donor] = c;
                ++sizes[c];
            }
            if (!ok) { out.message = "Unable to repair an empty cluster."; continue; }
            out.success = true;
            out.probabilities = soften_assignments(labels, k, smoothing_);
            out.message.clear();
            return out;
        }
        // Failure is explicit. Only the EM engine decides on parameter fallback.
        out.method = "failed";
        return out;
    }
};
} // namespace RcppEM
#endif
