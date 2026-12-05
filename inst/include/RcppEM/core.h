#ifndef RCPPEM_CORE_H
#define RCPPEM_CORE_H

#include "clustering.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <typeinfo>
#include <variant>
#include <vector>

namespace RcppEM {

using Parameter = std::variant<double, arma::Mat<double>, arma::Cube<double>>;
using Parameters = std::map<std::string, Parameter>;

namespace detail {
inline bool same_parameter_values(const Parameters& left, const Parameters& right) {
    if (left.size() != right.size()) return false;
    auto other = right.begin();
    for (const auto& entry : left) {
        if (entry.first != other->first || entry.second.index() != other->second.index())
            return false;
        const bool equal = std::visit([&](const auto& value) {
            using Value = std::decay_t<decltype(value)>;
            const Value& previous = std::get<Value>(other->second);
            if constexpr (std::is_same<Value, double>::value) {
                return value == previous;
            } else {
                if (value.n_rows != previous.n_rows || value.n_cols != previous.n_cols)
                    return false;
                if constexpr (std::is_same<Value, arma::Cube<double>>::value)
                    if (value.n_slices != previous.n_slices) return false;
                return std::equal(value.begin(), value.end(), previous.begin());
            }
        }, entry.second);
        if (!equal) return false;
        ++other;
    }
    return true;
}
} // namespace detail

// Observation axes: rows = observations; last axis = features. Extra trial
// counts are supplied per fit, not stored in a reusable distribution object.
template<class Array>
struct Data {
    Array x;
    Array trials;
};

struct Control {
    std::size_t max_iterations = 200;
    double tolerance = 1e-8;
    std::string initialization = "kmeans"; // kmeans, random, supplied
    std::size_t clustering_iterations = 30;
    std::shared_ptr<const Clustering> clustering;
    double initialization_smoothing = 0.01;
    std::uint64_t seed = 1;
};

inline void require(bool condition, const std::string& message) {
    if (!condition) throw std::invalid_argument(message);
}

template<class Array, class Param = Parameters>
class Component {
public:
    using array_type = Array;
    using parameter_type = Param;
    virtual ~Component() = default;
    // Conditional M-step for decorators. An extension must implement partial
    // constraints explicitly; restoring fields after an unconstrained update
    // is generally not a conditional maximization.
    virtual void update_free_parameters(const Data<Array>& data,
            const arma::Col<double>& q, Param& parameters, const Param&) const {
        throw std::invalid_argument(name() + " does not implement partial fixed-parameter updates; override update_free_parameters().");
    }
    virtual void prepare_fixed_parameters(const Data<Array>&, Param&, const Param&) const {}
    virtual arma::Col<double> fixed_initialization_weights(const Data<Array>&,
            arma::Col<double> q, const Param&) const { return q; }
    virtual bool uses_previous_free_parameters(const Data<Array>& data,
            const arma::Col<double>& q, const Param&) const {
        return uses_previous_parameters(data, q);
    }
    virtual std::string name() const = 0;
    // Components in one model must use a common dominating measure.
    virtual std::string measure() const = 0;
    virtual void validate_data(const Data<Array>& data) const = 0;
    virtual Param initial_parameters(const Data<Array>& data) const = 0;
    virtual void validate_parameters(const Data<Array>& data, const Param& parameters) const = 0;
    virtual arma::Col<double> log_density(const Data<Array>& data, const Param& parameters) const = 0;
    virtual void update_parameters(const Data<Array>& data,
                                   const arma::Col<double>& weighted_responsibilities,
                                   Param& parameters) const = 0;
    // Conservative default for extension components. Override together with
    // update_parameters() if its dependence on old parameters changes.
    virtual bool uses_previous_parameters(const Data<Array>&,
            const arma::Col<double>&) const { return true; }
    virtual bool warn_ignored_before_m_step(const Data<Array>& data,
            const arma::Col<double>& q, const Param& previous,
            const Param& parameters, std::size_t component) const {
        if constexpr (std::is_same<Param, Parameters>::value) {
            if (!uses_previous_parameters(data, q) &&
                    !detail::same_parameter_values(previous, parameters)) {
                const std::string message = name() + " (component " +
                    std::to_string(component + 1) +
                    "): before_m_step() changed component parameters, but this "
                    "distribution's M-step does not use old parameter values; "
                    "the changes will not affect this parameter update.";
                Rcpp::warning("%s", message.c_str());
                return true;
            }
        }
        return false;
    }
    virtual Param blind_initialize_parameters(const Data<Array>&,
            const arma::Col<double>&, std::size_t, std::uint64_t) const {
        throw std::invalid_argument("This component requires an override of blind_initialize_parameters() after clustering failure.");
    }
    // Both branches receive the complete data and separate sample weights.
    virtual Param initialize_parameters(const Data<Array>& data,
            const arma::Col<double>& weights, const ClusteringResult& assignments,
            std::size_t component, std::uint64_t seed) const {
        if (!assignments.success)
            return blind_initialize_parameters(data, weights, component, seed);
        Param parameters = initial_parameters(data);
        update_parameters(data, weights % assignments.probabilities.col(component), parameters);
        return parameters;
    }
    virtual double log_penalty(const Param&) const { return 0.0; }
    virtual arma::Mat<double> clustering_data(const Data<Array>&) const {
        throw std::invalid_argument("This component requires supplied initialization or an overridden clustering_data().");
    }
};

template<class Array, class Param = Parameters>
using Components = std::vector<std::shared_ptr<const Component<Array, Param>>>;

// Hook arguments explicitly distinguish mutable fit state from read-only data.
// A hook implementation may also define a (const) objective contribution.
template<class Array, class Param = Parameters>
class Hooks {
public:
    virtual ~Hooks() = default;
    virtual void after_clustering(arma::Col<double>&, std::vector<Param>&,
        const Data<Array>&, const arma::Col<double>&, const arma::Mat<double>&) const {}
    virtual void adjust_responsibilities(arma::Mat<double>&,
        const Data<Array>&, const arma::Col<double>&, const arma::Col<double>&,
        const std::vector<Param>&, std::size_t) const {}
    virtual void before_m_step(arma::Col<double>&, std::vector<Param>&,
        const Data<Array>&, const arma::Col<double>&, const arma::Mat<double>&,
        std::size_t) const {}
    virtual void after_m_step(arma::Col<double>&, std::vector<Param>&,
        const Data<Array>&, const arma::Col<double>&, const arma::Mat<double>&,
        std::size_t) const {}
    virtual double log_penalty(const arma::Col<double>&, const std::vector<Param>&) const { return 0.0; }
};

template<class Param = Parameters>
struct Initial {
    arma::Col<double> alpha;
    std::vector<Param> parameters;
};

template<class Param = Parameters>
struct Result {
    arma::Col<double> alpha;
    std::vector<Param> parameters;
    arma::Mat<double> responsibilities; // posterior at returned parameters
    arma::Mat<double> m_step_responsibilities; // last hook-adjusted E-step
    std::vector<double> log_likelihood_history;
    std::vector<double> objective_history;
    std::vector<std::string> component_names;
    std::size_t iterations = 0;
    std::size_t objective_decreases = 0;
    bool converged = false;
    std::string status = "max_iterations";
    std::string initialization_method = "supplied";
    std::string initialization_message;
    std::size_t clustering_attempts = 0;
};

inline void validate_control(const Control& c) {
    require(std::isfinite(c.tolerance) && c.tolerance >= 0, "tolerance must be finite and nonnegative.");
    require(c.clustering_iterations > 0, "clustering_iterations must be positive.");
    require(std::isfinite(c.initialization_smoothing) && c.initialization_smoothing >= 0 &&
            c.initialization_smoothing < 1, "initialization_smoothing must lie in [0, 1).");
    require(c.initialization == "kmeans" || c.initialization == "random" ||
            c.initialization == "supplied", "Unknown initialization method.");
}

inline arma::Col<double> validate_weights(const arma::Col<double>& input, arma::uword n) {
    arma::Col<double> w = input.n_elem ? input : arma::Col<double>(n, arma::fill::ones);
    require(w.n_elem == n && w.is_finite() && arma::all(w >= 0),
            "weights must have one finite, nonnegative value per observation.");
    require(std::isfinite(arma::accu(w)) && arma::accu(w) > 0,
            "The sum of weights must be finite and positive.");
    return w;
}

inline void validate_alpha(const arma::Col<double>& a, arma::uword k) {
    require(a.n_elem == k && a.is_finite() && arma::all(a >= 0) &&
            std::abs(arma::accu(a) - 1) <= 1e-8,
            "Mixing weights must be finite, nonnegative, and sum to one.");
}

inline void validate_responsibilities(const arma::Mat<double>& r, arma::uword n, arma::uword k) {
    require(r.n_rows == n && r.n_cols == k && r.is_finite() && arma::all(arma::vectorise(r) >= 0),
            "Responsibilities must be a finite, nonnegative observations-by-components matrix.");
    require(arma::all(arma::abs(arma::sum(r, 1) - 1) <= 1e-8),
            "Every responsibility row must sum to one.");
}

// Clustering is unweighted on positive-weight observations. Estimation after
// assignment is weighted. Center selection and explicit random assignments use
// a local generator; Armadillo may use the R RNG for emergency center recovery.
inline ClusteringResult initialize_assignments(const arma::mat& x,
        const arma::vec& w, arma::uword k, const Control& control) {
    const arma::uvec positive = arma::find(w > 0);
    require(k > 0 && k <= positive.n_elem, "Initialization requires at least K positive-weight observations.");
    require(x.n_rows == w.n_elem && x.n_cols > 0 && x.is_finite(), "Invalid clustering representation.");
    ClusteringResult out;
    if (k == 1) {
        out.success = true;
        out.probabilities.ones(positive.n_elem, 1);
        out.method = "single_component";
    } else if (control.initialization == "kmeans") {
        const ArmadilloKMeans defaults(control.clustering_iterations, 3, "keep_existing",
                                      control.initialization_smoothing);
        const Clustering& strategy = control.clustering ? *control.clustering : defaults;
        out = strategy.cluster(x.rows(positive), k, control.seed);
    } else {
        out = random_clusters(positive.n_elem, k, control.seed, control.initialization_smoothing);
    }
    if (!out.success) {
        require(out.probabilities.n_elem == 0, "Failed clustering must not return soft assignments.");
        return out;
    }
    const arma::uword selected = out.probabilities.n_cols;
    const bool selecting = control.clustering && control.clustering->selects_k();
    require(selected > 0 && (selecting ? selected <= k : selected == k),
            "Clustering returned an invalid number of components.");
    validate_responsibilities(out.probabilities, positive.n_elem, selected);
    arma::mat full(w.n_elem, selected, arma::fill::ones);
    full /= static_cast<double>(selected);
    full.rows(positive) = out.probabilities;
    out.probabilities = std::move(full);
    return out;
}
template<class Array, class Param>
inline void validate_state(const Data<Array>& data, const Components<Array, Param>& components,
        const arma::vec& alpha, const std::vector<Param>& parameters) {
    validate_alpha(alpha, components.size());
    require(parameters.size() == components.size(), "One parameter object is required per component.");
    for (std::size_t k = 0; k < components.size(); ++k)
        components[k]->validate_parameters(data, parameters[k]);
}

template<class Array, class Param>
inline double expectation(const Data<Array>& data, const Components<Array, Param>& components,
        const arma::vec& w, const arma::vec& alpha, const std::vector<Param>& parameters,
        arma::mat& r) {
    const arma::uword n = data.x.n_rows, k = components.size();
    arma::mat logp(n, k);
    for (arma::uword c = 0; c < k; ++c) {
        const arma::vec column = components[c]->log_density(data, parameters[c]);
        require(column.n_elem == n, "A component returned the wrong number of log densities.");
        for (double value : column)
            require(!std::isnan(value) && value != std::numeric_limits<double>::infinity(),
                    "Component log densities must be finite or negative infinity.");
        if (alpha[c] == 0) logp.col(c).fill(-std::numeric_limits<double>::infinity());
        else logp.col(c) = column + std::log(alpha[c]);
    }
    r.set_size(n, k);
    double likelihood = 0;
    for (arma::uword i = 0; i < n; ++i) {
        const double maximum = logp.row(i).max();
        if (!std::isfinite(maximum)) {
            require(w[i] == 0, "A positive-weight observation has zero probability under every active component.");
            r.row(i) = alpha.t(); // explicitly excluded from fitting and likelihood
            continue;
        }
        const arma::rowvec terms = arma::exp(logp.row(i) - maximum);
        const double total = arma::accu(terms);
        r.row(i) = terms / total;
        if (w[i] > 0) likelihood += w[i] * (maximum + std::log(total));
    }
    require(std::isfinite(likelihood), "The weighted log likelihood overflowed.");
    return likelihood;
}

template<class Array, class Param = Parameters>
Result<Param> fit_em(const Data<Array>& data, const Components<Array, Param>& supplied_components,
        const arma::Col<double>& weights = arma::Col<double>(), const Control& control = Control(),
        const std::optional<Initial<Param>>& initial = std::nullopt,
        const Hooks<Array, Param>& hooks = Hooks<Array, Param>(),
        const std::function<void()>& interrupt = std::function<void()>()) {
    validate_control(control);
    Components<Array, Param> components = supplied_components;
    const arma::uword n = data.x.n_rows;
    arma::uword k = components.size();
    require(n > 0 && k > 0, "Data and components must be nonempty.");
    const bool selecting = control.clustering && control.clustering->selects_k();
    if (selecting) {
        require(!initial && control.initialization == "kmeans",
                "K selection requires k-means initialization and no supplied initial parameters.");
        for (const auto& component : components)
            require(component == components.front(),
                    "K selection requires copies of the same component object.");
    }
    const arma::vec w = validate_weights(weights, n);
    Result<Param> out;
    for (const auto& component : components) {
        require(static_cast<bool>(component), "A component pointer is null.");
        component->validate_data(data);
        out.component_names.push_back(component->name());
    }
    for (const auto& component : components)
        require(component->measure() == components.front()->measure(),
                "Components must use the same observation measure (PMFs and PDFs cannot be combined directly).");
    if (initial) {
        out.alpha = initial->alpha;
        out.parameters = initial->parameters;
    } else {
        require(control.initialization != "supplied", "Supplied initialization requires alpha and parameters.");

        arma::mat representation;
        if (control.initialization == "random") representation.zeros(n, 1);
        else representation = components.front()->clustering_data(data);
        const ClusteringResult initialization = initialize_assignments(representation, w, k, control);
        out.initialization_method = initialization.success ? initialization.method : "blind_fallback";
        out.initialization_message = initialization.message;
        out.clustering_attempts = initialization.attempts;
        if (initialization.success) {
            k = initialization.probabilities.n_cols;
            components.resize(k);
            out.component_names.resize(k);
            arma::mat q = initialization.probabilities;
            q.each_col() %= w;
            out.alpha = arma::sum(q, 0).t() / arma::accu(w);
        } else {
            Rcpp::warning("Clustering failed; using distribution-specific blind initialization with data and weights. %s",
                          initialization.message.c_str());
            out.alpha.ones(k);
            out.alpha /= static_cast<double>(k);
        }
        for (arma::uword c = 0; c < k; ++c)
            out.parameters.push_back(components[c]->initialize_parameters(data, w, initialization, c, control.seed));
        hooks.after_clustering(out.alpha, out.parameters, data, w, initialization.probabilities);
    }
    validate_state(data, components, out.alpha, out.parameters);
    auto objective = [&](double likelihood) {
        double value = likelihood + hooks.log_penalty(out.alpha, out.parameters);
        for (arma::uword c = 0; c < k; ++c) value += components[c]->log_penalty(out.parameters[c]);
        require(std::isfinite(value), "The penalized objective is not finite; check parameters and priors.");
        return value;
    };
    double likelihood = expectation(data, components, w, out.alpha, out.parameters, out.responsibilities);
    out.log_likelihood_history.push_back(likelihood);
    out.objective_history.push_back(objective(likelihood));
    out.m_step_responsibilities = out.responsibilities;
    std::vector<bool> warned_before_m_step(k, false);
    const bool custom_hooks = typeid(hooks) != typeid(Hooks<Array, Param>);
    for (std::size_t iteration = 1; iteration <= control.max_iterations; ++iteration) {
        if (interrupt) interrupt();
        arma::mat r = out.responsibilities;
        hooks.adjust_responsibilities(r, data, w, out.alpha, out.parameters, iteration);
        validate_responsibilities(r, n, k);
        arma::mat q = r;
        q.each_col() %= w;
        std::vector<std::optional<Param>> before_hook;
        if (custom_hooks) {
            before_hook.resize(k);
            for (arma::uword c = 0; c < k; ++c)
                if (!warned_before_m_step[c] &&
                        !components[c]->uses_previous_parameters(data, q.col(c)))
                    before_hook[c] = out.parameters[c];
        }
        hooks.before_m_step(out.alpha, out.parameters, data, w, r, iteration);
        validate_state(data, components, out.alpha, out.parameters);
        out.alpha = arma::sum(q, 0).t() / arma::accu(w);
        for (arma::uword c = 0; c < k; ++c) {
            if (custom_hooks && before_hook[c])
                warned_before_m_step[c] = components[c]->warn_ignored_before_m_step(
                    data, q.col(c), *before_hook[c], out.parameters[c], c);
            components[c]->update_parameters(data, q.col(c), out.parameters[c]);
        }
        hooks.after_m_step(out.alpha, out.parameters, data, w, r, iteration);
        validate_state(data, components, out.alpha, out.parameters);
        likelihood = expectation(data, components, w, out.alpha, out.parameters, out.responsibilities);
        const double value = objective(likelihood);
        const double previous = out.objective_history.back();
        const double scale = 1 + std::abs(previous);
        const double roundoff = 64 * std::numeric_limits<double>::epsilon() * scale;
        if (value < previous - roundoff) ++out.objective_decreases;
        out.log_likelihood_history.push_back(likelihood);
        out.objective_history.push_back(value);
        out.m_step_responsibilities = std::move(r);
        out.iterations = iteration;
        if (value >= previous - roundoff && std::abs(value - previous) <= control.tolerance * scale) {
            out.converged = true;
            out.status = "converged";
            break;
        }
    }
    return out;
}

template<class Array, class Param = Parameters>
struct FitInput {
    Data<Array> data;
    Components<Array, Param> components;
    arma::Col<double> weights;
    Control control;
    std::optional<Initial<Param>> initial;
    std::shared_ptr<const Hooks<Array, Param>> hooks;
};

template<class Array, class Param = Parameters>
std::vector<Result<Param>> fit_em_vec(const std::vector<FitInput<Array, Param>>& inputs,
        const std::function<void()>& interrupt = std::function<void()>()) {
    std::vector<Result<Param>> results;
    results.reserve(inputs.size());
    const Hooks<Array, Param> defaults;
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        const auto& input = inputs[i];
        try {
            results.push_back(fit_em(input.data, input.components, input.weights, input.control,
                             input.initial, input.hooks ? *input.hooks : defaults, interrupt));
        } catch (const std::exception& error) {
            throw std::runtime_error("Fit " + std::to_string(i + 1) + ": " + error.what());
        }
    }
    return results;
}

} // namespace RcppEM
#endif
