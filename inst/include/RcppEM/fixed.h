#ifndef RCPPEM_FIXED_H
#define RCPPEM_FIXED_H
#include "core.h"

namespace RcppEM {
namespace detail {
// Scalar values broadcast; matrices/cubes have exact dimensions. Copies own
// their storage, including values originally constructed from R or temporaries.
inline Parameters resolve_fixed(const Parameters& values, const Parameters& prototype) {
    Parameters out;
    for (const auto& entry : values) {
        auto target = prototype.find(entry.first);
        require(target != prototype.end(), "Unknown fixed parameter: " + entry.first);
        out[entry.first] = std::visit([&](const auto& model) -> Parameter {
            using T = std::decay_t<decltype(model)>;
            const double* scalar = std::get_if<double>(&entry.second);
            if constexpr (std::is_same<T, double>::value) {
                require(scalar && std::isfinite(*scalar), "Fixed parameter must be a finite scalar: " + entry.first);
                return *scalar;
            } else {
                T value = model;
                if (scalar) value.fill(*scalar);
                else {
                    const auto* supplied = std::get_if<T>(&entry.second);
                    require(supplied != nullptr, "Wrong type for fixed parameter: " + entry.first);
                    bool shape = supplied->n_rows == model.n_rows && supplied->n_cols == model.n_cols;
                    if constexpr (std::is_same<T, arma::Cube<double>>::value)
                        shape = shape && supplied->n_slices == model.n_slices;
                    require(shape, "Wrong dimensions for fixed parameter: " + entry.first);
                    value = *supplied;
                }
                require(value.is_finite(), "Fixed parameters must be finite: " + entry.first);
                return value;
            }
        }, target->second);
    }
    return out;
}
inline void apply_fixed(Parameters& parameters, const Parameters& values) {
    for (const auto& entry : values) parameters[entry.first] = entry.second;
}
inline void check_fixed(const Parameters& parameters, const Parameters& values) {
    for (const auto& entry : values) {
        const auto it = parameters.find(entry.first);
        require(it != parameters.end() && same_parameter_values(
            Parameters{{entry.first, it->second}}, Parameters{{entry.first, entry.second}}),
            "Parameter '" + entry.first + "' conflicts with fixed(); initial values and hooks must preserve fixed values.");
    }
}
} // namespace detail

template<class Array>
class FixedComponent : public Component<Array> {
    std::shared_ptr<const Component<Array>> component_;
    Parameters values_;
protected:
    virtual Parameters resolved(const Data<Array>& data) const {
        return detail::resolve_fixed(values_, component_->initial_parameters(data));
    }
public:
    FixedComponent(std::shared_ptr<const Component<Array>> component, Parameters values)
        : component_(std::move(component)), values_(values) {
        // Deliberately copy the variants: moving an Armadillo external-memory
        // view would retain its borrowed storage. Copy construction detaches it.
        require(static_cast<bool>(component_), "fixed() requires a non-null component.");
        require(!values_.empty(), "fixed() requires at least one named parameter.");
        // Re-decoration merges constraints; the outermost value wins.
        if (auto inner = std::dynamic_pointer_cast<const FixedComponent<Array>>(component_)) {
            Parameters merged = inner->values_;
            detail::apply_fixed(merged, values_);
            values_ = std::move(merged);
            component_ = inner->component_;
        }
    }
    virtual const Parameters& fixed_parameters() const { return values_; }
    virtual std::string name() const override { return component_->name(); }
    virtual std::string measure() const override { return component_->measure(); }
    virtual void validate_data(const Data<Array>& d) const override {
        component_->validate_data(d);
        const Parameters p = initial_parameters(d);
        component_->validate_parameters(d, p);
    }
    virtual Parameters initial_parameters(const Data<Array>& d) const override {
        Parameters p = component_->initial_parameters(d);
        const Parameters held = detail::resolve_fixed(values_, p);
        detail::apply_fixed(p, held);
        component_->prepare_fixed_parameters(d, p, held);
        detail::check_fixed(p, held);
        return p;
    }
    virtual void validate_parameters(const Data<Array>& d, const Parameters& p) const override {
        detail::check_fixed(p, resolved(d));
        component_->validate_parameters(d, p);
    }
    virtual arma::Col<double> log_density(const Data<Array>& d, const Parameters& p) const override {
        return component_->log_density(d, p);
    }
    virtual double log_penalty(const Parameters& p) const override { return component_->log_penalty(p); }
    virtual arma::Mat<double> clustering_data(const Data<Array>& d) const override {
        return component_->clustering_data(d);
    }
    virtual bool uses_previous_parameters(const Data<Array>& d, const arma::Col<double>& q) const override {
        const Parameters held = resolved(d);
        return held.size() == component_->initial_parameters(d).size() ||
            component_->uses_previous_free_parameters(d, q, held);
    }
    virtual void update_parameters(const Data<Array>& d, const arma::Col<double>& q,
                                   Parameters& p) const override {
        const Parameters held = resolved(d);
        detail::check_fixed(p, held);
        if (held.size() != component_->initial_parameters(d).size())
            component_->update_free_parameters(d, q, p, held);
        detail::check_fixed(p, held);
    }
    virtual Parameters initialize_parameters(const Data<Array>& d,
            const arma::Col<double>& weights, const ClusteringResult& assignments,
            std::size_t component, std::uint64_t seed) const override {
        if (!assignments.success) return blind_initialize_parameters(d, weights, component, seed);
        Parameters p = initial_parameters(d);
        const Parameters held = resolved(d);
        const arma::Col<double> q = component_->fixed_initialization_weights(
            d, arma::Col<double>(weights % assignments.probabilities.col(component)), held);
        update_parameters(d, q, p);
        return p;
    }
    virtual Parameters blind_initialize_parameters(const Data<Array>& d,
            const arma::Col<double>& weights, std::size_t component, std::uint64_t seed) const override {
        // Preserve the distribution's blind initializer, then condition its
        // free parameters using reproducible perturbed observation weights.
        const Parameters held = resolved(d);
        if (held.size() == component_->initial_parameters(d).size()) return initial_parameters(d);
        Parameters p = component_->blind_initialize_parameters(d, weights, component, seed);
        detail::apply_fixed(p, held);
        component_->prepare_fixed_parameters(d, p, held);
        arma::Col<double> q = weights;
        std::mt19937_64 rng(seed + UINT64_C(0x9e3779b97f4a7c15) * (component + 1));
        std::uniform_real_distribution<double> perturb(0.25, 1.75);
        for (double& value : q) value *= perturb(rng);
        q = component_->fixed_initialization_weights(d, std::move(q), held);
        update_parameters(d, q, p);
        return p;
    }
};

// Typed overloads use ordinary copy/move semantics, never C varargs. The
// shared-pointer overload preserves the dynamic type of extension components.
template<class C>
inline auto fixed(std::shared_ptr<C> component, Parameters values)
        -> std::shared_ptr<const Component<typename C::array_type>> {
    using Array = typename C::array_type;
    return std::make_shared<FixedComponent<Array>>(std::move(component), std::move(values));
}
template<class C>
inline auto fixed(C component, Parameters values)
        -> std::shared_ptr<const Component<typename C::array_type>> {
    return fixed(std::make_shared<C>(std::move(component)), std::move(values));
}
} // namespace RcppEM
#endif
