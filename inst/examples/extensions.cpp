// Copy this installed example to a working directory, then compile with
// Rcpp::sourceCpp("extensions.cpp"). See the README for a complete example.
// [[Rcpp::depends(RcppEM, RcppArmadillo, extraDistr)]]
// [[Rcpp::plugins(cpp17)]]
#include <RcppEM.h>

// A further derived component: update overrides remain dynamically dispatched.
class MvCountedGaussian : public RcppEM::MvGaussian<double> {
public:
    mutable std::size_t updates = 0;
    MvCountedGaussian() : MvGaussian(0.01) {}
    std::string name() const override { return "MvCountedGaussian"; }
    void update_parameters(const RcppEM::Data<arma::mat>& data,
            const arma::vec& q, RcppEM::Parameters& parameters) const override {
        ++updates;
        MvGaussian::update_parameters(data, q, parameters);
    }
};

class RecordingHooks : public RcppEM::Hooks<arma::mat> {
public:
    mutable std::vector<std::string> calls;
    void after_clustering(arma::vec&, std::vector<RcppEM::Parameters>&,
            const RcppEM::Data<arma::mat>&, const arma::vec&, const arma::mat&) const override {
        calls.push_back("initial");
    }
    void adjust_responsibilities(arma::mat& r, const RcppEM::Data<arma::mat>&,
            const arma::vec&, const arma::vec&, const std::vector<RcppEM::Parameters>&,
            std::size_t) const override {
        calls.push_back("soft");
        r.fill(1.0 / r.n_cols);
    }
    void before_m_step(arma::vec&, std::vector<RcppEM::Parameters>&,
            const RcppEM::Data<arma::mat>&, const arma::vec&, const arma::mat&,
            std::size_t) const override {
        calls.push_back("before");
    }
    void after_m_step(arma::vec& alpha, std::vector<RcppEM::Parameters>&,
            const RcppEM::Data<arma::mat>&, const arma::vec&, const arma::mat&,
            std::size_t) const override {
        calls.push_back("after");
        alpha.fill(1.0 / alpha.n_elem);
    }
};

// Custom cube data: independent unit-variance normals at every coordinate.
// This example is deliberately a different type from the built-in matrix model.
class MviCubeNormal : public RcppEM::Component<arma::Cube<double>, arma::Cube<double>> {
public:
    std::string name() const override { return "MviCubeNormal"; }
    std::string measure() const override { return "Lebesgue"; }
    void validate_data(const RcppEM::Data<arma::cube>& data) const override {
        RcppEM::require(data.x.is_finite() && data.x.n_cols > 0 && data.x.n_slices > 0,
                        "Invalid cube.");
    }
    arma::cube initial_parameters(const RcppEM::Data<arma::cube>& data) const override {
        return arma::cube(1, data.x.n_cols, data.x.n_slices, arma::fill::zeros);
    }
    void validate_parameters(const RcppEM::Data<arma::cube>& data,
            const arma::cube& mean) const override {
        RcppEM::require(mean.n_rows == 1 && mean.n_cols == data.x.n_cols &&
                        mean.n_slices == data.x.n_slices && mean.is_finite(), "Wrong mean shape.");
    }
    arma::vec log_density(const RcppEM::Data<arma::cube>& data,
            const arma::cube& mean) const override {
        arma::vec values(data.x.n_rows, arma::fill::zeros);
        for (arma::uword f = 0; f < data.x.n_slices; ++f)
            for (arma::uword c = 0; c < data.x.n_cols; ++c)
                values -= 0.5 * (arma::square(data.x.slice(f).col(c) - mean(0, c, f)) +
                                 std::log(2 * arma::datum::pi));
        return values;
    }
    void update_parameters(const RcppEM::Data<arma::cube>& data,
            const arma::vec& q, arma::cube& mean) const override {
        if (arma::accu(q) == 0) return;
        for (arma::uword f = 0; f < data.x.n_slices; ++f)
            for (arma::uword c = 0; c < data.x.n_cols; ++c)
                mean(0, c, f) = arma::dot(q, data.x.slice(f).col(c)) / arma::accu(q);
    }
};

// [[Rcpp::export]]
Rcpp::List extension_checks() {
    using namespace RcppEM;
    using Counts = arma::Mat<std::int64_t>;
    Counts x(3, 1), trials(3, 1);
    x[0] = 1; x[1] = 2; x[2] = 4;
    trials[0] = 2; trials[1] = 4; trials[2] = 5;
    Components<Counts> binomial{std::make_shared<MviBinomial<std::int64_t>>()};
    Data<Counts> counts{x, trials};
    const arma::vec weights{0.5, 2, 1};
    const auto count_fit = RcppEM::fit_em(counts, binomial, weights);
    FitInput<Counts> input{counts, binomial, weights, Control(), std::nullopt, nullptr};
    const auto vector_fit = RcppEM::fit_em_vec(std::vector<FitInput<Counts>>{input, input});

    arma::mat observations{{-3, -2}, {-2, -3}, {2, 3}, {3, 2}};
    const auto custom = std::make_shared<MvCountedGaussian>();
    Components<arma::mat> mixed{custom, std::make_shared<MvGaussian<double>>(0.1)};
    Control control;
    control.max_iterations = 1;
    RecordingHooks hooks;
    const auto fit = RcppEM::fit_em(Data<arma::mat>{observations, arma::mat()},
                                  mixed, arma::vec(), control, std::optional<Initial<>>(), hooks);

    arma::cube cube(3, 2, 2);
    for (arma::uword f = 0; f < 2; ++f)
        for (arma::uword j = 0; j < 2; ++j)
            for (arma::uword i = 0; i < 3; ++i) cube(i, j, f) = i + 10 * j + 100 * f;
    Components<arma::cube, arma::cube> cube_components{std::make_shared<MviCubeNormal>()};
    Control cube_control;
    cube_control.initialization = "random";
    const auto cube_fit = RcppEM::fit_em(Data<arma::cube>{cube, arma::cube()},
                                        cube_components, arma::vec(), cube_control);
    return Rcpp::List::create(
        Rcpp::_["binomial_probability"] = matrix_parameter(count_fit.parameters[0], "probability"),
        Rcpp::_["vector_probability"] = matrix_parameter(vector_fit[1].parameters[0], "probability"),
        Rcpp::_["hook_calls"] = hooks.calls,
        Rcpp::_["override_updates"] = static_cast<int>(custom->updates),
        Rcpp::_["adjusted"] = fit.m_step_responsibilities,
        Rcpp::_["cube_mean"] = cube_fit.parameters[0]);
}

// A custom owning handle is sufficient for the existing R fit functions.
// [[Rcpp::export]]
Rcpp::RObject custom_gaussian_component() {
    return RcppEM::component_handle(std::make_shared<MvCountedGaussian>());
}

// [[Rcpp::export]]
Rcpp::RObject custom_em_hooks() {
    return RcppEM::hooks_handle(std::make_shared<RecordingHooks>());
}

// These call the generated registered C++ interfaces, not the templates.
// [[Rcpp::export]]
Rcpp::List generated_interface_check(Rcpp::RObject data, Rcpp::RObject distribution) {
    return RcppEM::fit_em(data, distribution, R_NilValue, R_NilValue,
                         R_NilValue, R_NilValue, R_NilValue, R_NilValue, R_NilValue);
}

// [[Rcpp::export]]
Rcpp::List generated_vector_interface_check(Rcpp::List data, Rcpp::List distributions) {
    return RcppEM::fit_em_vec(data, distributions, R_NilValue, R_NilValue,
                             R_NilValue, R_NilValue, R_NilValue, R_NilValue, R_NilValue);
}

// A deterministic failure exercises EM's fallback without relying on a
// particular Armadillo version's treatment of duplicated observations.
class AlwaysFailKMeans : public RcppEM::ArmadilloKMeans {
protected:
    virtual bool run(arma::mat&, const arma::mat&, arma::uword) const override {
        return false;
    }
public:
    AlwaysFailKMeans() : ArmadilloKMeans(10, 1) {}
};

class MvInitializationProbe : public RcppEM::MvGaussian<double> {
public:
    mutable bool saw_success = false;
    mutable bool saw_failure = false;
    mutable bool received_full_data_and_weights = false;
    virtual RcppEM::Parameters initialize_parameters(
            const RcppEM::Data<arma::mat>& data, const arma::vec& weights,
            const RcppEM::ClusteringResult& assignments,
            std::size_t component, std::uint64_t seed) const override {
        saw_success = assignments.success;
        saw_failure = !assignments.success && assignments.probabilities.n_elem == 0;
        received_full_data_and_weights = data.x.n_rows == 4 && weights.n_elem == 4 &&
            weights[0] == 0 && data.x(0, 0) == 100;
        if (assignments.success) {
            RcppEM::require(arma::all(arma::abs(arma::sum(assignments.probabilities, 1) - 1) < 1e-12),
                            "Soft counts must sum to one before applying weights.");
        }
        return MvGaussian::initialize_parameters(data, weights, assignments, component, seed);
    }
};

// [[Rcpp::export]]
Rcpp::RObject failing_clustering() {
    return RcppEM::clustering_handle(std::make_shared<AlwaysFailKMeans>());
}

// [[Rcpp::export]]
Rcpp::List initialization_checks() {
    static_assert(std::is_base_of<RcppEM::MvGaussian<double>, RcppEM::MviGaussian<double>>::value,
                  "MviGaussian must derive from MvGaussian");
    using namespace RcppEM;
    Data<arma::mat> data{arma::mat{{100, 200}, {-2, -1}, {0, 2}, {3, 4}}, arma::mat()};
    const arma::vec weights{0, 1, 2, 3};
    auto component = std::make_shared<MvInitializationProbe>();
    Components<arma::mat> components{component, component};
    Control control;
    control.max_iterations = 0;
    control.clustering = std::make_shared<AlwaysFailKMeans>();
    const auto fit = RcppEM::fit_em(data, components, weights, control);
    const bool failure_received = component->saw_failure && component->received_full_data_and_weights;
    control.clustering = std::make_shared<ArmadilloKMeans>(30, 1, "static_spread", 0.1);
    const auto successful = RcppEM::fit_em(data, components, weights, control);
    return Rcpp::List::create(
        Rcpp::_["failure_received"] = failure_received,
        Rcpp::_["success_received"] = component->saw_success && component->received_full_data_and_weights,
        Rcpp::_["method"] = fit.initialization_method,
        Rcpp::_["attempts"] = static_cast<int>(fit.clustering_attempts),
        Rcpp::_["alpha"] = fit.alpha,
        Rcpp::_["success_method"] = successful.initialization_method);
}

// Check integer counts that cannot be represented exactly by R doubles.
// [[Rcpp::export]]
arma::vec wide_count_checks() {
    using namespace RcppEM;
    using Counts = arma::Mat<std::int64_t>;
    const std::int64_t n = INT64_C(1152921504606846979); // 2^60 + 3
    const double rare = 1.0 / static_cast<double>(n);
    const std::vector<std::int64_t> counts{0, 1, 2, n / 2, n - 1, n - 1, n, 1000};
    const std::vector<double> probabilities{rare, rare, rare, 0.5,
        std::nextafter(1.0, 0.0), 1.0, 1.0, 900 * rare};
    MviBinomial<std::int64_t> component;
    arma::vec values(counts.size());
    for (std::size_t i = 0; i < counts.size(); ++i) {
        Data<Counts> data{Counts(1, 1), Counts(1, 1)};
        data.x[0] = counts[i];
        data.trials[0] = n;
        component.validate_data(data);
        Parameters parameters{{"probability", arma::mat(1, 1, arma::fill::value(probabilities[i]))}};
        values[i] = component.log_density(data, parameters)[0];
    }
    return values;
}

// Broadcasting lives in the typed component, without R objects or expansion.
// [[Rcpp::export]]
bool typed_trial_broadcast_checks() {
    using namespace RcppEM;
    using Counts = arma::Mat<std::int64_t>;
    Counts x{{0, 1}, {1, 2}, {4, 5}, {5, 6}};
    Counts scalar(1, 1); scalar[0] = 6;
    Counts feature{{5, 6}};
    Counts scalar_full(4, 2, arma::fill::value(6));
    Counts feature_full(4, 2);
    feature_full.col(0).fill(5);
    feature_full.col(1).fill(6);
    const auto component = std::make_shared<MviBinomial<std::int64_t>>(0.5);
    const Components<Counts> components{component, component};
    const arma::vec weights{1, 0.5, 2, 1};
    for (const auto& trials : std::vector<std::pair<Counts, Counts>>{
            {scalar, scalar_full}, {feature, feature_full}, {feature.t(), feature_full}}) {
        const Data<Counts> compact{x, trials.first}, expanded{x, trials.second};
        const auto a = RcppEM::fit_em(compact, components, weights);
        const auto b = RcppEM::fit_em(expanded, components, weights);
        require(arma::approx_equal(a.alpha, b.alpha, "absdiff", 1e-14), "Broadcast mixing weights differ.");
        require(arma::approx_equal(a.responsibilities, b.responsibilities, "absdiff", 1e-14),
                "Broadcast responsibilities differ.");
        require(arma::approx_equal(component->clustering_data(compact),
                                  component->clustering_data(expanded), "absdiff", 1e-14),
                "Broadcast clustering proportions differ.");
        for (std::size_t k = 0; k < components.size(); ++k)
            require(arma::approx_equal(matrix_parameter(a.parameters[k], "probability"),
                                      matrix_parameter(b.parameters[k], "probability"), "absdiff", 1e-14),
                    "Broadcast parameter updates differ.");
    }
    return true;
}

// Cube components and hooks use owning handles with the cube-specific tag.
class MviCustomDirichlet : public RcppEM::MviDirichlet<double> {
public:
    std::string name() const override { return "MviCustomDirichlet"; }
};
class CubeUniformHooks : public RcppEM::Hooks<arma::cube> {
public:
    void adjust_responsibilities(arma::mat& r, const RcppEM::Data<arma::cube>&,
            const arma::vec&, const arma::vec&, const std::vector<RcppEM::Parameters>&,
            std::size_t) const override {
        r.fill(1.0 / r.n_cols);
    }
};
// [[Rcpp::export]]
Rcpp::RObject custom_dirichlet_component() {
    return RcppEM::component_handle(std::make_shared<MviCustomDirichlet>());
}
// [[Rcpp::export]]
Rcpp::RObject custom_cube_hooks() {
    return RcppEM::hooks_handle(std::make_shared<CubeUniformHooks>());
}
// [[Rcpp::export]]
Rcpp::List typed_new_family_checks() {
    using Counts = arma::Mat<std::int64_t>;
    using CountCube = arma::Cube<std::int64_t>;
    RcppEM::Data<Counts> counts{Counts{{1, 0}, {4, 2}, {8, 1}}, Counts()};
    RcppEM::Components<Counts> poisson{std::make_shared<RcppEM::MviPoisson<std::int64_t>>()};
    const arma::vec weights{1, 2, 3};
    const auto p = RcppEM::fit_em(counts, poisson, weights);

    CountCube x(3, 2, 2);
    x.slice(0) = Counts{{1, 2}, {2, 0}, {3, 4}};
    x.slice(1) = Counts{{2, 1}, {0, 2}, {4, 3}};
    RcppEM::Components<CountCube> multinomial{std::make_shared<RcppEM::MviMultinomial<std::int64_t>>()};
    const auto m = RcppEM::fit_em(RcppEM::Data<CountCube>{x, CountCube()}, multinomial, weights);
    return Rcpp::List::create(
        Rcpp::_["lambda"] = RcppEM::matrix_parameter(p.parameters[0], "lambda"),
        Rcpp::_["probability"] = RcppEM::matrix_parameter(m.parameters[0], "probability"));
}