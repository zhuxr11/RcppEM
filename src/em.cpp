#include <RcppEM/r_interface.h>

// [[Rcpp::interfaces(r, cpp)]]

namespace {

arma::mat numeric_matrix(Rcpp::RObject input, const std::string& name) {
    RcppEM::require((TYPEOF(input) == REALSXP || TYPEOF(input) == INTSXP) && Rf_isMatrix(input),
                    name + " must be a numeric or integer matrix.");
    RcppEM::require(!Rf_inherits(input, "integer64"),
                    "bit64 integer64 storage is not an ordinary numeric matrix; use the int64_t C++ interface for exact 64-bit counts.");
    Rcpp::NumericMatrix value = Rcpp::as<Rcpp::NumericMatrix>(input);
    return arma::mat(value.begin(), value.nrow(), value.ncol(), true);
}

// Shape conversion only: distribution-specific classes interpret the shape.
arma::mat numeric_matrix_or_vector(Rcpp::RObject input, const std::string& name) {
    if (Rf_isMatrix(input)) return numeric_matrix(input, name);
    RcppEM::require((TYPEOF(input) == REALSXP || TYPEOF(input) == INTSXP) &&
                    Rf_isNull(Rf_getAttrib(input, R_DimSymbol)) && Rf_xlength(input) > 0,
                    name + " must be a nonempty numeric or integer scalar, vector, or matrix.");
    RcppEM::require(!Rf_inherits(input, "integer64"),
                    "bit64 integer64 storage is not an ordinary numeric vector; use the int64_t C++ interface.");
    const Rcpp::NumericVector value = Rcpp::as<Rcpp::NumericVector>(input);
    return arma::mat(value.begin(), 1, value.size());
}

double scalar_number(Rcpp::RObject input, const std::string& name) {
    RcppEM::require((TYPEOF(input) == REALSXP || TYPEOF(input) == INTSXP) && Rf_xlength(input) == 1,
                    name + " must be a numeric scalar.");
    double value = Rcpp::as<double>(input);
    RcppEM::require(std::isfinite(value), name + " must be finite.");
    return value;
}

std::size_t nonnegative_integer(Rcpp::RObject input, const std::string& name, bool positive = false) {
    double value = scalar_number(input, name);
    RcppEM::require(value >= (positive ? 1 : 0) && value == std::floor(value) && value <= INT_MAX,
                    name + " must be a representable " + (positive ? "positive" : "nonnegative") + " integer.");
    return static_cast<std::size_t>(value);
}

RcppEM::Control read_control(Rcpp::RObject input) {
    RcppEM::Control out;
    if (Rf_isNull(input)) return out;
    RcppEM::require(TYPEOF(input) == VECSXP, "control must be a named list.");
    const Rcpp::List values(input);
    if (values.size() == 0) return out;
    RcppEM::require(!Rf_isNull(Rf_getAttrib(values, R_NamesSymbol)), "control must be a named list.");
    const Rcpp::CharacterVector names = values.names();
    RcppEM::require(names.size() == values.size(), "control must be a named list.");
    for (R_xlen_t i = 0; i < values.size(); ++i) {
        RcppEM::require(STRING_ELT(names, i) != NA_STRING, "control names cannot be missing.");
        const std::string key = Rcpp::as<std::string>(names[i]);
        if (key == "max_iterations") out.max_iterations = nonnegative_integer(values[i], key);
        else if (key == "tolerance") out.tolerance = scalar_number(values[i], key);
        else if (key == "initialization") out.initialization = Rcpp::as<std::string>(values[i]);
        else if (key == "clustering_iterations") out.clustering_iterations = nonnegative_integer(values[i], key, true);
        else if (key == "initialization_smoothing") out.initialization_smoothing = scalar_number(values[i], key);
        else if (key == "seed") out.seed = nonnegative_integer(values[i], key);
        else Rcpp::stop("Unknown control option: %s", key);
    }
    RcppEM::validate_control(out);
    return out;
}

Rcpp::RObject read_component_handle(Rcpp::RObject input) {
    Rcpp::RObject handle(input);
    if (TYPEOF(input) != EXTPTRSXP) {
        RcppEM::require(Rf_isS4(input) || TYPEOF(input) == ENVSXP,
                        "distribution must be a concrete RcppEM component object, handle, or list of components.");
        Rcpp::Function dollar = Rcpp::Environment::base_env()["$"];
        Rcpp::Function accessor = dollar(input, "pointer");
        handle = accessor();
    }
    return handle;
}

bool uses_cube_components(Rcpp::RObject distribution) {
    if (TYPEOF(distribution) == VECSXP) {
        RcppEM::require(Rf_xlength(distribution) > 0, "The component list must not be empty.");
        distribution = VECTOR_ELT(distribution, 0);
    }
    const Rcpp::RObject handle = read_component_handle(distribution);
    RcppEM::require(TYPEOF(handle) == EXTPTRSXP && R_ExternalPtrAddr(handle) &&
        (R_ExternalPtrTag(handle) == Rf_install("RcppEM_component_v1") ||
         R_ExternalPtrTag(handle) == Rf_install("RcppEM_cube_component_v1")),
        "Invalid or expired RcppEM component handle.");
    return R_ExternalPtrTag(handle) == Rf_install("RcppEM_cube_component_v1");
}

template<class Array>
std::shared_ptr<const RcppEM::Component<Array>> read_component(Rcpp::RObject input) {
    const Rcpp::RObject handle = read_component_handle(input);
    RcppEM::require(TYPEOF(handle) == EXTPTRSXP &&
        R_ExternalPtrTag(handle) == Rf_install(std::is_same<Array, arma::mat>::value ? "RcppEM_component_v1" : "RcppEM_cube_component_v1") && R_ExternalPtrAddr(handle),
        "Invalid, expired, or wrong-dimension RcppEM component handle; use a matrix component for a matrix and a cube component for a 3D array.");
    const Rcpp::XPtr<std::shared_ptr<const RcppEM::Component<Array>>> pointer(handle);
    RcppEM::require(static_cast<bool>(*pointer), "Null distribution component.");
    return *pointer;
}

std::shared_ptr<const RcppEM::Clustering> read_clustering(Rcpp::RObject input) {
    Rcpp::RObject handle(input);
    if (TYPEOF(input) != EXTPTRSXP) {
        RcppEM::require(Rf_isS4(input) || TYPEOF(input) == ENVSXP,
                        "clustering must be an ArmadilloKMeans object or custom clustering handle.");
        Rcpp::Function dollar = Rcpp::Environment::base_env()["$"];
        Rcpp::Function accessor = dollar(input, "pointer");
        handle = accessor();
    }
    RcppEM::require(TYPEOF(handle) == EXTPTRSXP &&
        R_ExternalPtrTag(handle) == Rf_install("RcppEM_clustering_v1") && R_ExternalPtrAddr(handle),
        "Invalid or expired clustering handle.");
    const Rcpp::XPtr<std::shared_ptr<const RcppEM::Clustering>> pointer(handle);
    RcppEM::require(static_cast<bool>(*pointer), "Null clustering strategy.");
    return *pointer;
}
RcppEM::Parameters read_parameters(Rcpp::RObject input) {
    RcppEM::require(TYPEOF(input) == VECSXP, "Each component parameter object must be a named list.");
    Rcpp::List values(input);
    RcppEM::Parameters out;
    if (values.size() == 0) return out;
    RcppEM::require(!Rf_isNull(Rf_getAttrib(values, R_NamesSymbol)), "Component parameters must be named.");
    Rcpp::CharacterVector names = values.names();
    RcppEM::require(names.size() == values.size(), "Component parameters must be named.");
    for (R_xlen_t i = 0; i < values.size(); ++i) {
        RcppEM::require(STRING_ELT(names, i) != NA_STRING, "Parameter names cannot be missing.");
        const std::string name = Rcpp::as<std::string>(names[i]);
        SEXP value = values[i];
        RcppEM::require(TYPEOF(value) == REALSXP || TYPEOF(value) == INTSXP, "Parameters must be numeric.");
        Rcpp::IntegerVector dimensions;
        SEXP shape = Rf_getAttrib(value, R_DimSymbol);
        if (!Rf_isNull(shape)) dimensions = Rcpp::IntegerVector(shape);
        if (dimensions.size() == 3) {
            Rcpp::NumericVector buffer = Rcpp::as<Rcpp::NumericVector>(value);
            out[name] = arma::cube(buffer.begin(), dimensions[0], dimensions[1], dimensions[2], true);
        } else if (dimensions.size() == 2) {
            out[name] = numeric_matrix(value, name);
        } else {
            RcppEM::require(dimensions.size() == 0, "Parameters support vectors, matrices, and three-dimensional arrays.");
            Rcpp::NumericVector buffer = Rcpp::as<Rcpp::NumericVector>(value);
            out[name] = arma::mat(buffer.begin(), buffer.size(), 1, true);
        }
    }
    return out;
}

Rcpp::List wrap_parameters(const RcppEM::Parameters& parameters) {
    Rcpp::List out;
    for (const auto& entry : parameters)
        out[entry.first] = std::visit([](const auto& value) -> SEXP { return Rcpp::wrap(value); }, entry.second);
    return out;
}

Rcpp::List wrap_result(const RcppEM::Result<>& fit) {
    Rcpp::List parameters(fit.parameters.size());
    for (std::size_t i = 0; i < fit.parameters.size(); ++i) parameters[i] = wrap_parameters(fit.parameters[i]);
    Rcpp::List out = Rcpp::List::create(
        Rcpp::_["alpha"] = Rcpp::NumericVector(fit.alpha.begin(), fit.alpha.end()),
        Rcpp::_["parameters"] = parameters,
        Rcpp::_["responsibilities"] = fit.responsibilities,
        Rcpp::_["m_step_responsibilities"] = fit.m_step_responsibilities,
        Rcpp::_["log_likelihood"] = fit.log_likelihood_history.back(),
        Rcpp::_["objective"] = fit.objective_history.back(),
        Rcpp::_["log_likelihood_history"] = fit.log_likelihood_history,
        Rcpp::_["objective_history"] = fit.objective_history,
        Rcpp::_["iterations"] = static_cast<double>(fit.iterations),
        Rcpp::_["converged"] = fit.converged,
        Rcpp::_["status"] = fit.status,
        Rcpp::_["objective_decreases"] = static_cast<double>(fit.objective_decreases),
        Rcpp::_["component_names"] = fit.component_names,
        Rcpp::_["initialization"] = Rcpp::List::create(
            Rcpp::_["method"] = fit.initialization_method,
            Rcpp::_["clustering_attempts"] = static_cast<double>(fit.clustering_attempts),
            Rcpp::_["message"] = fit.initialization_message));
    out.attr("class") = Rcpp::CharacterVector::create("RcppEM_fit", "list");
    return out;
}

template<class Array>
Rcpp::List run_fit_typed(const RcppEM::Data<Array>& data, Rcpp::RObject distribution, Rcpp::RObject K,
                   Rcpp::RObject weights, Rcpp::RObject initial, Rcpp::RObject control, Rcpp::RObject hooks, Rcpp::RObject clustering) {
    RcppEM::Components<Array> components;
    if (TYPEOF(distribution) == VECSXP) {
        Rcpp::List supplied(distribution);
        RcppEM::require(supplied.size() > 0, "The component list must not be empty.");
        if (!Rf_isNull(K)) RcppEM::require(nonnegative_integer(K, "K", true) == static_cast<std::size_t>(supplied.size()),
                                           "K must equal the number of supplied components.");
        for (SEXP component : supplied) components.push_back(read_component<Array>(component));
    } else {
        const auto component = read_component<Array>(distribution);
        const std::size_t count = Rf_isNull(K) ? 1 : nonnegative_integer(K, "K", true);
        components.assign(count, component);
    }
    arma::vec w;
    if (!Rf_isNull(weights)) w = Rcpp::as<arma::vec>(weights);
    RcppEM::Control settings = read_control(control);
    if (!Rf_isNull(clustering)) settings.clustering = read_clustering(clustering);
    if (settings.clustering && settings.clustering->selects_k()) {
        RcppEM::require(TYPEOF(distribution) != VECSXP,
                        "K selection requires a single component object, not a component list.");
        RcppEM::require(Rf_isNull(initial) && settings.initialization == "kmeans",
                        "K selection requires k-means initialization and no supplied initial parameters.");
    }
    std::optional<RcppEM::Initial<>> start;
    if (!Rf_isNull(initial)) {
        RcppEM::require(TYPEOF(initial) == VECSXP, "initial must be a list containing alpha and parameters.");
        const Rcpp::List supplied(initial);
        RcppEM::require(supplied.containsElementNamed("alpha") && supplied.containsElementNamed("parameters"),
                        "initial must contain alpha and parameters.");
        start.emplace();
        start->alpha = Rcpp::as<arma::vec>(supplied["alpha"]);
        const Rcpp::List parameters = supplied["parameters"];
        for (SEXP parameter : parameters) start->parameters.push_back(read_parameters(parameter));
    }
    using HooksPtr = std::shared_ptr<const RcppEM::Hooks<Array>>;
    HooksPtr callbacks = std::make_shared<RcppEM::Hooks<Array>>();
    if (!Rf_isNull(hooks)) {
        RcppEM::require(TYPEOF(hooks) == EXTPTRSXP && R_ExternalPtrTag(hooks) == Rf_install(std::is_same<Array, arma::mat>::value ? "RcppEM_hooks_v1" : "RcppEM_cube_hooks_v1") &&
                        R_ExternalPtrAddr(hooks), "hooks must be a valid RcppEM hooks handle.");
        callbacks = *Rcpp::XPtr<HooksPtr>(hooks);
        RcppEM::require(static_cast<bool>(callbacks), "Null hooks.");
    }
    return wrap_result(RcppEM::fit_em(data, components, w, settings, start, *callbacks,
                                     []() { Rcpp::checkUserInterrupt(); }));
}

void conversion_message(const std::string& text) {
    const Rcpp::Function message = Rcpp::Environment::base_env()["message"];
    message(text);
}

arma::mat observation_matrix(Rcpp::RObject input) {
    if (Rf_isMatrix(input)) return numeric_matrix(input, "data");
    SEXP dims = Rf_getAttrib(input, R_DimSymbol);
    RcppEM::require((TYPEOF(input) == REALSXP || TYPEOF(input) == INTSXP) &&
        (Rf_isNull(dims) || Rf_length(dims) == 1) && Rf_xlength(input) > 0,
        "data must be a nonempty numeric or integer vector or observations-by-features matrix.");
    RcppEM::require(!Rf_inherits(input, "integer64"),
        "bit64 integer64 storage is not an ordinary numeric vector; use the int64_t C++ interface.");
    const Rcpp::NumericVector buffer = Rcpp::as<Rcpp::NumericVector>(input);
    arma::mat out(buffer.begin(), buffer.size(), 1);
    conversion_message("Converting data vector to a " + std::to_string(out.n_rows) +
        " x 1 matrix (observations x features).");
    return out;
}

Rcpp::List run_fit(Rcpp::RObject input, Rcpp::RObject distribution, Rcpp::RObject K, Rcpp::RObject weights, Rcpp::RObject N,
                   Rcpp::RObject initial, Rcpp::RObject control, Rcpp::RObject hooks, Rcpp::RObject clustering) {
    SEXP dims = Rf_getAttrib(input, R_DimSymbol);
    const int rank = Rf_isNull(dims) ? 0 : Rf_length(dims);
    if (rank == 3 || uses_cube_components(distribution)) {
        RcppEM::require(rank == 2 || rank == 3,
            "Cube-component data must be an observations-by-coordinates matrix or an observations-by-coordinates-by-features array.");
        RcppEM::require((TYPEOF(input) == REALSXP || TYPEOF(input) == INTSXP) &&
                        !Rf_inherits(input, "integer64"), "data must be an ordinary numeric or integer array.");
        RcppEM::require(Rf_isNull(N), "N is not accepted for cube components.");
        Rcpp::IntegerVector shape(dims);
        Rcpp::NumericVector buffer = Rcpp::as<Rcpp::NumericVector>(input);
        RcppEM::Data<arma::cube> data{
            arma::cube(buffer.begin(), shape[0], shape[1], rank == 2 ? 1 : shape[2], true), arma::cube()};
        if (rank == 2) conversion_message("Converting 2D data to a " +
            std::to_string(shape[0]) + " x " + std::to_string(shape[1]) +
            " x 1 array (observations x coordinates/categories x features).");
        return run_fit_typed(data, distribution, K, weights, initial, control, hooks, clustering);
    }
    RcppEM::Data<arma::mat> data{observation_matrix(input), arma::mat()};
    if (!Rf_isNull(N)) data.trials = numeric_matrix_or_vector(N, "N");
    return run_fit_typed(data, distribution, K, weights, initial, control, hooks, clustering);
}
void validate_list_argument(Rcpp::RObject value, R_xlen_t size, const std::string& name) {
    RcppEM::require(Rf_isNull(value) || (TYPEOF(value) == VECSXP && Rf_xlength(value) == size),
                    name + " must be NULL or a list with one entry per model.");
}

Rcpp::RObject list_element(Rcpp::RObject value, R_xlen_t index) {
    return Rf_isNull(value) ? R_NilValue : VECTOR_ELT(value, index);
}
} // anonymous namespace

//' Estimate a finite mixture model by weighted expectation-maximization
//'
//' Fit a mixture with reusable component objects, optional clustering
//' initialization, sample weights, and C++ extension hooks. For an observation
//' \eqn{x_i}, component PMFs or PDFs \eqn{f_k(x_i;\theta_k)}, and mixing
//' proportions \eqn{\alpha_k\geq 0}, \eqn{\sum_{k=1}^K\alpha_k=1}, the
//' observed mixture is a weighted sum:
//' \deqn{p(x_i\mid\alpha,\theta)=\sum_{k=1}^K\alpha_k f_k(x_i;\theta_k).}
//' Introduce a latent label \eqn{Z_i\mid\alpha\sim\mathrm{Categorical}(\alpha)}
//' and indicators \eqn{z_{ik}=1} when \eqn{Z_i=k}, and zero otherwise.
//' Exactly one indicator is one, so the conditional and joint models have
//' equivalent product forms:
//' \deqn{p(x_i\mid z_i,\theta)=\prod_{k=1}^K f_k(x_i;\theta_k)^{z_{ik}},
//' \qquad p(x_i,z_i\mid\alpha,\theta)=
//' \prod_{k=1}^K[\alpha_k f_k(x_i;\theta_k)]^{z_{ik}}.}
//' Only the selected component contributes; factors with zero exponent are one.
//' Summing over the K possible labels recovers the weighted-sum mixture above.
//' These exponents
//' are membership indicators, not mixing proportions: the geometric product
//' \eqn{\prod_k f_k(x_i;\theta_k)^{\alpha_k}} generally is not a normalized
//' mixture distribution. A Bayesian extension treats \eqn{\alpha} itself as
//' Dirichlet-distributed; see the mixing-proportion prior below.
//'
//' This implementation follows the latent-indicator formulation described in
//' the original 'RcppEM'
//' methylation-haplotype derivation, generalized to arbitrary component
//' distributions. CelFiE (Caggiano et al., 2021) is an example of this EM
//' formulation in methylation-based cell-type decomposition; 'RcppEM' does not
//' reproduce CelFiE's reference-panel or multi-individual model.
//'
//' @param data An observations-by-features numeric or integer matrix. A vector
//'   (including a one-dimensional array) becomes a one-column matrix: multiple
//'   observations of one feature. For [MviDirichlet] or [MviMultinomial], use an
//'   observations-by-coordinates-by-features array, or an observations-by-coordinates
//'   matrix (two-dimensional array), which gains a one-feature third dimension.
//'   The first dimension is always observations. Automatic conversions emit
//'   messages with the resulting dimensions; use [base::suppressMessages()] for
//'   quiet conversion.
//' @param distribution One concrete component object, replicated K times, or
//'   a list of component objects for one mixture. Components must describe the
//'   same observations relative to the same probability measure.
//' @param K Number of mixture components. NULL means one for a single object,
//'   or the length of a component list. With [ClusterRKMeans], K is the
//'   maximum number of components considered.
//' @param weights Nonnegative, finite double sample weights, one per row.
//'   NULL means all ones. At least one weight must be positive.
//' @param N For binomial components, nonnegative integer-valued trial counts:
//'   a scalar shared by all observations and features; a vector with one count
//'   per feature, shared across observations; or a matrix with the same
//'   dimensions as data. N is required for MviBinomial and MviBetaBinomial. Use MviBernoulli for
//'   binary data without N. Broadcasting is implemented by MviBinomial.
//'   Other supplied families do not accept N.
//' @param initial NULL for initialization, or a list with alpha and parameters.
//'   alpha is a probability vector; parameters is a list of K named parameter
//'   lists. See [RcppEM-distributions] for the available families and their parameters.
//'   Supplying initial bypasses clustering and the post-clustering hook.
//' @param control A named list. Defaults: max_iterations = 200, tolerance =
//'   1e-8, initialization = "kmeans", clustering_iterations = 30,
//'   initialization_smoothing = 0.01, seed = 1. initialization can also be
//'   "random" or "supplied". A supplied initial value always takes precedence.
//' @param hooks NULL, or an owning external pointer created in C++ with
//'   RcppEM::hooks_handle(). See [RcppEM-extension] for in-place hook signatures.
//' @param clustering NULL for default Armadillo k-means, or an
//'   [ArmadilloKMeans], [ClusterRKMeans], or custom clustering handle. Used only with
//'   kmeans initialization; its settings override clustering_iterations.
//'
//' @section General mixture model:
//' For observations independent conditional on alpha and theta, the observed-
//' data likelihood multiplies mixture densities across observations, retaining
//' the sum over components:
//' \deqn{L(\alpha,\theta)=\prod_i\left[\sum_k\alpha_k f_k(x_i;\theta_k)\right].}
//' When the latent indicators are included, the complete-data likelihood is
//' \deqn{L_c(\alpha,\theta;x,z)=\prod_i\prod_k
//'       [\alpha_k f_k(x_i;\theta_k)]^{z_{ik}}.}
//' Taking logarithms gives
//' \deqn{\ell_c=\sum_i\sum_k z_{ik}
//'       [\log\alpha_k+\log f_k(x_i;\theta_k)].}
//' EM takes the conditional expectation of this log likelihood over the
//' unobserved indicators. It does not replace the observed mixture sum with
//' a geometric product.
//'
//' @section Mixing-proportion prior:
//' In a Bayesian formulation, the vector of mixing proportions is a random
//' variable \eqn{\alpha\sim\mathrm{Dirichlet}(\gamma_1,\ldots,\gamma_K)},
//' where fixed hyperparameters \eqn{\gamma_k>0} govern its prior distribution.
//' For \eqn{K\geq 2}, its density on the simplex is
//' \deqn{p(\alpha\mid\gamma)=
//' \frac{\Gamma(\sum_k\gamma_k)}{\prod_k\Gamma(\gamma_k)}
//' \prod_k\alpha_k^{\gamma_k-1}.}
//' Given \eqn{\alpha}, labels are categorical as above; the indicators remain
//' discrete zero-or-one variables. The Dirichlet prior mean is
//' \eqn{\gamma_k/\sum_l\gamma_l}. Writing \eqn{\gamma_k=\tau m_k} separates
//' a positive prior mean vector \eqn{m}, whose entries sum to one, from concentration
//' \eqn{\tau>0}. For \eqn{K=1} the only mixing proportion is \eqn{\alpha=1}.
//'
//' The current default estimates \eqn{\alpha} by maximum likelihood. This gives the
//' same maximizer as a uniform Dirichlet prior (all \eqn{\gamma} entries equal one),
//' but does not integrate over \eqn{\alpha} or return its posterior distribution.
//' A nonuniform Dirichlet prior is an optional C++ hook extension, not a
//' built-in fit_em argument. Its MAP update is derived below.
//'
//' @section E-step and weights:
//' At iteration t, Bayes' rule gives posterior responsibilities
//' \deqn{r_{ik}^{(t)} =
//' \frac{\alpha_k^{(t)} f_k(x_i;\theta_k^{(t)})}
//' {\sum_l\alpha_l^{(t)}f_l(x_i;\theta_l^{(t)})}.}
//' Sample weights are case or frequency weights in the objective
//' \deqn{\ell_w(\alpha,\theta)=\sum_i w_i
//' \log\left[\sum_k\alpha_k f_k(x_i;\theta_k)\right].}
//' They do not enter the posterior normalization. Define
//' \eqn{q_{ik}=w_i r_{ik}^{(t)}}. The expected complete-data objective is
//' \deqn{Q=\sum_{i,k}q_{ik}
//'       [\log\alpha_k+\log f_k(x_i;\theta_k)]+\log\pi(\theta).}
//' The unpenalized part can equivalently be written as
//' \deqn{\exp(Q_{\mathrm{unpenalized}})=
//'       \prod_i\prod_k[\alpha_k f_k(x_i;\theta_k)]^{w_i r_{ik}^{(t)}}.}
//' This product is the exponentiated expected complete-data log likelihood,
//' not the observed-data likelihood. A Dirichlet prior on \eqn{\alpha} adds
//' \eqn{\sum_k(\gamma_k-1)\log\alpha_k} to \eqn{Q}, up to a constant.
//' Multiplying every sample weight by a constant preserves unpenalized
//' estimates, but changes the relative strength of a fixed prior.
//'
//' @section M-step:
//' Let \eqn{n_k=\sum_i q_{ik}}. A Lagrange multiplier for
//' \eqn{\sum_k\alpha_k=1} gives
//' \eqn{n_k/\alpha_k-\lambda=0}, hence \eqn{\lambda=\sum_i w_i} and
//' \deqn{\alpha_k^{(t+1)}=\frac{\sum_i q_{ik}}{\sum_i w_i}.}
//' The exact M-step for each component maximizes
//' \deqn{\theta_k^{(t+1)}=\operatorname*{arg\,max}_{\theta_k}
//' \left\{\sum_i q_{ik}\log f_k(x_i;\theta_k)+\log\pi_k(\theta_k)\right\}.}
//' Exact closed-form families use this maximizer. Other supplied families take
//' one accepted Newton or augmented-EM step, satisfying the generalized EM
//' condition \eqn{Q_k(\theta_k^{(t+1)})\ge Q_k(\theta_k^{(t)})} up to rounding.
//' There is no inner parameter-convergence loop. Sequential parameter blocks
//' use newly updated values from earlier blocks; beta and Dirichlet
//' concentrations use one joint vector step. Backtracking only damps the
//' proposed step to preserve feasibility and objective improvement.
//' Distribution-specific children implement log densities and these updates;
//' see their class documentation for the derivations.
//'
//'
//' For \eqn{K\ge 2}, with a Dirichlet prior on \eqn{\alpha}, its part of \eqn{Q} is instead
//' \eqn{\sum_k(n_k+\gamma_k-1)\log\alpha_k}. Setting
//' \eqn{(n_k+\gamma_k-1)/\alpha_k-\lambda=0} and enforcing the simplex
//' constraint gives the interior MAP update
//' \deqn{\alpha_k^{(t+1)}=
//'       \frac{n_k+\gamma_k-1}{\sum_i w_i+\sum_l\gamma_l-K}.}
//' This interior formula requires every \eqn{n_k+\gamma_k-1>0}. If the
//' coefficients are all nonnegative with a positive sum, zero coefficients
//' can instead receive zero mixing proportion at the boundary. A negative
//' coefficient makes this objective unbounded as that proportion approaches
//' zero, so the formula is not a valid general update for such hyperparameters.
//' In the degenerate case where all coefficients are zero, this \eqn{\alpha}
//' objective is constant. Adding \eqn{\gamma_k} rather than \eqn{\gamma_k-1} to the
//' effective counts gives a different update, not this MAP M-step.
//'
//' To implement the Dirichlet extension, override after_m_step() to update
//' alpha from the weighted responsibilities, and log_penalty() to add the
//' matching Dirichlet term. Initialization and boundary handling must also
//' respect the chosen prior. See [RcppEM-extension].
//'
//' @section Initialization and numerical behavior:
//' Armadillo k-means operates on positive-weight rows. Binomial initialization
//' uses \eqn{X/N}, taking \eqn{N=0} entries as 0.5; Gaussian initialization uses the raw
//' data. Clustering is unweighted; the initial parameter estimation is weighted.
//' Random initialization assigns shuffled rows to components. Both use a local
//' seeded generator for initial assignments/centers and soften assignments by
//' initialization_smoothing. Armadillo may additionally draw from R's RNG for
//' emergency recovery of empty centers; set.seed() controls those draws.
//' They require at least K positive-weight rows. Supplied values bypass this
//' restriction. Duplicate-point empty clusters are repaired by moving a row.
//' The clustering class retries failed runs and returns either soft counts
//' whose rows sum to one, or a failure status. The EM function checks that
//' status. On success it passes the soft counts, data, and separate sample
//' weights to each component's virtual initialize_parameters().
//' On failure EM warns, sets equal mixing proportions, and calls the same
//' initializer with failure status, full data, and weights. That branch calls
//' the component's virtual blind_initialize_parameters(), without assignments.
//' Built-in binomial probabilities are then drawn from Uniform(0.1, 0.9);
//' Gaussian means are selected from positive-weight data rows and their
//' covariances use global weighted estimates with the family's constraints.
//' The initialization diagnostics identify this path as blind_fallback.
//' Different families share the first component's clustering representation;
//' use supplied initialization when that representation is inappropriate.
//'
//' Likelihoods use log-sum-exp. Full-covariance Gaussian densities use Cholesky
//' solves; independent Gaussian densities sum scalar C++ R::dnorm log densities.
//' Empty components receive \eqn{\alpha=0}; their unpenalized parameters are retained.
//' No unrequested component reseeding occurs. An impossible positive-weight
//' observation causes an error. An impossible zero-weight row is ignored in
//' the objective and its returned responsibilities are set to alpha.
//'
//' @section Convergence and hooks:
//' The objective is the weighted observed log likelihood plus component and
//' hook log penalties, omitting parameter-independent prior constants.
//' Convergence requires an absolute objective change no larger than
//' tolerance times (1 + absolute previous objective), with no decrease beyond
//' floating-point roundoff. A positive decrease counter diagnoses violations;
//' unrestricted hooks need not preserve EM monotonicity. A converged flag
//' indicates this stopping criterion, not a global optimum or identifiability.
//' Multiple initializations may be needed.
//'
//' Hook order is: post-clustering; E-step; responsibility adjustment;
//' pre-M-step; M-step; post-M-step. Hook state is validated before proceeding.
//' The pre-M-step hook supplies starting parameters; closed-form updates can
//' overwrite them. Enforce persistent constraints in an update override or
//' post-M-step hook. Returned posterior responsibilities are recalculated at
//' the final parameters without invoking the adjustment hook an extra time.
//'
//' @return A list of class RcppEM_fit containing alpha; one parameter list per
//'   component; responsibilities at the returned parameters; the last
//'   hook-adjusted m_step_responsibilities; log_likelihood; objective; their
//'   histories including initialization; iterations; converged; status;
//'   objective_decreases; component_names; and initialization diagnostics. With max_iterations=0,
//'   m_step_responsibilities equals the initial posterior.
//' @references Caggiano C, Celona B, Garton F, Mefford J, Black BL,
//'   Henderson R, Lomen-Hoerth C, Dahl A, Zaitlen N (2021).
//'   Comprehensive cell type decomposition of circulating cell-free DNA
//'   with CelFiE. Nature Communications 12, 2717.
//'   \doi{10.1038/s41467-021-22901-x}.
//'
//'   Stan Development Team. Stan Functions Reference: Dirichlet distribution.
//'   \url{https://mc-stan.org/docs/functions-reference/simplex_distributions.html#dirichlet-distribution}.
//' @seealso [MviBernoulli], [MviBinomial], [MvGaussian], [MviGaussian], [fit_em_vec()],
//'   [RcppEM-extension]
//' @examples
//' x <- matrix(c(0, 0, 1, 1, 0, 1, 0, 1), ncol = 2)
//' fit <- fit_em(x, mvi_bernoulli(prob_penalty = 0.5), K = 2)
//' fit$alpha
//' rowSums(fit$responsibilities)
//' @export
// [[Rcpp::export]]
Rcpp::List fit_em(Rcpp::RObject data, Rcpp::RObject distribution, Rcpp::RObject K = R_NilValue,
                  Rcpp::RObject weights = R_NilValue, Rcpp::RObject N = R_NilValue,
                  Rcpp::RObject initial = R_NilValue, Rcpp::RObject control = R_NilValue,
                  Rcpp::RObject hooks = R_NilValue, Rcpp::RObject clustering = R_NilValue) {
    return run_fit(data, distribution, K, weights, N, initial, control, hooks, clustering);
}

//' Fit a list of independent mixture models in C++
//'
//' Iterates over models in C++, with one independent fit per outer list entry.
//' Models may differ in component families, dimensions, component counts,
//' parameters, weights, and controls. Execution is serial.
//'
//' @param data A list of observation vectors, matrices, or three-dimensional
//'   arrays; names are preserved. Each entry uses the conversions and messages
//'   described in [fit_em()].
//' @param distributions A list with one entry per model. Each entry is one
//'   component object or a list of component objects for that model.
//' @param K NULL, a common component count, or one count per model.
//' @param weights,N,initial,control,hooks,clustering NULL, or lists with one entry per
//'   model. A NULL entry uses the default for [fit_em()].
//' @return A list of RcppEM_fit results in input order, preserving data names.
//'   An empty data list returns an empty list. Errors identify the model index
//'   and stop the call; partial results are not returned.
//' @seealso [fit_em()]
//' @examples
//' x <- matrix(c(0, 1, 0, 1), ncol = 1)
//' y <- matrix(c(-2, -1, 1, 2), ncol = 1)
//' fits <- fit_em_vec(list(binary = x, continuous = y),
//'   list(mvi_bernoulli(0.5), mv_gaussian()), K = c(2, 2))
//' @export
// [[Rcpp::export]]
Rcpp::List fit_em_vec(Rcpp::List data, Rcpp::List distributions, Rcpp::RObject K = R_NilValue,
                      Rcpp::RObject weights = R_NilValue, Rcpp::RObject N = R_NilValue,
                      Rcpp::RObject initial = R_NilValue, Rcpp::RObject control = R_NilValue,
                      Rcpp::RObject hooks = R_NilValue, Rcpp::RObject clustering = R_NilValue) {
    const R_xlen_t size = data.size();
    RcppEM::require(distributions.size() == size, "distributions must have one entry per model.");
    validate_list_argument(weights, size, "weights");
    validate_list_argument(N, size, "N");
    validate_list_argument(initial, size, "initial");
    validate_list_argument(control, size, "control");
    validate_list_argument(hooks, size, "hooks");
    validate_list_argument(clustering, size, "clustering");
    Rcpp::NumericVector counts;
    if (!Rf_isNull(K)) {
        RcppEM::require(TYPEOF(K) == REALSXP || TYPEOF(K) == INTSXP, "K must be numeric.");
        counts = Rcpp::as<Rcpp::NumericVector>(K);
        RcppEM::require(counts.size() == 1 || counts.size() == size, "K must have length one or the number of models.");
    }
    Rcpp::List out(size);
    for (R_xlen_t i = 0; i < size; ++i) {
        Rcpp::checkUserInterrupt();
        try {
            Rcpp::RObject count = Rf_isNull(K) ? Rcpp::RObject(R_NilValue) :
                Rcpp::RObject(Rcpp::wrap(counts[counts.size() == 1 ? 0 : i]));
            out[i] = run_fit(data[i], distributions[i], count, list_element(weights, i),
                            list_element(N, i), list_element(initial, i),
                            list_element(control, i), list_element(hooks, i), list_element(clustering, i));
        } catch (const std::exception& error) {
            Rcpp::stop("Fit %d: %s", static_cast<int>(i + 1), error.what());
        }
    }
    if (!Rf_isNull(data.names())) out.attr("names") = data.names();
    return out;
}

// Construct an owning component handle. Scalar broadcasting is resolved by the
// C++ decorator when the data establish parameter dimensions.
// [[Rcpp::export(.fixed_component)]]
Rcpp::RObject fixed_component_cpp(Rcpp::RObject distribution, Rcpp::List values) {
    RcppEM::Parameters held = read_parameters(values);
    RcppEM::require(values.size() > 0, "At least one fixed parameter is required.");
    Rcpp::CharacterVector names = values.names();
    for (R_xlen_t i = 0; i < values.size(); ++i) {
        SEXP value = values[i];
        const std::string key = Rcpp::as<std::string>(names[i]);
        RcppEM::require(!key.empty(), "Fixed parameter names cannot be empty.");
        if (Rf_isNull(Rf_getAttrib(value, R_DimSymbol)) && Rf_xlength(value) == 1)
            held[key] = scalar_number(value, key);
    }
    if (uses_cube_components(distribution))
        return RcppEM::component_handle(RcppEM::fixed(read_component<arma::cube>(distribution), std::move(held)));
    return RcppEM::component_handle(RcppEM::fixed(read_component<arma::mat>(distribution), std::move(held)));
}