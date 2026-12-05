#' Configure Armadillo k-means initialization
#'
#' Clustering returns either soft assignments whose rows sum to one, or a
#' failure status. The EM function decides how to initialize each distribution
#' from that result, always passing the observations and sample weights.
#'
#' @param max_iterations Positive Armadillo iteration limit.
#' @param retries Nonnegative number of additional attempts after a failed run.
#' @param seed_mode "keep_existing" uses centers selected with the fit's local
#'   seed, then passes them to Armadillo. "static_subset" and "static_spread"
#'   select Armadillo's deterministic modes; these run once.
#' @param smoothing Value in [0, 1) used to soften successful hard assignments.
#'   Each probability is smoothing/K plus (1 - smoothing) for the assigned
#'   component. Default 0.01. This overrides control$initialization_smoothing
#'   when an explicit clustering object is supplied.
#'
#' @details A false Armadillo return value, invalid centers, overflowed
#'   distances, or a numerical runtime error triggers another attempt.
#'   For keep_existing, each retry selects new initial centers. Empty groups
#'   due to tied distances are repaired by moving a row from a larger group.
#'
#'   After attempts are exhausted, clustering returns failure with no soft
#'   assignments. The EM function issues a warning, sets equal initial mixing
#'   proportions, and calls each distribution's initializer with the failure
#'   status, full data, and separate sample weights. No fabricated clustering
#'   probabilities are passed on this path.
#'
#'   Blind binomial initialization draws valid feature probabilities from
#'   Uniform(0.1, 0.9). Blind Gaussian initialization selects positive-weight
#'   data rows as component means and estimates a global weighted covariance;
#'   MviGaussian uses only feature variances. Both apply their variance bounds.
#'   Center selection and blind initialization use a local seed. Armadillo may
#'   use R's RNG during emergency empty-center recovery; set.seed() controls
#'   those additional draws. User-defined components can override
#'   both successful and blind initialization independently.
#'
#'   Zero-weight rows do not influence clustering but remain present in data
#'   passed to initialization. One-component fits bypass clustering. Invalid
#'   data and fewer than K positive-weight rows are errors. A zero Gaussian
#'   variance bound can still give singular parameters on the blind path.
#'   Supplied parameters bypass initialization entirely.
#'
#'   The fit's initialization list reports method, clustering_attempts,
#'   and message. The method blind_fallback identifies failed clustering.
#' @return An ArmadilloKMeans 'Rcpp' module object with an owning pointer() handle.
#'   The C++ Clustering base is abstract and has no R constructor.
#' @name ArmadilloKMeans
#' @aliases Rcpp_ArmadilloKMeans-class
#' @seealso [fit_em()], [fit_em_vec()], [RcppEM-extension]
#' @examples
#' strategy <- armadillo_kmeans(max_iterations = 50, retries = 2)
#' x <- matrix(c(-3, -2, 2, 3), ncol = 1)
#' fit <- fit_em(x, mv_gaussian(), K = 2, clustering = strategy)
#' fit$initialization
#' @export
armadillo_kmeans <- function(max_iterations = 30L, retries = 3L,
                             seed_mode = "keep_existing", smoothing = 0.01) {
  stopifnot(length(max_iterations) == 1L, is.finite(max_iterations),
            max_iterations >= 1, max_iterations <= .Machine$integer.max,
            max_iterations == floor(max_iterations),
            length(retries) == 1L, is.finite(retries),
            retries >= 0, retries <= .Machine$integer.max, retries == floor(retries))
  methods::new(ArmadilloKMeans, as.integer(max_iterations), as.integer(retries),
               seed_mode, smoothing)
}
#' Select a cluster count using 'ClusterR' k-means
#'
#' The 'ClusterR' package's AIC or BIC criterion is evaluated for each feasible cluster count
#' from one to `K`; the smallest score determines the number of EM components.
#' Supply one distribution object, and omit `initial`. A list of distinct
#' components has a fixed count and cannot be used with this strategy.
#'
#' @param criterion Either `"AIC"` or `"BIC"`.
#' @param max_iterations Positive limit on each 'ClusterR' k-means run.
#' @param starts Positive number of starting configurations per count.
#' @param smoothing Responsibility smoothing in [0, 1).
#' @details For n positive-weight observations in d clustering coordinates,
#'   'ClusterR' defines these scores as WCSS + 2*d*k and WCSS + log(n)*d*k,
#'   respectively. WCSS is within-cluster squared error. These are the 'ClusterR' package's
#'   k-means criteria, not the AIC or BIC of the fitted mixture likelihood;
#'   they depend on the scale of the clustering coordinates. Clustering ignores
#'   the magnitudes of positive weights; the subsequent EM fit uses them.
#'   'ClusterR' requires K <= n - 2 when K > 1. Counts exceeding the number of
#'   distinct observations cannot yield nonempty k-means groups and are skipped
#'   with a warning. Failed candidate counts are also reported with a warning.
#'   The one-cluster result is computed directly. Ties choose the smaller count.
#'   Initial centers use the fit's seed and the user's R RNG state is preserved.
#' @return A ClusterRKMeans 'Rcpp' module object.
#' @name ClusterRKMeans
#' @aliases Rcpp_ClusterRKMeans-class
#' @seealso [ArmadilloKMeans], [fit_em()]
#' @examples
#' x <- matrix(c(-5, -4.8, -4.6, 4.6, 4.8, 5), ncol = 1)
#' fit <- fit_em(x, mvi_gaussian(), K = 3,
#'               clustering = cluster_r_kmeans("BIC"))
#' length(fit$alpha)
#' @export
cluster_r_kmeans <- function(criterion = c("BIC", "AIC"),
                             max_iterations = 200L, starts = 3L, smoothing = 0.01) {
  criterion <- match.arg(criterion)
  stopifnot(length(max_iterations) == 1L, is.finite(max_iterations),
            max_iterations >= 1, max_iterations <= .Machine$integer.max,
            max_iterations == floor(max_iterations), length(starts) == 1L,
            is.finite(starts), starts >= 1, starts <= .Machine$integer.max,
            starts == floor(starts))
  methods::new(ClusterRKMeans, as.integer(max_iterations), as.integer(starts), criterion, smoothing)
}
