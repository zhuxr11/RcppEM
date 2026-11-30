library(RcppEM)
extension_dir <- tempfile("extension-", tmpdir = Sys.getenv("TMPDIR", tempdir()))
dir.create(extension_dir, recursive = TRUE)
extension_file <- file.path(extension_dir, "extensions.cpp")
file.copy(system.file("examples", "extensions.cpp", package = "RcppEM"), extension_file)
Rcpp::sourceCpp(extension_file, cacheDir = file.path(extension_dir, "cache"),
                showOutput = TRUE, rebuild = TRUE)
out <- extension_checks()
stopifnot(
  isTRUE(all.equal(out$binomial_probability[1], 8.5 / 14)),
  identical(out$binomial_probability, out$vector_probability),
  identical(out$hook_calls, c("initial", "soft", "before", "after")),
  identical(out$override_updates, 2L),
  all(out$adjusted == 0.5),
  identical(dim(out$cube_mean), c(1L, 2L, 2L)),
  all(out$cube_mean == array(c(1, 11, 101, 111), c(1, 2, 2)))
)
x <- matrix(c(-3, -1, 1, 3), ncol = 1)
g <- mv_gaussian()
stopifnot(isTRUE(all.equal(generated_interface_check(x, g), fit_em(x, g))))
stopifnot(isTRUE(all.equal(
  generated_vector_interface_check(list(x, x), list(g, g)),
  fit_em_vec(list(x, x), list(g, g)))))
custom <- fit_em(x, list(custom_gaussian_component(), g), hooks = custom_em_hooks(),
                 control = list(max_iterations = 1))
stopifnot(identical(custom$component_names, c("MvCountedGaussian", "MvGaussian")),
          all(custom$m_step_responsibilities == 0.5))
cat("C++ templates, subclass dispatch, hooks, cube data, and registered interfaces passed.\n")
testthat::expect_warning(init <- initialization_checks(), "Clustering failed")
stopifnot(init$failure_received, init$success_received,
          init$method == "blind_fallback", init$attempts == 2L,
          all(init$alpha == 0.5), init$success_method == "kmeans")
clustering <- failing_clustering()
x <- rbind(c(-2, -1), c(0, 1), c(3, 4), c(5, 6))
w <- c(0, 1, 2, 3)
for (distribution in list(mv_gaussian(0.1), mvi_gaussian(0.1))) {
  testthat::expect_warning(
    fit <- fit_em(x, distribution, K = 2, weights = w, clustering = clustering,
                  control = list(max_iterations = 0)), "Clustering failed")
  testthat::expect_warning(
    repeated <- fit_em(x, distribution, K = 2, weights = w, clustering = clustering,
                       control = list(max_iterations = 0)), "Clustering failed")
  stopifnot(identical(fit, repeated), fit$initialization$method == "blind_fallback",
            all(fit$alpha == 0.5), all(is.finite(fit$log_likelihood)))
  global <- fit_em(x, distribution, weights = w)
  stopifnot(isTRUE(all.equal(fit$parameters[[1]]$covariance,
                            global$parameters[[1]]$covariance)))
  stopifnot(any(apply(x[w > 0, , drop = FALSE], 1,
                     function(row) all(row == drop(fit$parameters[[1]]$mean)))))
}
testthat::expect_warning(
  binomial <- fit_em(matrix(c(0, 1, 0, 1), ncol = 1), mvi_binomial(0.5), K = 2,
                     clustering = clustering, control = list(max_iterations = 0)),
  "Clustering failed")
stopifnot(all(vapply(binomial$parameters, function(p)
  p$probability > 0.1 && p$probability < 0.9, logical(1))))
cat("Clustering failure, warnings, soft counts, data/weights, and family-specific initialization passed.\n")

wide <- drop(wide_count_checks())
n <- 2^60
p <- 1 - 2^-53
expected <- c(-1, -1, log(0.5) - 1, -0.5 * log(pi * n / 2),
              log(n) + log1p(-p) + (n - 1) * log(p), -Inf, 0,
              dpois(1000, 900, log = TRUE))
stopifnot(isTRUE(all.equal(wide, expected, tolerance = 1e-12)))
cat("Wide int64 binomial tail, central, and exact-support log masses passed.\n")

stopifnot(typed_trial_broadcast_checks())
cat("Typed int64 scalar, feature-vector, and matrix trials passed.\n")

new_typed <- typed_new_family_checks()
stopifnot(isTRUE(all.equal(drop(new_typed$lambda), c(33/6, 7/6))),
          isTRUE(all.equal(new_typed$probability, matrix(c(14,14,14,14)/28,2,2))))
simplex <- array(c(.1,.2,.7,.8,.2,.3,.1,.1,.7,.5,.2,.1),c(4,3,1))
d <- mvi_dirichlet()
stopifnot(isTRUE(all.equal(generated_interface_check(simplex,d),fit_em(simplex,d))),
          isTRUE(all.equal(generated_vector_interface_check(list(x,simplex),list(g,d)),
                           fit_em_vec(list(x,simplex),list(g,d)))))
custom <- fit_em(simplex,list(custom_dirichlet_component(),d),
                 hooks=custom_cube_hooks(),control=list(max_iterations=1))
stopifnot(identical(custom$component_names,c("MviCustomDirichlet","MviDirichlet")),
          all(custom$m_step_responsibilities==.5))
for (item in list(
    list(matrix(c(.2,.5,1,3),ncol=1),mvi_gamma()),
    list(matrix(c(.1,.2,.7,.8),ncol=1),mvi_beta()),
    list(matrix(c(0,1,3,5),ncol=1),mvi_poisson()),
    list(simplex,mvi_dirichlet()),
    list(array(c(1,2,3,4,4,3,2,1),c(4,2,1)),mvi_multinomial()))) {
  testthat::expect_warning(
    fallback <- fit_em(item[[1]],item[[2]],K=2,clustering=clustering,
                       control=list(max_iterations=2)),
    "Clustering failed")
  stopifnot(fallback$initialization$method=="blind_fallback",
            all(is.finite(fallback$log_likelihood)),
            all(abs(rowSums(fallback$responsibilities)-1)<1e-12))
}
cat("Typed new families, cube handles/hooks, mixed-rank registered interfaces and fallback initialization passed.\n")