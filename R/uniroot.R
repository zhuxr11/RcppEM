#' Native C++ implementation of R's uniroot behavior
#'
#' The installed header \code{RcppEM/uniroot.h} provides a native C++ interface
#' using the copied numerical body of R's \code{R_zeroin2}, with its GPL notices.
#' The outer control flow ports \code{stats::uniroot} from R 4.6.0.
#' Function evaluation uses a C++ callable, never an R function callback.
#' There is no cbbinom dependency.
#'
#' @section C++ interface:
#' \preformatted{
#' #include <RcppEM.h>
#' RcppEM::UnirootOptions options;
#' options.tolerance = 1e-10;
#' options.check_convergence = true;
#' auto answer = RcppEM::uniroot_result(
#'     [](double x) { return std::cos(x) - x; }, 0.0, 1.0, options);
#' double root = answer.root;
#' }
#' The convenience overload \code{uniroot(f, lower, upper, tolerance,
#' max_iterations)} returns only the root. The full result additionally contains
#' \code{f_root}, \code{iterations}, optional \code{initial_iterations}, and
#' \code{estimated_precision}, corresponding to R's result fields.
#'
#' @section Options and behavior:
#' Defaults match R: tolerance is double epsilon to the power 0.25,
#' max_iterations=1000, extend_int="no", check_convergence=false, trace=0.
#' Extension modes are "no", "yes", "downX", and "upX", including unambiguous
#' prefixes. Optional \code{f_lower} and \code{f_upper} avoid reevaluating the
#' starting endpoints. Interval extension, endpoint truncation of infinities,
#' handling of interior non-finite evaluations, warning-to-error promotion,
#' final function evaluation, iteration counts and precision follow R.
#' Inputs are native doubles and integer controls; R-specific coercion and
#' lazy argument evaluation are not part of this typed interface. A C++
#' integer callback should convert an NA integer to NA_REAL explicitly.
#' Numerical agreement assumes the same function values and floating-point
#' environment. RcppEM's compatibility checks compare results and evaluation
#' sequences directly with the installed R implementation.
#'
#' @section Parameter updates:
#' The supplied distribution classes currently use direct or one-step Newton
#' updates and do not need an inner uniroot solve. The shared solver remains
#' available to downstream distribution classes requiring bracketed roots.
#'
#' @references
#' \url{https://stat.ethz.ch/R-manual/R-devel/library/stats/html/uniroot.html}
#'
#' \url{https://github.com/wch/r-source/blob/trunk/src/library/stats/src/zeroin.c}
#' @name RcppEM-uniroot
#' @seealso [RcppEM-extension], [RcppEM-distributions]
NULL
