stage <- file.path(tempfile("package-", tmpdir = Sys.getenv("TMPDIR", tempdir())), "RcppEM")
dir.create(stage, recursive = TRUE)
sources <- c("DESCRIPTION", "LICENSE.md", "NAMESPACE", "README.md",
             ".Rbuildignore", "R", "src", "inst", "man", "tests")
stopifnot(all(file.copy(sources, stage, recursive = TRUE)))
package <- pkgbuild::build(stage, dest_path = ".build", vignettes = FALSE, manual = FALSE)
check_options <- c("--no-manual", "--no-build-vignettes")
if (identical(Sys.getenv("RCPPEM_CHECK_DOCUMENTATION_ONLY"), "true"))
  check_options <- c(check_options, "--no-install", "--no-examples", "--no-tests",
                     paste0("--library=", normalizePath(.libPaths()[1L])))
check_result <- tryCatch(
  callr::rcmd("check", c(check_options, normalizePath(package)),
              wd = normalizePath(".build"), show = TRUE,
              env = c(R_LIBS = paste(.libPaths(), collapse = .Platform$path.sep),
                      NOT_CRAN = "true")),
  error = function(error) stop(error)
)
log <- file.path(".build", "RcppEM.Rcheck", "00check.log")
cat(tail(readLines(log), 5L), sep = "\n")
if (any(grepl("ERROR|WARNING", readLines(log)))) stop("Package check reported errors or warnings.")

stopifnot(check_result$status == 0L, any(grepl("^Status: OK", readLines(log))))
