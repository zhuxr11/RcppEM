# Preserve the existing development lockfile while recording extraDistr and
# its installed dependency closure. Run from the activated project root.
lock <- renv::lockfile_read("renv.lock")
stopifnot(requireNamespace("extraDistr", quietly = TRUE))
cat("extraDistr", as.character(utils::packageVersion("extraDistr")), "\n")
cat("Installed at:", find.package("extraDistr"), "\n")
renv::snapshot(packages = union(names(lock$Packages), "extraDistr"),
               prompt = FALSE)
updated <- renv::lockfile_read("renv.lock")
stopifnot("extraDistr" %in% names(updated$Packages))
cat("Recorded extraDistr", updated$Packages$extraDistr$Version, "\n")
