## Test environments

- Local Windows 10 x64 (build 19044), R 4.6.0 (UCRT), GCC 14.3.0: source-package `R CMD check --as-cran --no-manual`.
- The same environment with RStudio's Pandoc on PATH: a supplementary `--as-cran --no-manual --no-install --no-examples --no-tests` check using the package built in the full check.

Remote CRAN incoming checks were disabled because they stalled in this environment; the network timeout was five seconds. These checks do not replace Winbuilder, R-devel, or other platform checks.

## R CMD check results

- Full local check, before the module registration files were regrouped: 0 errors | 0 warnings | 1 note. The test suite passed with 902 passing expectations and one warning reported by 'testthat': the installed 'extraDistr' binary was built under R 4.6.2, newer than the local R 4.6.0. A detailed rerun identified the warning and passed.
- Supplementary Pandoc-enabled check, before the regrouping: 0 errors | 0 warnings | 0 notes. Installation, examples, and tests were skipped in this supplementary run.

After regrouping, the Windows sources were recompiled and the package was linked, installed, and tested with the focused clustering and distribution tests. Three compiler warnings from the 'ClusterR' header remain; the full R CMD check has not been rerun on this revision.

## Notes

The full local check reported that README.md could not be checked because Pandoc was not on PATH. The supplementary Pandoc-enabled check passed the top-level README check. The previous recorded result in this file described a new release; the current local checks did not verify remote submission status.

## Downstream dependencies

No locally installed packages declaring a dependency on 'RcppEM' were found. A broader reverse-dependency check was not run.

## Changes following reported checks

- Quoted 'Rcpp' in the title and replaced "templated" with "template" in the description.
- Removed the obsolete checklist link from the README and its stale build exclusion.
- Split the 'Rcpp' module registrations across smaller source files and removed the Windows-specific `-Wa,-mbig-obj` flag. The clean local install log does not contain that flag.
