cpp <- "inst/examples/uniroot_checks.cpp"
old_flags <- Sys.getenv("PKG_CPPFLAGS")
Sys.setenv(PKG_CPPFLAGS=paste(old_flags,paste0("-I",shQuote(normalizePath("inst/include")))))
Rcpp::sourceCpp(cpp,cacheDir=file.path(tempdir(),"uniroot-cache"),rebuild=TRUE,showOutput=TRUE)
Sys.setenv(PKG_CPPFLAGS=old_flags)
functions <- list(
 function(x)cos(x)-x, function(x)x*(x*x-1)+.5, function(x)x-1/3,
 function(x)x, function(x)(121-x*x)/(x*x+1), function(x)exp(-x)*(x-12),
 function(x)if(x<0)-Inf else if(x>0)Inf else 0,
 function(x)if(x==0)NaN else x, function(x)1e80*exp(x)-1e-300,
 function(x)1, function(x)if(x<0)NaN else sqrt(x)-.5,
 function(x)if(x==0)1 else sin(x)/x)
cases <- list(
 c(0,-pi,pi),c(1,-2,2),c(2,0,1),c(3,0,1),c(3,-1,0),
 c(4,0,10),c(5,0,2),c(6,-1,1),c(7,-1,1),c(8,-1000,0),
 c(9,0,1),c(10,.7,1),c(11,0,5))
capture <- function(expr) {
 warnings <- character()
 value <- withCallingHandlers(tryCatch(expr,error=function(e) structure(conditionMessage(e),class="root_error")),
                              warning=function(w){warnings <<- c(warnings,conditionMessage(w)); invokeRestart("muffleWarning")})
 list(value=value,warnings=warnings)
}
checks <- 0L
for(case in cases) for(mode in c("no","yes","upX","downX")) for(check in c(FALSE,TRUE)) {
 id <- case[1]; calls <- numeric()
 f <- function(x){calls <<- c(calls,x); functions[[id+1]](x)}
 args <- list(lower=case[2],upper=case[3],extendInt=mode,check.conv=check,tol=1e-10,maxiter=40L)
 expected <- capture(do.call(stats::uniroot,c(list(f=f),args)))
 actual <- capture(native_uniroot_check(id,case[2],case[3],mode,check,1e-10,40L))
 if(inherits(expected$value,"root_error")) {
   stopifnot(inherits(actual$value,"root_error"))
   testthat::expect_identical(unname(actual$value),unname(expected$value))
 } else {
   testthat::expect_equal(actual$value$result,expected$value,tolerance=0)
   testthat::expect_equal(actual$value$calls,calls,tolerance=0)
 }
 testthat::expect_identical(actual$warnings,expected$warnings)
 checks <- checks+1L
}
# Exact iteration-exhaustion and default-setting checks.
for(limit in c(1L,2L,4L,1000L)) {
 expected <- capture(uniroot(function(x)cos(x)-x,c(-pi,pi),maxiter=limit))
 actual <- capture(native_uniroot_check(0,-pi,pi,max_iterations=limit))
 testthat::expect_equal(actual$value$result,expected$value,tolerance=0)
 testthat::expect_identical(actual$warnings,expected$warnings)
}
cat("Native uniroot matched R results, evaluation sequence and conditions in",checks,"cases.\n")
