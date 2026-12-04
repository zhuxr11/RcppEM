gamma_start <- function(...) list(alpha=1, parameters=list(list(...)))
gamma_once <- function(x, family, initial, weights=rep(1,nrow(x))) {
  fit_em(x,family,weights=weights,initial=initial,
         control=list(max_iterations=1,tolerance=0))
}
gamma_log_prior <- function(theta,r) r*sum(log(theta)-theta)

test_that("Poisson Gamma MAP handles zero counts, weights and fixed rates", {
  x <- matrix(c(0,1,3,7),ncol=1); w <- c(1,2,3,4); r <- .5
  f <- fit_em(x,mvi_poisson(rate_penalty=r),weights=w)
  lambda <- (sum(w*x)+r)/(sum(w)+r)
  expect_equal(drop(f$parameters[[1]]$lambda),lambda)
  expect_equal(f$objective-f$log_likelihood,gamma_log_prior(lambda,r))
  expect_equal(f$log_likelihood,sum(w*dpois(x,lambda,log=TRUE)))
  repeated <- fit_em(x[rep(seq_len(nrow(x)),w),,drop=FALSE],mvi_poisson(r))
  expect_equal(repeated$parameters,f$parameters)
  expect_equal(repeated$objective,f$objective)
  z <- fit_em(matrix(0,3,1),mvi_poisson(r))
  expect_equal(drop(z$parameters[[1]]$lambda),r/(3+r))
  expect_equal(drop(fit_em(matrix(0,3,1),mvi_poisson())$parameters[[1]]$lambda),0)
  held <- fit_em(x,fixed(mvi_poisson(r),lambda=2),weights=w)
  expect_equal(held$parameters[[1]]$lambda,matrix(2))
  expect_equal(held$objective-held$log_likelihood,gamma_log_prior(2,r))
  expect_error(fit_em(x,fixed(mvi_poisson(r),lambda=0)),"positive")
})

test_that("conjugate updates match independent weighted sufficient statistics", {
  x <- matrix(c(.5,1,2,4),ncol=1); w <- c(1,2,3,1); W <- sum(w); r <- .7
  S <- sum(w*x); mu <- S/W; ss <- sum(w*(x-mu)^2)
  logmu <- weighted.mean(log(x),w); logss <- sum(w*(log(x)-logmu)^2)
  # All cases update their nuisance parameters too unless explicitly held.
  cases <- list(
    list(mvi_exponential(rate_penalty=r),list(scale=2),"scale",(S+r)/(W+r),-1),
    list(fixed(mvi_gamma(rate_penalty=r),shape=2),list(shape=2,scale=2),"scale",(S+r)/(2*W+r),-1),
    list(mvi_gaussian(prec_penalty=r),list(mean=0,covariance=2),"covariance",(ss+2*r)/(W+2*r),-1),
    list(mvi_lognormal(prec_penalty=r),list(meanlog=0,varlog=2),"varlog",(logss+2*r)/(W+2*r),-1),
    list(mvi_laplace(rate_penalty=r),list(location=0,scale=2),"scale",(sum(w*abs(x-2))+r)/(W+r),-1),
    list(mvi_half_normal(prec_penalty=r),list(scale=2),"scale",sqrt((sum(w*x^2)+2*r)/(W+2*r)),-2),
    list(mvi_rayleigh(prec_penalty=r),list(scale=2),"scale",sqrt((sum(w*x^2)/2+r)/(W+r)),-2),
    list(mvi_wald(shape_penalty=r),list(mean=1,shape=2),"shape",(W/2+r)/(sum(w*(x-mu)^2/(mu^2*x))/2+r),1),
    list(mvi_pareto(shape_penalty=r),list(shape=2,scale=.5),"shape",(W+r)/(sum(w*log(x/.5))+r),1),
    list(mvi_power(shape_penalty=r),list(shape=2,scale=4),"shape",(W+r)/(sum(w*log(4/x))+r),1),
    list(fixed(mvi_inverse_gamma(scale_penalty=r),shape=2),list(shape=2,scale=2),"scale",(2*W+r)/(sum(w/x)+r),1)
  )
  for (case in cases) {
    family <- case[[1]]; init <- list(alpha=1,parameters=list(case[[2]])); key <- case[[3]]
    f <- gamma_once(x,family,init,w)
    expect_equal(drop(f$parameters[[1]][[key]]),case[[4]],tolerance=1e-10)
    expect_equal(f$objective-f$log_likelihood,gamma_log_prior(case[[4]]^case[[5]],r),tolerance=1e-10)
    expect_true(all(diff(f$objective_history)>=-1e-9))
  }
  u <- x/5; a <- 2
  f <- gamma_once(u,fixed(mvi_kumaraswamy(shape2_penalty=r),shape1=a),gamma_start(shape1=a,shape2=2),w)
  b <- (W+r)/(r-sum(w*log1p(-u^a)))
  expect_equal(drop(f$parameters[[1]]$shape2),b)
  expect_equal(f$objective-f$log_likelihood,gamma_log_prior(b,r))
  # The first shape uses OLD shape2; the second then uses the accepted NEW shape1.
  free <- gamma_once(u,mvi_kumaraswamy(shape2_penalty=r),gamma_start(shape1=a,shape2=2),w)
  plain <- gamma_once(u,mvi_kumaraswamy(),gamma_start(shape1=a,shape2=2),w)
  anew <- drop(free$parameters[[1]]$shape1)
  expect_equal(free$parameters[[1]]$shape1,plain$parameters[[1]]$shape1)
  expect_equal(drop(free$parameters[[1]]$shape2),(W+r)/(r-sum(w*log1p(-u^anew))))
  expect_true(all(diff(free$objective_history)>=-1e-9))
})

test_that("fixed companions enter penalized conditional updates", {
  x <- matrix(c(.5,1,2,4),ncol=1); w <- c(1,2,3,1); r <- .7; W <- sum(w)
  f <- fit_em(x,fixed(mvi_gaussian(prec_penalty=r),mean=0),weights=w)
  expect_equal(drop(f$parameters[[1]]$covariance),(sum(w*x^2)+2*r)/(W+2*r))
  f <- fit_em(x,fixed(mvi_lognormal(prec_penalty=r),meanlog=0),weights=w)
  expect_equal(drop(f$parameters[[1]]$varlog),(sum(w*log(x)^2)+2*r)/(W+2*r))
  f <- fit_em(x,fixed(mvi_laplace(rate_penalty=r),location=0),weights=w)
  expect_equal(drop(f$parameters[[1]]$scale),(sum(w*x)+r)/(W+r))
  f <- fit_em(x,fixed(mvi_wald(shape_penalty=r),mean=1),weights=w)
  expect_equal(drop(f$parameters[[1]]$shape),(W/2+r)/(sum(w*(x-1)^2/x)/2+r))
  for (family in list(mvi_pareto(shape_penalty=r),mvi_power(shape_penalty=r))) {
    is_pareto <- inherits(family,"Rcpp_MviPareto")
    scale <- if(is_pareto) .25 else 5
    f <- fit_em(x,fixed(family,scale=scale),weights=w)
    D <- sum(w*if(is_pareto) log(x/scale) else log(scale/x))
    expect_equal(drop(f$parameters[[1]]$shape),(W+r)/(D+r))
  }
  # Fixing the penalized block keeps its prior constant and leaves the other MLE unchanged.
  f <- fit_em(x,fixed(mvi_gaussian(prec_penalty=r),covariance=2),weights=w)
  expect_equal(drop(f$parameters[[1]]$mean),weighted.mean(x,w))
  expect_equal(f$parameters[[1]]$covariance,matrix(2))
  expect_equal(f$objective-f$log_likelihood,gamma_log_prior(.5,r))
})

test_that("Gamma shape profile includes the conjugate rate prior in its derivatives", {
  x <- matrix(c(.3,.8,1.4,2.5,4),ncol=1); w <- c(1,2,1,3,1); r <- .6
  W <- sum(w); t <- r/W; m <- weighted.mean(x,w); l <- weighted.mean(log(x),w); a <- 2
  for (inverse in c(FALSE,TRUE)) {
    if(inverse) m <- weighted.mean(1/x,w)
    scale <- function(v) if(inverse) (v+t)/(m+t) else (m+t)/(v+t)
    objective <- function(v) if(inverse) v*log(scale(v))-lgamma(v)-(v+1)*l-scale(v)*m+t*(log(scale(v))-scale(v)) else
      (v-1)*l-m/scale(v)-lgamma(v)-v*log(scale(v))-t*(log(scale(v))+1/scale(v))
    g <- if(inverse) log(scale(a))-digamma(a)-l else l-log(scale(a))-digamma(a)
    h <- 1/(a+t)-trigamma(a)
    eps <- 1e-4
    expect_equal((objective(a+eps)-objective(a-eps))/(2*eps),g,tolerance=1e-6)
    expect_equal((objective(a+eps)-2*objective(a)+objective(a-eps))/eps^2,h,tolerance=1e-5)
    proposal <- max(1e-8,min(1e6,a-g/h)); eta <- 1
    while(objective(a+eta*(proposal-a))<objective(a)-1e-12*max(1,abs(objective(a)))) eta <- eta/2
    anew <- a+eta*(proposal-a)
    family <- if(inverse) mvi_inverse_gamma(scale_penalty=r) else mvi_gamma(rate_penalty=r)
    f <- gamma_once(x,family,gamma_start(shape=a,scale=2),w)
    expect_equal(drop(f$parameters[[1]]$shape),anew,tolerance=1e-9)
    expect_equal(drop(f$parameters[[1]]$scale),scale(anew),tolerance=1e-9)
    # Fixed scale makes the prior constant in the remaining shape update.
    fp <- gamma_once(x,fixed(family,scale=2),gamma_start(shape=a,scale=2),w)
    plain <- if(inverse) mvi_inverse_gamma() else mvi_gamma()
    fm <- gamma_once(x,fixed(plain,scale=2),gamma_start(shape=a,scale=2),w)
    expect_equal(fp$parameters,fm$parameters,tolerance=1e-10)
  }
})

test_that("Gamma penalties apply independently to features, not observations", {
  x <- cbind(c(0,1,3,7),c(1,0,0,2)); w <- c(1,2,3,4); r <- .5
  f <- fit_em(x,mvi_poisson(r),weights=w)
  rates <- (colSums(x*w)+r)/(sum(w)+r)
  expect_equal(drop(f$parameters[[1]]$lambda),rates)
  expect_equal(f$objective-f$log_likelihood,gamma_log_prior(rates,r))
  g <- fit_em(x,mvi_gaussian(prec_penalty=r),weights=w)
  mu <- colSums(x*w)/sum(w)
  v <- (colSums(sweep(x,2,mu)^2*w)+2*r)/(sum(w)+2*r)
  expect_equal(g$parameters[[1]]$covariance,diag(v))
  expect_equal(g$objective-g$log_likelihood,gamma_log_prior(1/v,r))
  z <- fit_em(matrix(0,3,1),mvi_exponential(min_scale=2,rate_penalty=r))
  expect_equal(drop(z$parameters[[1]]$scale),2)
})

test_that("new prior arguments are validated and exposed as module properties", {
  configs <- list(
    list(mvi_poisson,"rate_penalty"),list(mvi_exponential,"rate_penalty"),
    list(mvi_gamma,"rate_penalty"),list(mvi_laplace,"rate_penalty"),
    list(mvi_gaussian,"prec_penalty"),list(mvi_lognormal,"prec_penalty"),
    list(mvi_half_normal,"prec_penalty"),list(mvi_rayleigh,"prec_penalty"),
    list(mvi_wald,"shape_penalty"),list(mvi_pareto,"shape_penalty"),
    list(mvi_power,"shape_penalty"),list(mvi_inverse_gamma,"scale_penalty"),
    list(mvi_kumaraswamy,"shape2_penalty"))
  for(config in configs) {
    constructor <- config[[1]]; key <- config[[2]]
    expect_equal(do.call("$",list(do.call(constructor,setNames(list(.5),key)),key)),.5)
    expect_equal(do.call("$",list(constructor(),key)),0)
    for(bad in c(-1,Inf,NaN)) expect_error(do.call(constructor,setNames(list(bad),key)),key)
  }
})
