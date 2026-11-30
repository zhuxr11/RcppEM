test_that("new scalar log densities agree with R including normalizers", {
  x <- c(.15, .3, .6, .9); count <- c(0, 1, 3, 7); w <- c(1, 2, 0, 3)
  cases <- list(
    list(mvi_poisson(), count, list(lambda=2), dpois(count,2,log=TRUE)),
    list(mvi_exponential(), x, list(scale=2), dexp(x,.5,log=TRUE)),
    list(mvi_geometric(), count, list(mean=2,size=1), dgeom(count,1/3,log=TRUE)),
    list(mvi_negative_binomial(),count,list(mean=2,size=3),dnbinom(count,size=3,mu=2,log=TRUE)),
    list(mvi_lognormal(), x,list(meanlog=.4,varlog=.8),dlnorm(x,.4,sqrt(.8),log=TRUE)),
    list(mvi_uniform(),x,list(lower=0,upper=2),dunif(x,0,2,log=TRUE)),
    list(mvi_beta(),x,list(shape1=2,shape2=3),dbeta(x,2,3,log=TRUE)),
    list(mvi_gamma(),x,list(shape=2,scale=3),dgamma(x,2,scale=3,log=TRUE)),
    list(mvi_chisquared(),x,list(df=3),dchisq(x,3,log=TRUE)),
    list(mvi_weibull(),x,list(shape=2,scale=3),dweibull(x,2,3,log=TRUE)),
    list(mvi_student_t(df=4),x,list(location=2,scale=3),dt((x-2)/3,4,log=TRUE)-log(3)),
    list(mvi_cauchy(),x,list(location=2,scale=3),dcauchy(x,2,3,log=TRUE)),
    list(mvi_logistic(),x,list(location=2,scale=3),dlogis(x,2,3,log=TRUE))
  )
  for (case in cases) {
    fit <- fit_em(matrix(case[[2]],ncol=1),case[[1]],weights=w,
                  initial=list(alpha=1,parameters=list(case[[3]])),
                  control=list(max_iterations=0))
    expect_equal(tail(fit$log_likelihood_history,1),sum(w*case[[4]]),tolerance=1e-10)
  }
})

test_that("weighted analytic updates have the expected estimates", {
  x <- c(0,1,3,7); w <- c(1,3,0,2); m <- weighted.mean(x,w)
  expect_equal(drop(fit_single(x,mvi_poisson(),w)$parameters[[1]]$lambda),m)
  expect_equal(drop(fit_single(x,mvi_geometric(),w)$parameters[[1]]$mean),m)
  nb <- fit_single(x,mvi_negative_binomial(size=2),w)$parameters[[1]]
  expect_equal(drop(nb$mean),m); expect_equal(drop(nb$size),2)
  expect_equal(drop(fit_single(x,mvi_exponential(),w)$parameters[[1]]$scale),m)
  positive <- c(.1,.5,1.2,4)
  gamma <- fit_single(positive,mvi_gamma(shape=2),w)$parameters[[1]]
  expect_equal(drop(gamma$scale),weighted.mean(positive,w)/2)
  weib <- fit_single(positive,mvi_weibull(shape=2),w)$parameters[[1]]
  expect_equal(drop(weib$scale),sqrt(weighted.mean(positive^2,w)))
  logn <- fit_single(positive,mvi_lognormal(),w)$parameters[[1]]
  ml <- weighted.mean(log(positive),w)
  expect_equal(drop(logn$meanlog),ml)
  expect_equal(drop(logn$varlog),weighted.mean((log(positive)-ml)^2,w))
  unif <- fit_single(c(1,2,100,5),mvi_uniform(),w)$parameters[[1]]
  expect_equal(drop(unif$lower),1); expect_equal(drop(unif$upper),5)
})

test_that("numerical M-steps maximize weighted likelihoods", {
  x <- c(.07,.2,.3,.65,.9); w <- c(1,3,2,1,2)
  compare_optim <- function(family, keys, density, data=x, start=c(1,1)) {
    fit <- fit_single(data,family,w)
    par <- vapply(keys,function(k) drop(fit$parameters[[1]][[k]]),numeric(1))
    objective <- function(logpar) -sum(w*density(data,exp(logpar)))
    optimum <- optim(log(start),objective,method="BFGS",control=list(reltol=1e-12))
    expect_equal(objective(log(par)),optimum$value,tolerance=1e-7)
    expect_equal(par,unname(exp(optimum$par)),tolerance=2e-4,ignore_attr=TRUE)
    expect_true(all(diff(fit$objective_history)>=-1e-7))
  }
  compare_optim(mvi_beta(),c("shape1","shape2"),function(x,p) dbeta(x,p[1],p[2],log=TRUE))
  compare_optim(mvi_gamma(),c("shape","scale"),function(x,p) dgamma(x,p[1],scale=p[2],log=TRUE))
  compare_optim(mvi_weibull(),c("shape","scale"),function(x,p) dweibull(x,p[1],p[2],log=TRUE))
  df <- drop(fit_single(x,mvi_chisquared(),w)$parameters[[1]]$df)
  expect_equal(digamma(df/2),weighted.mean(log(x),w)-log(2),tolerance=1e-9)
  counts <- c(0,0,1,4,15)
  nb <- fit_single(counts,mvi_negative_binomial(),w)
  p <- nb$parameters[[1]]
  mu <- weighted.mean(counts,w)
  opt <- optimize(function(logsize)-sum(w*dnbinom(counts,mu=mu,size=exp(logsize),log=TRUE)),
                  c(log(1e-8),log(1e6)),tol=1e-10)
  expect_equal(log(drop(p$size)),opt$minimum,tolerance=1e-5)
  expect_equal(drop(p$mean),mu)
})

test_that("constraints handle constant data and active scale floors", {
  x <- rep(.4,4)
  beta <- fit_single(x,mvi_beta(max_concentration=50))$parameters[[1]]
  expect_equal(drop(beta$shape1+beta$shape2),50)
  # At a fixed total concentration the remaining beta score must vanish.
  a <- drop(beta$shape1); b <- drop(beta$shape2)
  expect_equal(digamma(a)-digamma(b),log(.4)-log(.6),tolerance=1e-8)
  expect_equal(drop(fit_single(x,mvi_gamma(max_shape=20))$parameters[[1]]$shape),20)
  expect_equal(drop(fit_single(x,mvi_weibull(max_shape=20))$parameters[[1]]$shape),20)
  for (family in list(mvi_gamma(min_scale=10),mvi_weibull(min_scale=10))) {
    fit <- fit_single(c(.1,.3,.8,1.2),family)
    expect_equal(drop(fit$parameters[[1]]$scale),10)
    expect_true(all(diff(fit$objective_history)>=-1e-7))
  }
  zeros <- rep(0,4)
  expect_equal(drop(fit_single(zeros,mvi_poisson())$parameters[[1]]$lambda),0)
  expect_equal(drop(fit_single(zeros,mvi_negative_binomial())$parameters[[1]]$mean),0)
  expect_equal(drop(fit_single(zeros,mvi_exponential(min_scale=.01))$parameters[[1]]$scale),.01)
})

test_that("augmented and conditional EM converge without decreasing likelihood", {
  x <- c(-4,-2,-.2,0,.3,.9,2,5,9); w <- c(1,1,2,1,3,2,1,1,1)
  cases <- list(
    list(mvi_student_t(5),function(x,p)dt((x-p[1])/exp(p[2]),5,log=TRUE)-p[2]),
    list(mvi_cauchy(),function(x,p)dcauchy(x,p[1],exp(p[2]),log=TRUE)),
    list(mvi_logistic(),function(x,p)dlogis(x,p[1],exp(p[2]),log=TRUE))
  )
  for(case in cases) {
    fit <- fit_single(x,case[[1]],w)
    expect_true(all(diff(fit$objective_history)>=-1e-7))
    p <- fit$parameters[[1]]
    objective <- function(p)-sum(w*case[[2]](x,p))
    opt <- optim(c(0,0),objective,method="BFGS",control=list(reltol=1e-12))
    expect_equal(objective(c(drop(p$location),log(drop(p$scale)))),opt$value,tolerance=1e-6)
  }
})

test_that("support restrictions work with heterogeneous continuous components", {
  x <- matrix(c(-2,-1,.1,.2,.7,.9,2,3),ncol=1)
  fit <- fit_em(x,list(mv_gaussian(.1),mvi_beta()),control=list(max_iterations=10))
  expect_true(all(is.finite(fit$objective_history)))
  expect_equal(fit$responsibilities[c(1,2,7,8),2],rep(0,4))
  expect_error(fit_single(c(0,1),mvi_beta()),"zero|impossible|density|support")
  expect_error(fit_single(c(.5,1),mvi_poisson()),"integer")
  expect_error(fit_single(c(1,2),mvi_gamma(shape=c(1,2))),"per feature")
  expect_error(mvi_beta(max_concentration=0),"\\[1, 1e10\\]")
})

test_that("weighted fitting equals integer replication for numerical families", {
  x <- c(.1,.2,.5,.8); w <- c(1,3,2,1)
  for(family in list(mvi_beta(),mvi_gamma(),mvi_weibull(),mvi_negative_binomial())) {
    data <- if(inherits(family,"Rcpp_MviNegativeBinomial")) c(0,1,4,10) else x
    a <- fit_single(data,family,w)$parameters
    b <- fit_single(rep(data,w),family)$parameters
    expect_equal(a,b,tolerance=1e-7)
  }
})
