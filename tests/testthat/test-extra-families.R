extra_cases <- function() {
  x <- c(.2, .5, 1.3, 3.2, 5)
  unit <- c(.08, .2, .4, .7, .9)
  list(
    list(mvi_laplace(), x-2, list(location=.3,scale=2), extraDistr::dlaplace(x-2,.3,2,log=TRUE)),
    list(mvi_half_normal(), x, list(scale=2), extraDistr::dhnorm(x,2,log=TRUE)),
    list(mvi_half_t(5), x, list(scale=2), extraDistr::dht(x,5,2,log=TRUE)),
    list(mvi_half_cauchy(), x, list(scale=2), extraDistr::dhcauchy(x,2,log=TRUE)),
    list(mvi_rayleigh(), x, list(scale=2), extraDistr::drayleigh(x,2,log=TRUE)),
    list(mvi_wald(), x, list(mean=2,shape=3), extraDistr::dwald(x,2,3,log=TRUE)),
    list(mvi_pareto(), x, list(shape=2,scale=.1), extraDistr::dpareto(x,2,.1,log=TRUE)),
    list(mvi_power(), x, list(shape=2,scale=6), extraDistr::dpower(x,6,2,log=TRUE)),
    list(mvi_gumbel(), x-2, list(location=.3,scale=2), extraDistr::dgumbel(x-2,.3,2,log=TRUE)),
    list(mvi_kumaraswamy(), unit, list(shape1=2,shape2=3), extraDistr::dkumar(unit,2,3,log=TRUE)),
    list(mvi_inverse_gamma(), x, list(shape=2,scale=3), extraDistr::dinvgamma(x,2,3,log=TRUE)),
    list(mvi_inverse_chisquared(), x, list(df=3), extraDistr::dinvchisq(x,3,log=TRUE)),
    list(mvi_frechet(), x, list(shape=2,scale=3), extraDistr::dfrechet(x,2,0,3,log=TRUE)),
    list(mvi_beta_prime(), x, list(shape1=2,shape2=3), extraDistr::dbetapr(x,2,3,log=TRUE))
  )
}
extra_one <- function(x, model, p, w=rep(1,length(x))) {
  fit_em(matrix(x,ncol=1),model,weights=w,
         initial=list(alpha=1,parameters=list(p)),control=list(max_iterations=1))
}

test_that("extraDistr log densities preserve normalizers and feature products", {
  w <- c(1,2,0,3,1)
  for(case in extra_cases()) {
    p <- lapply(case[[3]],function(v) matrix(rep(v,2),2,1))
    fit <- fit_em(cbind(case[[2]],case[[2]]),case[[1]],weights=w,
      initial=list(alpha=1,parameters=list(p)),control=list(max_iterations=0))
    expect_equal(fit$log_likelihood,2*sum(w*case[[4]]),tolerance=1e-10,info=class(case[[1]])[1])
  }
})

test_that("extraDistr closed-form weighted updates and caps are correct", {
  x <- c(.3,1,2,4,999); w <- c(1,3,2,1,0)
  avg <- function(z) weighted.mean(z,w)
  expect_equal(fit_single(x,mvi_laplace(),w)$parameters[[1]]$location[1],1)
  expect_equal(fit_single(x,mvi_laplace(),w)$parameters[[1]]$scale[1],avg(abs(x-1)))
  expect_equal(fit_single(x,mvi_half_normal(),w)$parameters[[1]]$scale[1],sqrt(avg(x^2)))
  expect_equal(fit_single(x,mvi_rayleigh(),w)$parameters[[1]]$scale[1],sqrt(avg(x^2)/2))
  p <- fit_single(x,mvi_wald(),w)$parameters[[1]]
  expect_equal(p$mean[1],avg(x))
  expect_equal(p$shape[1],1/avg((x-avg(x))^2/(avg(x)^2*x)))
  p <- fit_single(x,mvi_pareto(),w)$parameters[[1]]
  expect_equal(p$scale[1],.3); expect_equal(p$shape[1],1/avg(log(x/.3)))
  p <- fit_single(x,mvi_power(),w)$parameters[[1]]
  expect_equal(p$scale[1],4); expect_equal(p$shape[1],1/avg(log(4/x)))
  for(family in list(mvi_pareto(max_shape=20),mvi_power(max_shape=20),mvi_wald(max_shape=20))) {
    p <- fit_single(rep(2,3),family)$parameters[[1]]
    expect_equal(p$shape[1],20)
  }
  expect_equal(fit_single(c(0,0),mvi_half_normal(.01))$parameters[[1]]$scale[1],.01)
})

test_that("half-t performs exactly one latent-scale step at old parameters", {
  x <- c(0,.3,1,4); w <- c(1,2,3,1); s <- 2
  for(nu in c(1,5)) {
    model <- if(nu==1) mvi_half_cauchy() else mvi_half_t(nu)
    fit <- extra_one(x,model,list(scale=s),w)
    expected <- sqrt(weighted.mean((nu+1)*x^2/(nu+(x/s)^2),w))
    expect_equal(fit$parameters[[1]]$scale[1],expected)
    expect_gte(diff(fit$objective_history),-1e-10)
  }
})

test_that("extraDistr partial fixing uses conditional updates", {
  x <- c(.3,.8,1.5,4); w <- c(1,2,3,1); avg <- function(z) weighted.mean(z,w)
  cases <- list(
    list(fixed(mvi_laplace(),location=0),"scale",avg(abs(x))),
    list(fixed(mvi_laplace(),scale=2),"location",1.5),
    list(fixed(mvi_wald(),mean=2),"shape",1/avg((x-2)^2/(4*x))),
    list(fixed(mvi_wald(),shape=3),"mean",avg(x)),
    list(fixed(mvi_pareto(),scale=.2),"shape",1/avg(log(x/.2))),
    list(fixed(mvi_power(),scale=5),"shape",1/avg(log(5/x))),
    list(fixed(mvi_inverse_gamma(),shape=2),"scale",2/avg(1/x)),
    list(fixed(mvi_frechet(),shape=2),"scale",1/sqrt(avg(x^-2)))
  )
  for(case in cases) {
    fit <- fit_single(x,case[[1]],w)
    expect_equal(fit$parameters[[1]][[case[[2]]]][1],case[[3]],tolerance=1e-8)
    expect_equal(fit$objective_decreases,0)
  }
  for(case in extra_cases()) {
    model <- do.call(fixed,c(list(case[[1]]),case[[3]]))
    fit <- fit_single(case[[2]],model)
    for(key in names(case[[3]])) expect_equal(fit$parameters[[1]][[key]][1],case[[3]][[key]])
  }
})

test_that("one-step inverse-gamma, inverse-chi-squared and Kumaraswamy scores agree", {
  x <- c(.2,.4,.7,1.2); w <- c(1,2,3,1); avg <- function(z) weighted.mean(z,w)
  a <- 2; b <- 1
  expected <- a-(log(b)-digamma(a)-avg(log(x)))/(-trigamma(a))
  f <- extra_one(x,fixed(mvi_inverse_gamma(),scale=b),list(shape=a,scale=b),w)
  expect_equal(f$parameters[[1]]$shape[1],expected)
  v <- 2
  expected <- v+2*(-avg(log(x))-log(2)-digamma(v/2))/trigamma(v/2)
  f <- extra_one(x,mvi_inverse_chisquared(),list(df=v),w)
  expect_equal(f$parameters[[1]]$df[1],expected)
  x <- c(.1,.3,.5,.8)
  a <- 1; b <- 1
  expected <- a-(1/a+avg(log(x)))/(-1/a^2)
  f <- extra_one(x,mvi_kumaraswamy(),list(shape1=a,shape2=b),w)
  expect_equal(f$parameters[[1]]$shape1[1],expected)
  expect_equal(f$parameters[[1]]$shape2[1],-1/avg(log1p(-x^expected)))
})

test_that("numerical extraDistr fits agree with independent optimizers", {
  x <- c(.15,.3,.6,1,2,4,8); w <- c(1,3,2,1,3,2,1)
  cases <- list(
    list(mvi_gumbel(),c("location","scale"),function(x,p)extraDistr::dgumbel(x,p[1],exp(p[2]),log=TRUE),FALSE,x),
    list(mvi_inverse_gamma(),c("shape","scale"),function(x,p)extraDistr::dinvgamma(x,exp(p[1]),exp(p[2]),log=TRUE),TRUE,x),
    list(mvi_frechet(),c("shape","scale"),function(x,p)extraDistr::dfrechet(x,exp(p[1]),0,exp(p[2]),log=TRUE),TRUE,x),
    list(mvi_beta_prime(),c("shape1","shape2"),function(x,p)extraDistr::dbetapr(x,exp(p[1]),exp(p[2]),log=TRUE),TRUE,x),
    list(mvi_kumaraswamy(),c("shape1","shape2"),function(x,p)extraDistr::dkumar(x,exp(p[1]),exp(p[2]),log=TRUE),TRUE,x/(1+x))
  )
  for(case in cases) {
    fit <- fit_single(case[[5]],case[[1]],w)
    p <- vapply(case[[2]],function(key) fit$parameters[[1]][[key]][1],numeric(1))
    transformed <- if(case[[4]]) log(p) else c(p[1],log(p[2]))
    objective <- function(theta) -sum(w*case[[3]](case[[5]],theta))
    opt <- optim(c(0,0),objective,method="BFGS",control=list(reltol=1e-12))
    expect_equal(objective(transformed),opt$value,tolerance=2e-6,info=class(case[[1]])[1])
    expect_equal(fit$log_likelihood,-objective(transformed),tolerance=1e-10,info=class(case[[1]])[1])
    expect_true(all(diff(fit$objective_history)>=-1e-7))
  }
})

test_that("extraDistr weights match replication and components mix correctly", {
  w <- c(1,2,3,1,2)
  for(case in extra_cases()) {
    a <- fit_single(case[[2]],case[[1]],w)
    b <- fit_single(rep(case[[2]],w),case[[1]])
    expect_equal(a$parameters,b$parameters,tolerance=1e-6)
    expect_true(all(diff(a$objective_history)>=-1e-7))
  }
  x <- matrix(c(-3,-1,0,.2,.5,1,3),ncol=1)
  fit <- fit_em(x,list(mvi_laplace(),mvi_half_normal(),mvi_beta_prime()),
                control=list(max_iterations=20))
  expect_equal(fit$responsibilities[1:2,2:3],matrix(0,2,2))
  expect_equal(fit$responsibilities[3,3],0)
  expect_true(all(is.finite(fit$objective_history)))
  expect_equal(rowSums(fit$responsibilities),rep(1,nrow(x)))
  models <- fit_em_vec(list(x,x^2+.1),list(mvi_laplace(),mvi_inverse_gamma()))
  expect_length(models,2)
})

test_that("new families validate constraints, fixed support and df dimensions", {
  expect_error(mvi_half_normal(0),"positive")
  expect_error(mvi_half_t(numeric()),"empty")
  expect_error(mvi_wald(max_shape=0),"max_shape")
  expect_error(fit_single(c(1,2),mvi_half_t(c(2,3))),"per feature")
  expect_error(fit_single(c(0,1),mvi_rayleigh()),"density|impossible|support|zero")
  expect_error(fit_single(c(0,1),mvi_inverse_gamma()),"density|impossible|support|zero")
  expect_error(fit_single(c(.1,.3),fixed(mvi_pareto(),scale=.2)),"density|impossible|support|zero")
  fit <- fit_em(matrix(c(.1,.3,1,2),ncol=1),
    list(fixed(mvi_power(),scale=.5),fixed(mvi_pareto(),scale=1)))
  expect_equal(fit$responsibilities,rbind(c(1,0),c(1,0),c(0,1),c(0,1)))
  for(family in list(mvi_inverse_gamma(min_scale=10),mvi_frechet(min_scale=10),mvi_gumbel(min_scale=10))) {
    fit <- fit_single(c(.2,.5,1,2),family)
    expect_equal(fit$parameters[[1]]$scale[1],10,tolerance=1e-10)
    expect_true(all(diff(fit$objective_history)>=-1e-7), info=paste(class(family)[1], min(diff(fit$objective_history))))
  }
})

test_that("power includes its fitted upper endpoint by the continuous density limit", {
  p <- list(shape=2,scale=4)
  fit <- fit_em(matrix(c(1,4),ncol=1),mvi_power(),
    initial=list(alpha=1,parameters=list(p)),control=list(max_iterations=0))
  expect_equal(fit$log_likelihood,log(2/16)+log(2/4))
  expect_equal(extraDistr::dpower(4,4,2),0)
})

test_that("beta-prime updates retain finite log statistics near zero", {
  fit <- extra_one(c(1e-310,2e-310,5e-310),fixed(mvi_beta_prime(),shape2=2),
                   list(shape1=.1,shape2=2))
  expect_true(all(is.finite(fit$objective_history)))
  expect_gte(diff(fit$objective_history),-1e-10)
  expect_gt(fit$parameters[[1]]$shape1[1],0)
  expect_lt(fit$parameters[[1]]$shape1[1],.1)
})
