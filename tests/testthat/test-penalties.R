prior_value <- function(a, s, target = 1) s * sum(log(a) - a / target)
penalty_start <- function(...) list(alpha = 1, parameters = list(list(...)))
penalty_once <- function(x, family, initial, weights = rep(1, nrow(x)), N = NULL) {
  fit_em(x, family, weights = weights, N = N, initial = initial,
         control = list(max_iterations = 1, tolerance = 0))
}
# Independent R reference for a single safeguarded scalar step.
penalty_step <- function(old, objective, score, curvature, upper = 1e6) {
  target <- min(upper, max(.Machine$double.xmin,
    old + if (curvature < 0) -score/curvature else sign(score)*max(1, abs(old))))
  fraction <- 1
  for (j in seq_len(60)) {
    candidate <- old + fraction*(target-old)
    if (is.finite(objective(candidate)) &&
        objective(candidate) >= objective(old)-1e-12*max(1, abs(objective(old)))) return(candidate)
    fraction <- fraction/2
  }
  old
}

test_that("multinomial MAP adds pseudocounts once with weighted counts", {
  x <- array(c(5,3,0,0,1,0), c(2,3,1)); w <- c(2,3); r <- .5
  fit <- fit_em(x,mvi_multinomial(r),weights=w)
  counts <- colSums(x[,,1]*w)
  expected <- (counts+r)/sum(counts+r)
  expect_equal(drop(fit$parameters[[1]]$probability),expected)
  expect_equal(fit$objective-fit$log_likelihood,r*sum(log(expected)))
  expect_true(all(expected>0 & expected<1))
  zero <- fit_em(array(0,c(2,3,1)),mvi_multinomial(r))
  expect_equal(drop(zero$parameters[[1]]$probability),rep(1/3,3))
  expect_equal(fit_em(x,mvi_multinomial())$objective,
               fit_em(x,mvi_multinomial())$log_likelihood)
  held <- fixed(mvi_multinomial(r),probability=matrix(c(.2,.3,.5),3))
  expect_equal(drop(fit_em(x,held)$parameters[[1]]$probability),c(.2,.3,.5))
  expect_error(fit_em(x,fixed(mvi_multinomial(r),probability=matrix(c(1,0,0),3))),"strictly positive")
})

test_that("unpenalized Beta uses its joint Hessian and is invariant to weight scaling", {
  x <- matrix(c(.1,.2,.4,.65,.85),ncol=1); w <- c(1,2,1,3,1)
  a <- c(2,3); s <- 0; target <- 1.5; W <- sum(w)
  logs <- c(weighted.mean(log(x),w),weighted.mean(log1p(-x),w))
  g <- digamma(sum(a))-digamma(a)+logs+s/W*(1/a-1/target)
  H <- matrix(trigamma(sum(a)),2,2)-diag(trigamma(a)+s/W/a^2)
  delta <- -drop(solve(H,g))
  objective <- function(v) sum(w*dbeta(x,v[1],v[2],log=TRUE))+prior_value(v,s,target)
  eta <- min(1,if(any(delta<0)) min(-.99*a[delta<0]/delta[delta<0]) else 1)
  while(any(a+eta*delta<=0) || objective(a+eta*delta)<objective(a)) eta <- eta/2
  f <- penalty_once(x,mvi_beta(),penalty_start(shape1=2,shape2=3),w)
  actual <- c(f$parameters[[1]]$shape1,f$parameters[[1]]$shape2)
  expect_equal(actual,a+eta*delta,tolerance=1e-10)
  expect_equal(f$objective-f$log_likelihood,prior_value(actual,s,target))
  repeated <- x[rep(seq_len(nrow(x)),w),,drop=FALSE]
  f2 <- penalty_once(repeated,mvi_beta(),penalty_start(shape1=2,shape2=3))
  expect_equal(f$parameters,f2$parameters,tolerance=1e-10)
  stronger_data <- penalty_once(x,mvi_beta(),penalty_start(shape1=2,shape2=3),w*10)
  expect_equal(f$parameters,stronger_data$parameters)
  held <- penalty_once(x,fixed(mvi_beta(),shape2=3),penalty_start(shape1=2,shape2=3),w)
  expect_equal(held$parameters[[1]]$shape2,matrix(3))
  g <- W*(digamma(5)-digamma(2)+logs[1])+s*(1/2-1/target)
  H <- W*(trigamma(5)-trigamma(2))-s/4
  expected <- penalty_step(2,function(v) objective(c(v,3)),g,H,1e6-3)
  expect_equal(drop(held$parameters[[1]]$shape1),expected,tolerance=1e-10)
})

test_that("unpenalized Dirichlet agrees with the two-coordinate Beta objective", {
  v <- c(.1,.2,.4,.65,.85); x <- array(c(v,1-v),c(5,2,1)); w <- c(1,2,1,3,1)
  b <- penalty_once(matrix(v,ncol=1),mvi_beta(),penalty_start(shape1=2,shape2=3),w)
  d <- penalty_once(x,mvi_dirichlet(),penalty_start(concentration=matrix(c(2,3),2)),w)
  expect_equal(drop(d$parameters[[1]]$concentration),c(b$parameters[[1]]$shape1,b$parameters[[1]]$shape2),tolerance=1e-10)
  expect_equal(d$objective,b$objective,tolerance=1e-10)
})

test_that("compound PMFs match direct R beta and gamma formulas", {
  x <- matrix(c(0,1,3,8,10),ncol=1); n <- 10; a <- 2; b <- 3
  f <- fit_em(x,mvi_beta_binomial(),N=n,
    initial=penalty_start(shape1=a,shape2=b),control=list(max_iterations=0))
  expected <- sum(lchoose(n,x)+lbeta(x+a,n-x+b)-lbeta(a,b))
  expect_equal(f$log_likelihood,expected,tolerance=1e-10)
  expect_equal(f$objective-expected,0,tolerance=1e-10)
  cube <- array(c(x,n-x),c(5,2,1))
  dm <- fit_em(cube,mvi_dirichlet_multinomial(),
    initial=penalty_start(concentration=matrix(c(a,b),2)),control=list(max_iterations=0))
  expect_equal(dm$objective,f$objective,tolerance=1e-10)
  counts <- matrix(c(3,0,1,2,0,4,2,1,5),nrow=3); alpha <- c(.4,2,3)
  dm <- fit_em(array(counts,c(3,3,1)),mvi_dirichlet_multinomial(),
    initial=penalty_start(concentration=matrix(alpha,3)),control=list(max_iterations=0))
  expected <- sum(apply(counts,1,function(x) lgamma(sum(x)+1)-sum(lgamma(x+1))+
    lgamma(sum(alpha))-lgamma(sum(alpha)+sum(x))+sum(lgamma(alpha+x)-lgamma(alpha))))
  expect_equal(dm$log_likelihood,expected,tolerance=1e-10)
  # Uniform Beta gives a uniform PMF over counts, including huge trial totals.
  huge <- fit_em(matrix(c(0,2^52,2^53-1),ncol=1),fixed(mvi_beta_binomial(),shape1=1,shape2=1),N=2^53-1)
  expect_equal(huge$log_likelihood,-3*log(2^53),tolerance=1e-10)
})

test_that("beta-binomial takes sequential unpenalized steps with the new companion", {
  x <- matrix(c(0,1,3,8,10),ncol=1); w <- c(1,2,1,3,1); n <- 10
  s <- 0; target <- 2; a <- 1.5; b <- 2.5
  objective <- function(a,b) sum(w*(lchoose(n,x)+lbeta(x+a,n-x+b)-lbeta(a,b)))+prior_value(c(a,b),s,target)
  derivatives <- function(a,b,x) c(
    sum(w*(digamma(x+a)-digamma(a)+digamma(a+b)-digamma(n+a+b)))+s*(1/a-1/target),
    sum(w*(trigamma(x+a)-trigamma(a)+trigamma(a+b)-trigamma(n+a+b)))-s/a^2)
  g <- derivatives(a,b,x)
  anew <- penalty_step(a,function(v) objective(v,b),g[1],g[2],1e6-b)
  g <- derivatives(b,anew,n-x)
  bnew <- penalty_step(b,function(v) objective(anew,v),g[1],g[2],1e6-anew)
  f <- penalty_once(x,mvi_beta_binomial(),penalty_start(shape1=a,shape2=b),w,N=n)
  expect_equal(c(f$parameters[[1]]$shape1,f$parameters[[1]]$shape2),c(anew,bnew),tolerance=1e-10)
  f <- penalty_once(x,fixed(mvi_beta_binomial(),shape2=b),penalty_start(shape1=a,shape2=b),w,N=n)
  expect_equal(c(f$parameters[[1]]$shape1,f$parameters[[1]]$shape2),c(anew,b),tolerance=1e-10)
  # Check a converged conditional estimate against an independent scalar optimizer.
  f <- fit_em(x,fixed(mvi_beta_binomial(),shape2=b),N=n,weights=w,
    initial=penalty_start(shape1=a,shape2=b),control=list(max_iterations=500,tolerance=1e-13))
  optimum <- optimize(function(v) objective(v,b),c(.001,20),maximum=TRUE,tol=1e-10)$maximum
  expect_equal(drop(f$parameters[[1]]$shape1),optimum,tolerance=1e-5)
  expect_true(all(diff(f$objective_history)>=-1e-8))
})

test_that("compound models handle zero counts, broadcasting, fixed and vector fits", {
  bb <- mvi_beta_binomial()
  f <- fit_em(matrix(0,3,2),bb,N=0)
  expect_equal(f$parameters[[1]]$shape1,matrix(1,2))
  expect_equal(f$parameters[[1]]$shape2,matrix(1,2))
  x <- matrix(c(0,1,2,1,3,4),3)
  byfeature <- fit_em(x,bb,N=c(2,4))
  full <- fit_em(x,bb,N=matrix(rep(c(2,4),each=3),3))
  expect_equal(byfeature$parameters,full$parameters)
  dm <- mvi_dirichlet_multinomial()
  expect_equal(fit_em(array(0,c(2,3,2)),dm)$parameters[[1]]$concentration,matrix(1,3,2))
  held <- fixed(dm,concentration=matrix(c(1,2,3),3))
  cube <- array(c(3,0,1,2,0,4),c(2,3,1))
  expect_equal(fit_em(cube,held)$parameters[[1]]$concentration,matrix(c(1,2,3),3))
  v <- fit_em_vec(list(matrix(c(0,1,3),ncol=1),cube),list(bb,dm),N=list(3,NULL))
  expect_length(v,2)
  expect_equal(v[[1]]$component_names,"MviBetaBinomial")
  expect_equal(v[[2]]$component_names,"MviDirichletMultinomial")
  for (fit in v) expect_true(all(diff(fit$objective_history)>=-1e-7))
  mixed <- fit_em(matrix(c(0,1,3,8,10),ncol=1),list(mvi_binomial(.5),bb),N=10)
  expect_true(all(is.finite(mixed$responsibilities)))
  expect_true(all(diff(mixed$objective_history)>=-1e-7))
})

test_that("negative-binomial and geometric penalties use conditional MAP updates", {
  x <- matrix(c(0,0,1,4),ncol=1); w <- c(1,2,1,3); c <- .5; r <- 2
  f <- fit_em(x,mvi_negative_binomial(size=r,prob_penalty=c),weights=w)
  expected <- r*(sum(w*x)+c)/(sum(w)*r+c)
  expect_equal(drop(f$parameters[[1]]$mean),expected)
  prob <- r/(r+expected)
  expect_equal(f$objective-f$log_likelihood,c*(log(prob)+log1p(-prob)))
  g <- fit_em(x,mvi_geometric(c),weights=w)
  expect_equal(drop(g$parameters[[1]]$mean),(sum(w*x)+c)/(sum(w)+c))
  z <- fit_em(matrix(0,3,1),mvi_negative_binomial(size=r,prob_penalty=c))
  expect_gt(drop(z$parameters[[1]]$mean),0)
  n <- fit_em(x,mvi_negative_binomial(prob_penalty=c),weights=w)
  expect_true(all(diff(n$objective_history)>=-1e-7))
  held <- fit_em(x,fixed(mvi_negative_binomial(prob_penalty=c),mean=2),weights=w)
  expect_equal(held$parameters[[1]]$mean,matrix(2))
  expect_true(all(diff(held$objective_history)>=-1e-7))
  expect_error(fit_em(x,fixed(mvi_negative_binomial(prob_penalty=c),mean=0)),"strictly positive")
})

test_that("regularization configurations and domains are validated", {
  for (ctor in list(mvi_beta,mvi_dirichlet,mvi_beta_binomial,mvi_dirichlet_multinomial,mvi_negative_binomial)) {
    expect_false("shape_penalty" %in% names(formals(ctor)))
    expect_false("shape_target" %in% names(formals(ctor)))
    expect_error(ctor(shape_penalty=.5), "unused argument")
    expect_error(ctor(shape_target=2), "unused argument")
  }
  expect_error(mvi_multinomial(-1),"penalty")
  expect_error(mvi_negative_binomial(prob_penalty=-1),"penalty")
  expect_error(fit_em(matrix(1,2,1),mvi_beta_binomial()),"explicit trial")
  expect_error(fit_em(matrix(2,2,1),mvi_beta_binomial(),N=1),"0 <= X <= N")
  expect_error(fit_em(array(1,c(2,2,1)),mvi_dirichlet_multinomial(),N=2),"N is not accepted")
})


test_that("Dirichlet-multinomial coordinates use fresh concentrations and correct derivatives", {
  x <- matrix(c(3,0,1,2,0,4,2,1,5),nrow=3); w <- c(1,2,3)
  n <- rowSums(x); a <- c(.5,2,3); strength <- 0; target <- 1.5
  objective <- function(v) sum(w*(lgamma(n+1)-rowSums(lgamma(x+1))+
    lgamma(sum(v))-lgamma(sum(v)+n)+rowSums(sweep(lgamma(sweep(x,2,v,"+")),2,lgamma(v),"-"))))+
    prior_value(v,strength,target)
  expected <- a
  for (j in seq_along(a)) {
    A <- sum(expected); v <- expected[j]
    g <- sum(w*(digamma(x[,j]+v)-digamma(v)+digamma(A)-digamma(n+A)))+strength*(1/v-1/target)
    H <- sum(w*(trigamma(x[,j]+v)-trigamma(v)+trigamma(A)-trigamma(n+A)))-strength/v^2
    f <- function(value) { z <- expected; z[j] <- value; objective(z) }
    eps <- 1e-4
    expect_equal(g,(f(v+eps)-f(v-eps))/(2*eps),tolerance=1e-5)
    expect_equal(H,(f(v+eps)-2*f(v)+f(v-eps))/eps^2,tolerance=1e-4)
    expected[j] <- penalty_step(v,f,g,H,1e6-sum(expected[-j]))
  }
  fit <- penalty_once(array(x,c(3,3,1)),
    mvi_dirichlet_multinomial(),
    penalty_start(concentration=matrix(a,3)),w)
  expect_equal(drop(fit$parameters[[1]]$concentration),expected,tolerance=1e-9)
  expect_equal(fit$objective,objective(expected),tolerance=1e-9)
  capped <- fit_em(array(0,c(2,3,1)),mvi_dirichlet_multinomial(max_conc=3))
  expect_equal(capped$parameters[[1]]$concentration,matrix(1,3))
})


test_that("compound concentration caps allow probability redistribution", {
  x <- matrix(1,ncol=1)
  bb <- penalty_once(x,mvi_beta_binomial(max_conc=3),
    penalty_start(shape1=1.5,shape2=1.5),N=1)
  a <- c(bb$parameters[[1]]$shape1,bb$parameters[[1]]$shape2)
  expect_lte(sum(a),3)
  expect_gt(a[1]/sum(a),.5)
  expect_gt(tail(bb$objective_history,1),head(bb$objective_history,1))
  dm <- penalty_once(array(c(1,0,0),c(1,3,1)),
    mvi_dirichlet_multinomial(max_conc=3),
    penalty_start(concentration=matrix(1,3)))
  a <- drop(dm$parameters[[1]]$concentration)
  expect_lte(sum(a),3)
  expect_gt(a[1]/sum(a),1/3)
  expect_gt(tail(dm$objective_history,1),head(dm$objective_history,1))
})
