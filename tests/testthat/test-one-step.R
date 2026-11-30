test_that("one outer iteration performs one Newton step with fresh dependent parameters", {
  x <- c(.1,.2,.4,.65,.85); w <- c(1,2,1,3,1)
  once <- function(family,p,data=x) fit_em(matrix(data,ncol=1),family,weights=w,
      initial=list(alpha=1,parameters=list(p)),control=list(max_iterations=1))$parameters[[1]]
  shape <- c(2,3); logs <- c(weighted.mean(log(x),w),weighted.mean(log1p(-x),w))
  g <- digamma(sum(shape))-digamma(shape)+logs
  H <- matrix(trigamma(sum(shape)),2,2)-diag(trigamma(shape))
  expected <- shape-drop(solve(H,g))
  expect_true(all(expected>0))
  objective <- function(a) sum(w*dbeta(x,a[1],a[2],log=TRUE))
  # The full Newton proposal lowers Q; one half step is accepted.
  expect_lt(objective(expected),objective(shape))
  accepted <- (shape+expected)/2
  expect_gt(objective(accepted),objective(shape))
  beta <- once(mvi_beta(),list(shape1=shape[1],shape2=shape[2]))
  expect_equal(c(drop(beta$shape1),drop(beta$shape2)),accepted,tolerance=1e-10)

  shape <- 1; m <- weighted.mean(x,w); l <- weighted.mean(log(x),w)
  updated <- shape-(log(shape)-digamma(shape)-log(m)+l)/(1/shape-trigamma(shape))
  gamma <- once(mvi_gamma(),list(shape=shape,scale=2))
  expect_equal(drop(gamma$shape),updated,tolerance=1e-10)
  expect_equal(drop(gamma$scale),m/updated,tolerance=1e-10)

  df <- 2; target <- l-log(2)
  proposed <- df+2*(target-digamma(df/2))/trigamma(df/2)
  # This proposal crosses zero; the actual step must damp it and increase Q.
  chi <- once(mvi_chisquared(),list(df=df))
  expect_true(drop(chi$df)>0)
  expect_gte(sum(w*dchisq(x,drop(chi$df),log=TRUE)),sum(w*dchisq(x,df,log=TRUE)))

  data <- c(-2,-.5,.1,1,4)
  t <- tanh(data/2)
  new_mu <- sum(w*t)/sum(w*(1-t*t)/2)
  z <- data-new_mu; t <- tanh(z/2)
  new_log_scale <- (weighted.mean(z*t,w)-1)/weighted.mean(z*t+z*z*(1-t*t)/2,w)
  logistic <- once(mvi_logistic(),list(location=0,scale=1),data)
  expect_equal(drop(logistic$location),new_mu,tolerance=1e-10)
  expect_equal(drop(logistic$scale),exp(new_log_scale),tolerance=1e-10)
})
