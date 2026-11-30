test_that("Dirichlet cube axes, density and score equations are correct", {
  x <- array(0,c(5,3,2))
  x[,,1] <- rbind(c(.2,.3,.5),c(.3,.4,.3),c(.1,.2,.7),c(.25,.6,.15),c(.5,.1,.4))
  x[,,2] <- rbind(c(.7,.2,.1),c(.4,.4,.2),c(.6,.1,.3),c(.2,.5,.3),c(.1,.3,.6))
  w <- c(1,3,0,2,1)
  fit <- fit_single(x,mvi_dirichlet(),w)
  a <- fit$parameters[[1]]$concentration
  expect_equal(dim(a),c(3L,2L))
  expected <- 0
  for(j in 1:2) {
    logs <- colSums(log(x[,,j])*w)/sum(w)
    expect_equal(digamma(a[,j])-digamma(sum(a[,j])),logs,tolerance=1e-8)
    ll <- lgamma(sum(a[,j]))-sum(lgamma(a[,j]))+drop(log(x[,,j])%*%(a[,j]-1))
    expected <- expected+sum(w*ll)
    objective <- function(loga) {
      a0 <- exp(loga)
      -sum(w)*(lgamma(sum(a0))-sum(lgamma(a0))+sum((a0-1)*logs))
    }
    opt <- optim(rep(0,3),objective,method="BFGS",control=list(reltol=1e-12))
    expect_equal(objective(log(a[,j])),opt$value,tolerance=1e-7)
  }
  expect_equal(tail(fit$log_likelihood_history,1),expected,tolerance=1e-10)
  expect_error(fit_em(x,mvi_gamma()),"wrong-dimension")
  bad <- x; bad[1,1,1] <- .9
  expect_error(fit_em(bad,mvi_dirichlet()),"sum to one")
  bad <- x; bad[1,1,1] <- 0
  expect_error(fit_em(bad,mvi_dirichlet()),"strictly between")
})

test_that("two-coordinate Dirichlet matches beta including capped estimates", {
  y <- c(.1,.2,.4,.6,.9); w <- c(1,2,3,1,1)
  x <- array(c(y,1-y),c(5,2,1))
  for(cap in c(1,3,1000)) {
    beta <- fit_single(y,mvi_beta(cap),w)
    dir <- fit_single(x,mvi_dirichlet(cap),w)
    expect_equal(drop(dir$parameters[[1]]$concentration),
                 c(drop(beta$parameters[[1]]$shape1),drop(beta$parameters[[1]]$shape2)),
                 tolerance=1e-8)
    expect_equal(tail(dir$log_likelihood_history,1),tail(beta$log_likelihood_history,1),tolerance=1e-8)
  }
  constant <- array(rep(c(.2,.3,.5),each=4),c(4,3,1))
  p <- fit_single(constant,mvi_dirichlet(50))$parameters[[1]]$concentration
  expect_equal(sum(p),50)
  expect_equal(drop(digamma(p)-log(c(.2,.3,.5))),rep(digamma(p[1])-log(.2),3),tolerance=1e-8)
})

test_that("multinomial cube updates and masses agree with R", {
  x <- array(c(1,0,3,2,0,1,4,0,2, 5,1,2,0,3,1,0,2,4),c(3,3,2))
  w <- c(1,0,3)
  fit <- fit_single(x,mvi_multinomial(),w)
  p <- fit$parameters[[1]]$probability
  expect_equal(dim(p),c(3L,2L))
  ll <- 0
  for(j in 1:2) {
    expected <- colSums(x[,,j]*w); expected <- expected/sum(expected)
    expect_equal(p[,j],expected)
    ll <- ll+sum(w*vapply(1:3,function(i)dmultinom(x[i,,j],prob=p[,j],log=TRUE),numeric(1)))
  }
  expect_equal(tail(fit$log_likelihood_history,1),ll,tolerance=1e-10)
  zero <- array(0,c(3,3,2))
  expect_equal(fit_single(zero,mvi_multinomial())$parameters[[1]]$probability,
               matrix(1/3,3,2))
  boundary <- array(c(0,0,2,4,0,0),c(2,3,1))
  fit <- fit_single(boundary,mvi_multinomial())
  expect_equal(drop(fit$parameters[[1]]$probability),c(0,1,0))
  expect_equal(tail(fit$log_likelihood_history,1),0)
  expect_error(fit_em(x,mvi_multinomial(),N=3),"N is not accepted")
  expect_error(fit_single(x+.5,mvi_multinomial()),"integer")
})

test_that("vector fits support mixed data ranks and preserve independent results", {
  simplex <- array(c(.2,.3,.7,.7,.6,.2,.1,.1,.1),c(3,3,1))
  data <- list(matrix(c(1,3,2),ncol=1),simplex,array(c(1,3,2,0,1,4),c(2,3,1)))
  families <- list(mvi_poisson(),mvi_dirichlet(),mvi_multinomial())
  fits <- fit_em_vec(data,families)
  for(i in seq_along(data)) expect_equal(fits[[i]],fit_em(data[[i]],families[[i]]))
})
