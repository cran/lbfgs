## ----setup, echo = FALSE------------------------------------------------------
options(width = 80, digits = 4)
knitr::opts_chunk$set(
  echo = TRUE, message = FALSE, error = FALSE, size = "small")

.def.chunk.hook  <- knitr::knit_hooks$get("chunk")
knitr::knit_hooks$set(chunk = function(x, options) {
  x <- .def.chunk.hook(x, options)
  ifelse(options$size != "normalsize",
         paste0("\\", options$size,"\n\n", x, "\n\n \\normalsize"),
         x)
})

## ----first_ex-----------------------------------------------------------------
objective <- function(x) {   
  100 * (x[2] - x[1]^2)^2 + (1 - x[1])^2
}

gradient <- function(x) {
  c(-400 * x[1] * (x[2] - x[1]^2) - 2 * (1 - x[1]),
    200 * (x[2] - x[1]^2))
}

library(lbfgs)
out.lbfgs <- lbfgs(objective, gradient, c(-1.2, 1), invisible = 1)
out.optim <- optim(c(-1.2, 1), objective, gradient, method="L-BFGS-B")

## ----first_output-------------------------------------------------------------
out.lbfgs$value
out.lbfgs$par
out.optim$value
out.optim$par

all.equal(out.lbfgs[c("value", "par")], out.optim[c("value", "par")], 
          tolerance = 1e-5)

## ----bench_first--------------------------------------------------------------
library(microbenchmark)
microbenchmark(
  lbfgs = lbfgs(objective, gradient, c(-1.2, 1), invisible=1), 
  optim = optim(c(-1.2, 1), objective, gradient, method="L-BFGS-B"))

## ----booth_ex-----------------------------------------------------------------
objective <- function(x){
  (x[1] + 2*x[2] - 7)^2 + (2*x[1] + x[2] - 5)^2
}

gradient <- function(x){
  c(10*x[1] + 8*x[2] -34, 8*x[1] + 10*x[2] - 38)
}

microbenchmark(
  lbfgs = 
    out.lbfgs <- lbfgs(objective, gradient, c(-1.2, 1), invisible=1), 
  optim = 
    out.optim <- optim(c(-1.2, 1), objective, gradient, method="L-BFGS-B"))

all.equal(out.lbfgs[c("value", "par")], out.optim[c("value", "par")], 
          tolerance = 1e-5)

## ----logistic_reg-------------------------------------------------------------
data(Leukemia)
X <- Leukemia$x
y <- Leukemia$y

## ----logistic_asg_funcs-------------------------------------------------------
likelihood <- l_logistic <- function(par, X, y, prec) {
  Xbeta <- X %*% par
  -(sum(y * Xbeta - log(1 + exp(Xbeta))) - .5 * sum(par^2*prec))
}

gradient <- g_logistic <- function(par, X, y, prec) {
  p <-  1/(1 + exp(-X %*% par))
  -(crossprod(X,(y - p)) - par * prec)
}

## ----logistic_start_vals------------------------------------------------------
X1 <- cbind(1, X)
init <- rep(0, ncol(X1))

## ----logistic_estimate--------------------------------------------------------
lbfgs.out <-lbfgs(likelihood, gradient, init, invisible=1, X=X1, y=y, 
                  prec=2)
optim.out <- optim(init, likelihood, gradient, method = "L-BFGS-B", 
                   X=X1, y=y, prec=2)

all.equal(optim.out$value, lbfgs.out$value)

## ----logistic_bench-----------------------------------------------------------
microbenchmark(
  lbfgs = lbfgs(likelihood, gradient, init, invisible=1, X=X1, y=y, prec=2), 
  optim = optim(init, likelihood, gradient, method = "L-BFGS-B", X=X1, y=y, 
                prec=2), times = 10)

## ----poisson_setup------------------------------------------------------------
N <- 500
p <- 20
nzc <- 5
x <- matrix(rnorm(N * p), N, p)
beta <- rnorm(nzc)
f <- x[, seq(nzc)] %*% beta
mu <- exp(f)
y <- rpois(N, mu)
X1 <- cbind(1,x)
init <- rep(0, ncol(X1))

## ----poisson_glmnet-----------------------------------------------------------
library(glmnet)
fit <- glmnet(x, y, family="poisson", standardize=FALSE)

## ----poisson_get_penal--------------------------------------------------------
lambda_use <- fit$lambda[25]
C <- lambda_use*nrow(x)

## ----poisson_ass_funcs--------------------------------------------------------
likelihood <- function(par, X, y, prec=0) {
  Xbeta <- X %*% par
  -(sum(y * Xbeta - exp(Xbeta)) - .5 * sum(par^2*prec))
}

gradient <- function(par, X, y, prec=0) {
  Xbeta <- X %*% par
  -(crossprod(X, (y - exp(Xbeta))) - par * prec)
}

## ----poisson_fit--------------------------------------------------------------
out <- lbfgs(likelihood, gradient, init, X=X1, y=y, prec=0, 
                invisible=1, orthantwise_c=C, 
                linesearch_algorithm="LBFGS_LINESEARCH_BACKTRACKING",
                orthantwise_start = 1,
                orthantwise_end = ncol(X1))

all.equal(out$par, as.vector(coef(fit, s = lambda_use)))

## ----poisson_bench------------------------------------------------------------
microbenchmark(
  lbfgs = lbfgs(likelihood, gradient, init, X=X1, y=y, prec=0, 
                invisible=1, orthantwise_c=C, 
                linesearch_algorithm="LBFGS_LINESEARCH_BACKTRACKING",
                orthantwise_start = 1,
                orthantwise_end = ncol(X1)),
  glmnet = glmnet(x, y, family="poisson", standardize=FALSE))

## ----text_ass_cpp_funcs-------------------------------------------------------
objective.include <- 'Rcpp::NumericVector rosenbrock(SEXP xs) { 
  Rcpp::NumericVector x(xs);
  double x1 = x[0];
  double x2 = x[1];
  double sum = 100 * (x2 - x1 * x1) * (x2 - x1 * x1)  + (1 - x1) * (1 - x1);
  Rcpp::NumericVector out(1);
  out[0] = sum;
  return(out);
}
'

gradient.include <- 'Rcpp::NumericVector rosengrad(SEXP xs) {
  Rcpp::NumericVector x(xs);
  double x1 = x[0];
  double x2 = x[1];
  double g1 = -400 * x1 * (x2 - x1 * x1) - 2 * (1 - x1);
  double g2 = 200 * (x2 - x1 * x1);
  Rcpp::NumericVector out(2);
  out[0] = g1;
  out[1] = g2;
  return(out);
}
'

## ----ass_cpp_bodies-----------------------------------------------------------
objective.body <- '
     typedef Rcpp::NumericVector (*funcPtr)(SEXP);
     return(XPtr<funcPtr>(new funcPtr(&rosenbrock)));
'

gradient.body <- '
     typedef Rcpp::NumericVector (*funcPtr)(SEXP);
     return(XPtr<funcPtr>(new funcPtr(&rosengrad)));
'

## ----use_inline---------------------------------------------------------------
library(inline)
objective <- cxxfunction(signature(), body=objective.body, 
                         inc=objective.include, plugin="Rcpp")

gradient <- cxxfunction(signature(), body=gradient.body, 
                        inc=gradient.include, plugin="Rcpp")

## ----fit_w_cpp----------------------------------------------------------------
out.CPP <- lbfgs(objective(), gradient(), c(-1.2,1), invisible=1)

## ----ass_R_again--------------------------------------------------------------
objective.R <- function(par, ...) {   
  100 * (par[2] - par[1]^2)^2 + (1 - par[1])^2
}

gradient.R <- function(par, ...) {
  c(-400 * par[1] * (par[2] - par[1]^2) - 2 * (1 - par[1]),
    200 * (par[2] - par[1]^2))
}

## ----benc_w_cpp---------------------------------------------------------------
microbenchmark(
  `lbfgs (C++)` = 
    out.CPP <- lbfgs(objective(), gradient(), c(-1.2,1), invisible=1), 
  `lbfgs (R)` = 
    out.R <- lbfgs(objective.R, gradient.R, c(-1.2,1), invisible=1), 
  optim =  
    out.optim <- optim(c(-1.2, 1), objective.R, gradient.R, 
                       method="L-BFGS-B"))

all.equal(out.CPP$par, out.R$par)
all.equal(out.CPP$par, out.optim$par, tolerance = 1e-5)

## ----cpp_w_args---------------------------------------------------------------
likelihood.include <- 'Rcpp::NumericVector lhood(SEXP xs, SEXP env){
  arma::vec par = Rcpp::as<arma::vec>(xs);
  Rcpp::Environment e = Rcpp::as<Rcpp::Environment>(env);
  arma::mat X = Rcpp::as<arma::mat>(e["X"]);
  arma::vec y = Rcpp::as<arma::vec>(e["y"]);
  double prec = Rcpp::as<double>(e["prec"]);
  arma::mat Xbeta = X * par;
  double sum1 = accu(y % Xbeta - log(1 + exp(Xbeta)));
  double sum2 = accu(pow(par, 2 * prec));
  return Rcpp::NumericVector::create(-(sum1 - 0.5 * sum2));
}
'

gradient.include <- 'Rcpp::NumericVector grad(SEXP xs, SEXP env){
  arma::vec par = Rcpp::as<arma::vec>(xs);
  Rcpp::Environment e = Rcpp::as<Rcpp::Environment>(env);
  arma::mat X = Rcpp::as<arma::mat>(e["X"]);
  arma::vec y = Rcpp::as<arma::vec>(e["y"]);
  double prec = Rcpp::as<double>(e["prec"]);
  arma::vec p = 1 / (1 + exp(-(X * par)));
  arma::vec grad = -((trans(X) * (y - p)) - par * prec);
  Rcpp::NumericVector ret = Rcpp::as<Rcpp::NumericVector>(wrap(grad));
  return ret;
}
'

## ----body_cpp_w_args----------------------------------------------------------
likelihood.body <- '
     typedef Rcpp::NumericVector (*funcPtr)(SEXP, SEXP);
     return(XPtr<funcPtr>(new funcPtr(&lhood)));
'

gradient.body <- '
     typedef Rcpp::NumericVector (*funcPtr)(SEXP, SEXP);
     return(XPtr<funcPtr>(new funcPtr(&grad)));
'

likelihood.CPP <- cxxfunction(
  signature(), body=likelihood.body, inc=likelihood.include, 
  plugin="RcppArmadillo")

gradient.CPP <- cxxfunction(
  signature(), body=gradient.body, inc=gradient.include, 
  plugin="RcppArmadillo")

## ----ass_data_cpp_w_args------------------------------------------------------
data(Leukemia)

X <- Leukemia$x
y <- Leukemia$y
X1 <- cbind(1, X)
init <- rep(0, ncol(X1))

env <- new.env()
env[["X"]] <- X1
env[["y"]] <- y
env[["prec"]] <- 1

output <- lbfgs(likelihood.CPP(), gradient.CPP(), init, environment=env, 
                invisible = 1)

## ----bench_cpp_w_args---------------------------------------------------------
microbenchmark(
  `lbfgs (C++)` = 
    out.CPP <- lbfgs(likelihood.CPP(), gradient.CPP(), invisible=1, init, 
                     environment=env), 
  `lbfgs (R)` = 
    out.R <- lbfgs(l_logistic, g_logistic, init, invisible=1, X=X1, y=y, 
                   prec=1), times = 10)

all.equal(out.CPP, out.R)

