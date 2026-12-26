# R worker for the published BART/DART and regularization paths.
# One request per line. Binary arrays use IEEE doubles in column-major order.
options(warn=1)
input <- file("stdin","r")
work <- commandArgs(trailingOnly=TRUE)[1]
run_one <- function(msg) {
  parts <- strsplit(msg, " ")[[1]]
  method <- parts[1]
  pars <- as.integer(parts[-1])
  n <- pars[1]; p <- pars[2]; m <- pars[3]; set.seed(pars[4])
  file <- file(file.path(work, "in.bin"),"rb")
  X <- matrix(readBin(file, "double", n*p, endian="little"), nrow=n)
  y <- readBin(file, "double", n, endian="little")
  Z <- matrix(readBin(file, "double", m*p, endian="little"), nrow=m, ncol=p)
  obs <- readBin(file, "double", m, endian="little")
  close(file)
  start <- proc.time()[3]
  pred <- lpdf <- numeric(m)
  if (method %in% c("bart", "dart")) {
    sparse <- method == "dart"
    # wbart transposes only nonempty matrices and reads the number of test
    # observations from ncol afterwards. Use its documented empty default.
    if (m == 0L) Z <- matrix(0, 0L, 0L)
    fit <- BART::wbart(X,y,x.test=Z,sparse=sparse, nskip=pars[5], ndpost=pars[6],
                       ntree=pars[7],printevery=1000000L,rm.const=TRUE)
    stopifnot(nrow(fit$varcount)==pars[6])
    if (m > 0L) stopifnot(ncol(fit$yhat.test)==m)
    count <- fit$varcount
    pip <- colMeans(count>0)
    # PIPs have spacing 1/ndpost. A smaller tiebreaker cannot reverse them.
    importance <- if (sparse) pip + colMeans(fit$varprob)/(2*pars[6]) else
        colMeans(count/pmax(rowSums(count),1))
    score <- prob <- numeric(p)
    prob[fit$rm.const] <- pip
    score[fit$rm.const] <- importance
    selected <- prob > .5
    if (m>0) {
      pred <- colMeans(fit$yhat.test)
      for (j in seq_len(m)) {
        z <- dnorm(obs[j],fit$yhat.test[,j],tail(fit$sigma,pars[6]),log=TRUE)
        lpdf[j] <- max(z) + log(mean(exp(z-max(z))))
      }
    }
  } else {
    # Inputs have been standardized using training rows. Use the same CV folds.
    fold <- sample(rep(seq_len(5),length.out=n))
    if (method %in% c("scad","mcp")) {
      fit <- ncvreg::cv.ncvreg(X,y,penalty=toupper(method),fold=fold, nfolds=5)
      beta <- fit$fit$beta[,fit$min]
    } else {
      stopifnot(method %in% c("lasso","enet"))
      fit <- glmnet::cv.glmnet(X,y,alpha=if (method=="lasso") 1 else .5, foldid=fold)
      beta <- as.numeric(coef(fit,s="lambda.min"))
    }
    score <- abs(beta[-1]); selected <- score>0; prob <- numeric(p)
    if (m>0) pred <- as.numeric(Z %*% beta[-1])+beta[1]
  }
  writeBin(c(as.numeric(proc.time()[3]-start),score,as.numeric(selected),prob,pred,lpdf),
           file.path(work,"out.bin"),size=8,endian="little")
}
repeat {
  msg <- readLines(input, n=1, warn=FALSE)
  if (!length(msg) || msg=="exit") break
  tryCatch({run_one(msg); cat("\n__SUCCESS__\n")},
           error=function(e) cat("\n__FAIL__",gsub("\n"," ",conditionMessage(e)),"\n"))
  flush(stdout())
}
close(input)
