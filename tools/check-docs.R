rd <- tools::parse_Rd("man/fit_em.Rd")
arguments <- Filter(function(node) identical(attr(node,"Rd_tag"),"\\arguments"),rd)[[1]]
items <- Filter(function(node) identical(attr(node,"Rd_tag"),"\\item"),arguments)
argument_names <- vapply(items,function(item) paste(unlist(item[[1]]),collapse=""),character(1))
stopifnot(identical(argument_names,c("data","distribution","K","weights","N","initial","control","hooks","clustering")))
title <- Filter(function(node) identical(attr(node,"Rd_tag"),"\\title"),rd)[[1]]
stopifnot(grepl("^Estimate a finite mixture model",paste(unlist(title),collapse="")))
exports <- readLines("R/RcppExports.R")
start <- grep("^#' Estimate a finite mixture model", exports)
end <- grep("^fit_em <- function", exports)
stopifnot(length(start)==1L, length(end)==1L, start<end,
          !any(exports[seq.int(start,end)]=="NULL"))
tools::checkDocFiles(dir=".")
tools::checkDocStyle(dir=".")
cat("Complete fit_em introduction, nine arguments and package documentation checks passed.\n")
