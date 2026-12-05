#include <Rcpp.h>

void register_count();
void register_simplex();
void register_gaussian();
void register_location_scale();
void register_gamma();
void register_positive();
void register_bounded();
void register_half();
void register_clustering();

RCPP_MODULE(RcppEM_distributions) {
    register_count();
    register_simplex();
    register_gaussian();
    register_location_scale();
    register_gamma();
    register_positive();
    register_bounded();
    register_half();
    register_clustering();
}
