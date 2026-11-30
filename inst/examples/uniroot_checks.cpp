// [[Rcpp::depends(RcppArmadillo)]]
// [[Rcpp::plugins(cpp17)]]
#include <RcppEM/uniroot.h>

// Test entry point: the function itself is evaluated entirely in C++.
// [[Rcpp::export]]
Rcpp::List native_uniroot_check(int id, double lower, double upper,
    std::string extend = "no", bool check = false,
    double tolerance = 0.0001220703125,
    int max_iterations = 1000, int trace = 0) {
    std::vector<double> calls;
    auto f = [&](double x) {
        calls.push_back(x);
        switch(id) {
        case 0: return std::cos(x)-x;
        case 1: return x*(x*x-1)+0.5;
        case 2: return x-1.0/3;
        case 3: return x;
        case 4: return (121-x*x)/(x*x+1);
        case 5: return std::exp(-x)*(x-12);
        case 6: return x<0 ? -std::numeric_limits<double>::infinity() : (x>0 ? std::numeric_limits<double>::infinity() : 0);
        case 7: return (x==0) ? std::numeric_limits<double>::quiet_NaN() : x;
        case 8: return 1e80*std::exp(x)-1e-300;
        case 9: return 1.0;
        case 10: return x<0 ? std::numeric_limits<double>::quiet_NaN() : std::sqrt(x)-0.5;
        case 11: return x==0 ? 1.0 : std::sin(x)/x;
        default: return x-11;
        }
    };
    RcppEM::UnirootOptions options;
    options.extend_int=extend; options.check_convergence=check; options.tolerance=tolerance;
    options.max_iterations=max_iterations; options.trace=trace;
    const auto result=RcppEM::uniroot_result(f,lower,upper,options);
    return Rcpp::List::create(
        Rcpp::_["result"]=Rcpp::List::create(Rcpp::_["root"]=result.root,
            Rcpp::_["f.root"]=result.f_root,Rcpp::_["iter"]=result.iterations,
            Rcpp::_["init.it"]=result.initial_iterations ? *result.initial_iterations : NA_INTEGER,
            Rcpp::_["estim.prec"]=result.estimated_precision),
        Rcpp::_["calls"]=calls);
}
