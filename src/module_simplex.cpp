// Register the simplex classes in the current Rcpp module.
#include <RcppEM/r_interface.h>

void register_simplex() {
    using namespace Rcpp;
    class_<RcppEM::MviDirichletModule>("MviDirichlet")
        .constructor()
        .constructor<double>()
        .method("pointer", &RcppEM::MviDirichletModule::pointer);
    class_<RcppEM::MviMultinomialModule>("MviMultinomial")
        .constructor()

        .constructor<double>()
        .property("prob_penalty", &RcppEM::MviMultinomialModule::prob_penalty)
        .method("pointer", &RcppEM::MviMultinomialModule::pointer);
    class_<RcppEM::MviDirichletMultinomialModule>("MviDirichletMultinomial")
        .constructor()
        .constructor<double>()
        .method("pointer", &RcppEM::MviDirichletMultinomialModule::pointer);
}
