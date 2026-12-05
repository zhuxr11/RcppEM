#include <Rcpp.h>

void register_rcppem_classes_1();
void register_rcppem_classes_2();
void register_rcppem_classes_3();
void register_rcppem_classes_4();
void register_rcppem_classes_5();
void register_rcppem_classes_6();
void register_rcppem_classes_7();

RCPP_MODULE(RcppEM_distributions) {
    register_rcppem_classes_1();
    register_rcppem_classes_2();
    register_rcppem_classes_3();
    register_rcppem_classes_4();
    register_rcppem_classes_5();
    register_rcppem_classes_6();
    register_rcppem_classes_7();
}
