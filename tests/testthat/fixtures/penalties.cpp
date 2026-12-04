// [[Rcpp::depends(RcppEM, RcppArmadillo, extraDistr)]]
// [[Rcpp::plugins(cpp17)]]
#include <RcppEM.h>

// [[Rcpp::export]]
Rcpp::List penalty_native_checks() {
    using namespace RcppEM;
    using Count = std::int64_t;
    Data<arma::Mat<Count>> counts;
    counts.x.set_size(11,1);
    for (arma::uword i=0;i<11;++i) counts.x[i]=static_cast<Count>(i);
    counts.trials=arma::Mat<Count>(1,1,arma::fill::value(10));
    MviBetaBinomial<Count> bb(1e6);
    bb.validate_data(counts);
    auto p=bb.initial_parameters(counts);
    p["shape1"]=arma::mat(1,1,arma::fill::value(.3));
    p["shape2"]=arma::mat(1,1,arma::fill::value(2.7));
    const arma::vec logmass=bb.log_density(counts,p);
    const bool normalized=std::abs(arma::accu(arma::exp(logmass))-1)<1e-12;
    arma::vec zero(11,arma::fill::zeros);
    bb.update_parameters(counts,zero,p);
    const bool empty_bb=matrix_parameter(p,"shape1")[0]==.3 && matrix_parameter(p,"shape2")[0]==2.7;
    auto held=fixed(bb,Parameters{{"shape2",3.0}});
    auto hp=held->initial_parameters(counts);
    held->update_parameters(counts,zero,hp);
    const bool empty_fixed=matrix_parameter(hp,"shape1")[0]==1 && matrix_parameter(hp,"shape2")[0]==3;
    Data<arma::Cube<Count>> categories;
    categories.x.set_size(11,2,1);
    for (arma::uword i=0;i<11;++i) {
        categories.x(i,0,0)=counts.x[i]; categories.x(i,1,0)=10-counts.x[i];
    }
    MviDirichletMultinomial<Count> dm(1e6);
    auto dp=dm.initial_parameters(categories);
    dp["concentration"]=arma::mat(arma::vec{.3,2.7});
    const bool equivalent=arma::approx_equal(dm.log_density(categories,dp),logmass,"absdiff",1e-12);
    dm.update_parameters(categories,zero,dp);
    const bool empty_dm=arma::approx_equal(matrix_parameter(dp,"concentration"),arma::mat(arma::vec{.3,2.7}),"absdiff",0);
    MviMultinomial<Count> multi(.5);
    auto mp=multi.initial_parameters(categories);
    mp["probability"]=arma::mat(arma::vec{.1,.9});
    multi.update_parameters(categories,zero,mp);
    const bool empty_mult=arma::all(arma::vectorise(matrix_parameter(mp,"probability"))==.5);
    Data<arma::Mat<double>> proportions;
    proportions.x=arma::mat(3,1,arma::fill::value(.2));
    MviBeta<> beta(3);
    auto bp=beta.initial_parameters(proportions);
    beta.update_parameters(proportions,arma::vec(3,arma::fill::zeros),bp);
    const bool empty_beta=matrix_parameter(bp,"shape1")[0]==1 && matrix_parameter(bp,"shape2")[0]==1;
    Data<arma::Cube<double>> simplex;
    simplex.x=arma::cube(3,3,1,arma::fill::value(1.0/3));
    MviDirichlet<> dir(3);
    auto dirp=dir.initial_parameters(simplex);
    dir.update_parameters(simplex,arma::vec(3,arma::fill::zeros),dirp);
    const bool empty_dir=arma::all(arma::vectorise(matrix_parameter(dirp,"concentration"))==1);
    MviNegativeBinomial<Count> nb(arma::vec(),1e6,.5);
    auto np=nb.initial_parameters(counts);
    nb.update_parameters(counts,zero,np);
    const bool empty_nb=matrix_parameter(np,"size")[0]==1 && matrix_parameter(np,"mean")[0]==1;
    Control control; control.max_iterations=3;
    Components<arma::Mat<Count>> models{std::make_shared<MviBetaBinomial<Count>>(bb)};
    const auto fit=fit_em(counts,models,arma::vec(),control);
    const bool typed_fit=fit.parameters.size()==1 && std::isfinite(fit.objective_history.back());
    // Default zero penalties remain exact no-ops in the objective.
    MviBetaBinomial<Count> mle;
    const bool zero_penalty=mle.log_penalty(p)==0;
    return Rcpp::List::create(Rcpp::Named("normalized")=normalized,
        Rcpp::Named("empty_bb")=empty_bb,Rcpp::Named("empty_fixed")=empty_fixed,
        Rcpp::Named("equivalent")=equivalent,Rcpp::Named("empty_dm")=empty_dm,
        Rcpp::Named("empty_mult")=empty_mult,Rcpp::Named("empty_beta")=empty_beta,
        Rcpp::Named("empty_dir")=empty_dir,Rcpp::Named("empty_nb")=empty_nb,
        Rcpp::Named("typed_fit")=typed_fit,Rcpp::Named("zero_penalty")=zero_penalty);
}

// [[Rcpp::export]]
Rcpp::List conjugate_empty_checks() {
    using namespace RcppEM;
    Data<arma::mat> d; d.x=arma::mat(3,2,arma::fill::value(.5));
    arma::vec zero(3,arma::fill::zeros);
    Rcpp::List out;
    auto check=[&](const Component<arma::mat>& family,const char* key) {
        auto p=family.initial_parameters(d);
        for (auto& item:p) std::get<arma::mat>(item.second)*=2;
        const auto before=p;
        family.update_parameters(d,zero,p);
        const arma::mat target=std::string(key)=="covariance" ? arma::mat(arma::eye(2,2)) : arma::mat(2,1,arma::fill::ones);
        bool ok=arma::approx_equal(matrix_parameter(p,key),target,"absdiff",0);
        for (const auto& item:p) if(item.first!=key)
            ok=ok && arma::approx_equal(std::get<arma::mat>(item.second),matrix_parameter(before,item.first.c_str()),"absdiff",0);
        p=before;
        family.update_free_parameters(d,zero,p,Parameters{{key,matrix_parameter(before,key)}});
        ok=ok && arma::approx_equal(matrix_parameter(p,key),matrix_parameter(before,key),"absdiff",0);
        out[family.name()]=ok;
    };
    check(MviPoisson<double>(.5),"lambda");
    check(MviExponential<>(1e-8,.5),"scale");
    check(MviGamma<>({},1e6,1e-8,.5),"scale");
    check(MviGaussian<>(1e-6,.5),"covariance");
    check(MviLogNormal<>(1e-6,.5),"varlog");
    check(MviLaplace<>(1e-8,.5),"scale");
    check(MviHalfNormal<>(1e-8,.5),"scale");
    check(MviRayleigh<>(1e-8,.5),"scale");
    check(MviWald<>(1e6,1e-8,.5),"shape");
    check(MviPareto<>(1e6,.5),"shape");
    check(MviPower<>(1e6,.5),"shape");
    check(MviInverseGamma<>(1e6,1e-8,.5),"scale");
    check(MviKumaraswamy<>(1e6,.5),"shape2");
    Data<arma::Mat<std::int64_t>> counts;
    counts.x=arma::Mat<std::int64_t>(3,1,arma::fill::zeros);
    MviPoisson<> poisson(.5);
    auto p=poisson.initial_parameters(counts);
    poisson.update_parameters(counts,arma::vec{1,2,3},p);
    out["typed_poisson"]=std::abs(matrix_parameter(p,"lambda")[0]-.5/6.5)<1e-15;
    return out;
}
