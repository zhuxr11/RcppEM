// [[Rcpp::depends(RcppEM, RcppArmadillo, extraDistr)]]
// [[Rcpp::plugins(cpp17)]]
#include <RcppEM.h>

// A downstream component with genuinely non-trivial cube-valued parameters.
class CubeLocation : public RcppEM::Component<arma::Cube<double>> {
public:
    virtual std::string name() const override { return "CubeLocation"; }
    virtual std::string measure() const override { return "Lebesgue"; }
    virtual void validate_data(const RcppEM::Data<arma::Cube<double>>&) const override {}
    virtual RcppEM::Parameters initial_parameters(const RcppEM::Data<arma::Cube<double>>& d) const override {
        return {{"offset", arma::Cube<double>(1, d.x.n_cols, d.x.n_slices, arma::fill::zeros)}, {"bias", 0.0}};
    }
    virtual void validate_parameters(const RcppEM::Data<arma::Cube<double>>&, const RcppEM::Parameters& p) const override {
        RcppEM::require(std::get<arma::Cube<double>>(p.at("offset")).is_finite(), "Invalid offset.");
    }
    virtual arma::Col<double> log_density(const RcppEM::Data<arma::Cube<double>>& d,
            const RcppEM::Parameters& p) const override {
        const auto& offset = std::get<arma::Cube<double>>(p.at("offset"));
        const double bias = std::get<double>(p.at("bias"));
        arma::Col<double> out(d.x.n_rows, arma::fill::zeros);
        for (arma::uword k=0; k<d.x.n_slices; ++k)
            for (arma::uword j=0; j<d.x.n_cols; ++j)
                for (arma::uword i=0; i<d.x.n_rows; ++i)
                    out[i] += R::dnorm(d.x(i,j,k), offset(0,j,k)+bias, 1, true);
        return out;
    }
    virtual void update_parameters(const RcppEM::Data<arma::Cube<double>>& d,
            const arma::Col<double>& q, RcppEM::Parameters& p) const override {
        update_free_parameters(d,q,p,{{"offset",p.at("offset")}});
    }
    virtual void update_free_parameters(const RcppEM::Data<arma::Cube<double>>& d,
            const arma::Col<double>& q, RcppEM::Parameters& p, const RcppEM::Parameters& held) const override {
        RcppEM::require(held.count("offset") && !held.count("bias"), "Fixture only implements free bias.");
        if (arma::accu(q)==0) return;
        const auto& offset=std::get<arma::Cube<double>>(p.at("offset"));
        double sum=0;
        for (arma::uword k=0;k<d.x.n_slices;++k)
            for (arma::uword j=0;j<d.x.n_cols;++j)
                for (arma::uword i=0;i<d.x.n_rows;++i) sum+=q[i]*(d.x(i,j,k)-offset(0,j,k));
        p["bias"]=sum/(arma::accu(q)*d.x.n_cols*d.x.n_slices);
    }
    virtual arma::Mat<double> clustering_data(const RcppEM::Data<arma::Cube<double>>& d) const override {
        return d.x.slice(0);
    }
};

class CubeNoPartial : public CubeLocation {
public:
    virtual void update_free_parameters(const RcppEM::Data<arma::Cube<double>>& d,
            const arma::Col<double>& q, RcppEM::Parameters& p, const RcppEM::Parameters& held) const override {
        RcppEM::Component<arma::Cube<double>>::update_free_parameters(d,q,p,held);
    }
};

class FixedEditHook : public RcppEM::Hooks<arma::Mat<double>> {
    int stage_;
    std::string key_;
    void edit(std::vector<RcppEM::Parameters>& p) const {
        std::get<arma::Mat<double>>(p[0].at(key_))[0] += 0.1;
    }
public:
    FixedEditHook(int stage, std::string key): stage_(stage), key_(std::move(key)) {}
    void after_clustering(arma::Col<double>&, std::vector<RcppEM::Parameters>& p,
        const RcppEM::Data<arma::Mat<double>>&, const arma::Col<double>&,
        const arma::Mat<double>&) const override { if (stage_==0) edit(p); }
    void before_m_step(arma::Col<double>&, std::vector<RcppEM::Parameters>& p,
        const RcppEM::Data<arma::Mat<double>>&, const arma::Col<double>&,
        const arma::Mat<double>&, std::size_t) const override { if (stage_==1) edit(p); }
    void after_m_step(arma::Col<double>&, std::vector<RcppEM::Parameters>& p,
        const RcppEM::Data<arma::Mat<double>>&, const arma::Col<double>&,
        const arma::Mat<double>&, std::size_t) const override { if (stage_==2) edit(p); }
};
// [[Rcpp::export]]
Rcpp::RObject fixed_edit_hook(int stage, std::string key="mean") {
    return RcppEM::hooks_handle(std::make_shared<FixedEditHook>(stage,key));
}
// [[Rcpp::export]]
Rcpp::RObject fixed_cube_component() {
    arma::Cube<double> offset(1,2,1,arma::fill::ones);
    return RcppEM::component_handle(std::make_shared<CubeLocation>());
}
// [[Rcpp::export]]
Rcpp::List test_fixed_native() {
    using IntArray=arma::Mat<std::int64_t>;
    RcppEM::Data<IntArray> counts{IntArray(3,2,arma::fill::ones),IntArray(1,1,arma::fill::value(4))};
    auto binomial=RcppEM::fixed(RcppEM::MviBinomial<>(),{{"probability",0.25}});
    auto integer_fit=RcppEM::fit_em(counts,RcppEM::Components<IntArray>{binomial});
    RcppEM::require(arma::all(arma::vectorise(RcppEM::matrix_parameter(integer_fit.parameters[0],"probability"))==0.25),"Integer fixed fit failed.");

    // Moving a view does not make Armadillo own its external buffer. The
    // decorator must detach even when both the view and map are moved into it.
    std::vector<double> mean_storage(2,2);
    RcppEM::Parameters mean_values{{"mean",0.0}};
    mean_values.at("mean").emplace<arma::Mat<double>>(mean_storage.data(),2,1,false,true);
    RcppEM::require(std::get<arma::Mat<double>>(mean_values.at("mean")).memptr()==mean_storage.data(),"Matrix fixture is not a borrowed view.");
    auto gaussian=RcppEM::fixed(std::make_shared<RcppEM::MviGaussian<>>(),std::move(mean_values));
    std::fill(mean_storage.begin(),mean_storage.end(),99);
    RcppEM::Data<arma::Mat<double>> data{arma::Mat<double>{{1,2},{3,4},{5,6}}, {}};
    auto gaussian_fit=RcppEM::fit_em(data,RcppEM::Components<arma::Mat<double>>{gaussian});
    RcppEM::require(arma::all(RcppEM::matrix_parameter(gaussian_fit.parameters[0],"mean").col(0)==2),"Matrix ownership failed.");
    const auto blind=gaussian->blind_initialize_parameters(data,arma::Col<double>(3,arma::fill::ones),0,1);
    gaussian->validate_parameters(data,blind);

    RcppEM::Data<arma::Cube<double>> cube{arma::Cube<double>(3,2,2,arma::fill::value(4)),{}};
    std::vector<double> offset_storage(4,1.5);
    RcppEM::Parameters offset_values{{"offset",0.0}};
    offset_values.at("offset").emplace<arma::Cube<double>>(offset_storage.data(),1,2,2,false,true);
    RcppEM::require(std::get<arma::Cube<double>>(offset_values.at("offset")).memptr()==offset_storage.data(),"Cube fixture is not a borrowed view.");
    auto component=RcppEM::fixed(std::make_shared<CubeLocation>(),std::move(offset_values));
    std::fill(offset_storage.begin(),offset_storage.end(),200);
    auto cube_fit=RcppEM::fit_em(cube,RcppEM::Components<arma::Cube<double>>{component});
    const auto& stored=std::get<arma::Cube<double>>(cube_fit.parameters[0].at("offset"));
    RcppEM::require(arma::accu(stored==1.5)==4 && std::get<double>(cube_fit.parameters[0].at("bias"))==2.5,"Cube ownership or conditional extension failed.");
    RcppEM::FitInput<arma::Cube<double>> request;
    request.data=cube;
    request.components={component};
    const auto batch=RcppEM::fit_em_vec(std::vector<RcppEM::FitInput<arma::Cube<double>>>{request,request});
    RcppEM::require(batch.size()==2 && std::get<double>(batch[1].parameters[0].at("bias"))==2.5,"Typed vectorized fixed fit failed.");

    auto all=RcppEM::fixed(CubeNoPartial(),{{"offset",1.0},{"bias",2.0}});
    const auto complete=RcppEM::fit_em(cube,RcppEM::Components<arma::Cube<double>>{all});
    all->validate_parameters(cube,all->blind_initialize_parameters(cube,arma::Col<double>(3,arma::fill::ones),0,1));
    bool rejected=false;
    try {
        auto partial=RcppEM::fixed(CubeNoPartial(),{{"offset",1.0}});
        RcppEM::fit_em(cube,RcppEM::Components<arma::Cube<double>>{partial});
    } catch(const std::invalid_argument& error) {
        rejected=std::string(error.what()).find("does not implement partial")!=std::string::npos;
    }
    RcppEM::require(rejected,"Unsupported partial update was not rejected.");
    return Rcpp::List::create(Rcpp::_["integer"]=true,Rcpp::_["matrix"]=true,
        Rcpp::_["cube"]=true,Rcpp::_["vectorized"]=true,Rcpp::_["extension"]=true);
}

// [[Rcpp::export]]
Rcpp::List extra_native_checks() {
    using namespace RcppEM;
    Data<arma::mat> d{arma::mat(arma::vec{.2,.5,1,3}), {}};
    arma::vec w{1,2,0,1};
    MviLaplace<double> laplace;
    Parameters p = laplace.initial_parameters(d);
    laplace.update_parameters(d,w,p);
    const Parameters saved = p;
    laplace.update_parameters(d,arma::vec(4,arma::fill::zeros),p);
    auto decorated = fixed(MviLaplace<double>(), Parameters{{"location",0.0}});
    const auto fitted = fit_em(d, Components<arma::mat>{decorated}, w);
    Data<arma::Mat<float>> typed{arma::conv_to<arma::Mat<float>>::from(d.x),{}};
    MviHalfNormal<float> half;
    Parameters hp = half.initial_parameters(typed);
    half.update_parameters(typed,w,hp);
    const Parameters blind1=laplace.blind_initialize_parameters(d,w,1,31);
    const Parameters blind2=laplace.blind_initialize_parameters(d,w,1,31);
    return Rcpp::List::create(
        Rcpp::_["median"]=matrix_parameter(p,"location"),
        Rcpp::_["scale"]=matrix_parameter(p,"scale"),
        Rcpp::_["fixed_scale"]=matrix_parameter(fitted.parameters[0],"scale"),
        Rcpp::_["typed_scale"]=matrix_parameter(hp,"scale"),
        Rcpp::_["empty_preserved"]=detail::same_parameter_values(saved,p),
        Rcpp::_["repeatable_blind"]=detail::same_parameter_values(blind1,blind2),
        Rcpp::_["conditional_ignores_old"]=!MviInverseGamma<double>().uses_previous_free_parameters(d,w,Parameters{{"shape",2.0}}));
}

// [[Rcpp::export]]
Rcpp::List bernoulli_native_checks() {
    using namespace RcppEM;
    using Counts = arma::Mat<std::int64_t>;
    Counts x(3, 1); x[0] = 0; x[1] = 1; x[2] = 1;
    Data<Counts> d{x, {}};
    const arma::vec q{1,2,3};
    MviBernoulli<> bernoulli(0.5);
    auto p = bernoulli.initial_parameters(d);
    bernoulli.validate_data(d);
    bernoulli.update_parameters(d,q,p);
    const auto held = fixed(MviBernoulli<>(), {{"probability",0.25}});
    const auto fit = fit_em(d, Components<Counts>{held}, q);
    bool missing_trials = false;
    try { MviBinomial<>().validate_data(d); }
    catch (const std::exception& e) {
        missing_trials = std::string(e.what()).find("require explicit trial counts N") != std::string::npos;
    }
    auto saved = p;
    MviBernoulli<>().update_parameters(d,arma::vec(3,arma::fill::zeros),p);
    const auto blind1 = bernoulli.blind_initialize_parameters(d,q,1,17);
    const auto blind2 = bernoulli.blind_initialize_parameters(d,q,1,17);
    return Rcpp::List::create(
        Rcpp::_["probability"] = matrix_parameter(p,"probability"),
        Rcpp::_["log_density"] = bernoulli.log_density(d,p),
        Rcpp::_["fixed_likelihood"] = fit.log_likelihood_history.back(),
        Rcpp::_["missing_trials_rejected"] = missing_trials,
        Rcpp::_["empty_preserved"] = detail::same_parameter_values(saved,p),
        Rcpp::_["repeatable_blind"] = detail::same_parameter_values(blind1,blind2));
}
