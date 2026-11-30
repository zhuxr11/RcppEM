#ifndef RCPPEM_LOCATION_SCALE_H
#define RCPPEM_LOCATION_SCALE_H
#include "numerical_families.h"

namespace RcppEM {
template<class Scalar = double>
class MviStudentT : public IndependentMatrix<Scalar> {
    arma::vec df_;
    double min_scale_;
public:
    explicit MviStudentT(arma::vec df = arma::vec{4.0}, double min_scale = 1e-8)
        : df_(std::move(df)), min_scale_(detail::positive_bound(min_scale,"min_scale")) {
        detail::fixed_positive(df_,"df");
        require(df_.n_elem>0,"Student t degrees of freedom must be supplied and fixed.");
    }
    virtual const arma::vec& fixed_df() const {return df_;}
    virtual double min_scale() const {return min_scale_;}
    virtual std::string name() const override {return "MviStudentT";}
    virtual bool supported(double) const override {return true;}
    virtual std::vector<std::string> parameter_names() const override {return {"location","scale"};}
    virtual void validate_data(const Data<arma::Mat<Scalar>>& d) const override {
        IndependentMatrix<Scalar>::validate_data(d);
        detail::feature_shape(df_,d.x.n_cols,"df");
    }
    virtual Parameters initial_parameters(const Data<arma::Mat<Scalar>>& d) const override {
        return {{"location",detail::column(d.x.n_cols,0)},{"scale",detail::column(d.x.n_cols,std::max(1.0,min_scale_))}};
    }
    virtual void validate_feature(const Parameters& p,arma::uword j) const override {
        require(matrix_parameter(p,"scale")[j]>=min_scale_,"Student t scale violates min_scale.");
    }
    virtual double scalar_log_density(double x,const Parameters& p,arma::uword j) const override {
        double scale=matrix_parameter(p,"scale")[j];
        return R::dt((x-matrix_parameter(p,"location")[j])/scale,detail::feature_value(df_,j),true)-std::log(scale);
    }
    virtual void update_feature(const Data<arma::Mat<Scalar>>& d,const arma::vec& q,
                                arma::uword j,Parameters& p) const override {
        update_free_feature(d, q, j, p, {});
    }
    virtual void update_free_feature(const Data<arma::Mat<Scalar>>& d,const arma::vec& q,
            arma::uword j,Parameters& p,const Parameters& held) const override {
        const double df=detail::feature_value(df_,j);
        const double old_mu=matrix_parameter(p,"location")[j], old_s=matrix_parameter(p,"scale")[j];
        arma::vec qu=q;
        for(arma::uword i=0;i<q.n_elem;++i) if(q[i]>0) {
            const long double z=(static_cast<long double>(d.x(i,j))-old_mu)/old_s;
            qu[i]=q[i]*static_cast<double>((df+1)/(df+z*z));
        }
        require(arma::accu(qu)>0,"Student t latent weights underflowed; rescale the data.");
        const double mu=held.count("location") ? old_mu : detail::weighted_mean(d.x,j,qu);
        long double variance=0;
        for(arma::uword i=0;i<q.n_elem;++i) if(qu[i]>0) {
            const long double delta=static_cast<long double>(d.x(i,j))-mu;
            variance+=qu[i]*delta*delta;
        }
        std::get<arma::mat>(p["location"])[j]=mu;
        if (!held.count("scale")) std::get<arma::mat>(p["scale"])[j]=std::max(min_scale_,std::sqrt(static_cast<double>(variance/arma::accu(q))));
    }
};
template<class Scalar=double>
class MviCauchy : public MviStudentT<Scalar> {
public:
    explicit MviCauchy(double min_scale=1e-8):MviStudentT<Scalar>(arma::vec{1.0},min_scale){}
    virtual std::string name() const override {return "MviCauchy";}
    virtual double scalar_log_density(double x,const Parameters& p,arma::uword j) const override {
        return R::dcauchy(x,matrix_parameter(p,"location")[j],matrix_parameter(p,"scale")[j],true);
    }
};

template<class Scalar=double>
class MviLogistic : public IndependentMatrix<Scalar> {
    double min_scale_;
public:
    explicit MviLogistic(double min_scale=1e-8):min_scale_(detail::positive_bound(min_scale,"min_scale")){}
    virtual double min_scale() const {return min_scale_;}
    virtual std::string name() const override {return "MviLogistic";}
    virtual bool supported(double) const override {return true;}
    virtual std::vector<std::string> parameter_names() const override {return {"location","scale"};}
    virtual Parameters initial_parameters(const Data<arma::Mat<Scalar>>& d) const override {
        return {{"location",detail::column(d.x.n_cols,0)},{"scale",detail::column(d.x.n_cols,std::max(1.0,min_scale_))}};
    }
    virtual void validate_feature(const Parameters& p,arma::uword j) const override {
        require(matrix_parameter(p,"scale")[j]>=min_scale_,"Logistic scale violates min_scale.");
    }
    virtual double scalar_log_density(double x,const Parameters& p,arma::uword j) const override {
        return R::dlogis(x,matrix_parameter(p,"location")[j],matrix_parameter(p,"scale")[j],true);
    }
    virtual void update_feature(const Data<arma::Mat<Scalar>>& d,const arma::vec& q,
                                arma::uword j,Parameters& p) const override {
        update_free_feature(d, q, j, p, {});
    }
    virtual void update_free_feature(const Data<arma::Mat<Scalar>>& d,const arma::vec& q,
            arma::uword j,Parameters& p,const Parameters& held) const override {
        double lo=std::numeric_limits<double>::infinity(),hi=-lo;
        for(arma::uword i=0;i<q.n_elem;++i) if(q[i]>0) {
            lo=std::min(lo,static_cast<double>(d.x(i,j)));
            hi=std::max(hi,static_cast<double>(d.x(i,j)));
        }
        const double old_scale=matrix_parameter(p,"scale")[j];
        const double mu=held.count("location") ? matrix_parameter(p,"location")[j] : lo==hi ? lo : detail::newton_maximize(
            matrix_parameter(p,"location")[j],lo,hi,[&](double location) {
                double value=0, gradient=0, curvature=0;
                const arma::vec w=detail::weights_normalized(q);
                for(arma::uword i=0;i<q.n_elem;++i) if(w[i]>0) {
                    const double x=static_cast<double>(d.x(i,j));
                    const double t=std::tanh((x-location)/old_scale/2);
                    value+=w[i]*R::dlogis(x,location,old_scale,true);
                    gradient+=w[i]*t/old_scale;
                    curvature-=w[i]*(1-t*t)/(2*old_scale*old_scale);
                }
                return arma::vec{value,gradient,curvature};
            });
        std::get<arma::mat>(p["location"])[j]=mu;
        if (held.count("scale")) return;
        const double upper=std::max(min_scale_,std::max(std::abs(lo-mu),std::abs(hi-mu)));
        const double log_scale=detail::newton_maximize(std::log(old_scale),
            std::log(min_scale_),std::log(upper),[&](double eta) {
                const double scale=std::exp(eta);
                double value=0, gradient=-1, curvature=0;
                const arma::vec w=detail::weights_normalized(q);
                for(arma::uword i=0;i<q.n_elem;++i) if(w[i]>0) {
                    const double x=static_cast<double>(d.x(i,j)),z=(x-mu)/scale,t=std::tanh(z/2);
                    value+=w[i]*R::dlogis(x,mu,scale,true);
                    gradient+=w[i]*z*t;
                    curvature-=w[i]*(z*t+z*z*(1-t*t)/2);
                }
                return arma::vec{value,gradient,curvature};
            });
        const double scale=std::max(min_scale_,std::exp(log_scale));

        std::get<arma::mat>(p["location"])[j]=mu;
        std::get<arma::mat>(p["scale"])[j]=std::max(min_scale_,scale);
    }
};
} // namespace RcppEM
#endif
