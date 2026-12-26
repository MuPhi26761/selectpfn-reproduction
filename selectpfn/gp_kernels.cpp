// Double-precision GP enumeration kernels. Independent of fitted models and targets.
// BLAS/LAPACK routines are provided by Accelerate or the system LAPACK and BLAS.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

extern "C" {
void dpotrf_(const char*, const int*, double*, const int*, int*);
void dtrsm_(const char*, const char*, const char*, const char*, const int*,
            const int*, const double*, const double*, const int*, double*, const int*);
}
using V = std::vector<double>;
constexpr double log2pi = 1.83787706640934548356;
constexpr double neginf = -std::numeric_limits<double>::infinity();
static inline double logadd(double a, double b) {
    if (a == neginf) return b;
    if (b == neginf) return a;
    return std::max(a,b)+std::log1p(std::exp(-std::abs(a-b)));
}
static inline double dot(int n,const double* a,const double* b){
    double t=0.;
    for(int i=0;i<n;++i)t+=a[i]*b[i];
    return t;
}

// k is (n+m) by n in row-major form. Only the upper triangle of k[:n] is used.
struct Work {
    int n,m;
    V a,b,mean,var;
    double det{},quad{};
    Work(int n,int m):n(n),m(m),a(n*n),b(n*(m+1)),mean(m),var(m){}
    bool factor(const double* k, const double* y, double noise, double diag) {
        for(int i=0;i<n;++i){
            std::copy(k+i*n+i,k+i*n+n,a.data()+i*n+i);
            a[i*n+i]+=noise;
        }
        int info=0;
        dpotrf_("L",&n,a.data(),&n,&info);
        if(info)return false;
        det=0.;
        for(int i=0;i<n;++i)det+=std::log(a[i*n+i]);
        std::copy(y,y+n,b.data());
        if(m)std::copy(k+n*n,k+(n+m)*n,b.data()+n);
        const int cols=m+1;
        const double one=1.;
        dtrsm_("L","L","N","N",&n,&cols,&one,a.data(),&n,b.data(),&n);
        quad=dot(n,b.data(),b.data());
        for(int j=0;j<m;++j){
            const auto v=b.data()+(j+1)*n;
            mean[j]=dot(n,b.data(),v);
            var[j]=std::max(1.e-14,diag+noise-dot(n,v,v));
        }
        return true;
    }
    double marginal(double vf)const{
        return -.5*(quad/vf+n*(log2pi+std::log(vf)))-det;
    }
    void add(double vf,const double* y,double* out)const{
        const double ld=marginal(vf);
        out[0]=logadd(out[0],ld);
        for(int j=0;j<m;++j){
            const double v=vf*var[j],e=y[n+j]-mean[j];
            out[1+j]=logadd(out[1+j],ld-.5*(log2pi+std::log(v)+e*e/v));
        }
    }
};

// For each subset output log sum likelihood and m joint log sums (D,y*_j).
// The two parameter pairs with noise/signal ratio 0.1 share a factorization.
// Only the 27 hyperparameter choices are summed here; the mask prior is in Python.
extern "C" int subset_grid(int n,int m,int p,const double* x,const double* y,double* out){
    if(n<=0||m<0||p<1||p>16)return -1;
    const int size=n*(n+m);
    V dist(size,0.),diff(size*p,0.),k(size,0.);
    for(int a=0;a<p;++a)for(int i=0;i<n+m;++i)for(int j=(i<n?i:0);j<n;++j){
        double v=x[i*p+a]-x[j*p+a];
        diff[a*size+i*n+j]=v*v;
    }
    Work work(n,m);
    const double ratio[]={.1,.4,1.,.05,.2,.5,.025,.25};
    const double signal[]={.5,.5,.5,1.,1.,1.,2.,2.};
    for(int t=0;t<(1<<p);++t){
        int mask=t^(t>>1);
        if(t){
            const int a=__builtin_ctz(t);
            const double sign=(mask&(1<<a))?1.:-1.;
            const double *d=diff.data()+a*size;
            for(int j=0;j<size;++j)dist[j]+=sign*d[j];
        }
        double* r=out+mask*(m+1);
        std::fill(r,r+m+1,neginf);
        for(int i=0;i<n+m;++i)for(int j=(i<n?i:0);j<n;++j)
            k[i*n+j]=std::exp(-.125*std::max(0.,dist[i*n+j]));
        for(int scale=0;scale<3;++scale){
            if(scale>0)for(double &v:k){v*=v;v*=v;}
            for(int idx=0;idx<8;++idx){
                if(!work.factor(k.data(),y,ratio[idx],1.))return mask+1;
                work.add(signal[idx],y,r);
                if(idx==0)work.add(2.,y,r);
            }
        }
    }
    return 0;
}

// Exact additive GP and additive-plus-one-product GP structures, with fixed variance.
extern "C" int toy_grid(int n,const double* x,const double* y,double noise,
                        int count,const int* specs,double main_var,double pair_var,double* out){
    if(n<=0||count<=0||noise<=0)return -1;
    const int size=n*n;
    V uni(size*6,0.),sum(size,0.),k(size,0.);
    Work work(n,0);
    for(int a=0;a<6;++a)for(int i=0;i<n;++i)for(int j=i;j<n;++j){
        const double v=x[6*i+a]-x[6*j+a];
        uni[a*size+i*n+j]=std::exp(-.5*v*v);
    }
    int prev=-1;
    for(int s=0;s<count;++s){
        int mask=specs[3*s],a=specs[3*s+1],b=specs[3*s+2];
        if(mask!=prev){
            std::fill(sum.begin(),sum.end(),0.);
            for(int i=0;i<6;++i)if(mask&(1<<i)){
                for(int j=0;j<size;++j)sum[j]+=main_var*uni[i*size+j];
            }
            prev=mask;
        }
        if(a>=0){
            for(int j=0;j<size;++j)k[j]=sum[j]+pair_var*uni[a*size+j]*uni[b*size+j];
        }
        if(!work.factor(a>=0?k.data():sum.data(),y,noise,0.))return s+1;
        out[s]=work.marginal(1.);
    }
    return 0;
}
