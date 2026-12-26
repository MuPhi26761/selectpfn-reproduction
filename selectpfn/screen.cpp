// O(p n log n) squared distance correlation for univariate columns and response.
// Compute row sums on sorted inputs, and the cross term with a Fenwick tree.
#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>

struct Totals {
    double c=0., x=0., y=0., xy=0.;
    void add(double a,double b) {
        c+=1.; x+=a; y+=b; xy+=a*b;
    }
    void add(Totals const& a) {
        c+=a.c; x+=a.x; y+=a.y; xy+=a.xy;
    }
    double signed_sum(double a,double b) const {return a*b*c-a*y-b*x+xy;}
};

using Order=std::vector<int>;
using Vec=std::vector<double>;

static void distances(const double* v,int n,Order& order,Vec& sums,double& total,double& norm) {
    std::iota(order.begin(),order.end(),0);
    std::sort(order.begin(),order.end(),[v](int i,int j){return v[i]<v[j];});
    double z=0.,z2=0.,prefix=0.,ss=0.;
    for(int j=0;j<n;j++){z+=v[j]; z2+=v[j]*v[j];}
    total=0.;
    for(int i=0;i<n;++i){
        int j=order[i];
        double d=(2*i-n)*v[j]+z-2*prefix;
        sums[j]=d; total+=d; ss+=d*d;
        prefix+=v[j];
    }
    norm=std::max(0.,2*(n*z2-z*z)-2*ss/n+(total/n)*(total/n));
}

extern "C" int screen(int n,int p,const double* x,const double* y,double* out) {
    if(n<2 || p<1) return -1;
    Order ix(n),iy(n),r(n);
    Vec a(n),b(n);
    std::vector<Totals> tree(n+1);
    double sy,yn;
    distances(y,n,iy,b,sy,yn);
    for(int i=0;i<n;++i) r[iy[i]]=i+1;
    for(int j=0;j<p;++j) {
        const double* z=x+static_cast<long>(n)*j;
        double sx,xn;
        distances(z,n,ix,a,sx,xn);
        if(yn==0. || xn==0.) {out[j]=0.; continue;}
        std::fill(tree.begin(),tree.end(),Totals{});
        Totals all;
        double cross=0.,rows=0.;
        for(int i:ix) {
            Totals low;
            for(int k=r[i]; k>0; k-=k&-k) low.add(tree[k]);
            cross+=2*low.signed_sum(z[i],y[i])-all.signed_sum(z[i],y[i]);
            rows+=a[i]*b[i];
            all.add(z[i],y[i]);
            for(int k=r[i]; k<=n; k+=k&-k) tree[k].add(z[i],y[i]);
        }
        double numerator=2*cross-2*rows/n+(sx/n)*(sy/n);
        out[j]=std::clamp(numerator/std::sqrt(xn*yn),0.,1.);
    }
    return 0;
}
