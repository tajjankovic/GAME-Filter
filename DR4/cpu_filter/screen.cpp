// Four independent trial geometries per vector. Never reduce across CCDs.
#include <immintrin.h>
#include <cmath>
#include <limits>
#include <algorithm>
extern "C" void compute(int,int,const double*,const double*,double,int,double*);

using V = __m256d;
static inline V broadcast(double x){return _mm256_set1_pd(x);}
static inline V mad(V a,V b,V c){return _mm256_fmadd_pd(a,b,c);}
static inline V sub(V a,V b,V c){return _mm256_fmsub_pd(a,b,c);}
static inline V col(const double* v,int k){
    return _mm256_setr_pd(v[k],v[k+5],v[k+10],v[k+15]);
}

extern "C" void screen4(int n,int m,const double* d,const double* v,double* out) {
    double tmp[7];
    const double inf=std::numeric_limits<double>::infinity();
    int k=0;
    for(;k+4<=m;k+=4,v+=20) {
        V t=col(v,0),te=col(v,1),u=col(v,2),p=col(v,3);
        double cosines[4],sines[4];
        for(int j=0;j<4;++j){
            cosines[j]=std::cos(v[5*j+4]);
            sines[j]=std::sin(v[5*j+4]);
        }
        V cs=_mm256_loadu_pd(cosines),sn=_mm256_loadu_pd(sines);
        V dot={},ss={},c0={},c1={},c2={},c3={},c4={};
        for(int i=0;i<n;++i){
            const double *r=d+12*i;
            V a=mad(broadcast(r[1]),cs,broadcast(r[2])*sn);
            V b=sub(broadcast(r[2]),cs,broadcast(r[1])*sn);
            V tau=mad(p,mad(a,broadcast(r[3]),b*broadcast(r[4])),(broadcast(r[0])-t)/te);
            V be=mad(p,sub(b,broadcast(r[3]),a*broadcast(r[4])),u);
            V w=_mm256_fnmsub_pd(a,tau,b*be)*broadcast(r[5])/(mad(tau,tau,be*be)+broadcast(2.));
            dot=mad(w,broadcast(r[6]),dot);ss=mad(w,w,ss);
            c0=mad(w,broadcast(r[7]),c0);c1=mad(w,broadcast(r[8]),c1);
            c2=mad(w,broadcast(r[9]),c2);c3=mad(w,broadcast(r[10]),c3);
            c4=mad(w,broadcast(r[11]),c4);
        }
        V norm=ss-mad(c4,c4,mad(c3,c3,mad(c2,c2,mad(c1,c1,c0*c0))));
        double norm4[4],dot4[4],ss4[4];
        _mm256_storeu_pd(norm4,norm);_mm256_storeu_pd(dot4,dot);_mm256_storeu_pd(ss4,ss);
        for(int j=0;j<4;++j){
            if(norm4[j]<1.e-3*ss4[j]) {
                // In the near-collinear regime use the full residual projection.
                compute(n,1,d,v+5*j,inf,0,tmp);
                out[k+j]=tmp[0];
            } else {
                double h=norm4[j]>0 ? std::max(dot4[j]/norm4[j],0.) : 0.;
                out[k+j]=h*std::fma(-2.,dot4[j],h*norm4[j]);
            }
        }
    }
    for(;k<m;++k,v+=5){
        compute(n,1,d,v,inf,0,tmp);
        out[k]=tmp[0];
    }
}
