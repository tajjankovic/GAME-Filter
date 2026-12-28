// Profile the five source terms using their weighted QR basis, then theta_E.
// Input trial: t0 in JD-2450000, tE in days, signed u0, piE amplitude, azimuth E of N.
// Output derivatives w.r.t. t0, ln tE, ln|u0|, ln piE, phi (independent amplitude).
#include <cmath>
#include <algorithm>
#include <vector>
extern "C" void compute(int n, int m, const double* data, const double* v, double cap, int grad, double* output){
    // Reuse scratch space across the ~2,000 evaluations of a typical fit.
    static thread_local std::vector<double> lens;
    lens.resize(n);
    for(int k=0;k<m;++k,v+=5,output+=7){
        const double t0=v[0], te=v[1], u=v[2], p=v[3], cs=cos(v[4]), sn=sin(v[4]);
        double dot=0, ss=0, c0=0,c1=0,c2=0,c3=0,c4=0;
        for(int i=0;i<n;++i){
            const double* d=data+12*i;
            const double a=d[1]*cs+d[2]*sn,b=d[2]*cs-d[1]*sn;
            const double tau=(d[0]-t0)/te+p*(a*d[3]+b*d[4]), be=u+p*(b*d[3]-a*d[4]);
            double w=(-a*tau-b*be)*d[5]/(tau*tau+be*be+2);
            lens[i]=w;
            dot+=w*d[6];ss+=w*w;
            c0+=w*d[7]; c1+=w*d[8]; c2+=w*d[9]; c3+=w*d[10]; c4+=w*d[11];
        }
        double norm=ss-(c0*c0+c1*c1+c2*c2+c3*c3+c4*c4);
        if(grad || norm<1e-3*ss){
            norm=0; dot=0;
            for(int i=0;i<n;++i){
                const double* d=data+12*i;
                double z=lens[i]-c0*d[7]-c1*d[8]-c2*d[9]-c3*d[10]-c4*d[11];
                norm+=z*z; dot+=z*d[6];
            }
        }
        const double hi=cap*te/365.25;
        double th=norm>0?std::clamp(dot/norm,0.,hi):0.;
        output[0]=th*(th*norm-2*dot);output[1]=th;
        if(!grad)continue;
        double g0=0,g1=0,g2=0,g3=0,g4=0;
        for(int i=0;i<n;++i){
            const double* d=data+12*i;
            const double a=d[1]*cs+d[2]*sn,b=d[2]*cs-d[1]*sn;
            const double x=(d[0]-t0)/te, y=p*(a*d[3]+b*d[4]), z=p*(b*d[3]-a*d[4]);
            const double tau=x+y, be=u+z;
            const double res=d[6]-th*(lens[i]-c0*d[7]-c1*d[8]-c2*d[9]-c3*d[10]-c4*d[11]);
            const double mlt=2*th*res/(tau*tau+be*be+2);
            const double gt=mlt*(a*d[5]+2*tau*lens[i]),gb=mlt*(b*d[5]+2*be*lens[i]);
            g0-=gt/te; g1-=x*gt; g2+=u*gb; g3+=y*gt+z*gb;
            g4+=z*gt-y*gb+mlt*d[5]*(b*tau-a*be);
        }
        if(th==hi) g1+=2*th*(th*norm-dot);
        output[2]=g0;output[3]=g1;output[4]=g2;output[5]=g3;output[6]=g4;
    }
}
