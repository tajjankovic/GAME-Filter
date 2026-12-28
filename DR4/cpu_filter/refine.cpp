// Reverse communication with SciPy 1.12's own f2py setulb entry point.
// Build this translation unit without FMA contraction to match Python transforms.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <cstddef>
extern "C" void compute(int,int,const double*,const double*,double,int,double*);
using setulb_fn = void (*)(int*,int*,double*,double*,double*,int*,double*,double*,
    double*,double*,double*,int*,char*,int*,char*,int*,int*,double*,int*,size_t,size_t);

static double factor(double angle) {
    return std::max(std::abs(std::sin(angle)),std::abs(std::cos(angle)));
}
static void unpack(const double *x,double center,double scale,double sign,double *v) {
    v[0]=center+x[0]*scale;
    v[1]=std::exp(x[1]);
    v[2]=sign*std::exp(x[2]);
    v[3]=std::exp(x[3])/factor(x[4]);
    v[4]=x[4];
}

// One call for all starts. Output per row: 5 geometry values, nit, neval,
// success, profiled objective, radius, norm of transformed chi-square gradient.
extern "C" int batch_refine_v2(setulb_fn step,int rows,const double* data,
        int count,const double* starts,double lo,double hi,const double* cfg,double* result) {
    if (!step || rows<1 || count<1) return -1;
    constexpr double inf=std::numeric_limits<double>::infinity();
    for (int j=0;j<count;++j) {
        const double* a=starts+5*j;
        double* out=result+11*j;
        double center=a[0],scale=std::clamp(a[1],2.,400.),sign=std::copysign(1.,a[2]);
        double x[]={0.,std::log(a[1]),std::log(std::abs(a[2])),
                    std::log(a[3]*factor(a[4])),a[4]};
        double l[]={(lo-center)/scale,std::log(cfg[0]),std::log(cfg[2]),cfg[4],0.};
        double u[]={(hi-center)/scale,std::log(cfg[1]),std::log(cfg[3]),std::log(cfg[5]),0.};
        int nbd[]={2,2,2,2,0};
        for(int i=0;i<4;i++) x[i]=std::clamp(x[i],l[i],u[i]);
        int n=5,m=10,iprint=-1,maxls=static_cast<int>(cfg[8]),nit=0,neval=0;
        double factr=cfg[9]/std::numeric_limits<double>::epsilon(),pgtol=cfg[10];
        double wa[1305]={},dsave[29]={},f=0.,g[5]={},last[5]={},value[7];
        int iwa[15]={},lsave[4]={},isave[44]={};
        char task[60],csave[60];
        std::memset(task,' ',60);std::memcpy(task,"START",5);
        std::memset(csave,' ',60);
        for (;;) {
            step(&n,&m,x,l,u,nbd,&f,g,&factr,&pgtol,wa,iwa,task,&iprint,csave,
                 lsave,isave,dsave,&maxls,60,60);
            if (!std::memcmp(task,"FG",2)) {
                if(neval && std::equal(x,x+5,last)) continue;
                std::copy(x,x+5,last);
                unpack(x,center,scale,sign,out);
                compute(rows,1,data,out,inf,1,value);
                f=value[0];
                const double c=std::cos(x[4]),s=std::sin(x[4]);
                g[0]=scale*value[2];g[1]=value[3];g[2]=value[4];g[3]=value[5];
                g[4]=value[6]+value[5]*(std::abs(c)>=std::abs(s)?s/c:-c/s);
                ++neval;
                if(!std::isfinite(f) || !std::all_of(g,g+5,[](double v){return std::isfinite(v);}))return j+1;
            } else if (!std::memcmp(task,"NEW_X",5)) {
                ++nit;
                if(nit>=cfg[6] || neval>cfg[7]) {
                    std::memset(task,' ',60);
                    std::memcpy(task,"STOP: LIMIT",11);
                }
            } else break;
        }
        unpack(x,center,scale,sign,out);
        compute(rows,1,data,out,inf,1,value);
        out[5]=nit;out[6]=neval;out[7]=!std::memcmp(task,"CONV",4);
        out[8]=value[0];out[9]=value[1];
        const double c=std::cos(x[4]),s=std::sin(x[4]);
        value[2]*=scale;
        value[6]+=value[5]*(std::abs(c)>=std::abs(s)?s/c:-c/s);
        double norm=0;
        for(int k=2;k<7;++k)norm+=value[k]*value[k];
        out[10]=std::sqrt(norm);
    }
    return 0;
}
