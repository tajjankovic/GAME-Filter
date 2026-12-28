"""Two scrambled Sobol searches and profiled five-dimensional L-BFGS-B."""
import math
from time import perf_counter as clock
import numpy as np
from scipy.stats import qmc
from . import native, portable, config

source_names=['drac','ddec','pmrac_source','pmdec_source','parallax']
def vector(r):
    n,e=float(r['piEN']),float(r['piEE'])
    return np.array([float(r['t0']),float(r['tE']),float(r['u0']),math.hypot(n,e),math.atan2(e,n)])
def geometry(v):
    t,te,u,p,phi=v
    return dict(t0=t,tE=te,u0=u,piEN=p*math.cos(phi),piEE=p*math.sin(phi))
class Fit:
    def __init__(self,i,arr,compact=False,*,cfg=None,backend="auto"):
        self.cfg = config.default() if cfg is None else config.validate(cfg)
        self.backend = native.resolve(backend)
        self.b = self.cfg['bounds']
        self.search = self.cfg['search']
        self.i=i
        self.tr,self.t,self.c,self.s,self.y,self.err,self.al,self.ac,self.X=arr
        self.n=len(self.t)
        self.first=float(np.min(self.t))
        self.span=float(np.ptp(self.t))
        padding = self.b['t0_padding_years']*365.25
        self.lo=self.first-padding
        self.hi=float(np.max(self.t))+padding
        self.Q,self.R=np.linalg.qr(self.X,mode='reduced')
        if np.linalg.matrix_rank(self.R)!=5:
            raise ValueError("Singular source model")
        self.null=self.y-self.Q@(self.Q.T@self.y)
        self.chi=float(self.null@self.null)
        self.data=np.ascontiguousarray(np.column_stack([self.t,self.c,self.s,self.al,self.ac,1/self.err,self.null,self.Q]),dtype='d')
        if (self.n<=11 or self.data.shape!=(self.n,12) or not np.isfinite(self.data).all()
            or np.any(self.err<=0) or self.tr.dtype.kind not in 'iu' or self.tr.shape!=(self.n,)):
            raise ValueError("Expected finite CCDs with positive errors and integer transit IDs")
        self.packed=self.data
        if compact:
            # Mock only. All nine weighted design rows are equal, so projecting
            # onto (1,...,1)/3 leaves only a constant residual in the other axes.
            d=self.data.reshape(-1,9,12)
            if not np.all(d[:,:,:6]==d[:,:1,:6]) or not np.all(self.tr.reshape(-1,9)==self.tr[::9,None]):
                raise ValueError("Nine identical weighted CCD designs required")
            z=d[:,0].copy()
            z[:,5]*=3
            z[:,6:]=d[:,:,6:].sum(axis=1)/3
            self.packed=np.ascontiguousarray(z)

    def template(self,v):
        t,te,u,p,phi=v
        a=self.c*np.cos(phi)+self.s*np.sin(phi)
        b=self.s*np.cos(phi)-self.c*np.sin(phi)
        tau=(self.t-t)/te+p*(a*self.al+b*self.ac)
        beta=u+p*(b*self.al-a*self.ac)
        return (-a*tau-b*beta)/(tau*tau+beta*beta+2)/self.err
    def score(self, v, cap=np.inf, grad=False):
        v=np.require(v,dtype='d',requirements=['A','C']).reshape(-1,5)
        o=np.empty((len(v),7))
        lib = native._load()[0] if self.backend == 'native' else portable.kernel()
        if lib is None:
            if np.isfinite(cap):
                raise ValueError("This solver only supports uncapped thetaE")
            return portable.numpy_score(self.packed,v,grad)
        lib.compute(len(self.packed),len(v),self.packed,v,cap,int(grad),o)
        return o

    def residual(self,r):
        return self.y-self.X@np.array([float(r[k]) for k in source_names])-float(r['thetaE'])*self.template(vector(r))
    def report(self,v,cap=np.inf,objective=None):
        lens=self.template(v)
        q=lens-self.Q@(self.Q.T@lens)
        norm = q@q
        th=np.clip((self.null@q)/norm,0,cap*v[1]/365.25) if norm > 0 else 0.
        coeff=np.linalg.solve(self.R,self.Q.T@(self.y-th*lens))
        res=self.y-self.X@coeff-th*lens
        chi=res@res
        if objective is None:
            objective=self.score(v,cap)[0,0]
        if abs(chi-self.chi-objective)>max(2e-5,1e-8*self.chi):raise ValueError((self.i,chi,self.chi,objective))
        return dict(source_id=self.i,n_ccd=self.n,**geometry(v),thetaE=th,**dict(zip(source_names,coeff)),chi2=chi,
                    chi2_5p=self.chi,MUWE=np.sqrt(chi/(self.n-11)),delta_BIC=self.chi-chi-6*np.log(self.n),
                    mu_rel=365.25*th/v[1],product=th*v[1])
    def trials(self,floor,seed):
        # Scrambled space-filling points. No reference lens fits enter the search.
        s = self.search
        n = s['trials_per_search']
        engine = qmc.Sobol(7,scramble=True,seed=seed)
        if self.backend == 'native' and n == 16384:
            z = native.draw(engine)
        else:
            z = engine.random_base2(n.bit_length()-1)
        t0=self.lo+(self.hi-self.lo)*z[:,0]
        te=floor*(self.b['tE_days'][1]/floor)**z[:,1]
        # Retain all seven Sobol coordinates to preserve the scrambled design.
        u=np.where(z[:,3]<.5,-1.,1.) * s['abs_u0_start']
        phi=z[:,4]*(2*np.pi)
        p0 = s['min_parallax_start']
        p=p0*(self.b['max_abs_pi_component']/p0)**z[:,5]/np.maximum(abs(np.cos(phi)),abs(np.sin(phi)))
        # Half of trials cover the full range. One quarter concentrates on observed
        # visits, one quarter on the mission span at intermediate duration and small parallax.
        j=slice(n//2,3*n//4)
        t0[j]=np.clip(self.t[(z[j,0]*self.n).astype(int)]+te[j]*(z[j,6]*(2*s['t0_visit_radius_tE'])-s['t0_visit_radius_tE']),self.lo,self.hi)
        j=slice(3*n//4,None)
        lo,hi = s['focused_tE_days']
        te[j]=lo*((hi/lo)**z[j,1])
        t0[j]=self.first+self.span*z[j,0]
        lo,hi = s['focused_pi_magnitude']
        p[j]=lo*(hi/lo)**z[j,5]
        return np.ascontiguousarray(np.column_stack([t0,te,u,p,phi]))
    def select(self,trials,score):
        edges = self.search['duration_breaks_days']
        tfrac, loggap, cosine = self.search['separation']
        if not np.isfinite(score).all():
            raise ValueError("Invalid trial scores")
        selected = None
        if (self.backend == 'native' and edges == [10,60,300] and
                (tfrac,loggap,cosine) == (.4,.65,.3)):
            selected=native.choose(trials,score)
        if selected is not None:
            return selected
        # Two strongest well-separated candidates in each duration band for each sign.
        sel=[]
        for sign in (-1,1):
            for lo,hi in zip([0.,*edges],[*edges,np.inf]):
                subset=np.where((trials[:,2]*sign>0)&(trials[:,1]>=lo)&(trials[:,1]<hi))[0]
                if not len(subset):
                    raise ValueError("Empty duration band, increase the grid or change the breaks")
                order=subset[np.argsort(score[subset])]
                j=order[0];sel.append(j)
                v=trials[j]
                for k in order[1:]:
                    x=trials[k]
                    if abs(x[0]-v[0])>tfrac*min(x[1],v[1]) or abs(math.log(x[1]/v[1]))>loggap or math.cos(x[4]-v[4])<cosine:
                        sel.append(k);break
        return sel


    def run(self, *, diagnostics=True, vectorized=True):
        """Return the minimum-chi-square fit, optional attempts, and phase times.

        All geometry times in days. Seeds depend on the exact identifier.
        The diagnostic mode evaluates every final model on the full CCD data.
        """
        stages=np.zeros(5)
        indices=[]
        starts=[]
        for offset in self.search['seed_offsets']:
            a=clock()
            v=self.trials(self.b['tE_days'][0],int(self.i)+offset)
            b=clock()
            costs=native.screen(self.packed,v) if vectorized and self.backend == 'native' else self.score(v)[:,0]
            c=clock()
            pick=self.select(v,costs)
            if len(pick)!=16:
                raise RuntimeError("Insufficient independent trial geometries")
            indices.extend(pick)
            starts.append(v[pick])
            d=clock()
            stages[:3]+=np.diff([a,b,c,d])
        starts=np.concatenate(starts)
        a=clock()
        if self.backend == 'native':
            opt=native.refine(self.packed,starts,self.lo,self.hi,self.cfg)
        else:
            opt=portable.refine(self,starts)
        stages[3]=clock()-a
        a=clock()
        # Rank with the full CCD likelihood, including near ties.
        reports=[self.report(x[:5],objective=x[8]) for x in opt]
        j=min(range(len(reports)),key=lambda k:reports[k]['chi2'])
        ans=dict(reports[j],iterations=int(opt[j,5]),success=bool(opt[j,7]),best_attempt=j)
        stages[4]=clock()-a
        return ans,(indices,starts,opt,reports) if diagnostics else None,stages
