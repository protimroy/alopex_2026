"""Reference query accounting and low-rank SCV/DCP/HCV estimators."""
from dataclasses import dataclass
import numpy as np
from .perturbations import allocation, frame, frame_variance


@dataclass(frozen=True)
class Factors:
    a: np.ndarray
    b: np.ndarray

    def __post_init__(self):
        if self.a.ndim != 2 or self.b.ndim != 2 or self.a.shape[1] != self.b.shape[1]:
            raise ValueError('incompatible factors')

    def dense(self):
        return self.a@self.b.T

    def inner(self, other):
        return np.sum((self.a.T@other.a)*(self.b.T@other.b))

    def scaled(self, c):
        return Factors(c*self.a, self.b)

    def project(self, u, v):
        return Factors(u@(u.T@self.a), v@(v.T@self.b))


def join(*xs):
    if not xs:
        raise ValueError('empty factor list')
    return Factors(np.concatenate([x.a for x in xs],axis=1), np.concatenate([x.b for x in xs],axis=1))


def rank1(a,b):
    return Factors(a[:,None],b[:,None])


def gaussian(m,n,rng):
    return rank1(rng.normal(size=m),rng.normal(size=n))


class QueryBudget:
    """Counts attempted objective calls; reject an unaffordable pair before either call."""
    def __init__(self, objective, budget):
        if not isinstance(budget,int) or budget < 0:
            raise ValueError('invalid budget')
        self._objective, self.budget, self.used = objective, budget, 0

    def slope(self,w,z,sigma):
        if not np.isfinite(sigma) or sigma <= 0:
            raise ValueError('invalid radius')
        if self.used+2 > self.budget:
            raise RuntimeError('objective query budget exceeded')
        dz=sigma*z.dense()
        self.used+=1; plus=self._objective(w+dz)
        self.used+=1; minus=self._objective(w-dz)
        return (plus-minus)/(2*sigma)


def stream(seed, domain, step, arm=0):
    """Explicit independent streams; trajectory and batch use arm=0."""
    return np.random.default_rng(np.random.SeedSequence([seed,domain,step,arm]))


def estimate(w, u, v, budget, guided, sigma, query, rng, method='dcp', orthogonal=True, alpha=None, prior=None):
    """Return factors; budget is directions, query.budget is objective calls.

    No access to true gradient. Default SCV alpha assumes noiseless slopes;
    caller may provide a pre-probe calibrated alpha. Guided frames are tiled.
    Dense perturbation materialization is reference-objective only.
    """
    m,n=w.shape; k=u.shape[1]
    if u.shape!=(m,k) or v.shape!=(n,k) or not np.allclose(u.T@u,np.eye(k),atol=1e-10) or not np.allclose(v.T@v,np.eye(k),atol=1e-10):
        raise ValueError('invalid bases')
    if method not in ('dcp','scv','hcv'):
        raise ValueError('unknown method')
    kg,ke=allocation(m,n,k,budget,guided)
    if query.budget-query.used < 2*budget:
        raise RuntimeError('step budget insufficient')
    if method=='hcv' and (kg or prior is None):
        raise ValueError('HCV needs prior and full-space probes')
    if kg==0:
        xs=[]
        for _ in range(ke):
            z=gaussian(m,n,rng); s=query.slope(w,z,sigma)
            if method=='hcv': s-=prior.inner(z)
            xs.append(z.scaled(s/ke))
        out=join(*xs)
        return join(prior,out) if method=='hcv' else out
    sg=sigma*np.sqrt(m*n)/k
    zg=(rank1(a,b) for a,b in frame(u,v,kg,rng)) if orthogonal else (rank1(u@rng.normal(size=k),v@rng.normal(size=k)) for _ in range(kg))
    h=join(*(z.scaled(query.slope(w,z,sg)/kg) for z in zg))
    if ke==0: return h
    if alpha is None:
        vg=frame_variance(k,kg) if orthogonal else ((k+2)**2-1)/kg
        alpha=1/(1+vg)
    if not 0<=alpha<=1: raise ValueError('alpha outside [0,1]')
    sq=sigma*np.sqrt(m*n/(m*n-k*k)); xs=[h]
    for _ in range(ke):
        z=gaussian(m,n,rng); q=join(z,z.project(u,v).scaled(-1))
        s=query.slope(w,q,sq) if method=='dcp' else query.slope(w,z,sigma)-alpha*h.inner(z)
        xs.append(q.scaled(s/ke))
    return join(*xs)
