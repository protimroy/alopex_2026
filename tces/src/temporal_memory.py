"""Matrix-free cross-half moment actions; no dense m-by-m/n-by-n covariance."""
import numpy as np
from .estimators import Factors, join


def cross_action(x,y,q,side):
    # Gx Gy.T Q = Ax [Bx.T (By (Ay.T Q))]; avoid rank-by-rank Gram.
    if side=='right':
        x,y=Factors(x.b,x.a),Factors(y.b,y.a)
    elif side!='left':
        raise ValueError('invalid side')
    return x.a@(x.b.T@(y.b@(y.a.T@q)))


def smooth(xs, weights):
    if len(xs)!=len(weights) or not len(xs):
        raise ValueError('invalid filter')
    return join(*(x.scaled(w) for x,w in zip(xs,weights)))


def lag_action(a,b,lag,q,side='left',mode='ma',weights=None):
    """MA targets matched-lag products; SM targets products of filtered means.

    Both halves must be independently probed conditional on a common trajectory.
    Filter weights apply to aligned windows; signed weights allow demodulation.
    SM overlapping windows retain shared-batch noise contractions, even at lag>0.
    Disjoint windows or independent batches are required for noise-free population targets.
    """
    if len(a)!=len(b) or not 0<=lag<len(a):
        raise ValueError('invalid history or lag')
    n=len(a)-lag
    ac,bc,ap,bp=a[lag:],b[lag:],a[:n],b[:n]
    w=np.ones(n)/n if weights is None else np.asarray(weights,dtype=float)
    if w.shape!=(n,) or not np.isfinite(w).all(): raise ValueError('invalid weights')
    def sym(x,y): return cross_action(x,y,q,side)+cross_action(y,x,q,side)
    if mode=='ma':
        return sum((wi*(sym(x,y)+sym(z,t))/4 for wi,x,y,z,t in zip(w,ac,bp,bc,ap)),np.zeros_like(q))
    if mode=='sm':
        return (sym(smooth(ac,w),smooth(bp,w))+sym(smooth(bc,w),smooth(ap,w)))/4
    raise ValueError('invalid operator mode')
