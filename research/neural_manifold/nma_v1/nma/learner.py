"""Frozen MECH37 nominal Neural Manifold ALOPEX, NumPy CPU reference.
No exact hidden gradients or autodiff. Recursive learned feedback is NOT Noise-compliant.
"""
from dataclasses import dataclass
import hashlib
import numpy as np
from scipy.special import expit
from scipy.linalg.lapack import sposv
EPS=1e-12

def aug(x):return np.column_stack((x,np.ones(len(x),dtype=x.dtype)))
def softmax(o):
    a=np.exp(o-o.max(1,keepdims=True));return a/a.sum(1,keepdims=True)
def forward(x,W):
    h=[aug(x)];z=[]
    for w in W[:-1]:z.append(h[-1]@w);h.append(aug(np.tanh(z[-1])))
    return h,z,h[-1]@W[-1]
def error(o,y):
    e=softmax(o);e[np.arange(len(y)),y]-=1;return e
def init_weights(dims,seed):
    r=np.random.default_rng(seed)
    W=[(r.normal(size=(a+1,b))/np.sqrt(a)).astype('f') for a,b in zip(dims,dims[1:])]
    for w in W:w[-1]=0
    return W
def basis(h,z,o,y,ks,t):
    e=error(o,y);U=[]
    for l,k in enumerate(ks):
        if t and l<len(ks)-1:M=np.cov(z[l].T)
        else:
            a=h[l+1][:,:-1];a=a-a.mean(0);b=o-o.mean(0)
            ridge=1e-3*max(float(np.mean(a*a)),1e-6)
            F=np.linalg.solve(a.T@a/len(y)+ridge*np.eye(a.shape[1]),a.T@b/len(y))
            d=(e@F.T)*(1-h[l+1][:,:-1]**2);M=d.T@d
        U.append(np.linalg.eigh(M)[1][:,-k:].astype('f'))
    return U
def recursive_feedback(h,e,U,F):
    q=[None]*len(U);v=e
    for l in reversed(range(len(U))):
        v=(((v@F[l].T)@U[l].T)*(1-h[l+1][:,:-1]**2))@U[l];q[l]=v
    return q
@dataclass(frozen=True)
class Config:
    widths:tuple=(64,64,64,32)
    batch:int=64
    rank_fraction:float=.5
    refresh:int=200
    calibration:int=512
    gamma:float=.5
    ridge:float=1e-4
    hidden_scale:float=.002
    final_hidden_scale:float=.003
    head_lr:float=.15
    def __post_init__(self):
        if not self.widths or min(self.widths)<2 or not 0<self.rank_fraction<=1 or min(self.batch,self.refresh,self.calibration)<1 or not 0<self.gamma<=1 or self.ridge<=0:raise ValueError('Invalid configuration')

class ManifoldALOPEX:
    def __init__(self,input_dim,n_classes,seed,config=Config(),deterministic=False):
        self.cfg=config;self.W=init_weights([input_dim,*config.widths,n_classes],seed)
        self.ks=[max(1,int(n*config.rank_fraction)) for n in config.widths];self.depth=len(self.ks);self.classes=n_classes
        self.U=[np.eye(n,dtype='f') for n in config.widths];self.J=[np.eye(k+1,dtype='f') for k in self.ks]
        self.G=[a*.01 for a in self.J];self.C=[np.zeros((k+1,m),'f') for k,m in zip(self.ks,self.ks[1:]+[n_classes])]
        self.buffers=[np.empty((config.batch,k+1),'f') for k in self.ks]
        for a in self.buffers:a[:,-1]=1
        self.D=[None]*self.depth;self.rng=np.random.default_rng(seed+40000);self.t=0;self.fail=0;self.calibration_examples=0;self.deterministic=deterministic
    def step(self,x,y,scale0,calibration=None):
        c=self.cfg;W=self.W;ks=self.ks;h,z,o=forward(x,W);e=error(o,y)
        if len(x)!=c.batch:raise ValueError('Expected fixed batch size')
        if self.t%c.refresh==0:
            old=self.U
            if self.t:ch,cz,co,cy=h,z,o,y
            else:
                if calibration is None:raise ValueError('Initial training-only calibration required')
                cx,cy=calibration;ch,cz,co=forward(cx,W);self.calibration_examples+=len(cx)
            self.U=basis(ch,cz,co,cy,ks,self.t)
            if self.t:
                for l in range(self.depth):
                    A=np.eye(ks[l]+1,dtype='f');A[:-1,:-1]=old[l].T@self.U[l]
                    Q=old[l+1].T@self.U[l+1] if l<self.depth-1 else np.eye(self.classes,dtype='f')
                    self.G[l]=A.T@self.G[l]@A+.0001*self.J[l];self.C[l]=A.T@self.C[l]@Q
        F=[]
        for l in range(self.depth):
            a=self.buffers[l];np.matmul(h[l+1][:,:-1],self.U[l],out=a[:,:-1]);b=z[l+1]@self.U[l+1] if l<self.depth-1 else o
            self.G[l]*=1-c.gamma;self.G[l]+=(c.gamma/c.batch)*(a.T@a);self.C[l]*=1-c.gamma;self.C[l]+=(c.gamma/c.batch)*(a.T@b)
            M=self.G[l]+c.ridge*self.J[l];_,sol,info=sposv(M,self.C[l],lower=0)
            if info:self.fail+=1;sol=np.linalg.solve(M,self.C[l])
            F.append(sol[:-1])
        q=recursive_feedback(h,e,self.U,F);g=[h[l].T@q[l]/c.batch for l in range(self.depth)];head=h[-1].T@e/c.batch;moves=[]
        for l,a in enumerate(g):
            scale=(c.final_hidden_scale if l==self.depth-1 else c.hidden_scale)*scale0
            m=np.mean(abs(a));self.D[l]=m if self.D[l] is None else .5*m+.5*self.D[l]
            p=expit(a/(self.D[l]+EPS));amp=scale*abs(a)/(np.sqrt(np.mean(a**2))+EPS)
            if self.deterministic:
                mean=(amp*(1-2*p)).astype('f');move=(mean*(np.linalg.norm(amp)/(float(np.linalg.norm(mean))+EPS))).astype('f')
            else:move=(amp*np.where(self.rng.random(a.shape)>p,1.,-1.)).astype('f')
            moves.append(move@self.U[l].T)
        for l,move in enumerate(moves):W[l]+=move
        W[-1]-=c.head_lr*head;self.t+=1
    def predict(self,x):return forward(x,self.W)[2]
    def weight_hash(self):return hashlib.sha256(b''.join(w.tobytes() for w in self.W)).hexdigest()
