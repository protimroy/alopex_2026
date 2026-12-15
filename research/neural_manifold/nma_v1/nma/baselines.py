"""Benchmark controls only. Never imported by the candidate learner."""
import numpy as np
from scipy.special import expit
from .learner import init_weights,forward,error,softmax,EPS
class Baseline:
    def __init__(self,input_dim,n_classes,seed,config,arm):
        self.W=init_weights([input_dim,*config.widths,n_classes],seed);self.cfg=config;self.arm=arm;self.t=0;self.fail=0;self.calibration_examples=0
        self.m=[np.zeros_like(w) for w in self.W];self.v=[np.zeros_like(w) for w in self.W];self.rng=np.random.default_rng(seed+40000);self.signal=None;self.D=None;self.signs=None;self.extra_forwards=0
    def step(self,x,y,scale0,calibration=None):
        h,z,o=forward(x,self.W);B=len(x)
        if self.arm=='scalar_bia':
            before=float(-np.log(softmax(o)[np.arange(B),y]+EPS).mean());signs=[]
            for l,w in enumerate(self.W):
                p=.5 if self.signal is None else expit(self.signs[l]*self.signal);s=np.where(self.rng.random(w.shape)>p,1.,-1.).astype('f');signs.append(s);w+=s*((.003 if l>=len(self.W)-2 else .002)*scale0)
            after=self.predict(x);de=float(-np.log(softmax(after)[np.arange(B),y]+EPS).mean())-before;self.D=abs(de) if self.D is None else .5*self.D+.5*abs(de);self.signal=de/(self.D+EPS);self.signs=signs;self.extra_forwards+=1
        else:
            e=error(o,y);v=e;d=[None]*(len(self.W)-1)
            for l in reversed(range(len(d))):v=(v@self.W[l+1][:-1].T)*(1-h[l+1][:,:-1]**2);d[l]=v
            g=[a.T@b/B for a,b in zip(h,d+[e])]
            for l,a in enumerate(g):
                if self.arm=='bp_sgd':self.W[l]-=.15*a
                elif self.arm=='adamw':
                    self.m[l]=.9*self.m[l]+.1*a;self.v[l]=.999*self.v[l]+.001*a*a;self.W[l]*=(1-.001*.01);self.W[l]-=.001*(self.m[l]/(1-.9**(self.t+1)))/(np.sqrt(self.v[l]/(1-.999**(self.t+1)))+1e-8)
                else:raise ValueError(self.arm)
        self.t+=1
    def predict(self,x):return forward(x,self.W)[2]
