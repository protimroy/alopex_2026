import numpy as np
from scipy.signal import lfilter
from scipy.linalg import solve_discrete_lyapunov
from pathlib import Path
import csv
from numpy.polynomial.hermite import hermgauss
P=Path(__file__).parent
# Frozen mean and stationary Gaussian AR(1), scalar per coordinate.
# b_t uses strictly past rewards. r = sin(.4 + a^T x) + .1 ||x||^2.
a=np.full(3,.6); rho=np.array([0.,.9,.99]); beta=.9
expected=a*np.cos(.4)*np.exp(-a@a/2)
atten=(1-rho)/(1-beta*rho)
# independent seeded trajectories, initial stationary distribution, 2k warmup for baseline
rows=[]
for seed in range(50600,50616):
    rng=np.random.default_rng(seed); n=202000
    z=rng.normal(size=(n,3)); x=np.empty_like(z)
    for j,p in enumerate(rho):
        x[:,j]=lfilter([np.sqrt(1-p*p)],[1,-p],z[:,j],zi=[p*rng.normal()])[0]
    r=np.sin(.4+x@a)+.1*np.sum(x*x,axis=1)
    b=np.r_[0.,lfilter([1-beta],[1,-beta],r[:-1])]
    sl=slice(2000,None)
    raw=np.mean(x[sl]*r[sl,None],axis=0)
    centered=np.mean(x[sl]*(r[sl]-b[sl])[:,None],axis=0)
    for j in range(3): rows.append([seed,j,rho[j],raw[j],centered[j],expected[j],expected[j]*atten[j]])
with (P/'results.csv').open('w') as f:
    w=csv.writer(f); w.writerow(['seed','coordinate','rho','raw','centered','expected_raw','expected_centered']);w.writerows(rows)
arr=np.array(rows).reshape(16,3,7)
with (P/'summary.txt').open('w') as f:
    for j in range(3):
        x=arr[:,j,3:5]; m=x.mean(0); se=x.std(0,ddof=1)/4
        print('rho',rho[j],'attenuation',atten[j],'theory',arr[0,j,5:7],'MC',m,'SE',se,'z',(m-arr[0,j,5:7])/se,file=f)
    # matrix geometric-series check (non-symmetric stable A and nonisotropic C)
    A=np.array([[.7,.2],[-.1,.8]]); C=solve_discrete_lyapunov(A,np.eye(2)); I=np.eye(2)
    target=(I-A)@np.linalg.solve(I-beta*A,C)
    S=np.zeros_like(A); power=I.copy()
    for k in range(1,300):
        power=power@A; S+=(1-beta)*beta**(k-1)*power
    print('matrix geometric sum error',np.max(np.abs((I-S)@C-target)),file=f)
    # exact Gaussian quadrature for marginal and cross-lag reward correlations
    # use 1D projection T=a^T x; conditional x_j given T is a_j T/(a^T a)
    nodes,weights=hermgauss(48); t=nodes*np.sqrt(2*(a@a)); w=weights/np.sqrt(np.pi)
    moment=np.sum(w*t*np.sin(.4+t))*a/(a@a)
    print('nonlinear marginal quadrature error',np.max(np.abs(moment-expected)),file=f)
print((P/'summary.txt').read_text())
