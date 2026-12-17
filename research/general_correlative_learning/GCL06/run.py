import csv, math
from pathlib import Path
import numpy as np
from scipy.signal import lfilter
P=Path(__file__).parent
D=8; BETA=.9; A=.9; N=202000; WARM=2000
RHOS=[0.,.9,.99]; LAGS=[0,8,16,32]
g=.6*math.cos(.4)*math.exp(-.6**2/2)
k=np.arange(1,4097); wb=(1-BETA)*BETA**(k-1)
jj=np.arange(4096); w=(1-A)*A**jj

def K(rho,j,d,innovation=False):
    # state covariance with unit stationary variance, or eta/Q covariance
    offset=np.asarray(j)-np.asarray(d)
    if innovation: return np.where(offset>=0, rho**np.maximum(offset,0),0.)
    return rho**np.abs(offset)

def theory(rho,j,innovation=False):
    raw=K(rho,j,D,innovation)
    center=raw-np.dot(wb,K(rho,j,D+k,innovation))
    return g*np.array([raw,center])

def trace_theory(rho,innovation=False):
    raw=np.dot(w,K(rho,jj,D,innovation))
    # efficient truncated sum over baseline lags
    center=raw-sum(v*np.dot(w,K(rho,jj,D+i,innovation)) for i,v in zip(k[:512],wb[:512]))
    return g*np.array([raw,center])

records=[]
for seed in range(50700,50716):
    rng=np.random.default_rng(seed)
    for rho in RHOS:
        Q=1-rho**2
        eta=rng.normal(size=N)*math.sqrt(Q)
        x=lfilter([1.],[1.,-rho],eta)
        r=np.zeros(N); u=x[:-D]; r[D:]=np.sin(.4+.6*u)+.1*u*u
        b=np.zeros(N); b[1:]=lfilter([1-BETA],[1,-BETA],r[:-1]); z=r-b
        t=np.arange(WARM,N)
        for kind,tag,innov in [('state',x,False),('innovation_over_Q',eta/Q,True)]:
            for j in LAGS:
                val=tag[t-j]; th=theory(rho,j,innov)
                records.append((seed,rho,kind,str(j),np.mean(val*r[t]),np.mean(val*z[t]),*th))
            val=lfilter([1-A],[1,-A],tag)[t]; th=trace_theory(rho,innov)
            records.append((seed,rho,kind,'EMA',np.mean(val*r[t]),np.mean(val*z[t]),*th))
with (P/'seed_results.csv').open('w') as f:
    wri=csv.writer(f);wri.writerow(['seed','rho','tag','lag','raw','centered','raw_theory','centered_theory']);wri.writerows(records)
summary=[]
for rho in RHOS:
    for tag in ['state','innovation_over_Q']:
        for lag in [*map(str,LAGS),'EMA']:
            a=np.array([r[4:] for r in records if r[1:4]==(rho,tag,lag)])
            m=a[:,:2].mean(0); se=a[:,:2].std(0,ddof=1)/4; th=a[0,2:]; err=(m-th)/se
            summary.append((rho,tag,lag,*th,*m,*se,*err))
with (P/'summary.csv').open('w') as f:
    wri=csv.writer(f);wri.writerow(['rho','tag','lag','raw_theory','centered_theory','raw_mc','centered_mc','raw_se','centered_se','raw_z','centered_z']);wri.writerows(summary)
print('g',g,'max |z|',max(max(abs(r[-1]),abs(r[-2])) for r in summary))
for r in summary: print(r[:3], 'theory',np.round(r[3:5],6),'mc',np.round(r[5:7],6),'se',np.round(r[7:9],6))
# validate closed form normalized innovation trace, independently of convolution
for rho in RHOS:
    raw=g*(1-A)*A**D/(1-A*rho)
    expected=np.array([raw,raw*(1-A)/(1-BETA*A)])
    np.testing.assert_allclose(trace_theory(rho,True),expected,rtol=1e-12,atol=1e-14)
    for j in [0,D]:
        raw=g*rho**(D-j)
        expected=np.array([raw,raw*(1-rho)/(1-BETA*rho)])
        np.testing.assert_allclose(theory(rho,j),expected,rtol=1e-12,atol=1e-14)
print('Closed-form checks PASS')
