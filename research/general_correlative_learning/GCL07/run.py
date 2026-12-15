import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import numpy as np
from scipy.signal import lfilter
from pathlib import Path
import csv
P=Path(__file__).parent
K=16; L=K+1; h=np.zeros(L); h[[3,8,12,13]]=[1,-.8,.5,-.7]; sigma=.5; beta=.9
rhos=[0,.9,.99,.999]; ns=[4096,32768]; seeds=range(50800,50816)
rows=[]; analytic=[]; checks=[]
for rho in rhos:
 G=rho**np.abs(np.arange(L)[:,None]-np.arange(L)); Q=1-rho**2
 c=G@h; rec=np.linalg.solve(G,c); U=np.tril(rho**np.maximum(np.arange(L)[:,None]-np.arange(L),0)); z=U@h
 assert np.max(abs(rec-h))<1e-10
 assert np.max(abs(np.r_[z[0],z[1:]-rho*z[:-1]]-h))<1e-12
 # one or four fixed exponential trace moments; full trace includes only L lags
 E=np.array([(1-a)*a**np.arange(L) for a in [.2,.5,.8,.95]])
 M=E@G; _,sv,Vt=np.linalg.svd(M,full_matrices=True); v=Vt[-1]; assert np.linalg.norm(M@v)<1e-12
 analytic.append(dict(rho=rho,condition=np.linalg.cond(G),min_eig=np.linalg.eigvalsh(G)[0],raw_relerr=np.linalg.norm(c-h)/np.linalg.norm(h),raw_norm=np.linalg.norm(c),signal_sd=np.sqrt(h@G@h),trace_rank=np.linalg.matrix_rank(M),null_residual=np.linalg.norm(M@v),null_difference=np.linalg.norm(v),one_trace_rank=np.linalg.matrix_rank(M[:1]),population_recovery_error=np.max(abs(rec-h))))
 for seed in seeds:
  rng=np.random.default_rng(seed); burn=4096; total=burn+max(ns)+L+2
  eta=rng.standard_normal(total)*np.sqrt(Q); x=lfilter([1],[1,-rho],eta,zi=[rho*rng.standard_normal()])[0]
  # reward generated from complete lag vectors, start L-1; preceding reward baseline strictly lagged
  X=np.lib.stride_tricks.sliding_window_view(x,L)[:,::-1].copy(); Z=np.lib.stride_tricks.sliding_window_view(eta,L)[:,::-1].copy(); y=X@h+sigma*rng.standard_normal(len(X)); b=lfilter([0,1-beta],[1,-beta],y); yc=y-b
  Xc=X-lfilter([0,1-beta],[1,-beta],X,axis=0)
  for n in ns:
   s=slice(burn,burn+n); xx=X[s]; yy=y[s]; zz=Z[s]; c_hat=xx.T@yy/n
   zz_corr=zz.T@yy/(n*Q); inv=np.r_[zz_corr[0],zz_corr[1:]-rho*zz_corr[:-1]]
   # same samples for all arms, true rho given to known covariance and innovation methods
   est={'raw_correlation':c_hat,'population_cov_inverse':np.linalg.solve(G,c_hat),'lagged_OLS':np.linalg.lstsq(xx,yy,rcond=None)[0], 'innovation_deconv':inv,'centered_naive_OLS':np.linalg.lstsq(xx,yc[s],rcond=None)[0], 'centered_matched_OLS':np.linalg.lstsq(Xc[s],yc[s],rcond=None)[0]}
   # identical difference filter applied to input and output. white input with colored residual
   xw=Z[s]; yw=yy-rho*y[burn-1:burn+n-1]
   est['prewhiten_correlation']=xw.T@yw/(n*Q)
   cov=xx.T@xx; ols_rms=np.sqrt(sigma**2*np.trace(np.linalg.inv(cov)))/np.linalg.norm(h)
   for method,w in est.items():
    err=w-h; rows.append(dict(rho=rho,n=n,seed=seed,method=method,relative_l2=np.linalg.norm(err)/np.linalg.norm(h),signal_prediction_rmse=np.sqrt(err@G@err),sign_correct=int(np.all(np.sign(w[h!=0])==np.sign(h[h!=0]))),top4_exact=int(set(np.argsort(abs(w))[-4:])==set(np.flatnonzero(h))),cond_sample=np.linalg.cond(cov),ols_conditional_rms=ols_rms))
   # exact filtered linearity without noise, and innovation filter equivalence
   assert np.max(abs(Xc[s]@h-(X@h-lfilter([0,1-beta],[1,-beta],X@h))[s]))<1e-12
   assert np.max(abs(Z[s]-(xx-rho*X[burn-1:burn+n-1])))<1e-12
# summary
summary=[]
for rho in rhos:
 for n in ns:
  for method in dict.fromkeys(r['method'] for r in rows):
   rs=[r for r in rows if r['rho']==rho and r['n']==n and r['method']==method]
   summary.append(dict(rho=rho,n=n,method=method,median_relative_l2=np.median([r['relative_l2'] for r in rs]),rms_relative_l2=np.sqrt(np.mean([r['relative_l2']**2 for r in rs])),median_signal_prediction_rmse=np.median([r['signal_prediction_rmse'] for r in rs]),sign_success=sum(r['sign_correct'] for r in rs),top4_success=sum(r['top4_exact'] for r in rs),median_cond_sample=np.median([r['cond_sample'] for r in rs]),median_ols_conditional_rms=np.median([r['ols_conditional_rms'] for r in rs])))
for name,data in [('results',rows),('summary',summary),('analytic',analytic)]:
 with (P/(name+'.csv')).open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
print('ANALYTIC',analytic)
for r in summary:
 if r['n']==32768: print(r['rho'],r['method'],round(r['median_relative_l2'],5),round(r['median_signal_prediction_rmse'],5),r['sign_success'],r['top4_success'])
print('rows',len(rows),'all exact identity checks passed')
