import numpy as np,pandas as pd
from pathlib import Path
p=Path(__file__).parent
unit=lambda x:x/np.linalg.norm(x,axis=-1,keepdims=True)
rows=[]; checks=[]; ranks=[]
for seed in range(50400,50416):
 rng=np.random.default_rng(seed); K=unit(rng.normal(size=(72,32))); V=unit(rng.normal(size=(72,32))); A=rng.normal(size=(32,512)); G=rng.normal(size=(32,512))
 phi=lambda x:(x@A)*(x@G)
 F=phi(K); old=F[:64]; W=old.T@np.linalg.solve(old@old.T,V[:64]); U=np.linalg.qr(old.T,mode='complete')[0][:,64:]; N=F[64:]@U; res=V[64:]-F[64:]@W
 def queries(n):
  t=rng.normal(size=(64,n,32)); t=unit(t-(t*K[:64,None]).sum(-1,keepdims=True)*K[:64,None]); return phi((np.cos(.75)*K[:64,None]+np.sin(.75)*t).reshape(-1,32)).reshape(64,n,512)
 train=queries(16); test=queries(32).reshape(-1,512); tr=train.reshape(-1,512)@U; te=test@U; out0=test@W; y=np.repeat(np.arange(64),32)
 def acc(out):
  s=unit(out)@V[:64].T; return np.mean(s.argmax(1)==y)
 acc0=acc(out0); base_sq=(N*N).sum(1)
 def measure(name,weights,rank,protect):
  # weights in old null coordinates; rows are independent exact write directions normalized to a^T w=1
  for j,v in enumerate(weights):
   if v is None:
    rows.append(dict(seed=seed,arm=name,candidate=j,rank=rank,feasible=0)); continue
   dw=np.outer(U@v,res[j]); drift=np.outer(te@v,res[j]); trdrift=np.outer(tr@v,res[j]); norm=np.linalg.norm(dw); norm0=np.linalg.norm(res[j])/np.sqrt(base_sq[j]); err0=np.max(abs(old@dw)); err1=np.max(abs(F[64+j]@(W+dw)-V[64+j])); ep=np.max(abs(protect@v)) if len(protect) else 0
   rows.append(dict(seed=seed,arm=name,candidate=j,rank=rank,feasible=1,norm_ratio=norm/norm0,heldout_rms=np.sqrt(np.mean(drift**2)),train_rms=np.sqrt(np.mean(trdrift**2)),acc=acc(out0+drift),acc0=acc0,acc_change=acc(out0+drift)-acc0))
   checks.append(dict(seed=seed,arm=name,candidate=j,old_err=err0,new_err=err1,protected_err=ep))
 for k in [0,1,2,4,6,7,8]:
  q=train[:,:k].reshape(-1,512)@U
  if k:
   _,s,vt=np.linalg.svd(q,full_matrices=True); rank=int((s>s[0]*1e-10).sum()); B=vt[rank:].T; proj=(N@B)@B.T
  else: rank=0; proj=N.copy()
  sq=(proj*proj).sum(1); frac=sq/base_sq
  for j,f in enumerate(frac): ranks.append(dict(seed=seed,k=k,candidate=j,rank=rank,remaining=448-rank,fraction=f))
  measure(f'hard{k}',[proj[j]/sq[j] if frac[j]>1e-12 else None for j in range(8)],rank,q)
 C=tr.T@tr/len(tr); ev, E=np.linalg.eigh(C); scale=ev.mean()
 for lam in [1,.1,.01]:
  B=((N@E)/(ev+lam*scale))@E.T; den=(B*N).sum(1); measure(f'soft{lam}',list(B/den[:,None]),448,np.empty((0,448)))
df=pd.DataFrame(rows); ck=pd.DataFrame(checks); rk=pd.DataFrame(ranks); df.to_csv(p/'results.csv',index=False); ck.to_csv(p/'checks.csv',index=False); rk.to_csv(p/'ranks.csv',index=False)
assert ck[['old_err','new_err','protected_err']].max().max()<1e-8
assert len(df)==16*8*10 and not df.duplicated(['seed','arm','candidate']).any()
assert np.isfinite(df[df.feasible==1].select_dtypes('number')).all().all()
ss=df.groupby(['seed','arm']).mean(numeric_only=True); su=ss.groupby('arm').median(numeric_only=True); su.to_csv(p/'summary.csv'); print(su.to_string()); print(rk.groupby('k')[['remaining','fraction']].median().to_string()); print(ck[['old_err','new_err','protected_err']].max()); print(df.groupby('arm').feasible.sum())
b=ss.xs('hard0',level='arm'); a=ss.xs('soft0.1',level='arm'); d=(a.heldout_rms/b.heldout_rms).to_numpy(); rng=np.random.default_rng(50499); ci=np.quantile(np.median(rng.choice(d,(10000,16)),axis=1),[.025,.975]); print('paired soft0.1 ratio',np.median(d),ci,'lower',sum(d<1)); pd.DataFrame([dict(median=np.median(d),lo=ci[0],hi=ci[1],lower=sum(d<1))]).to_csv(p/'bootstrap.csv',index=False)
# GCL Gaussian linear observations: information gain / posterior trace.
d=8;n=64;I=np.eye(d);Xrep=np.tile(I[0],(n,1)); Xbal=np.tile(I,(8,1)); Xnear=unit(Xrep+.1*Xbal); R=.9**np.abs(np.arange(n)[:,None]-np.arange(n)); tab=[]
for name,X in [('repeat',Xrep),('balanced',Xbal),('near',Xnear)]:
 for noise,S in [('iid',np.eye(n)),('AR1',R)]:
  J=X.T@np.linalg.solve(S,X); C=np.linalg.inv(I+J); info=.5*np.linalg.slogdet(I+J)[1]; err=0
  if noise=='iid':
   P=I.copy(); total=0
   for x in X:
    z=P@x; v=1+x@z; total+=.5*np.log(v); P-=np.outer(z,z)/v
   err=max(abs(total-info),np.max(abs(P-C))); assert err<1e-12
  tab.append(dict(design=name,noise=noise,rank=np.linalg.matrix_rank(X),min_eig=np.linalg.eigvalsh(J)[0],max_eig=np.linalg.eigvalsh(J)[-1],info_nats=info,posterior_trace=np.trace(C),identity_error=err))
g=pd.DataFrame(tab);g.to_csv(p/'gcl04.csv',index=False);print(g.to_string(index=False))
