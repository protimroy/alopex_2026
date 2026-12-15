import numpy as np, pandas as pd
from pathlib import Path
from reference import model, grad, init, X,Y,OH,D,H,C,T
P=Path(__file__).parent
Z=np.load(P/'input_states.npz'); seeds=Z['seeds']; n=len(seeds); delta=.02
w,x,den,dl,rng=init(seeds); _,_,l,_=model(w)
ls=np.empty((T+1,n,8));ls[0]=l; hist=np.empty((T,n)); expected=np.empty((T,n,8)); directional=np.empty_like(expected); realized=np.empty_like(expected); prior=np.zeros((T,n,8)); maxw=maxs=maxg=0.; first=np.full(n,-1); mc=[]; rngmc=np.random.default_rng(49100)
def keygrad(w):
 h,z,l,a=model(w); q=np.exp(z-z.max(-1,keepdims=True));e=q/q.sum(-1,keepdims=True)-OH; b=np.einsum('snc,shc->snh',e,a)*(1-h*h)
 return np.concatenate([np.einsum('ni,snh->snih',X,b).reshape(-1,8,3*H),b,np.einsum('snh,snc->snhc',h,e).reshape(-1,8,H*C),e],axis=-1)
for t in range(T):
 score=np.clip(-dl/np.maximum(den,1e-12),-50,50); m=np.tanh(score/2); hist[t]=score
 g=keygrad(w); maxg=max(maxg,np.max(np.abs(g.mean(1)-grad(w))))
 directional[t]=delta*np.einsum('snd,sd->sn',g,x); expected[t]=m[:,None]*directional[t]
 if t>0: prior[t]=ls[t]-ls[t-1]
 eligible=(t>0)&(first<0)&(dl<0)&(prior[t]>1e-12).any(1)
 if t%20==0 and eligible.any():
  ids=np.where(eligible)[0]; R=64; u=rngmc.random((len(ids),R,D)); ww=w[ids]; xx=x[ids]; gg=g[ids]; mm=m[ids]; old=l[ids]; hurt=prior[t,ids]>1e-12; helped=prior[t,ids]<-1e-12
  for arm,mm2 in [('actual',mm),('rotate',np.tanh(Z['rotated_scores'][t,ids]/2)),('iid',np.zeros(len(ids))),('stochgrad',np.abs(mm))]:
   if arm=='stochgrad':
    sg=np.sign(gg.mean(1)); v=np.where(sg[:,None,:]==0,np.where(u<.5,1.,-1.),-sg[:,None,:]*np.where(u<(1+mm2[:,None,None])/2,1.,-1.)); mu=-delta*mm2[:,None]*sg
   else:
    v=xx[:,None,:]*np.where(u<(1+mm2[:,None,None])/2,1.,-1.);mu=delta*mm2[:,None]*xx
   diff=model((ww[:,None,:]+delta*v).reshape(-1,D))[2].reshape(len(ids),R,8)-old[:,None,:]; ef=np.einsum('snd,sd->sn',gg,mu)
   for j,i in enumerate(ids):
    d=diff[j]; h=hurt[j]; b=helped[j]; mc.append(dict(seed=seeds[i],t=t,arm=arm,n_hurt=h.sum(),n_help=b.sum(),global_change=d.mean(),hurt_change=d[:,h].mean(),help_change=d[:,b].mean(),hurt_worse=(d[:,h]>1e-12).mean(),help_worse=(d[:,b]>1e-12).mean(),first_global=ef[j].mean(),first_hurt=ef[j,h].mean(),first_help=ef[j,b].mean()))
 u=np.stack([r.random(D) for r in rng]); x=x*np.where(u<1/(1+np.exp(-score[:,None])),1.,-1.); w+=delta*x
 newl=model(w)[2]; realized[t]=newl-l; den=.5*den+.5*np.abs(dl);dl=newl.mean(1)-l.mean(1);l=newl;ls[t+1]=l
 first[(first<0)&(l.mean(1)<=.1)]=t+1
 if (t+1)%100==0: maxw=max(maxw,np.max(np.abs(w-Z['actual_checkpoints'][(t+1)//100])))
maxs=np.max(np.abs(hist-Z['actual_scores']));assert maxw==0 and maxs==0 and maxg<1e-12
# confirm exact previous work identity within finite differences at 2 sample states; compare per-key analytic gradient to numerical independent at initial state
w0=Z['actual_checkpoints'][0,:2]; gg=keygrad(w0); fd=np.empty_like(gg)
for j in range(D):
 e=np.zeros_like(w0);e[:,j]=1e-6;fd[:,:,j]=(model(w0+e)[2]-model(w0-e)[2])/2e-6
err=np.max(np.abs(gg-fd));assert err<1e-8
rows=[]; rec=[]
for i,s in enumerate(seeds):
 t=np.arange(1,first[i]); prev=prior[t,i]; mask=(prev.mean(1)<0)&(prev>1e-12).any(1); tt=t[mask]; p=prev[mask]; h=p>1e-12;b=p<-1e-12; ef=expected[tt,i]; dr=directional[tt,i]; r=realized[tt,i]
 rows.append(dict(seed=s,first_01=first[i],eligible=len(tt),hurt_keys=h.sum(),help_keys=b.sum(),prior_hurt=p[h].mean(),prior_help=p[b].mean(),direction_hurt_agreement=(dr[h]>0).mean(),direction_help_agreement=(dr[b]<0).mean(),expected_hurt=ef[h].mean(),expected_help=ef[b].mean(),expected_global=ef.mean(),expected_hurt_worse=(ef[h]>0).mean(),expected_help_worse=(ef[b]>0).mean(),realized_hurt=r[h].mean(),realized_help=r[b].mean(),realized_global=r.mean(),realized_hurt_worse=(r[h]>1e-12).mean(),realized_help_worse=(r[b]>1e-12).mean()))
 for horizon in [1,10,50]:
  ok=tt+horizon<=first[i]; ti=tt[ok]; hm=h[ok];pre=ls[ti-1,i]; diff=ls[ti+horizon,i]-pre; rec.append(dict(seed=s,horizon=horizon,events=len(ti),hurt_keys=hm.sum(),recovered=(diff[hm]<=0).mean(),mean_change=diff[hm].mean()))
for name,data in [('seed_summary',rows),('finite_counterfactuals',mc),('recovery',rec)]:pd.DataFrame(data).to_csv(P/(name+'.csv'),index=False)
M=pd.DataFrame(mc); ms=M.groupby(['seed','arm']).mean(numeric_only=True).reset_index();ms.to_csv(P/'finite_by_seed.csv',index=False)
print('parity',maxw,maxs,'gradient mean',maxg,'FD',err,'states',len(M)//4,'draws',len(M)*64,'first',first,'events',sum(x['eligible'] for x in rows))
print('primary medians\n',pd.DataFrame(rows).median(numeric_only=True).to_string());print('MC medians\n',ms.groupby('arm').median(numeric_only=True).to_string()); print('recovery\n',pd.DataFrame(rec).groupby('horizon').median(numeric_only=True).to_string())
