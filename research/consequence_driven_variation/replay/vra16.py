import numpy as np, pandas as pd, itertools, sys
from pathlib import Path
import reference as r
P=Path(__file__).parent
src=Path(sys.argv[1]) if len(sys.argv)>1 else P/'inputs'/'states.npz'
a=np.load(src); seeds=a['seeds']; n=len(seeds); w,x,den,dl,rng=r.init(seeds); oldl=r.model(w)[2].mean(1); delta=.02
checkw=checks=0.; snapshots={}; S=[4500,5000,5500,6000]
for t in range(1,6001):
    score=np.clip(-dl/np.maximum(den,1e-12),-50,50)
    checks=max(checks,np.max(abs(score-a['actual_scores'][t-1])))
    u=np.stack([g.random(r.D) for g in rng]); x=x*np.where(u<1/(1+np.exp(-score[:,None])),1.,-1.)
    prev=w.copy(); oldprev=oldl.copy(); w+=delta*x
    oldl=r.model(w)[2].mean(1); den=.5*den+.5*abs(dl); dl=oldl-oldprev
    if t%100==0: checkw=max(checkw,np.max(abs(w-a['actual_checkpoints'][t//100])))
    if t in S: snapshots[t]=(w.copy(),prev,x.copy(),den.copy(),dl.copy(),oldprev,oldl.copy())
assert checkw==0 and checks==0,(checkw,checks)
def loss(w,y):
    z=r.model(w)[1]; return np.logaddexp.reduce(z-np.take_along_axis(z,y[None,:,None],axis=2),axis=2).mean(1)
def grad(w,y):
    h,z,_,A=r.model(w); q=np.exp(z-z.max(-1,keepdims=True)); e=(q/q.sum(-1,keepdims=True)-np.eye(r.C)[y])/8; b=(e@A.transpose(0,2,1))*(1-h*h)
    return np.concatenate([np.einsum('ni,snh->sih',r.X,b).reshape(-1,3*r.H),b.sum(1),np.einsum('snh,snc->shc',h,e).reshape(-1,r.H*r.C),e.sum(1)],1)
rows=[]; fdmax=0.; same=0.; N=128
for t,(w,prev,x,den,dl,oldprev,oldl) in snapshots.items():
    m=np.tanh(np.clip(-dl/np.maximum(den,1e-12),-50,50)/2)
    same=max(same,np.max(abs(loss(w,r.Y)-oldl)),np.max(abs(loss(prev,r.Y)-oldprev)))
    for aa,bb in itertools.combinations(range(4),2):
        y=r.Y.copy(); y[r.Y==aa]=bb; y[r.Y==bb]=aa
        L=loss(w,y); Lprev=loss(prev,y); e=L-Lprev; g=grad(w,y); direction=delta*(g*x).sum(1)
        if t==S[0] and aa==0 and bb==1:
            for j in range(r.D):
                v=np.zeros_like(w); v[:,j]=1e-6; fdmax=max(fdmax,np.max(abs((loss(w+v,y)-loss(w-v,y))/2e-6-g[:,j])))
        fresh=-np.sign(e)*abs(m); cross=np.tanh(np.clip(-(L-oldprev)/np.maximum(den,1e-12),-50,50)/2)
        for i,s in enumerate(seeds):
            U=np.random.default_rng(np.random.SeedSequence([int(s),t,aa,bb,1616])).random((N,r.D))
            row=dict(seed=int(s),step=t,swap=f'{aa}-{bb}',old_loss=oldl[i],new_loss=L[i],old_change=dl[i],new_prior_change=e[i],m_stale=m[i],m_fresh=fresh[i],m_cross=cross[i],directional=direction[i],sign_conflict=int(np.sign(dl[i])!=np.sign(e[i])),floor=int(den[i]<=1e-12))
            for arm,mi in [('stale',m[i]),('reset',0.),('fresh',fresh[i]),('cross',cross[i])]:
                v=delta*x[i]*np.where(U<(1+mi)/2,1.,-1.); changes=loss(w[i]+v,y)-L[i]
                row[arm+'_linear']=mi*direction[i]; row[arm+'_finite']=changes.mean(); row[arm+'_downfrac']=(changes<0).mean()
            rows.append(row)
assert fdmax<1e-7 and same<1e-12
f=pd.DataFrame(rows); assert len(f)==384 and not f.duplicated(['seed','step','swap']).any() and np.isfinite(f.select_dtypes('number')).all().all(); f.to_csv(P/'states.csv',index=False)
s=f.groupby('seed').mean(numeric_only=True); s['stale_minus_fresh_linear']=s.stale_linear-s.fresh_linear; s['stale_minus_reset_linear']=s.stale_linear-s.reset_linear;s['stale_minus_fresh_finite']=s.stale_finite-s.fresh_finite;s['stale_minus_reset_finite']=s.stale_finite-s.reset_finite;s.to_csv(P/'seed_summary.csv')
boot=np.random.default_rng(161601); idx=boot.integers(0,len(s),(10000,len(s))); br=[]
for col in [c for c in s if c.startswith('stale_minus')]:
    v=s[col].values; lo,hi=np.quantile(np.median(v[idx],axis=1),[.025,.975]);br.append(dict(metric=col,median=np.median(v),lo=lo,hi=hi,positive=(v>0).sum()))
pd.DataFrame(br).to_csv(P/'bootstrap.csv',index=False)
print('checks',checkw,checks,same,fdmax,'states',len(f),'candidates',len(f)*N*4); print('median seed means\n',s.median().to_string());print(pd.DataFrame(br).to_string(index=False));print('sign conflict raw',f.sign_conflict.mean(),'first-order stale positive',(f.stale_linear>0).mean(),'fresh positive',(f.fresh_linear>0).mean(),'abs(m) median',f.m_stale.abs().median(),'cross -1',(f.m_cross<-.999).mean());print('per step\n',f.groupby('step')[['stale_linear','fresh_linear','stale_finite','reset_finite','fresh_finite','cross_finite']].mean())
(P/'checks.txt').write_text(f'checkpoint_max_error={checkw}\nscore_max_error={checks}\nunchanged_objective_error={same}\nfinite_difference_gradient_error={fdmax}\nunique_states_swaps={len(f)}\nfinite_evals={len(f)*N*4}\n')
