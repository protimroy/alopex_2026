import numpy as np,pandas as pd,itertools
from pathlib import Path
from reference import X,Y,H,C,D,model
P=Path(__file__).parent
Z=np.load(P/'matched_states.npz'); seeds=Z['seeds']; arms=['actual','stochgrad','bp']; swaps=list(itertools.combinations(range(4),2)); T=600; lr=.15
meta=[]; w0=[]; ys=[]
for arm in arms:
 for i,s in enumerate(seeds):
  for a,b in swaps:
   y=Y.copy(); y[Y==a]=b; y[Y==b]=a
   meta.append((arm,int(s),a,b)); w0.append(Z[arm+'_matched'][i]); ys.append(y)
w0=np.array(w0); ys=np.array(ys); oh=np.eye(C)[ys]; changed=ys!=Y; n=len(w0)
def evaluate(w):
 h=np.tanh(X@w[:,:18].reshape(-1,3,H)+w[:,None,18:24]); a=w[:,24:48].reshape(-1,H,C); z=h@a+w[:,None,48:]; l=np.logaddexp.reduce(z-(z*oh).sum(-1,keepdims=True),axis=-1); return h,a,z,l
def gradient(w):
 h,a,z,l=evaluate(w); q=np.exp(z-z.max(-1,keepdims=True)); e=(q/q.sum(-1,keepdims=True)-oh)/8; b=(e@a.transpose(0,2,1))*(1-h*h); return np.concatenate([np.einsum('ni,snh->sih',X,b).reshape(-1,18),b.sum(1),np.einsum('snh,snc->shc',h,e).reshape(-1,24),e.sum(1)],1)
# oracle class permutation preserves original CE exactly
oracle=w0.copy(); A=oracle[:,24:48].reshape(-1,H,C); c=oracle[:,48:];
for i,(_,_,a,b) in enumerate(meta): A[i,:,[a,b]]=A[i,:,[b,a]].copy(); c[i,[a,b]]=c[i,[b,a]].copy()
old=model(w0)[2].mean(1); err=np.max(abs(evaluate(oracle)[3].mean(1)-old)); assert err<1e-14 and max(old)<=.1+1e-14
fd=[]; g=gradient(w0)
for j in [0,17,18,23,24,47,48,51]:
 e=np.zeros_like(w0);e[:,j]=1e-6;fd.append(np.max(abs((evaluate(w0+e)[3].mean(1)-evaluate(w0-e)[3].mean(1))/2e-6-g[:,j])))
assert max(fd)<1e-7
rows=[]; traces=[]; checks=[]
for mode in ['retain_full','zero_full','zero_frozen']:
 w=w0.copy()
 if mode.startswith('zero'): w[:,24:]=0
 h,a,z,l=evaluate(w); initial=l.mean(1); initial_unchanged=(l*(~changed)).sum(1)/4
 if mode.startswith('zero'): assert np.max(abs(initial-np.log(4)))<1e-14
 auc=np.zeros(n); auc_unchanged=np.zeros(n); first=np.full(n,601); allcorrect=np.full(n,601); prev=initial; pu=initial_unchanged
 for t in range(T+1):
  if t:
   gg=gradient(w)
   if mode=='zero_frozen':gg[:,:24]=0
   w-=lr*gg;h,a,z,l=evaluate(w)
  loss=l.mean(1); u=(l*(~changed)).sum(1)/4; ch=(l*changed).sum(1)/4; correct=z.argmax(-1)==ys
  if t:auc+=(prev+loss)/2;auc_unchanged+=(pu+u)/2
  prev=loss;pu=u;first[(first==601)&(loss<=.1)]=t;allcorrect[(allcorrect==601)&correct.all(1)]=t
  if t in [0,1,10,25,50,100,200,400,600]:
   for i,(arm,s,a1,b1) in enumerate(meta):traces.append(dict(arm=arm,seed=s,swap=f'{a1}-{b1}',mode=mode,step=t,loss=loss[i],changed_loss=ch[i],unchanged_loss=u[i],acc=correct[i].mean()))
 if mode=='zero_frozen':assert np.array_equal(w[:,:24],w0[:,:24])
 for i,(arm,s,a1,b1) in enumerate(meta):rows.append(dict(arm=arm,seed=s,swap=f'{a1}-{b1}',mode=mode,old_loss=old[i],initial=initial[i],auc=auc[i]/T,unchanged_auc=auc_unchanged[i]/T,final=loss[i],final_changed=ch[i],final_unchanged=u[i],first=first[i],allcorrect=allcorrect[i],hidden_displacement=np.linalg.norm(w[i,:24]-w0[i,:24])))
 print(mode,'done',flush=True)
a=pd.DataFrame(rows);b=pd.DataFrame(traces);assert not a.duplicated(['arm','seed','swap','mode']).any() and not b.duplicated(['arm','seed','swap','mode','step']).any();assert np.isfinite(a.select_dtypes('number')).all().all() and np.isfinite(b.select_dtypes('number')).all().all();a.to_csv(P/'runs.csv',index=False);b.to_csv(P/'traces.csv',index=False)
s=a.groupby(['mode','arm','seed']).mean(numeric_only=True).reset_index();s.to_csv(P/'seed_summary.csv',index=False);print('oracle error',err,'gradient check',max(fd),'runs',len(a),'trace rows',len(b));print(s.groupby(['mode','arm']).median(numeric_only=True).to_string());print('hits',a.assign(hit=a['first']<=600).groupby(['mode','arm']).hit.sum());rng=np.random.default_rng(49200);boot=[]
for mode in s['mode'].unique():
 for metric in ['auc','unchanged_auc','final','first','initial']:
  v=s[s['mode']==mode].pivot(index='seed',columns='arm',values=metric)
  for comp in ['stochgrad','bp']:
   d=(v.actual-v[comp]).values; bs=np.median(d[rng.integers(0,16,(10000,16))],axis=1);boot.append(dict(mode=mode,metric=metric,comparator=comp,difference=np.median(d),lo=np.quantile(bs,.025),hi=np.quantile(bs,.975),actual_lower=int(sum(d<0))))
pd.DataFrame(boot).to_csv(P/'bootstrap.csv',index=False);print(pd.DataFrame(boot).to_string(index=False));(P/'checks.txt').write_text(f'oracle error {err}\ngradient error {max(fd)}\nruns {len(a)}\ntrace rows {len(b)}\n')
