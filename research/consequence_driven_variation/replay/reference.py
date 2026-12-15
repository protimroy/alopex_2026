import numpy as np, itertools, sys, csv
from pathlib import Path
P=Path(__file__).parent
X=np.array(list(itertools.product([-1.,1.],repeat=3))); Y=np.minimum(np.arange(8),7-np.arange(8)); H=6; C=4; D=3*H+H+H*C+C; T=6000
B=np.stack([X[:,0]*X[:,1],X[:,0]*X[:,2],X[:,1]*X[:,2]],axis=1)/np.sqrt(8)
OH=np.eye(C)[Y]; CONTR=OH-(1-OH)/(C-1)
def model(w):
 h=np.tanh(X@w[:,:3*H].reshape(-1,3,H)+w[:,None,3*H:4*H]); a=w[:,4*H:-C].reshape(-1,H,C); z=h@a+w[:,None,-C:]; l=np.logaddexp.reduce(z-(z*OH).sum(-1,keepdims=True),axis=-1)
 return h,z,l,a
def grad(w):
 h,z,l,a=model(w); q=np.exp(z-z.max(-1,keepdims=True)); e=(q/q.sum(-1,keepdims=True)-OH)/8; b=(e@a.transpose(0,2,1))*(1-h*h); return np.concatenate([np.einsum('ni,snh->sih',X,b).reshape(-1,3*H),b.sum(1),np.einsum('snh,snc->shc',h,e).reshape(-1,H*C),e.sum(1)],1)
def init(seeds):
 rng=[np.random.default_rng(s) for s in seeds]; w=np.stack([r.normal(0,.35,D) for r in rng]); x=np.stack([r.choice([-1.,1.],D) for r in rng]); return w,x,np.full(len(seeds),.001),np.zeros(len(seeds)),rng

def run(seeds,delta,steps,arm='actual',replay=None,record=False):
 n=len(seeds); w,x,den,dl,rng=init(seeds); h,z,l,a=model(w); hist=np.zeros((steps,n)); first=np.full((n,4),-1); firstcorrect=np.full((n,8),-1); lastbad=np.full((n,8),-1); flips=np.zeros(n); correct_flips=np.zeros(n); total_improve=np.zeros(n); conflict=np.zeros(n); co=np.zeros(n); feat=np.zeros(n); head=np.zeros(n); fpath=np.zeros(n); apath=np.zeros(n); lag=np.zeros(n); rows=[]; milestones=[]; keyrows=[]; checkpoints={}; maxerr=0.; targets=[1.,.7,.3,.1]
 def metrics(t):
  correct=z.argmax(-1)==Y; hc=h-h.mean(1,keepdims=True); energy=(hc*hc).sum((1,2)); even=(np.einsum('ni,snh->sih',B,h)**2).sum((1,2))/np.maximum(energy,1e-15); norm=np.linalg.norm(w,axis=1); sat=(abs(h)>.95).mean((1,2)); margin=(z*OH).sum(-1)-np.max(np.where(OH==1,-1e100,z),axis=-1)
  for i,s in enumerate(seeds):
   yield dict(seed=s,arm=arm,step=t,loss=l[i].mean(),acc=correct[i].mean(),all_correct=int(correct[i].all()),min_margin=margin[i].min(),even_fraction=even[i],saturation=sat[i],norm=norm[i],flips=flips[i],retrieval_flips=correct_flips[i],feature_net=feat[i],readout_net=head[i],feature_path=fpath[i],readout_path=apath[i],improving_steps=total_improve[i],conflicting_steps=conflict[i],mean_hurt_fraction=co[i]/max(1,total_improve[i]),lag=lag[i]/max(1,t))
 if record: rows.extend(metrics(0)); checkpoints[0]=w.copy()
 firstcorrect[z.argmax(-1)==Y]=0; lastbad[z.argmax(-1)!=Y]=0
 for t in range(1,steps+1):
  oldl=l; oldh=h; olda=a.copy(); oldz=z; oldx=x.copy(); score=np.clip(-dl/np.maximum(den,1e-12),-50,50); hist[t-1]=score
  u=np.stack([r.random(D) for r in rng])
  if arm=='bp': w-=.15*grad(w)
  elif arm=='stochgrad':
   g=grad(w); p=(1+np.abs(np.tanh(replay[t-1]/2)))/2; x=np.where(g==0,np.where(u<.5,1.,-1.),-np.sign(g)*np.where(u<p[:,None],1.,-1.)); w+=delta*x
  else:
   if arm=='iid': score=np.zeros(n)
   elif arm=='rotate': score=replay[t-1]
   x=x*np.where(u<1/(1+np.exp(-score[:,None])),1.,-1.); w+=delta*x
  h,z,l,a=model(w); dlnew=l.mean(1)-oldl.mean(1); den=.5*den+.5*np.abs(dl); dl=dlnew; lag+=(x*oldx).mean(1)
  correct=z.argmax(-1)==Y; lastbad[~correct]=t; newly=correct&(firstcorrect<0); firstcorrect[newly]=t
  if record:
   flips+=((h>0)!=(oldh>0)).sum((1,2)); correct_flips+=(correct!=(oldz.argmax(-1)==Y)).sum(1)
   imp=dl<0; hurt=(l>oldl+1e-12).sum(1); total_improve+=imp; conflict+=imp&(hurt>0); co+=imp*hurt/8
   f=np.einsum('snh,shc,nc->s',h-oldh,(a+olda)/2,CONTR)/8; r=(np.einsum('snh,shc,nc->s',(h+oldh)/2,a-olda,CONTR)+np.einsum('snc,nc->s',z-oldz-(h@a-oldh@olda),CONTR))/8
   err=np.max(np.abs(f+r-np.einsum('snc,nc->s',z-oldz,CONTR)/8)); maxerr=max(maxerr,err); feat+=f; head+=r; fpath+=abs(f); apath+=abs(r)
  now=(l.mean(1)[:,None]<=np.array(targets))&(first<0); first[now]=t
  if record and now.any():
   obs=list(metrics(t))
   for i,j in zip(*np.where(now)): milestones.append(dict(obs[i],threshold=targets[j]))
  if record and (t%100==0 or t==steps):
   rows.extend(metrics(t)); checkpoints[t]=w.copy()
   for i,s in enumerate(seeds):
    for k in range(8): keyrows.append(dict(seed=s,arm=arm,step=t,key=k,value=Y[k],loss=l[i,k],correct=int(correct[i,k]),first_correct=firstcorrect[i,k],last_incorrect=lastbad[i,k]))
 return dict(loss=l.mean(1),first=first,history=hist,rows=rows,milestones=milestones,keyrows=keyrows,checkpoints=checkpoints,final=w,err=maxerr,lastbad=lastbad,firstcorrect=firstcorrect)
def write(name,rows):
 with open(P/name,'w') as f:
  c=csv.DictWriter(f,fieldnames=list(rows[0]));c.writeheader();c.writerows(rows)
if __name__=='__main__' and sys.argv[1]=='pilot':
 for d in [.02,.05,.1]:
  a=run(list(range(49000,49008)),d,T); print(d,'hits .1',sum(a['first'][:,-1]>=0),'loss',a['loss'],flush=True)
if __name__=='__main__' and sys.argv[1]=='main':
 delta=float(sys.argv[2]); seeds=list(range(49010,49026)); w=init([49001,49002])[0]; g=grad(w); fd=np.zeros_like(g)
 for j in range(D):
  e=np.zeros_like(w); e[:,j]=1e-6;fd[:,j]=(model(w+e)[2].mean(1)-model(w-e)[2].mean(1))/2e-6
 print('gradient error',abs(fd-g).max(),flush=True); assert abs(fd-g).max()<1e-8
 a=run(seeds,delta,T,record=True); rot=a['history'].copy()
 for i in range(0,T,100): rot[i:i+100]=np.roll(rot[i:i+100],50,axis=0); assert np.array_equal(np.sort(rot[i:i+100],axis=0),np.sort(a['history'][i:i+100],axis=0))
 out={'actual':a}; print('actual',a['first'],flush=True)
 for arm in ['rotate','iid','stochgrad','bp']:
  out[arm]=run(seeds,delta,T,arm,replay=a['history'] if arm=='stochgrad' else rot,record=True);print(arm,'coverage',(out[arm]['first']>=0).sum(0),flush=True)
 for k,name in [('rows','metrics.csv'),('milestones','milestones.csv'),('keyrows','keys.csv')]:write(name,[r for o in out.values() for r in o[k]])
 np.savez_compressed(P/'states.npz',seeds=seeds,keys=X,values=Y,**{k+'_checkpoints':np.stack(list(v['checkpoints'].values())) for k,v in out.items()},actual_scores=a['history'],rotated_scores=rot)
 print('max decomposition residual',max(o['err'] for o in out.values()),flush=True)
 for k,o in out.items():print(k,'median endpoint loss',np.median(o['loss']),'all correct',sum((model(o['final'])[1].argmax(-1)==Y).all(1)),flush=True)
