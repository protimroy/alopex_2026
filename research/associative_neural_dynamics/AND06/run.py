import os
os.environ['OPENBLAS_NUM_THREADS']='1'; os.environ['OMP_NUM_THREADS']='1'
import numpy as np, csv, argparse, json
from pathlib import Path
P=Path(__file__).resolve().parent; D=16; H=128; N=32; S=np.sqrt(H); I,J=np.triu_indices(D,1)
def norm(x): return x/np.linalg.norm(x,axis=-1,keepdims=True)
def phi(x): return np.c_[x*x,np.sqrt(2)*x[:,I]*x[:,J]]
def feat(x,p): return (x@p[0])*(x@p[1])/S
def pred(x,p): return feat(x,p)@p[2]
def coef(p):
 a,g,b=p; return np.r_[a*g,(a[I]*g[J]+a[J]*g[I])/np.sqrt(2)]@b/S
def stop(e,initial=False): return e.mean()<=.0004 if initial else e[:N].mean()<=.0009 and e[N:].mean()<=.0009
def lin(x,p,q):
 a,g,b=p; return feat(x,p)@q[2]+((x@q[0])*(x@g)+(x@a)*(x@q[1]))@b/S
def adam(x,v,p,mask,kind='nonlinear',initial=False,budget=None):
 q=[a.copy() for a in p] if kind=='nonlinear' else [np.zeros_like(a) for a in p] if kind=='linear' else [coef(p).copy()]
 m=[np.zeros_like(a) for a in q]; s=[np.zeros_like(a) for a in q]; first=fixed=None
 if kind=='linear': a,g,b=p; u=x@a; z=x@g; f=u*z/S; y0=f@b
 if kind=='lift': f=phi(x)
 for t in range(1501):
  if kind=='nonlinear': a,g,b=q; u=x@a; z=x@g; f=u*z/S; y=f@b
  elif kind=='linear': y=y0+f@q[2]+((x@q[0])*z+u*(x@q[1]))@b/S
  else: y=f@q[0]
  e=y-v; hit=bool(stop(np.sum(e*e,axis=1),initial))
  if budget==t: fixed=([a.copy() for a in q],t,hit)
  if first is None and (hit or t==1500): first=([a.copy() for a in q],t,hit)
  if first is not None and (budget is None or fixed is not None): return first,fixed
  if kind=='lift': grad=[f.T@e/len(x)]
  else:
   d=e@b.T/S/len(x); grad=[x.T@(d*z),x.T@(d*u),f.T@e/len(x)]
  for j in mask:
   m[j]=.9*m[j]+.1*grad[j]; s[j]=.999*s[j]+.001*grad[j]**2
   q[j]-=.01*(m[j]/(1-.9**(t+1)))/(np.sqrt(s[j]/(1-.999**(t+1)))+1e-8)
def jac(x,p):
 a,g,b=p; u=x@a; z=x@g; f=u*z/S
 return np.c_[np.einsum('ni,nj,jl->nlij',x,z,b).reshape(len(x)*D,-1)/S,np.einsum('ni,nj,jl->nlij',x,u,b).reshape(len(x)*D,-1)/S,np.einsum('nj,lk->nljk',f,np.eye(D)).reshape(len(x)*D,-1)]
def unpack(w,p): return [a.reshape(b.shape) for a,b in zip(np.split(w,np.cumsum([b.size for b in p])[:-1]),p)]
def score(y,v,lab):
 s=norm(y)@v.T; a=s[np.arange(len(y)),lab]; s[np.arange(len(y)),lab]=-np.inf
 return np.mean(a>s.max(1)),np.mean(a-s.max(1))
def rms(x): return float(np.sqrt(np.mean(x*x)))
def write(name,rows):
 with (P/name).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--states');args=ap.parse_args();saved=np.load(args.states) if args.states else None
 rows=[]; checks=[]
 for seed in range(50500,50516):
  rng=np.random.default_rng(seed); x=norm(rng.normal(size=(40,D)));v=norm(rng.normal(size=(40,D)));p=[rng.normal(size=(D,H)),rng.normal(size=(D,H)),rng.normal(scale=.1,size=(H,D))]
  (p,t0,h0),_=adam(x[:N],v[:N],p,[0,1,2],initial=True); assert h0
  t=rng.normal(size=(N,32,D));t=norm(t-(t*x[:N,None]).sum(-1,keepdims=True)*x[:N,None]);lab=np.repeat(np.arange(N),32)
  (j,tj,hj),_=adam(x,v,p,[0,1,2]);(r,tr,hr),_=adam(x,v,p,[2]);assert hj and hr
  err=0.
  if saved is not None:
   arrs={'X':x,'V':v,'T':t};arrs.update({f'{name}{i}':a for name,b in [('base',p),('joint',j),('readout',r)] for i,a in enumerate(b)})
   err=max(float(np.max(abs(a-saved[f'{seed}_{name}']))) for name,a in arrs.items());assert err<1e-10,(seed,err)
   p=[saved[f'{seed}_base{i}'] for i in range(3)];j=[saved[f'{seed}_joint{i}'] for i in range(3)];r=[saved[f'{seed}_readout{i}'] for i in range(3)]
  y0=pred(x,p);yj=pred(x,j);dy=yj-y0; f=feat(x,p);l=phi(x);J0=jac(x,p)
  dj=[a-b for a,b in zip(j,p)];flat=np.concatenate([a.ravel() for a in dj]);assert np.max(abs(l@coef(p)-y0))<1e-12
  je=np.max(abs((J0@flat).reshape(dy.shape)-lin(x,p,dj)));assert je<1e-12
  eps=1e-5;fd=(pred(x,[a+eps*b for a,b in zip(p,dj)])-pred(x,[a-eps*b for a,b in zip(p,dj)]))/(2*eps);fe=np.max(abs(fd-lin(x,p,dj)));assert fe<1e-8
  wl=np.linalg.lstsq(l,dy,rcond=1e-12)[0];wr=np.linalg.lstsq(f,dy,rcond=1e-12)[0];wn=unpack(J0.T@np.linalg.solve(J0@J0.T,dy.ravel()),p)
  ae=max(np.max(abs(a-dy)) for a in [l@wl,f@wr,lin(x,p,wn)]);assert ae<1e-10
  (ll,tl,hl),(lb,tb,hb)=adam(x,v,p,[0,1,2],kind='linear',budget=tj)
  (lr,tlr,hlr),_=adam(x,v,p,[2],kind='linear'); re=np.max(abs(lr[2]-(r[2]-p[2])));assert tlr==tr and hlr==hr and re<1e-10
  (dc,td,hd),(db,tdb,hdb)=adam(x,v,p,[0],kind='lift',budget=tj)
  arms={'frozen':(lambda z:pred(z,p),0),'joint':(lambda z:pred(z,j),tj),'readout':(lambda z:pred(z,r),tr),'linear_adam':(lambda z:pred(z,p)+lin(z,p,ll),tl),'linear_budget':(lambda z:pred(z,p)+lin(z,p,lb),tb),'lift_adam':(lambda z:phi(z)@dc[0],td),'lift_budget':(lambda z:phi(z)@db[0],tdb),'oracle_lift':(lambda z:pred(z,p)+phi(z)@wl,0),'oracle_readout':(lambda z:pred(z,p)+feat(z,p)@wr,0),'oracle_ntk':(lambda z:pred(z,p)+lin(z,p,wn),0),'actual_taylor':(lambda z:pred(z,p)+lin(z,p,dj),tj)}
  checks.append(dict(seed=seed,saved_maxerr=err,initial_steps=t0,joint_steps=tj,readout_steps=tr,jacobian_error=je,finite_diff_error=fe,oracle_anchor_error=ae,readout_replay_error=re,quadratic_rank=np.linalg.matrix_rank(l),feature_rank=np.linalg.matrix_rank(f),jac_rank=np.linalg.matrix_rank(J0@J0.T),lift_delta_norm=np.linalg.norm(coef(j)-coef(p)),min_lift_norm=np.linalg.norm(wl)))
  for ang in [.5,.75,1.]:
   z=(np.cos(ang)*x[:N,None]+np.sin(ang)*t).reshape(-1,D);base=pred(z,p);target=pred(z,j);ba,bm=score(base,v[:N],lab);assert np.max(abs(phi(z)@coef(j)-target))<1e-12
   for name,(fn,steps) in arms.items():
    yy=fn(z);ya=fn(x);e=np.sum((ya-v)**2,axis=1);a,m=score(yy,v[:N],lab)
    rows.append(dict(seed=seed,arm=name,angle=ang,steps=steps,hit=bool(stop(e)),old_mse=e[:N].mean(),new_mse=e[N:].mean(),acc=a,delta_acc=a-ba,margin=m,delta_margin=m-bm,drift=rms(yy-base),joint_residual=rms(yy-target),relative_joint_residual=rms(yy-target)/rms(target-base),anchor_joint_residual=rms(ya-yj)))
  print(seed,tj,tr,tl,td,err,flush=True)
 write('results.csv',rows);write('checks.csv',checks)
 summary=[];pairs=[];rng=np.random.default_rng(50699)
 for ang in [.5,.75,1.]:
  for name in arms:
   rs=[r for r in rows if r['angle']==ang and r['arm']==name];summary.append(dict(arm=name,angle=ang,nhit=sum(r['hit'] for r in rs),**{k:np.median([r[k] for r in rs]) for k in ['steps','old_mse','new_mse','acc','delta_acc','margin','delta_margin','drift','joint_residual','relative_joint_residual','anchor_joint_residual']}))
 for a,b in [('joint','readout'),('linear_adam','readout'),('linear_adam','joint'),('linear_budget','joint'),('lift_adam','joint'),('lift_adam','readout'),('oracle_lift','joint'),('oracle_readout','joint'),('oracle_ntk','joint'),('actual_taylor','joint')]:
  aa={r['seed']:r for r in rows if r['angle']==.75 and r['arm']==a};bb={r['seed']:r for r in rows if r['angle']==.75 and r['arm']==b}
  for k in ['acc','margin','drift']:
   z=np.array([aa[s][k]-bb[s][k] for s in aa]);lo,hi=np.quantile(np.median(rng.choice(z,(10000,len(z)),replace=True),axis=1),[.025,.975]);pairs.append(dict(a=a,b=b,metric=k,n=len(z),median=np.median(z),lo=lo,hi=hi,positive=sum(z>0),negative=sum(z<0)))
 write('summary.csv',summary);write('paired.csv',pairs)
 print(json.dumps({'rows':len(rows),'checks':len(checks),'numpy':np.__version__,'saved_verified':saved is not None,'max_saved_error':max(r['saved_maxerr'] for r in checks)}))
if __name__=='__main__': main()
