"""Paired initial benchmark: fixed updates and independently piloted CPU budget."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,csv,json,hashlib,time,math,platform,sys
from pathlib import Path
import numpy as np
import scipy,sklearn
from threadpoolctl import threadpool_limits,threadpool_info
from nma import Config,ManifoldALOPEX,__version__
from nma.learner import softmax,EPS
from nma.baselines import Baseline
from nma.data import load
ARMS=('nma','nma_det','scalar_bia','bp_sgd','adamw')

def metric(model,X,y):
    o=model.predict(X);return float(-np.log(softmax(o)[np.arange(len(y)),y]+EPS).mean()),float((o.argmax(1)==y).mean())
def run(dataset,depth,seed,arm,mode,steps,budget=None,npz=None,width=64):
    X,V,T,y,yv,yt=load(dataset,seed,npz);c=Config(widths=(width,)*(depth-1)+(max(2,width//2),));nclasses=len(np.unique(y))
    model=ManifoldALOPEX(X.shape[1],nclasses,seed,c,deterministic=arm=='nma_det') if arm.startswith('nma') else Baseline(X.shape[1],nclasses,seed,c,arm)
    cap=max(10000,steps*20);batches=np.random.default_rng(seed+10000).integers(len(X),size=(cap,c.batch));cal=np.random.default_rng(seed+20000).permutation(len(X))[:c.calibration]
    elapsed=wall=0.;curves=[];base=dict(dataset=dataset,depth=depth,width=width,seed=seed,arm=arm,mode=mode)
    def record(t):
        ce,acc=metric(model,V,yv);curves.append(dict(**base,step=t,cpu_s=elapsed,validation_ce=ce,validation_acc=acc))
    record(0)
    for t,ids in enumerate(batches):
        start=time.process_time();sw=time.perf_counter();scale=1-.75*(t/max(1,steps-1) if mode=='steps' else min(1,elapsed/budget))
        model.step(X[ids],y[ids],scale,(X[cal],y[cal]) if t==0 else None)
        elapsed+=time.process_time()-start;wall+=time.perf_counter()-sw
        stop=t+1>=steps if mode=='steps' else elapsed>=budget
        if (t+1)%50==0 or stop:record(t+1)
        if stop:break
    if not stop:raise RuntimeError('Budget cap reached')
    ce,acc=metric(model,T,yt);vce,vacc=metric(model,V,yv)
    row=dict(**base,step=t+1,cpu_s=elapsed,wall_s=wall,budget_s=budget,overshoot=elapsed/budget-1 if budget else 0,test_ce=ce,test_acc=acc,validation_ce=vce,validation_acc=vacc,parameters=sum(w.size for w in model.W),calibration_examples=model.calibration_examples,solver_failures=model.fail,extra_replay_forwards=getattr(model,'extra_forwards',0),train_examples=len(X),test_examples=len(T),weight_hash=hashlib.sha256(b''.join(w.tobytes() for w in model.W)).hexdigest())
    return row,curves

def write(path,rows):
    with path.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
    p=argparse.ArgumentParser();p.add_argument('--datasets',nargs='+',default=['digits','synthetic','breast_cancer']);p.add_argument('--depths',nargs='+',type=int,default=[4,8]);p.add_argument('--seeds',nargs='+',type=int,default=[380000,380001,380002]);p.add_argument('--steps',type=int,default=400);p.add_argument('--width',type=int,default=64);p.add_argument('--output',default='results');p.add_argument('--npz');a=p.parse_args();out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    rows=[];curves=[];pilots=[];budgets={}
    with threadpool_limits(limits=1):
        threads=threadpool_info();assert all(x['num_threads']==1 for x in threads)
        for dataset in a.datasets:
            for d in a.depths:
                times=[]
                for seed in (389990,389991,389992):
                    if seed in a.seeds:raise ValueError('Pilot seed overlap')
                    r,_=run(dataset,d,seed,'nma','steps',a.steps,npz=a.npz,width=a.width);times.append(r['cpu_s']);pilots.append(r)
                budget=math.ceil(float(np.median(times))*100)/100;budgets[f'{dataset}:{d}']=budget;print('PILOT',dataset,d,budget,flush=True)
                for seed in a.seeds:
                    order=[(arm,mode) for arm in ARMS for mode in ('steps','budget')];np.random.default_rng(seed+d).shuffle(order)
                    for arm,mode in order:
                        r,c=run(dataset,d,seed,arm,mode,a.steps,budget if mode=='budget' else None,a.npz,a.width);rows.append(r);curves.extend(c)
                    write(out/'runs.csv',rows);write(out/'curves.csv',curves);write(out/'pilots.csv',pilots);print('DONE',dataset,d,seed,flush=True)
        meta=dict(version=__version__,python=sys.version,numpy=np.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,platform=platform.platform(),threadpools=threads,arguments=vars(a),budgets=budgets,notes='Fixed historical baseline rates; not tuned. CPU time excludes evaluation and initial data/model setup; includes calibration and update. Pilots are disjoint from evaluation seeds.')
        (out/'metadata.json').write_text(json.dumps(meta,indent=2))
if __name__=='__main__':main()
