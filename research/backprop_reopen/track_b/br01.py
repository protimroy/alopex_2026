"""B-R01 stage 1: sequential hard gate, see BR01_LOCK.md."""
import json, math, sys, time
import numpy as np

N, D, CAP = 20, 20, 10000
H = np.geomspace(1., 1000., D)
ETA = 4/(math.sqrt(1000)+1)**2
BETA = ((math.sqrt(1000)-1)/(math.sqrt(1000)+1))**2
X0 = np.random.default_rng(20261201).normal(size=(N,D))

def run(variant, alpha, gamma, multiplier):
    x = X0.copy(); v = np.zeros_like(x)
    phi = np.full(N, math.log(ETA*multiplier))
    initial = .5*np.sum(H*x*x, axis=1)
    peak = np.ones(N); calls = np.full(N,CAP,dtype=int)
    status = np.full(N,'censored',dtype='<U12')
    mean = np.zeros(N); second = np.zeros(N); history = np.zeros(N)
    prev_g = np.zeros_like(x); prev_s = np.zeros_like(x)
    active = np.ones(N,dtype=bool)
    with np.errstate(over='ignore', invalid='ignore', divide='ignore', under='ignore'):
        for t in range(CAP):
            i = np.flatnonzero(active)
            if not len(i): break
            g = x[i]*H
            if t and variant != 'fixed':
                c = np.sum(g*prev_s[i],axis=1)
                if variant == 'B0':
                    mean[i] = gamma*mean[i]+(1-gamma)*c
                    second[i] = gamma*second[i]+(1-gamma)*c*c
                    signal = mean[i]/np.maximum(np.sqrt(second[i]),1e-30)
                else:
                    scale = np.linalg.norm(prev_g[i],axis=1)
                    if variant == 'B2': scale = np.maximum(scale,np.sqrt(history[i]))
                    q = c/(scale*np.linalg.norm(prev_s[i],axis=1)+1e-30)
                    mean[i] = gamma*mean[i]+(1-gamma)*q
                    signal = mean[i]
                phi[i] = np.clip(phi[i]-alpha*np.tanh(signal),-20,5)
                good = np.isfinite(phi[i]) & np.isfinite(mean[i]) & np.isfinite(second[i]) & np.isfinite(signal)
                bad = i[~good]; status[bad]='nonfinite'; active[bad]=False; calls[bad]=t+1
                i=i[good]; g=g[good]
            if not len(i): continue
            if variant == 'B2':
                gn2 = np.sum(g*g,axis=1)
                history[i] = gn2 if t==0 else .9*history[i]+.1*gn2
            v[i] = BETA*v[i]+g
            y = x[i]-np.exp(phi[i,None])*v[i]
            prev_g[i]=g; prev_s[i]=y-x[i]; x[i]=y
            ratio = .5*np.sum(H*y*y,axis=1)/initial[i]
            good = np.isfinite(ratio) & np.isfinite(history[i])
            peak[i] = np.maximum(peak[i],np.where(good,ratio,np.inf))
            bad=i[~good]; status[bad]='nonfinite'; active[bad]=False; calls[bad]=t+1
            hit=i[good & (ratio<=1e-6)]; status[hit]='target'; active[hit]=False; calls[hit]=t+1
    restricted = np.where(status=='target',calls,CAP)
    return dict(variant=variant,alpha=alpha,gamma=gamma,multiplier=multiplier,
                target=int(np.sum(status=='target')),nonfinite=int(np.sum(status=='nonfinite')),
                censored=int(np.sum(status=='censored')),restricted_mean=float(np.mean(restricted)),
                cases=[dict(seed_index=j,status=str(status[j]),calls=int(calls[j]),peak_ratio=float(peak[j]) if np.isfinite(peak[j]) else None,final_lr=float(np.exp(phi[j])) if np.isfinite(phi[j]) else None) for j in range(N)])

def main():
    start=time.perf_counter(); oracle=run('fixed',0,0,1.)
    rows=[oracle]; survivors=[]
    for variant in ('B0','B1','B2'):
        for alpha in (.001,.01,.1):
            for gamma in (.9,.99):
                group=[run(variant,alpha,gamma,m) for m in (.1,1.,10.)]
                rows.extend(group)
                if all(r['target']==N for r in group) and group[1]['restricted_mean']<=1.1*oracle['restricted_mean']:
                    survivors.append(dict(variant=variant,alpha=alpha,gamma=gamma))
    out=dict(eta=ETA,beta=BETA,numpy=np.__version__,seconds=time.perf_counter()-start,rows=rows,survivors=survivors,decision='STOP' if not survivors else 'STAGE_2_REQUIRED')
    with open(sys.argv[1] if len(sys.argv)>1 else 'br01_results.json','w') as f: json.dump(out,f,indent=2,allow_nan=False)
    print('oracle',oracle['restricted_mean'],'survivors',survivors,'seconds',out['seconds'])
    for r in rows: print(r['variant'],r['alpha'],r['gamma'],r['multiplier'],r['target'],r['nonfinite'],r['censored'],r['restricted_mean'])
if __name__=='__main__': main()
