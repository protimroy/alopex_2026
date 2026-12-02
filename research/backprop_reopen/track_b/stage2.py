"""Independent necessary competitive slice; see BR01_STAGE2_LOCK.md."""
import json, sys, time
import numpy as np
import br01 as b

def score(rows):
    return (rows[0]['restricted_mean']+rows[2]['restricted_mean'])/2

def group(variant, alpha, gamma):
    return [b.run(variant, alpha, gamma, m) for m in (.1,1.,10.)]

def main():
    t=time.perf_counter()
    b.X0=np.random.default_rng(20261202).normal(size=(b.N,b.D))
    dev=[]; selected=[]
    for variant in ('B1','B2'):
        options=[]
        for alpha in (.001,.01,.025,.05,.1,.2):
            rows=group(variant,alpha,0.)
            dev.extend(rows)
            if rows[0]['target']==b.N and rows[2]['target']==b.N:
                options.append((score(rows),alpha))
        if options: selected.append((variant,min(options)[1]))
    b.X0=np.random.default_rng(20261203).normal(size=(b.N,b.D))
    oracle=b.run('fixed',0,0,1.)
    candidate=group('B2',.1,.99)
    controls=[group(v,a,0.) for v,a in selected]
    eligible=[r for r in controls if r[0]['target']==b.N and r[2]['target']==b.N]
    best=min(eligible,key=score) if eligible else None
    improvement=1-score(candidate)/score(best) if best else None
    passes=all(r['target']==b.N for r in candidate) and candidate[1]['restricted_mean']<=1.1*oracle['restricted_mean'] and (improvement is not None and improvement>=.05)
    out=dict(seconds=time.perf_counter()-t,dev=dev,selected=selected,oracle=oracle,candidate=candidate,controls=controls,improvement=improvement,decision='MORE_COMPARISONS_REQUIRED' if passes else 'STOP')
    with open(sys.argv[1] if len(sys.argv)>1 else 'stage2_results.json','w') as f: json.dump(out,f,indent=2,allow_nan=False)
    print('selected',selected,'oracle',oracle['restricted_mean'],'improvement',improvement,'decision',out['decision'],'seconds',out['seconds'])
    for rows in [candidate]+controls:
        for r in rows: print(r['variant'],r['alpha'],r['gamma'],r['multiplier'],r['target'],r['nonfinite'],r['censored'],r['restricted_mean'])
if __name__=='__main__':main()
