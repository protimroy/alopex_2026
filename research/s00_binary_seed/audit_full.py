"""Retrospective S00-B audit; never updates a parameter or reruns an optimizer."""
import argparse
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from s00 import ARMS, Case, Quadratic, infer

def main():
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    m = json.loads((args.run / "metadata.json").read_text())
    summary = json.loads((args.run / "summary.json").read_text())
    digest = hashlib.sha256(Path(__file__).with_name("s00.py").read_bytes()).hexdigest()
    if digest != m["source_sha256"]:
        raise ValueError("s00.py hash differs from recorded experiment")
    if not m["full"] or m["horizon"] != 64:
        raise ValueError("expected full 64-step S00-B experiment")
    if m["numpy"] != np.__version__:
        raise ValueError("use recorded NumPy version for exact geometry regeneration")
    ids = [v["case"] for v in summary]
    if len(ids) != 117 or len(set(ids)) != 117:
        raise ValueError("expected 117 distinct cases")
    geometry = {v["case"]: Case(**{k:v[k] for k in
                ("family","d","bulk","rank","kout","angle")}) for v in summary}
    seeds = m["eval_seeds"]
    donors = dict(zip(seeds, m["donor_seeds"]))
    if len(seeds)!=10 or len(donors)!=10 or len(set(m["donor_seeds"]))!=10 or any(
        set(m[a]) & set(m[b]) for a,b in (
            ("tune_seeds","eval_seeds"),("tune_seeds","donor_seeds"),("eval_seeds","donor_seeds"))):
        raise ValueError("unexpected split")
    arms = set(ARMS)
    masks = {}
    final = {}
    count = 0
    path = args.run / "trajectory.csv.gz"
    if not path.exists():
        path = args.run / "trajectory.csv"
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="") as f:
        for r in csv.DictReader(f):
            c,seed,h = (int(r[k]) for k in ("case","seed","h"))
            a = r["arm"]
            if c not in geometry or seed not in seeds or a not in arms or not 1<=h<=64:
                raise ValueError("unexpected row identifier")
            key = c,seed,a
            bit = 1<<(h-1)
            if masks.get(key,0)&bit:
                raise ValueError("duplicate record")
            masks[key] = masks.get(key,0)|bit
            if (int(r["total_updates"]),int(r["forward_evals"]),int(r["backward_evals"])) != (
                    h+1,h+2,int(a!="A")):
                raise ValueError("evaluation count mismatch")
            if a=="D" and int(r["donor_seed"])!=donors[seed]:
                raise ValueError("donor mismatch")
            for k in ("loss","f0","reduction","c_perp","escape","rho","chi_ray","lpar","p","seed_overlap"):
                if not math.isfinite(float(r[k])):
                    raise ValueError("nonfinite "+k)
            if geometry[c].family=="Q0" and max(float(r["c_perp"]),float(r["escape"]))>1e-12:
                raise ValueError("Q0 negative-control violation")
            if h==64:
                final[key]=r
            count+=1
    expected=len(ids)*len(seeds)*len(arms)*64
    if count!=expected or len(masks)*64!=expected or any(v!=(1<<64)-1 for v in masks.values()):
        raise ValueError("incomplete trajectory coverage")
    results=[]
    pairs=[]
    for case in summary:
        i=case["case"]
        vals=[]
        for seed in seeds:
            q=Quadratic(geometry[i],seed)
            r=final[i,seed,"B"]
            f=float(r["loss"])
            for k,v in (("f0",q.f0),("lpar",q.lpar),("rho",q.rho)):
                np.testing.assert_allclose(float(r[k]),v,rtol=1e-9,atol=1e-12)
            # Exact best objective along the original signed seed; includes the seed point.
            ray=q.loss(q.exploit*q.D)
            gdir=-q.g
            scalar=-float(q.g@gdir)/float(gdir@q.mv(gdir))
            raw_ray=q.loss(scalar*gdir)
            assert q.lpar<=min(ray,raw_ray)+1e-12
            v=dict(seed=seed,case=i,binary_ray_advantage=(ray-f)/q.f0,
                   raw_gradient_ray_advantage=(raw_ray-f)/q.f0,
                   plane_advantage=(q.lpar-f)/q.f0,
                   b_reduction=(q.f0-f)/q.f0,
                   net_orthogonal=float(r["c_perp"])/q.f0)
            pairs.append(v)
            vals.append(v)
        out=dict(case=i,**{k:case[k] for k in ("family","d","rank","kout","angle","p0","candidate_screen")})
        for k in ("binary_ray_advantage","raw_gradient_ray_advantage","plane_advantage","b_reduction","net_orthogonal"):
            out[k]=infer([v[k] for v in vals],i)
        results.append(out)
    args.out.mkdir(parents=True,exist_ok=False)
    (args.out/"ray_audit.json").write_text(json.dumps(results,indent=2))
    with (args.out/"paired.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(pairs[0]))
        w.writeheader()
        w.writerows(pairs)
    report=dict(records=count,unique_trajectories=len(masks),source_sha256=digest,
                candidate_count=sum(v["candidate_screen"] for v in results),
                candidates_beating_binary_ray=sum(v["candidate_screen"] and v["binary_ray_advantage"]["lower"]>.01 for v in results),
                candidates_beating_raw_gradient_ray=sum(v["candidate_screen"] and v["raw_gradient_ray_advantage"]["lower"]>.01 for v in results),
                candidates_beating_both_rays=sum(v["candidate_screen"] and min(v["binary_ray_advantage"]["lower"],v["raw_gradient_ray_advantage"]["lower"])>.01 for v in results),
                plane_escape_count=sum(v["plane_advantage"]["lower"]>0 for v in results),
                exploratory_only=True)
    (args.out/"audit_metadata.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
    for v in results:
        if v["candidate_screen"]:
            print(v["case"],v["d"],"binary ray",v["binary_ray_advantage"],
                  "raw ray",v["raw_gradient_ray_advantage"])
if __name__=="__main__":
    main()
