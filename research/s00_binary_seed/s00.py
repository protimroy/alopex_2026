"""S00: one-shot binary seed audit. NumPy only; no MNIST or GPU."""
import argparse
import csv
import hashlib
import itertools
import json
import math
import platform
import subprocess
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np

VERSION = "s00_v1"
HORIZONS = (1, 2, 4, 8, 16, 32, 64)
P_GRID = (.51, .6, .75, .9, .99, .999)
TUNE = tuple(range(100, 105))
EVAL = tuple(range(200, 210))
DONOR = tuple(range(300, 310))
ARMS = ("A", "B", "C", "D", "F1", "F2-stop", "F2-reverse",
        "G-matched", "G-tuned", "G-norm")
CONTROLS = tuple(a for a in ARMS if a != "B")
EPS_FLOOR = 1e-12

@dataclass(frozen=True)
class Case:
    family: str
    d: int
    bulk: float = 1.
    rank: int = 0
    kout: float = 0.
    angle: float = 0.

def unit(x):
    return x / np.linalg.norm(x)

def project(Q, x):
    return Q @ (Q.T @ x)

def rng_for(seed, stream):
    return np.random.default_rng(np.random.SeedSequence([seed, stream]))

def sigmoid(x):
    return .5 * (1. + math.tanh(x / 2.))

def logit(p):
    return math.log(p / (1-p))

def sign_seed(g):
    return np.where(g >= 0., -1., 1.)

class Quadratic:
    # Coordinates are displacements from w0=0. f(x) >= 0.
    def __init__(self, case, seed):
        self.case = case
        d = case.d
        rng = rng_for(seed, 0)
        self.g = unit(rng.normal(size=d))
        self.D = sign_seed(self.g)
        self.Q = np.linalg.qr(np.column_stack((self.g, self.D)), mode="reduced")[0]
        self.diag = np.ones(d)
        self.U = np.empty((d, 0))
        self.mu = np.empty(0)
        if case.family == "Q1":
            self.diag = rng.permutation(np.geomspace(1., case.bulk, d))
        if case.rank:
            z = rng.normal(size=d)
            v = unit(z - project(self.Q, z))
            theta = math.radians(case.angle)
            u = math.cos(theta)*unit(self.D) + math.sin(theta)*v
            cols = [u]
            # Additional dense outliers orthogonal to seed plane and tilted axis.
            basis = np.column_stack((self.Q, v))
            for _ in range(case.rank-1):
                z = rng.normal(size=d)
                z -= project(basis, z)
                z -= project(basis, z)  # reorthogonalize
                z = unit(z)
                cols.append(z)
                basis = np.column_stack((basis, z))
            self.U = np.column_stack(cols)
            self.mu = np.full(case.rank, case.kout)
        self.trace = float(self.diag.sum() + self.mu.sum())
        self.HD = self.mv(self.D)
        self.rho = float(self.D @ self.HD / self.trace)
        self.c = float(-self.g @ self.D)
        self.exploit = self.c / float(self.D @ self.HD)
        # Woodbury solve H e = g, no dense Hessian.
        invg = self.g / self.diag
        if case.rank:
            V = self.U / self.diag[:, None]
            small = np.diag(1/self.mu) + self.U.T @ V
            invg -= V @ np.linalg.solve(small, self.U.T @ invg)
        self.e = invg
        self.f0 = .5*float(self.g @ self.e)
        HQ = np.column_stack([self.mv(q) for q in self.Q.T])
        self.qstar = -np.linalg.solve(self.Q.T @ HQ, self.Q.T @ self.g)
        self.lpar = self.loss(self.Q @ self.qstar)
        gr = self.grad(self.exploit*self.D)
        gp = gr - project(self.Q, gr)
        self.chi_ray = float(np.linalg.norm(gp) / max(np.linalg.norm(gr), EPS_FLOOR))
        # Crossover estimate at ray minimum, nominal p=.75. Diagnostic only.
        self.discover = 2*float(np.linalg.norm(gp))/(math.sqrt(.75)*self.trace)

    def mv(self, x):
        return self.diag*x + self.U @ (self.mu*(self.U.T @ x))

    def grad(self, x):
        return self.g + self.mv(x)

    def loss(self, x):
        z = x + self.e
        return .5*float(z @ self.mv(z))

def cases(full):
    dims = (128, 1024, 12730) if full else (128,)
    for d in dims:
        yield Case("Q0", d)
        for k in ((10., 100.) if full else (10.,)):
            yield Case("Q1", d, bulk=k)
        for r, k in itertools.product((1, 4, 16) if full else (1,),
                                      (10., 100., 1000.) if full else (100.,)):
            for a in ((30., 45.) if full else (30.,)):
                yield Case("Q2", d, rank=r, kout=k, angle=a)
            for a in ((75., 85.) if full else (85.,)):
                yield Case("Q3", d, rank=r, kout=k, angle=a)

def epsilon_grid(qs):
    e = float(np.median([q.exploit for q in qs]))
    z = [q.discover for q in qs if q.discover > e*1e-10]
    vals = [e*v for v in (.125, .5, 1., 2.2)]
    if z:
        c = float(np.median(z))
        vals += [c*v for v in (.25, 1., 4.)]
        vals += list(np.geomspace(min(c, e), max(c, e), 4))
    return sorted(set(float(v) for v in vals if v > 0.))

def run(q, arm, eps, p0, seed, cold_scale, donor=None, horizon=64, diagnostics=True):
    # All arms have h+1 total updates at post-seed horizon h.
    # A uses a cold random update instead of the common gradient step.
    # B/D use identical uniform random numbers for paired comparison.
    r = rng_for(seed, 1)
    cold = rng_for(seed, 2)
    D0 = q.D.copy()
    D = cold.choice((-1., 1.), q.case.d) if arm == "A" else D0.copy()
    x = eps*D
    prev = q.f0
    f = q.loss(x)
    delta = f-prev
    initial_delta = delta
    if arm == "C":
        D = cold.choice((-1., 1.), q.case.d)
    scale = cold_scale if arm == "A" else q.c
    T = eps*scale/logit(p0)
    tau = scale/logit(p0)
    axis = D0.copy()
    s = eps
    p_values, rows = [], []
    cum_curv = 0.
    cum_J = 0.
    for h in range(1, horizon+1):
        p = sigmoid(-delta/T)
        if arm == "D":
            if donor is None or len(donor) < h:
                raise ValueError("missing yoked p")
            p = float(donor[h-1])
        if arm in ("A", "B", "C", "D"):
            D *= np.where(r.random(q.case.d) < p, 1., -1.)
            step = eps*D
        elif arm == "F1":
            step = eps*D0
        elif arm == "F2-stop":
            s = 0. if delta > 0. or s == 0. else eps
            step = s*D0
        elif arm == "F2-reverse":
            if delta > 0.:
                axis = -axis
            step = eps*axis
        elif arm.startswith("G-"):
            # axis is the orientation before the previous signed step.
            if s != 0.:
                axis = math.copysign(1., s)*axis
            arg = (-delta/max(abs(s), EPS_FLOOR)/tau
                   if arm == "G-norm" else -delta/T)
            p = sigmoid(arg)
            s = eps*math.tanh(arg/2.)
            step = s*axis
        else:
            raise ValueError(arm)
        p_values.append(p)
        if diagnostics:
            gp = q.grad(x)
            gp -= project(q.Q, gp)
            perp = step - project(q.Q, step)
            cum_J -= float(gp @ perp)
            cum_curv += float(step @ q.mv(step))
        x += step
        fnew = q.loss(x)
        delta = fnew-f
        f = fnew
        if diagnostics:
            projected = project(q.Q, x)
            overlap = (float(D @ D0/q.case.d) if arm in ("A","B","C","D")
                       else float(step @ D0/(eps*q.case.d)))
            rows.append(dict(h=h, total_updates=h+1, forward_evals=h+2,
                backward_evals=int(arm != "A"), loss=f,
                reduction=(q.f0-f)/q.f0,
                c_perp=q.loss(projected)-f,
                escape=q.lpar-f,
                cum_J=cum_J, cum_curv=cum_curv, p=p,
                seed_overlap=overlap, step_norm=float(np.linalg.norm(step)),
                delta=delta, temperature=T, slope_temperature=tau,
                initial_raw_keep=sigmoid(-initial_delta/T),
                rho=q.rho, chi_ray=q.chi_ray, lpar=q.lpar, f0=q.f0))
    return f/q.f0, p_values, rows

def select(qs, seeds, arm, eps_values, p_values, cold_scale, horizon):
    candidates = []
    for e,p in itertools.product(eps_values,p_values):
        scores = [run(q, arm, e, p, s, cold_scale, horizon=horizon,
                      diagnostics=False)[0] for q,s in zip(qs,seeds)]
        candidates.append((float(np.mean(scores)), e, p))
    return min(candidates), candidates

def verify():
    # Exact enumeration verifies conditional moments and curvature tax.
    D = np.array([1., -1., 1.])
    H = np.array([[2., .3, .1], [.3, 3., .2], [.1, .2, 4.]])
    g = np.array([.3, -.8, 1.])
    e = .13
    for p in (.1, .5, .9):
        flips = np.array(list(itertools.product((-1.,1.), repeat=3)))
        probs = np.prod(np.where(flips == 1., p, 1-p),axis=1)
        X = flips*D
        mean = probs @ X
        cov = (X-mean).T @ (probs[:,None]*(X-mean))
        m = 2*p-1
        np.testing.assert_allclose(mean,m*D,atol=1e-13)
        np.testing.assert_allclose(cov,(1-m*m)*np.eye(3),atol=1e-13)
        f = lambda x: g@x+.5*x@H@x
        np.testing.assert_allclose(probs @ np.array([f(e*x) for x in X])-f(e*mean),
                                   .5*e*e*(1-m*m)*np.trace(H),atol=1e-13)
    for lam in (.8,1.,1.2):
        x=1.
        for _ in range(20000):
            x=math.tanh(lam*x)
        if lam<1: assert x<1e-10
        elif lam==1: np.testing.assert_allclose(x,math.sqrt(3/40000),rtol=.002)
        else: assert x>.1
    for c in [Case("Q0",128), Case("Q1",128,10),
              Case("Q2",128,rank=1,kout=100,angle=30),
              Case("Q3",128,rank=4,kout=100,angle=85)]:
        q=Quadratic(c,101)
        np.testing.assert_allclose(q.grad(-q.e),0.,atol=1e-11)
        np.testing.assert_allclose(q.Q.T@q.Q,np.eye(2),atol=1e-12)
        if c.rank:
            np.testing.assert_allclose(q.U.T@q.U,np.eye(c.rank),atol=1e-12)
            np.testing.assert_allclose(q.U[:,0]@unit(q.D),
                                       math.cos(math.radians(c.angle)),atol=1e-12)
            assert q.lpar>1e-12*q.f0
        if c.family=="Q0":
            assert q.lpar<1e-20
        if c.rank==1:
            np.testing.assert_allclose(q.rho,(1+c.kout*math.cos(math.radians(c.angle))**2)/
                                       (1+c.kout/c.d),rtol=1e-12)
        eps=q.exploit
        p0=.9
        _,ps,b=run(q,"B",eps,p0,201,q.c,horizon=8)
        _,_,d=run(q,"D",eps,p0,201,q.c,donor=ps,horizon=8)
        for br,dr in zip(b,d):
            assert br==dr  # self-yoking only as an exact identity test
        for arm in ARMS:
            _,_,r=run(q,arm,eps,p0,201,q.c,donor=ps,horizon=8)
            assert r[-1]["total_updates"]==9 and r[-1]["forward_evals"]==10
            assert r[-1]["backward_evals"]==int(arm!="A")
            assert all(np.isfinite(v) for row in r for v in row.values())
            if c.family=="Q0":
                assert max(row["c_perp"] for row in r)<1e-12
                assert max(row["escape"] for row in r)<1e-12
        # Calibration remains positive on both sides of first-step overshoot.
        for mult in (.000001,2.,2.2):
            ep=mult*eps
            T=ep*q.c/logit(p0)
            assert T>0
            actual=sigmoid(-(q.loss(ep*q.D)-q.f0)/T)
            if mult<1e-5: np.testing.assert_allclose(actual,p0,atol=1e-6)
            elif mult>2: assert actual<.5
    assert not(set(TUNE)&set(EVAL) or set(DONOR)&set(EVAL) or set(TUNE)&set(DONOR))
    print("S00-A PASS: moments, curvature, ramp, geometry, calibration, yoking, counts, Q0")

def infer(ds, seed):
    # Paired percentile bootstrap (descriptive screening only).
    x=np.asarray(ds)
    r=rng_for(seed,99)
    boot=x[r.integers(0,len(x),size=(4000,len(x)))].mean(axis=1)
    return dict(mean=float(x.mean()), lower=float(np.quantile(boot,.025)),
                upper=float(np.quantile(boot,.975)), n=len(x))

def experiment(out, full, horizon):
    out.mkdir(parents=True,exist_ok=False)
    tuning=[]
    report=[]
    for idx,c in enumerate(cases(full)):
        print("CASE",idx,asdict(c),flush=True)
        qs=[Quadratic(c,s) for s in TUNE]
        scale=float(np.median([q.c for q in qs]))
        es=epsilon_grid(qs)
        pg=P_GRID if full else (.6,.9,.99)
        best,grid=select(qs,TUNE,"B",es,pg,scale,horizon)
        _,eps,p=best
        settings={a:(eps,p) for a in ARMS}
        for value,e,pp in grid:
            tuning.append(dict(case=idx,arm="B",eps=e,p0=pp,mean_final_fraction=value))
        # Tuned controls share B's post-seed position; separate temperature selection.
        for a in ("A","C","G-tuned","G-norm"):
            best_a,grid_a=select(qs,TUNE,a,[eps],P_GRID,scale,horizon)
            settings[a]=(eps,best_a[2])
            for value,e,pp in grid_a:
                tuning.append(dict(case=idx,arm=a,eps=e,p0=pp,mean_final_fraction=value))
        final={a:[] for a in ARMS}
        case_rows=[]
        for seed,donor_seed in zip(EVAL,DONOR):
            q=Quadratic(c,seed)
            dq=Quadratic(c,donor_seed)
            _,donor_p,_=run(dq,"B",eps,p,donor_seed,scale,horizon=horizon,diagnostics=False)
            for a in ARMS:
                e,pp=settings[a]
                _,_,rows=run(q,a,e,pp,seed,scale,donor=donor_p if a=="D" else None,
                             horizon=horizon)
                for row in rows:
                    case_rows.append(dict(case=idx,**asdict(c),seed=seed,arm=a,
                         donor_seed=donor_seed if a=="D" else "",eps=e,p0=pp,**row))
                final[a].append(rows[-1])
        comparisons={}
        for a in CONTROLS:
            comparisons[a]=infer([b["reduction"]-v["reduction"] for b,v in
                                   zip(final["B"],final[a])],idx)
        net=infer([r["c_perp"]/r["f0"] for r in final["B"]],idx)
        yoked=infer([(b["c_perp"]-v["c_perp"])/b["f0"] for b,v in
                     zip(final["B"],final["D"])],idx)
        escape=infer([r["escape"]/r["f0"] for r in final["B"]],idx)
        # Practical 1% of initial objective difference, provisional, no automatic GO.
        passed=(c.family!="Q0" and all(v["lower"]>.01 for v in comparisons.values())
                and net["lower"]>0 and yoked["lower"]>0)
        report.append(dict(case=idx,**asdict(c),eps=eps,p0=p,comparisons=comparisons,
                           net_orthogonal=net,yoked_orthogonal=yoked,escape=escape,
                           candidate_screen=passed))
        print("SCREEN",passed,flush=True)
        with (out/"trajectory.csv").open("a",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(case_rows[0]))
            if idx==0: writer.writeheader()
            writer.writerows(case_rows)
    for name,rows in (("tuning.csv",tuning),):
        with (out/name).open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    (out/"summary.json").write_text(json.dumps(report,indent=2))
    try:
        git=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    except (OSError,subprocess.CalledProcessError):
        git=None
    meta=dict(version=VERSION,full=full,horizon=horizon,tune_seeds=TUNE,
              eval_seeds=EVAL,donor_seeds=DONOR,python=platform.python_version(),
              numpy=np.__version__,git=git,
              source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              screening_only=True,threshold=.01,
              diagnostic_cost="oracle/counterfactual excluded from optimizer counts",
              gradient_baselines="deferred to S02; no engineering claim")
    (out/"metadata.json").write_text(json.dumps(meta,indent=2))
    print("S00-B complete; screen only, no automatic S01 authorization:",out)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("verify","smoke","full"))
    p.add_argument("--out",type=Path)
    args=p.parse_args()
    verify()
    if args.stage!="verify":
        if args.out is None: p.error("--out required for experiment")
        experiment(args.out,args.stage=="full",64 if args.stage=="full" else 8)

if __name__=="__main__":
    main()
