"""NEW research diagnostics; reverse-mode oracle code is confined to this module."""
from pathlib import Path
import sys,json,copy,math,hashlib
from dataclasses import replace
from unittest.mock import patch
import torch
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from forward_cs_control import measure_site_jvp,ForwardCSControl,f,forward_only_guard
import fs2t_audit
import hfd_final_core as c


def relative(a,b):return ((a-b).norm()/b.norm().clamp_min(1e-30)).item()

def run(device):
    torch.set_num_threads(2);torch.manual_seed(1601)
    report=dict(device=device,role='Research diagnostics, not genuine-training oracle credit',tests={})
    report['tests']['fs2t_existing_audit']=fs2t_audit.run(device)
    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__();self.hidden=torch.nn.Linear(3,4);self.head=torch.nn.Linear(4,4)
        def forward(self,x):return self.head(torch.tanh(self.hidden(x)))
    model=Tiny().to(device).double();x=torch.randn(5,3,device=device,dtype=torch.float64);y=torch.arange(5,device=device)%4
    objective=lambda z,y:torch.nn.functional.cross_entropy(z,y,reduction='none')
    captured={};hook=model.hidden.register_forward_hook(lambda m,i,o:captured.update(a=o))
    losses=objective(model(x),y);hook.remove()
    # Diagnostic oracle only. No oracle values are passed into an optimizer.
    oracle=-torch.autograd.grad(losses.sum(),captured['a'])[0].detach()
    preact=captured['a'].detach();model.requires_grad_(False)
    cfg=f.FS2TConfig(K=4,rank=4,seed=1601)
    directions=(c.hadamard(4,device).double()*2)[:,None,:].expand(4,5,4)
    rng=lambda:torch.Generator(device=device).manual_seed(1601)
    jvp,count=measure_site_jvp(model,x,y,model.hidden,preact,cfg,rng(),objective,directions)
    assert relative(jvp,oracle)<1e-10
    rows=[]
    for sigma in [.1,.03,.01,.003,.001,.0001]:
        with forward_only_guard():probe,calls=f.measure_site(model,x,y,model.hidden,preact,replace(cfg,sigma_rel=0,sigma_min=sigma),rng(),objective,directions)
        rows.append(dict(sigma=sigma,relative_error_vs_exact_jvp=relative(probe,jvp),full_model_calls=calls))
    assert rows[-1]['relative_error_vs_exact_jvp']<1e-6
    assert rows[0]['relative_error_vs_exact_jvp']>rows[-1]['relative_error_vs_exact_jvp']*100
    report['tests']['finite_probe_vs_jvp']=dict(jvp_relative_error_vs_oracle=relative(jvp,oracle),jvp_dual_forwards=count,probe_rows=rows,full_rank_for_diagnostic_only=True)
    # Shared sparse direction samples need not recover the entire gradient exactly.
    random_jvp,_=measure_site_jvp(model,x,y,model.hidden,preact,replace(cfg,K=1),rng(),objective)
    report['tests']['one_channel']=dict(credit_relative_error=relative(random_jvp,oracle),interpretation='Exact directional measurement is not exact decoded full credit')
    # Same weights, batches, directions and actuator; only the evidence sensor differs.
    base=Tiny().to(device).requires_grad_(False)
    probes=f.FS2TOptimizer(copy.deepcopy(base),replace(cfg,sigma_rel=0,sigma_min=1e-3,basis_refresh_every=0),objective)
    forwards=ForwardCSControl(copy.deepcopy(base),replace(cfg,sigma_rel=0,sigma_min=1e-3,basis_refresh_every=0),objective)
    xx=x.float();trajectory=[]
    for step in range(8):
        probes.step(xx,y);forwards.step(xx,y)
        pa=torch.cat([p.flatten() for p in probes.model.parameters()]);pb=torch.cat([p.flatten() for p in forwards.model.parameters()])
        trajectory.append(dict(step=step+1,parameter_relative_difference=relative(pa,pb)))
    assert trajectory[-1]['parameter_relative_difference']<.01
    report['tests']['sensor_only_trajectory']=dict(rows=trajectory,basis_refresh=False,scope='Small-radius FP32 perturbation versus exact JVP; not a historical v0.1 replication')
    # CPU/CUDA class control executes refresh with coherent parameters and no reverse APIs.
    refresh=ForwardCSControl(c.ResidualMLP(24,3).to(device),replace(cfg,K=2,rank=16,basis_refresh_every=4))
    xr=torch.randn(8,3072,device=device);yr=torch.arange(8,device=device)
    for i in range(8):
        before=[p.clone() for p in refresh.model.parameters()];original=measure_site_jvp
        def spy(*args,**kw):
            assert all(torch.equal(a,b) for a,b in zip(before,refresh.model.parameters()))
            return original(*args,**kw)
        with patch('forward_cs_control.measure_site_jvp',spy):refresh.step(xr,yr)
    assert refresh.subspaces['head'].rank==10 and refresh.forward_evals==8*(1+2*4)
    report['tests']['forward_cs_guard_and_refresh']=dict(steps=8,head_rank=10,dual_forwards_per_step=8,total_primal_or_dual_forward_calls=refresh.forward_evals,probes=0)
    # Exact counterexample: transport elementwise scale of a constant correlation operator.
    rotation=torch.tensor([[1.,-1.],[1.,1.]],device=device,dtype=torch.float64)/math.sqrt(2)
    C=torch.eye(2,device=device,dtype=torch.float64);S=C.square()
    transported_C=rotation.T@C@rotation
    exact_constant_scale=transported_C.square()
    heuristic=rotation.T.abs()@S@rotation.abs()
    err=relative(heuristic,exact_constant_scale)
    assert err>.9
    report['tests']['scale_transport_counterexample']=dict(relative_error=err,expected_scale=exact_constant_scale.tolist(),heuristic_scale=heuristic.tolist(),conclusion='Absolute-overlap S transport is not exact even for a constant C in an unchanged subspace')
    # Also test the actual Procrustes-aligned, alpha=.25 refresh path (not just
    # an arbitrary rotation that the alignment would cancel).
    cfg_rotation=replace(cfg,rank=2,basis_alpha=.25)
    sub=f.CreditSubspace(3,3,cfg_rotation,device,1601)
    old=torch.eye(3,device=device)[:,:2]
    sub.U=old.clone();sub.V=old.clone();sub.C=torch.eye(2,device=device);sub.S=torch.eye(2,device=device)
    mix=torch.tensor([[1.,-1.],[1.,1.]],device=device)/math.sqrt(2)
    principal=old@mix
    target=principal.clone();target[:,0]=.5*principal[:,0]+math.sqrt(.75)*torch.tensor([0.,0.,1.],device=device)
    target=target@mix.T;G=target@target.T
    h=torch.eye(3,device=device)*math.sqrt(3);g=G.T*math.sqrt(3)
    sub.refresh(g,h,cfg_rotation)
    ru=old.T@sub.U;rv=old.T@sub.V
    exact_C=ru.T@torch.eye(2,device=device)@rv
    exact_S=exact_C.square()
    assert relative(sub.C,exact_C)<1e-5
    aligned_error=relative(sub.S,exact_S)
    assert aligned_error>1e-4
    report['tests']['actual_aligned_scale_transport']=dict(relative_error=aligned_error,
        expected_scale=exact_S.tolist(),heuristic_scale=sub.S.tolist(),basis_alpha=.25,
        scope='Actual repaired CreditSubspace.refresh with aligned QR and common rank; old constant-C scale',
        conclusion='Procrustes alignment does not make the S transport an exact second-moment transform')
    # C/S scale distinguishes persistent correlation from raw evidence-square normalization.
    C=0.;S=0.;rawS=0.;memory=[]
    for M in [1.,-1.]*50:
        C=.95*C+.05*M;S=.99*S+.01*C*C;rawS=.99*rawS+.01*M*M
        memory.append(dict(C=C,S=S,rawS=rawS))
    assert S<rawS/100
    report['tests']['two_timescales']=dict(final=memory[-1],conclusion='S tracks updated C squared; it is not Adam/raw-M-squared normalization')
    # A shared mean Jacobian cannot represent cancelling example-specific credit.
    jacobians=torch.tensor([[[1.],[0.]],[[-1.],[0.]]],device=device)
    mean_prior=jacobians.mean(0);e=torch.ones(2,1,device=device)
    prediction=e@mean_prior.T;truth=torch.bmm(jacobians,e[:,:,None]).squeeze(-1)
    assert prediction.norm()==0 and truth.norm()>0
    report['tests']['shared_prior_counterexample']=dict(relative_error=relative(prediction,truth),scope='Expressivity counterexample, not a measurement of its prevalence on CIFAR',conclusion='Even an exact mean prior can miss example-dependent true credit')
    report['passed']=True
    return report

if __name__=='__main__':
    device=sys.argv[1] if len(sys.argv)>1 else 'cpu'
    path=ROOT/'results'/f'math_{device}.json';path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(dict(passed=False,device=device,status='running'),indent=2))
    try:
        result=run(device);result['sources']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),ROOT/'forward_cs_control.py']}
        path.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps(result,indent=2))
    except Exception as e:
        path.write_text(json.dumps(dict(passed=False,device=device,error=str(e)),indent=2));raise
