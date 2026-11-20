"""RESEARCH DIAGNOSTICS ONLY. Reverse-mode oracle never enters FS-2T training."""
from dataclasses import replace
from unittest.mock import patch
import copy,json
from pathlib import Path
import torch
import fs2t_core as f
from hfd_final_core import ResidualMLP,hadamard,forward_only_guard


def run(device='cpu'):
    torch.set_num_threads(2);torch.manual_seed(7);report={}
    cfg=f.FS2TConfig(K=2,rank=16,basis_refresh_every=4,seed=7)
    # The reported out10 / configured rank16 failure, including two refreshes.
    model=ResidualMLP(24,3).to(device);opt=f.FS2TOptimizer(model,cfg)
    x=torch.randn(8,3072,device=device);y=torch.arange(8,device=device)
    hooks_before=sum(len(m._forward_hooks) for m in model.modules())
    for step in range(8):
        before=[p.detach().clone() for p in model.parameters()]
        original=f.measure_site
        def spy(*args,**kwargs):
            assert all(torch.equal(a,b) for a,b in zip(before,model.parameters())),'Parameters mutated before measurement phase ended'
            return original(*args,**kwargs)
        with patch.object(f,'measure_site',spy):z=opt.step(x,y)
        assert torch.isfinite(z).all()
        assert opt.last_counts['perturbed_forwards']==2*cfg.K*len(opt.modules)
        assert opt.forward_evals==(step+1)*(1+2*cfg.K*len(opt.modules))
        for name,space in opt.subspaces.items():
            module=opt.modules[name];r=min(cfg.rank,module.in_features,module.out_features)
            assert space.U.shape==(module.out_features,r) and space.V.shape==(module.in_features,r)
            assert space.C.shape==space.S.shape==(r,r)
            assert torch.isfinite(space.C).all() and torch.isfinite(space.S).all() and (space.S>=0).all()
            torch.testing.assert_close(space.U.T@space.U,torch.eye(r,device=device),atol=2e-5,rtol=2e-5)
        assert all(p.grad is None and not p.requires_grad for p in model.parameters())
    assert hooks_before==sum(len(m._forward_hooks) for m in model.modules())
    report['rank_refresh_and_frozen_measurements']=dict(steps=8,head_rank=opt.subspaces['head'].rank,
        forward_evaluations=opt.forward_evals,exact_expected_count=True,guard_active=True)
    # Rotated/sign-flipped equivalent bases must align identically.
    basis=f.orthobasis(20,6,device,3);q=f.orthobasis(6,6,device,4)
    aligned=f.align_basis(basis@q,basis)
    torch.testing.assert_close(aligned,basis,atol=1e-6,rtol=1e-6)
    report['procrustes_max_error']=(aligned-basis).abs().max().item()
    # Verify S uses updated C squared, and projected evidence identity.
    sub=f.CreditSubspace(10,20,cfg,device,1);g=torch.randn(8,10,device=device);h=torch.randn(8,20,device=device)
    expected_m=sub.U.T@(g.T@h/8)@sub.V
    sub.update(g,h,cfg)
    torch.testing.assert_close(sub.C,(1-cfg.rho)*expected_m,atol=1e-6,rtol=1e-5)
    torch.testing.assert_close(sub.S,(1-cfg.nu)*sub.C.square(),atol=1e-7,rtol=1e-5)
    report['projected_evidence_and_C_squared_scale']=True
    # Full orthogonal directions in FP64 audit finite differences against oracle.
    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__();self.hidden=torch.nn.Linear(3,4);self.head=torch.nn.Linear(4,4)
        def forward(self,x):return self.head(torch.tanh(self.hidden(x)))
    tiny=Tiny().to(device).double();xx=torch.randn(5,3,device=device,dtype=torch.float64);yy=torch.arange(5,device=device)%4
    objective=lambda z,y:torch.nn.functional.cross_entropy(z,y,reduction='none')
    captured={}
    handle=tiny.hidden.register_forward_hook(lambda m,i,o:captured.update(a=o))
    loss=objective(tiny(xx),yy).sum();handle.remove()
    exact=-torch.autograd.grad(loss,captured['a'])[0].detach()  # ORACLE DIAGNOSTIC ONLY
    dirs=(hadamard(4,device).double()*2)[:,None,:].expand(4,5,4)
    measured,_=f.measure_site(tiny,xx,yy,tiny.hidden,captured['a'].detach(),replace(cfg,sigma_rel=0,sigma_min=1e-4),
                             torch.Generator(device=device).manual_seed(3),objective,dirs)
    relative=(measured-exact).norm()/exact.norm()
    assert relative<1e-6,relative.item()
    report['fp64_full_basis_credit_relative_error']=relative.item()
    # Hook removal on an objective exception and no parameter mutation.
    snapshot=[p.detach().clone() for p in tiny.parameters()]
    def fail(z,y):raise RuntimeError('intentional objective failure')
    try:f.measure_site(tiny,xx,yy,tiny.hidden,captured['a'].detach(),cfg,opt.rng,fail)
    except RuntimeError as e:assert str(e)=='intentional objective failure'
    else:raise AssertionError('Exception swallowed')
    assert not tiny.hidden._forward_hooks
    assert all(torch.equal(a,b) for a,b in zip(snapshot,tiny.parameters()))
    report['exception_hook_cleanup']=True
    # Explicitly verify the existing guard blocks reverse entry points.
    try:
        with forward_only_guard():torch.autograd.grad(torch.tensor(1.),torch.tensor(1.))
    except RuntimeError:report['guard_rejects_reverse']=True
    else:raise AssertionError('Guard failed')
    report.update(passed=True,device=device,scope='Implementation/math diagnostics; no CIFAR competitiveness or scalar-verifier validation')
    return report


if __name__=='__main__':
    import sys
    print(json.dumps(run(sys.argv[1] if len(sys.argv)>1 else 'cpu'),indent=2))
