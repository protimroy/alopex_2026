"""FS-2T repair reference: independent site probes, synchronous parameter commit.

No reverse-mode credit. This is a new repaired reference, not a validated quality
result. Elementwise scale transport under basis rotation remains heuristic.
"""
from dataclasses import dataclass
import math
import torch
import torch.nn.functional as F
from hfd_final_core import forward_only_guard

@dataclass(frozen=True)
class FS2TConfig:
    K:int=4
    sigma_rel:float=.03
    sigma_min:float=1e-4
    rho:float=.95
    nu:float=.99
    u_max:float=.08
    eps:float=1e-8
    rank:int=64
    basis_refresh_every:int=8
    basis_alpha:float=.25
    lambda_persistent:float=1.
    lambda_transient:float=1.
    lr:float=.05
    label_smoothing:float=.05
    seed:int=1519

    def __post_init__(self):
        if self.K<1 or self.rank<1 or self.sigma_rel<0 or self.sigma_min<=0:raise ValueError('Invalid probe/rank configuration')
        if not 0<=self.rho<1 or not 0<=self.nu<1 or not 0<=self.basis_alpha<=1:raise ValueError('Invalid memory/basis rate')
        if self.basis_refresh_every<0 or self.lr<0 or self.eps<=0 or self.u_max<=0:raise ValueError('Invalid update configuration')
        if not 0<=self.label_smoothing<=1:raise ValueError('Invalid smoothing')


def orthobasis(n,r,device,seed):
    rng=torch.Generator().manual_seed(seed)
    q,_=torch.linalg.qr(torch.randn(n,r,generator=rng),mode='reduced')
    return q.to(device)


@torch.no_grad()
def align_basis(candidate,reference):
    """Orthogonal Procrustes: remove arbitrary orientation before blending."""
    u,_,vh=torch.linalg.svd(candidate.T@reference,full_matrices=False)
    return candidate@(u@vh)


class CreditSubspace:
    def __init__(self,out_dim,in_dim,cfg,device,seed):
        self.rank=min(cfg.rank,out_dim,in_dim)
        self.U=orthobasis(out_dim,self.rank,device,seed)
        self.V=orthobasis(in_dim,self.rank,device,seed+1)
        self.C=torch.zeros(self.rank,self.rank,device=device)
        self.S=torch.zeros_like(self.C)

    @torch.no_grad()
    def refresh(self,g,h,cfg):
        g,h=g.float(),h.float();b=len(h)
        uc,_=torch.linalg.qr(g.T@(h@self.V)/b,mode='reduced')
        vc,_=torch.linalg.qr(h.T@(g@self.U)/b,mode='reduced')
        uc=align_basis(uc,self.U);vc=align_basis(vc,self.V)
        un,_=torch.linalg.qr((1-cfg.basis_alpha)*self.U+cfg.basis_alpha*uc,mode='reduced')
        vn,_=torch.linalg.qr((1-cfg.basis_alpha)*self.V+cfg.basis_alpha*vc,mode='reduced')
        # Align the final QR too: its column signs are also arbitrary.
        un=align_basis(un,self.U);vn=align_basis(vn,self.V)
        ru=self.U.T@un;rv=self.V.T@vn
        self.C=ru.T@self.C@rv
        # Retained heuristic, NOT exact second-moment/covariance transport.
        self.S=(ru.T.abs()@self.S@rv.abs()).clamp_min(0)
        self.U,self.V=un,vn

    @torch.no_grad()
    def update(self,g,h,cfg):
        g,h=g.float(),h.float();e=(g@self.U).T@(h@self.V)/len(h)
        self.C.mul_(cfg.rho).add_(e,alpha=1-cfg.rho)
        self.S.mul_(cfg.nu).addcmul_(self.C,self.C,value=1-cfg.nu)
        p=(self.C/(self.S.sqrt()+cfg.eps)).clamp(-cfg.u_max,cfg.u_max)
        return self.U@p@self.V.T


def model_forward(model,x):
    if hasattr(model,'forward_with_cache'):return model.forward_with_cache(x)[0]
    return model(x)


@torch.no_grad()
def capture_linear_cache(model,x):
    cache={};handles=[]
    def capture(name):
        def hook(module,inputs,out):
            if name in cache:raise ValueError('Reused linear modules need an explicit site-indexed adapter')
            cache[name]=(inputs[0].detach(),out.detach())
        return hook
    try:
        for name,module in model.named_modules():
            if isinstance(module,torch.nn.Linear):handles.append(module.register_forward_hook(capture(name)))
        logits=model_forward(model,x)
    finally:
        for handle in handles:handle.remove()
    if any(h.ndim!=2 or a.ndim!=2 for h,a in cache.values()):raise ValueError('Reference supports 2D MLP linear sites only')
    return logits,cache


@torch.no_grad()
def measure_site(model,x,y,module,preact,cfg,rng,objective,directions=None):
    """Per-example descent credit. Independent site probes; weights never mutate."""
    dtype=torch.float64 if preact.dtype==torch.float64 else torch.float32
    sigma=max(cfg.sigma_min,cfg.sigma_rel*preact.to(dtype).square().mean().sqrt().item())
    credit=torch.zeros_like(preact,dtype=dtype);count=cfg.K if directions is None else len(directions)
    if count<1:raise ValueError('At least one direction required')
    def evaluate(delta):
        handle=module.register_forward_hook(lambda mod,inp,out:out+delta.to(out.dtype))
        try:loss=objective(model_forward(model,x),y)
        finally:handle.remove()
        if loss.shape!=(len(x),):raise ValueError('Objective must return one scalar per example; aggregate-only rewards need a separate estimator')
        if not torch.isfinite(loss).all():raise FloatingPointError('Nonfinite probe objective')
        return loss.to(dtype)
    for k in range(count):
        xi=(torch.randint(0,2,preact.shape,device=preact.device,generator=rng)*2-1).to(dtype) if directions is None else directions[k].to(dtype)
        if xi.shape!=preact.shape:raise ValueError('Probe direction shape mismatch')
        plus=evaluate(sigma*xi);minus=evaluate(-sigma*xi)
        credit.add_(((minus-plus)/(2*sigma))[:,None]*xi)
    return credit/count,2*count


class FS2TOptimizer:
    def __init__(self,model,cfg=FS2TConfig(),objective=None):
        self.model=model;model.requires_grad_(False);self.cfg=cfg;self.steps=0
        self.modules={n:m for n,m in model.named_modules() if isinstance(m,torch.nn.Linear)}
        self.subspaces={n:CreditSubspace(m.out_features,m.in_features,cfg,m.weight.device,1000+17*i)
                        for i,(n,m) in enumerate(self.modules.items())}
        self.rng=torch.Generator(device=next(model.parameters()).device).manual_seed(cfg.seed+7919)
        self.objective=objective or (lambda z,y:F.cross_entropy(z.float(),y,reduction='none',label_smoothing=cfg.label_smoothing))
        self.forward_evals=0;self.last_counts={}

    def step(self,x,y,lr=None):
        with forward_only_guard():
            logits,cache=capture_linear_cache(self.model,x)
            if cache.keys()!=self.modules.keys():raise ValueError('All optimized linear sites must execute exactly once')
            signals={};evals=1
            # Complete ALL measurements at theta_t before any parameter update.
            for name,module in self.modules.items():
                signals[name],calls=measure_site(self.model,x,y,module,cache[name][1],self.cfg,self.rng,self.objective)
                evals+=calls
            next_step=self.steps+1;updates=[]
            for name,module in self.modules.items():
                g=signals[name];h=cache[name][0];subspace=self.subspaces[name]
                if self.cfg.basis_refresh_every and next_step%self.cfg.basis_refresh_every==0:subspace.refresh(g,h,self.cfg)
                persistent=subspace.update(g,h,self.cfg)
                fresh=(g.float()/(g.float().square().mean().sqrt()+self.cfg.eps)).clamp(-self.cfg.u_max,self.cfg.u_max)
                transient=fresh.T@h.float()/len(h)
                dw=self.cfg.lambda_persistent*persistent+self.cfg.lambda_transient*transient
                db=self.cfg.lambda_transient*fresh.mean(0)
                if not torch.isfinite(dw).all() or not torch.isfinite(db).all():raise FloatingPointError('Nonfinite FS-2T update')
                updates.append((module,dw,db))
            gain=self.cfg.lr if lr is None else lr
            for module,dw,db in updates:
                module.weight.add_(gain*dw.to(module.weight.dtype))
                if module.bias is not None:module.bias.add_(gain*db.to(module.bias.dtype))
            self.steps=next_step;self.forward_evals+=evals
            self.last_counts=dict(base_forwards=1,perturbed_forwards=evals-1,optimized_sites=len(self.modules),
                                  pairs_per_site=self.cfg.K)
            assert all(p.grad is None and not p.requires_grad for p in self.model.parameters())
            return logits
