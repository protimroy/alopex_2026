"""NEW mechanism control, NOT a reconstruction claim about historical HFD v0.1.

Keep repaired FS-2T state and actuator; replace independent site finite probes by
exact per-example forward JVPs along the same Rademacher direction stream.
"""
import sys
from pathlib import Path
import torch
import torch._dynamo  # Initialize function registry before the reverse-API guard patches entrypoints.
ROOT=Path(__file__).resolve().parent
SRC=ROOT/'backprop_free_v1/current_experimentation'
sys.path[:0]=[str(SRC),str(SRC/'backprop_free_pair')]
import fs2t_core as f
from hfd_final_core import forward_only_guard


def measure_site_jvp(model,x,y,module,preact,cfg,rng,objective,directions=None):
    count=cfg.K if directions is None else len(directions)
    dtype=torch.float64 if preact.dtype==torch.float64 else torch.float32
    credit=torch.zeros_like(preact,dtype=dtype)
    def objective_at(delta):
        hook=module.register_forward_hook(lambda mod,inp,out:out+delta.to(out.dtype))
        try:return objective(f.model_forward(model,x),y)
        finally:hook.remove()
    with forward_only_guard():
        for k in range(count):
            xi=(torch.randint(0,2,preact.shape,device=preact.device,generator=rng)*2-1).to(dtype) if directions is None else directions[k].to(dtype)
            value,directional=torch.func.jvp(objective_at,(torch.zeros_like(preact),),(xi.to(preact.dtype),))
            if value.shape!=(len(x),):raise ValueError('Per-example objective required')
            if not torch.isfinite(directional).all():raise FloatingPointError('Nonfinite JVP')
            credit.add_(-directional.to(dtype)[:,None]*xi)
    return credit/count,count


class ForwardCSControl(f.FS2TOptimizer):
    """All probes replaced by exact forward derivatives; C/S dynamics unchanged."""
    def step(self,x,y,lr=None):
        with forward_only_guard():
            logits,cache=f.capture_linear_cache(self.model,x)
            if cache.keys()!=self.modules.keys():raise ValueError('Every site must execute once')
            signals={};dual_calls=0
            for name,module in self.modules.items():
                signals[name],calls=measure_site_jvp(self.model,x,y,module,cache[name][1],self.cfg,self.rng,self.objective)
                dual_calls+=calls
            next_step=self.steps+1;updates=[]
            for name,module in self.modules.items():
                g=signals[name];h=cache[name][0];subspace=self.subspaces[name]
                if self.cfg.basis_refresh_every and next_step%self.cfg.basis_refresh_every==0:subspace.refresh(g,h,self.cfg)
                persistent=subspace.update(g,h,self.cfg)
                fresh=(g.float()/(g.float().square().mean().sqrt()+self.cfg.eps)).clamp(-self.cfg.u_max,self.cfg.u_max)
                transient=fresh.T@h.float()/len(h)
                dw=self.cfg.lambda_persistent*persistent+self.cfg.lambda_transient*transient
                db=self.cfg.lambda_transient*fresh.mean(0)
                if not torch.isfinite(dw).all() or not torch.isfinite(db).all():raise FloatingPointError('Nonfinite update')
                updates.append((module,dw,db))
            gain=self.cfg.lr if lr is None else lr
            for module,dw,db in updates:
                module.weight.add_(gain*dw.to(module.weight.dtype))
                if module.bias is not None:module.bias.add_(gain*db.to(module.bias.dtype))
            self.steps=next_step;self.forward_evals+=1+dual_calls
            self.last_counts=dict(base_forwards=1,perturbed_forwards=0,dual_forward_evaluations=dual_calls,
                                  optimized_sites=len(self.modules),directions_per_site=self.cfg.K)
            assert all(p.grad is None and not p.requires_grad for p in self.model.parameters())
            return logits
