"""Fused FP32 primal/cache kernels. No reverse-mode implementation in this module."""
import math
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice
import hfd_final_core as c
from hfd_batched_core import BatchedGraphHFDOptimizer, batched_gradients_and_learn


@triton.jit
def activation_kernel(V,E,T,H,O,D,N:tl.constexpr,S:tl.constexpr,RES:tl.constexpr,B:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B);mask=i<N
    out=tl.load(V+i,mask,other=0)
    erf=tl.load(E+i,mask,other=0);term=tl.load(T+i,mask,other=0)
    # Preserve the eager pointwise operation order and disable contraction.
    d=(.5*(1.+erf))+term
    if RES:out=tl.load(H+i,mask,other=0)+S*out
    tl.store(O+i,out,mask);tl.store(D+i,d,mask)


@triton.jit
def norm_kernel(X,Y,R,W:tl.constexpr,B:tl.constexpr):
    row=tl.program_id(0);j=tl.arange(0,B);mask=j<W
    x=tl.load(X+row*W+j,mask,other=0)
    mean=tl.sum(x,0)/W
    xc=tl.where(mask,x-mean,0.)
    var=tl.sum(xc*xc,0)/W;inv=libdevice.rsqrt(var+1.e-5)
    tl.store(Y+row*W+j,xc*inv,mask);tl.store(R+row,inv)


def activation(a,h=None,scale=1.,emulate=False):
    if emulate:
        out=torch.nn.functional.gelu(a)
        return (out if h is None else h+scale*out),c.gelu_prime(a)
    assert a.is_cuda and a.dtype==torch.float32 and a.is_contiguous()
    value=torch.nn.functional.gelu(a)
    erf=torch.erf(a/c.SQRT_2)
    term=a*torch.exp(-.5*a*a)/c.SQRT_2PI
    out=torch.empty_like(a);deriv=torch.empty_like(a)
    activation_kernel[(triton.cdiv(a.numel(),256),)](value,erf,term,a if h is None else h,out,deriv,a.numel(),scale,h is not None,256,enable_fp_fusion=False)
    return out,deriv


def normalize(x,emulate=False):
    if emulate:return c.ln_cache(x)
    assert x.is_cuda and x.dtype==torch.float32 and x.is_contiguous()
    out=torch.empty_like(x);inv=torch.empty((len(x),1),device=x.device)
    norm_kernel[(len(x),)](x,out,inv,x.shape[1],triton.next_power_of_2(x.shape[1]),num_warps=4,enable_fp_fusion=False)
    return out,inv


@torch.no_grad()
def primal_cache(model,images,targets,emulate=False):
    x=images.flatten(1);a=model.inp(x);h,d=activation(a,emulate=emulate)
    inputs=[x];preacts=[a];derivs=[d];norms=[]
    for block in model.blocks:
        u,inv=c.ln_cache(h);norms.append((u,inv));a=block(u)
        h,d=activation(a,h,model.res_scale,emulate)
        inputs.append(u);preacts.append(a);derivs.append(d)
    u,inv=c.ln_cache(h);logits=model.head(u)
    p=torch.softmax(logits,-1);q=torch.full_like(p,c.LABEL_SMOOTHING/10.)
    q[torch.arange(len(targets),device=targets.device),targets]+=1.-c.LABEL_SMOOTHING
    return dict(local_inputs=inputs,preacts=preacts,gelu_derivs=derivs,ln_caches=norms,
                head_ln=(u,inv),uhead=u,logits=logits,lossgrad=p-q)


class PrimalGraphHFDOptimizer(BatchedGraphHFDOptimizer):
    def _body(self):
        cache=primal_cache(self.model,self.static_images,self.static_targets)
        measurements=self.transport(self.model,cache,self.static_directions,self.static_indices)
        self.last_grads=batched_gradients_and_learn(self.model,self.credit,self.prior_bank,cache,
                                                  self.static_directions,measurements,self.static_indices)
        self.actuator.apply(self.last_grads);self.logits=cache['logits']
