"""REVERSE-MODE ADAMW CONTROL ONLY: matched fused primal with explicit backward."""
import types
import torch
import triton
import triton.language as tl
from hfd_primal_core import activation,normalize


@triton.jit
def activation_backward(G,D,O,N:tl.constexpr,S:tl.constexpr,B:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B);mask=i<N
    g=tl.load(G+i,mask,other=0);d=tl.load(D+i,mask,other=0)
    tl.store(O+i,(g*S)*d,mask)


@triton.jit
def norm_backward(G,Y,R,O,W:tl.constexpr,B:tl.constexpr):
    row=tl.program_id(0);j=tl.arange(0,B);mask=j<W
    g=tl.load(G+row*W+j,mask,other=0);y=tl.load(Y+row*W+j,mask,other=0)
    inv=tl.load(R+row)
    out=inv*(g-tl.sum(g,0)/W-y*(tl.sum(g*y,0)/W))
    tl.store(O+row*W+j,out,mask)


class Activation(torch.autograd.Function):
    @staticmethod
    def forward(ctx,a,h,scale):
        out,d=activation(a,h,scale);ctx.save_for_backward(d);ctx.scale=scale;ctx.res=h is not None
        return out
    @staticmethod
    def backward(ctx,g):
        d,=ctx.saved_tensors;g=g.contiguous();da=torch.empty_like(g)
        activation_backward[(triton.cdiv(g.numel(),256),)](g,d,da,g.numel(),ctx.scale,256,enable_fp_fusion=False)
        return da,g if ctx.res else None,None


class Normalize(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x):
        y,r=normalize(x);ctx.save_for_backward(y,r);return y
    @staticmethod
    def backward(ctx,g):
        y,r=ctx.saved_tensors;g=g.contiguous();dx=torch.empty_like(g)
        norm_backward[(len(g),)](g,y,r,dx,g.shape[1],triton.next_power_of_2(g.shape[1]),num_warps=4,enable_fp_fusion=False)
        return dx


def forward(model,images):
    h=Activation.apply(model.inp(images.flatten(1)),None,1.)
    for block in model.blocks:h=Activation.apply(block(torch.nn.functional.layer_norm(h,(model.width,))),h,model.res_scale)
    return model.head(torch.nn.functional.layer_norm(h,(model.width,)))


def install(model):
    model.forward=types.MethodType(forward,model)
    return model
