"""Fused FP32 HFD Adam actuator. No reverse-mode credit or precision-policy change."""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice
from hfd_graph_core import TensorControlledAdam
from hfd_lookahead_core import LookaheadGraphHFDOptimizer


@triton.jit
def adam_fp32(P,G,M,V,C,N:tl.constexpr,B1:tl.constexpr,B2:tl.constexpr,
              EPS:tl.constexpr,DECAY:tl.constexpr,BLOCK:tl.constexpr):
    i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK);mask=i<N
    p=tl.load(P+i,mask,other=0);g=tl.load(G+i,mask,other=0)
    m=tl.load(M+i,mask,other=0);v=tl.load(V+i,mask,other=0)
    lr=tl.load(C);bc1=tl.load(C+1);bc2=tl.load(C+2)
    if DECAY:p=p*tl.load(C+3)
    # Preserve explicit FP32 stages. Small differences from eager CUDA's
    # compiler-contracted add/addcmul operations are audited, never assumed exact.
    m=(m*B1)+(g*(1.-B1))
    v=(v*B2)+(((1.-B2)*g)*g)
    numerator=tl.div_rn(m,bc1)
    denominator=libdevice.sqrt_rn(tl.div_rn(v,bc2))+EPS
    p=p+((-lr)*tl.div_rn(numerator,denominator))
    tl.store(P+i,p,mask);tl.store(M+i,m,mask);tl.store(V+i,v,mask)


class FusedHFDAdam(TensorControlledAdam):
    def __init__(self,model,emulate_cpu=False):
        super().__init__(model);self.emulate_cpu=emulate_cpu

    @torch.no_grad()
    def apply(self,grads):
        if len(grads)!=len(self.params):raise ValueError('Gradient count mismatch')
        for p,g,m,v in zip(self.params,grads,self.m,self.v):
            if not (p.dtype==g.dtype==m.dtype==v.dtype==torch.float32):raise ValueError('FP32 actuator tensors required')
            if p.shape!=g.shape or not p.is_contiguous() or not g.is_contiguous():raise ValueError('Contiguous matching gradients required')
            if self.emulate_cpu:
                if p.is_cuda:raise ValueError('CPU emulation is test-only')
                lr,bc1,bc2,decay=self.controls.unbind()
                if self.weight_decay and p.ndim>1:p.mul_(decay)
                m.copy_((m*self.beta1)+(g*(1-self.beta1)))
                v.copy_((v*self.beta2)+(((1-self.beta2)*g)*g))
                p.add_((-lr)*((m/bc1)/((v/bc2).sqrt()+self.eps)))
            else:
                if not p.is_cuda:raise RuntimeError('Local CUDA GPU required')
                adam_fp32[(triton.cdiv(p.numel(),256),)](p,g,m,v,self.controls,p.numel(),
                    self.beta1,self.beta2,self.eps,bool(self.weight_decay and p.ndim>1),256,
                    num_warps=4,enable_fp_fusion=False)


class ActuatorGraphHFDOptimizer(LookaheadGraphHFDOptimizer):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.actuator=FusedHFDAdam(self.model)


def offline_compile():
    from triton.compiler import ASTSource
    from triton.backends.compiler import GPUTarget
    for decay in [True,False]:
        result=triton.compile(ASTSource(adam_fp32,
            {k:'*fp32' for k in ['P','G','M','V','C']},
            constexprs={'N':513,'B1':.9,'B2':.999,'EPS':1e-8,'DECAY':decay,'BLOCK':256}),
            target=GPUTarget('cuda',86,32),options={'num_warps':4,'enable_fp_fusion':False})
        assert result.asm['cubin']
    print('PASS: FP32 actuator compiles for sm86, decay and no-decay variants.')
