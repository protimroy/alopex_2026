"""Fused CUDA kernels for the existing split-BF16 HFD transport.

No reverse-mode credit. GEMMs retain the audited three-product formulation.
"""
import torch
import triton
import triton.language as tl
import hfd_final_core as c
from hfd_gpu_core import GPUTransport,GPUCredit


@triton.jit
def rounded_bf16_as_fp32(value):
    # Opaque PTX forces the high-part rounding to occur before subtraction.
    return tl.inline_asm_elementwise(
        "{ .reg .b16 h; cvt.rn.bf16.f32 h, $1; mov.b32 $0, {0, h}; }",
        constraints="=f,f",args=[value],dtype=tl.float32,is_pure=True,pack=1)


@triton.jit
def ln_split_kernel(T,X,S,H,L,B:tl.constexpr,W:tl.constexpr,BLOCK:tl.constexpr):
    row=tl.program_id(0);col=tl.arange(0,BLOCK);mask=col<W
    t=tl.load(T+row*W+col,mask,other=0)
    x=tl.load(X+(row%B)*W+col,mask,other=0)
    scale=tl.load(S+row%B)
    value=scale*(t-tl.sum(t,0)/W-x*(tl.sum(t*x,0)/W))
    high=rounded_bf16_as_fp32(value)
    tl.store(H+row*W+col,high.to(tl.bfloat16),mask)
    tl.store(L+row*W+col,(value-high).to(tl.bfloat16),mask)


@triton.jit
def weight_split_kernel(WT,H,L,N:tl.constexpr,BLOCK:tl.constexpr):
    i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK);mask=i<N
    value=tl.load(WT+i,mask,other=0)
    high=rounded_bf16_as_fp32(value)
    tl.store(H+i,high.to(tl.bfloat16),mask)
    tl.store(L+i,(value-high).to(tl.bfloat16),mask)


@triton.jit
def residual_kernel(T,P0,P1,P2,D,N:tl.constexpr,B:tl.constexpr,W:tl.constexpr,SCALE:tl.constexpr,BLOCK:tl.constexpr):
    i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK);mask=i<N
    delta=(tl.load(P0+i,mask,other=0)+tl.load(P1+i,mask,other=0))+tl.load(P2+i,mask,other=0)
    derivative=tl.load(D+i%(B*W),mask,other=0)
    old=tl.load(T+i,mask,other=0)
    tl.store(T+i,old+(delta*derivative)*SCALE,mask)


class TritonTransport(GPUTransport):
    def __init__(self,mode='split_bf16',compiled=True,emulate_cpu=False):
        if mode!='split_bf16' or emulate_cpu:raise ValueError('Custom backend requires CUDA split_bf16')
        super().__init__(mode,compiled)
        self.scratch=None

    @torch.no_grad()
    def __call__(self,model,cache,directions):
        if not cache['logits'].is_cuda:raise RuntimeError('Triton backend requires local CUDA GPU')
        if any(u.ndim!=2 for u in directions):raise ValueError('Shared JP directions required')
        batch=cache['logits'].shape[0];width=model.width
        ranks=[u.shape[1] for u in directions];shape=(sum(ranks),batch,width)
        if self.bank is None or self.bank.shape!=shape or self.bank.device!=cache['logits'].device:
            self.bank=torch.empty(shape,device=cache['logits'].device,dtype=torch.float32)
            # Only channels from previous stages require residual products.
            rows=(sum(ranks)-ranks[-1])*batch
            self.scratch=[torch.empty((rows,width),device=self.bank.device,dtype=d)
                          for d in [torch.bfloat16,torch.bfloat16,torch.float32,torch.float32,torch.float32]]
            self.wh=torch.empty((width,width),device=self.bank.device,dtype=torch.bfloat16)
            self.wl=torch.empty_like(self.wh)
        offset=0;spans=[]
        for j,u in enumerate(directions):
            if j:
                rows=offset*batch;active=self.bank[:offset]
                high,low,p0,p1,p2=[t[:rows] for t in self.scratch]
                xhat,invstd=cache['ln_caches'][j-1]
                ln_split_kernel[(rows,)](active,xhat,invstd,high,low,batch,width,
                    triton.next_power_of_2(width),enable_fp_fusion=False,num_warps=4)
                weight=model.blocks[j-1].weight
                weight_split_kernel[(triton.cdiv(weight.numel(),1024),)](
                    weight,self.wh,self.wl,weight.numel(),1024,enable_fp_fusion=False)
                torch.mm(high,self.wh.T,out_dtype=torch.float32,out=p0)
                torch.mm(high,self.wl.T,out_dtype=torch.float32,out=p1)
                torch.mm(low,self.wh.T,out_dtype=torch.float32,out=p2)
                n=rows*width
                residual_kernel[(triton.cdiv(n,1024),)](active,p0,p1,p2,
                    cache['gelu_derivs'][j],n,batch,width,model.res_scale,1024,enable_fp_fusion=False)
            end=offset+ranks[j]
            self.bank[offset:end].copy_(u.T[:,None,:].expand(-1,batch,-1))
            spans.append((offset,end));offset=end
        active=self.bank[:offset]
        if self.compiled:torch._dynamo.mark_dynamic(active,0)
        du=self.normalize(active,*cache['head_ln'])
        dz=(du.reshape(-1,width)@model.head.weight.T).reshape(offset,batch,-1)
        return [dz[lo:hi].permute(1,0,2) for lo,hi in spans]


class TritonHFDOptimizer(c.HFDOptimizer):
    def __init__(self,model,config,seed,mode='split_bf16',compiled=True,emulate_cpu=False):
        super().__init__(model,config,seed)
        self.credit=GPUCredit(model,config,seed,TritonTransport(mode,compiled,emulate_cpu))


def offline_compile():
    """Compile every kernel for Ampere without claiming execution correctness."""
    from triton.compiler import ASTSource
    from triton.backends.compiler import GPUTarget
    entries=[
        (ln_split_kernel,{'T':'*fp32','X':'*fp32','S':'*fp32','H':'*bf16','L':'*bf16'}, {'B':128,'W':512,'BLOCK':512}),
        (weight_split_kernel,{'WT':'*fp32','H':'*bf16','L':'*bf16'},{'N':512*512,'BLOCK':1024}),
        (residual_kernel,{k:'*fp32' for k in ['T','P0','P1','P2','D']},{'N':16*128*512,'B':128,'W':512,'SCALE':.5,'BLOCK':1024})]
    for fn,signature,constants in entries:
        result=triton.compile(ASTSource(fn,signature,constexprs=constants),target=GPUTarget('cuda',86,32),options={'enable_fp_fusion':False,'num_warps':4})
        assert result.asm['ptx'] and result.asm['cubin']
        print('Compiled for sm86:',fn.__name__,flush=True)
