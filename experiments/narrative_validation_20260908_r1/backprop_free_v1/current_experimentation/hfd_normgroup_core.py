"""Four tangent rows per normalization CTA; unchanged GEMM and FP16 boundary."""
import torch
import triton
import triton.language as tl
from hfd_indexed_core import IndexedTransport
from hfd_tiles_core import SELECTED,launch
from hfd_primal_core import PrimalGraphHFDOptimizer


@triton.jit
def grouped_norm(T,X,S,H,I,B:tl.constexpr,W:tl.constexpr,BLOCK:tl.constexpr,M:tl.constexpr,R:tl.constexpr):
    # A one-dimensional row with four warps retains the reference reduction
    # layout. A two-dimensional [R, BLOCK] tile changes lane ownership.
    col=tl.arange(0,BLOCK)
    for offset in range(R):
        row=tl.program_id(0)*R+offset
        mask=(row<M)&(col<W)
        t=tl.load(T+row*W+col,mask,other=0)
        source=tl.load(I+row%B,row<M,other=0)
        x=tl.load(X+source*W+col,mask,other=0)
        scale=tl.load(S+source,row<M,other=0)
        value=scale*(t-tl.sum(t,0)/W-x*(tl.sum(t*x,0)/W))
        tl.store(H+row*W+col,value.to(tl.float16),mask)


class GroupedTransport(IndexedTransport):
    @torch.no_grad()
    def __call__(self,model,cache,directions,indices):
        if not cache['logits'].is_cuda:raise RuntimeError('Triton backend requires local CUDA GPU')
        if any(u.ndim!=2 for u in directions):raise ValueError('Shared JP directions required')
        batch=indices.numel();width=model.width
        if indices.dtype!=torch.int64 or indices.ndim!=1 or not indices.is_contiguous():raise ValueError('Contiguous int64 sample indices required')
        if batch<1 or indices.device!=cache['logits'].device:raise ValueError('Nonempty indices on the model device required')
        ranks=[u.shape[1] for u in directions];shape=(sum(ranks),batch,width)
        if self.bank is None or self.bank.shape!=shape or self.bank.device!=cache['logits'].device:
            self.bank=torch.empty(shape,device=cache['logits'].device,dtype=torch.float32)
            # Only channels from previous stages require residual products.
            rows=(sum(ranks)-ranks[-1])*batch
            self.scratch=[torch.empty((rows,width),device=self.bank.device,dtype=d)
                          for d in [torch.float16]]
            self.wh=torch.empty((width,width),device=self.bank.device,dtype=torch.float16)
        offset=0;spans=[]
        for j,u in enumerate(directions):
            if j:
                rows=offset*batch;active=self.bank[:offset]
                high=self.scratch[0][:rows]
                xhat,invstd=cache['ln_caches'][j-1]
                grouped_norm[(triton.cdiv(rows,4),)](active,xhat,invstd,high,indices,batch,width,
                    triton.next_power_of_2(width),rows,4,enable_fp_fusion=False,num_warps=4)
                weight=model.blocks[j-1].weight
                self.wh.copy_(weight)
                index=SELECTED.get(str(rows),0) if width==512 and batch==16 else 0
                launch(high,self.wh,active,cache['gelu_derivs'][j],indices,rows,batch,width,model.res_scale,index)
            end=offset+ranks[j]
            self.bank[offset:end].copy_(u.T[:,None,:].expand(-1,batch,-1))
            spans.append((offset,end));offset=end
        active=self.bank[:offset]
        if self.compiled:torch._dynamo.mark_dynamic(active,0)
        # Retain the two small head gathers to keep its compiled normalization unchanged.
        du=self.normalize(active,*(t.index_select(0,indices) for t in cache['head_ln']))
        dz=(du.reshape(-1,width)@model.head.weight.T).reshape(offset,batch,-1)
        return [dz[lo:hi].permute(1,0,2) for lo,hi in spans]


class GroupedGraphHFDOptimizer(PrimalGraphHFDOptimizer):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.transport=GroupedTransport()


def offline_compile():
    from triton.compiler import ASTSource
    from triton.backends.compiler import GPUTarget
    compiled=triton.compile(ASTSource(grouped_norm,
        {'T':'*fp32','X':'*fp32','S':'*fp32','H':'*fp16','I':'*i64'},
        constexprs=dict(B=16,W=512,BLOCK=512,M=7936,R=4)),
        target=GPUTarget('cuda',86,32),options={'num_warps':4,'enable_fp_fusion':False})
    assert compiled.asm['cubin']
    print('PASS: grouped normalization compiled for sm86; shared bytes',compiled.metadata.shared)
