"""Direct sampled-row tangent transport; no per-layer cache gathering."""
import torch
import triton
import triton.language as tl
import hfd_final_core as c
from hfd_gpu_core import GPUTransport


BM=32
BN=64
BK=32


@triton.jit
def ln_indexed_kernel(T,X,S,H,I,B:tl.constexpr,W:tl.constexpr,BLOCK:tl.constexpr):
    row=tl.program_id(0);col=tl.arange(0,BLOCK);mask=col<W
    t=tl.load(T+row*W+col,mask,other=0)
    source=tl.load(I+row%B)
    x=tl.load(X+source*W+col,mask,other=0)
    scale=tl.load(S+source)
    value=scale*(t-tl.sum(t,0)/W-x*(tl.sum(t*x,0)/W))
    tl.store(H+row*W+col,value.to(tl.float16),mask)


@triton.jit
def indexed_gemm_residual(H,WH,T,D,I,M,B:tl.constexpr,W:tl.constexpr,
                       SCALE:tl.constexpr,TM:tl.constexpr,TN:tl.constexpr,TK:tl.constexpr):
    rows=tl.program_id(0)*TM+tl.arange(0,TM)
    cols=tl.program_id(1)*TN+tl.arange(0,TN)
    ks=tl.arange(0,TK)
    acc=tl.zeros((TM,TN),tl.float32)
    for block in range(triton.cdiv(W,TK)):
        k=block*TK+ks
        a=tl.load(H+rows[:,None]*W+k[None,:],(rows[:,None]<M)&(k[None,:]<W),other=0)
        b=tl.load(WH+cols[None,:]*W+k[:,None],(cols[None,:]<W)&(k[:,None]<W),other=0)
        acc=tl.dot(a,b,acc)
    mask=(rows[:,None]<M)&(cols[None,:]<W)
    pos=rows[:,None]*W+cols[None,:]
    old=tl.load(T+pos,mask,other=0)
    source=tl.load(I+rows%B,rows<M,other=0)
    derivative=tl.load(D+source[:,None]*W+cols[None,:],mask,other=0)
    tl.store(T+pos,old+(acc*derivative)*SCALE,mask)


class IndexedTransport(GPUTransport):
    def __init__(self,mode='split_bf16',compiled=True,emulate_cpu=False):
        # Legacy argument is retained for parent API compatibility, not precision metadata.
        if mode!='split_bf16' or emulate_cpu:raise ValueError('Single-product backend requires CUDA and the default compatibility mode')
        super().__init__(mode,compiled)
        self.scratch=None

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
                ln_indexed_kernel[(rows,)](active,xhat,invstd,high,indices,batch,width,
                    triton.next_power_of_2(width),enable_fp_fusion=False,num_warps=4)
                weight=model.blocks[j-1].weight
                self.wh.copy_(weight)
                indexed_gemm_residual[(triton.cdiv(rows,BM),triton.cdiv(width,BN))](
                    high,self.wh,active,cache['gelu_derivs'][j],indices,rows,
                    batch,width,model.res_scale,BM,BN,BK,
                    num_warps=4,num_stages=3,enable_fp_fusion=False)
            end=offset+ranks[j]
            self.bank[offset:end].copy_(u.T[:,None,:].expand(-1,batch,-1))
            spans.append((offset,end));offset=end
        active=self.bank[:offset]
        if self.compiled:torch._dynamo.mark_dynamic(active,0)
        # Retain the two small head gathers to keep its compiled normalization unchanged.
        du=self.normalize(active,*(t.index_select(0,indices) for t in cache['head_ln']))
        dz=(du.reshape(-1,width)@model.head.weight.T).reshape(offset,batch,-1)
        return [dz[lo:hi].permute(1,0,2) for lo,hi in spans]


from hfd_actuator_core import ActuatorGraphHFDOptimizer
from hfd_sample_core import decode_and_learn


class IndexedGraphHFDOptimizer(ActuatorGraphHFDOptimizer):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.transport=IndexedTransport()

    def _body(self):
        cache=c.primal_cache(self.model,self.static_images,self.static_targets)
        measurements=self.transport(self.model,cache,self.static_directions,self.static_indices)
        credits=decode_and_learn(self.credit,cache,self.static_directions,measurements,self.static_indices)
        self.last_grads=c.gradients_from_hidden_credit(self.model,cache,credits)
        self.actuator.apply(self.last_grads)
        self.logits=cache['logits']


def offline_compile():
    from triton.compiler import ASTSource
    from triton.backends.compiler import GPUTarget
    target=GPUTarget('cuda',86,32)
    triton.compile(ASTSource(ln_indexed_kernel,
        {'T':'*fp32','X':'*fp32','S':'*fp32','H':'*fp16','I':'*i64'},
        constexprs={'B':16,'W':512,'BLOCK':512}),target=target,
        options={'num_warps':4,'enable_fp_fusion':False})
    kernel=triton.compile(ASTSource(indexed_gemm_residual,
        {'H':'*fp16','WH':'*fp16','T':'*fp32','D':'*fp32','I':'*i64','M':'i32'},
        constexprs={'B':16,'W':512,'SCALE':.5,'TM':BM,'TN':BN,'TK':BK}),target=target,
        options={'num_warps':4,'num_stages':3,'enable_fp_fusion':False})
    assert 'mma.sync' in kernel.asm['ptx'] and kernel.asm['cubin']
    print('PASS: indexed normalization/GEMM compile for sm86; shared bytes',kernel.metadata.shared)
