"""Experimental single FP16 product; FP32 normalization, accumulation and state."""
import torch
import triton
import triton.language as tl
import hfd_final_core as c
from hfd_gpu_core import GPUTransport,GPUCredit


BM=32
BN=64
BK=32


@triton.jit
def ln_half_kernel(T,X,S,H,B:tl.constexpr,W:tl.constexpr,BLOCK:tl.constexpr):
    row=tl.program_id(0);col=tl.arange(0,BLOCK);mask=col<W
    t=tl.load(T+row*W+col,mask,other=0)
    x=tl.load(X+(row%B)*W+col,mask,other=0)
    scale=tl.load(S+row%B)
    value=scale*(t-tl.sum(t,0)/W-x*(tl.sum(t*x,0)/W))
    tl.store(H+row*W+col,value.to(tl.float16),mask)


@triton.jit
def half_gemm_residual(H,WH,T,D,M,B:tl.constexpr,W:tl.constexpr,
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
    derivative=tl.load(D+(rows[:,None]%B)*W+cols[None,:],mask,other=0)
    tl.store(T+pos,old+(acc*derivative)*SCALE,mask)


class HalfTransport(GPUTransport):
    def __init__(self,mode='split_bf16',compiled=True,emulate_cpu=False):
        # Legacy argument is retained for parent API compatibility, not precision metadata.
        if mode!='split_bf16' or emulate_cpu:raise ValueError('Single-product backend requires CUDA and the default compatibility mode')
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
                          for d in [torch.float16]]
            self.wh=torch.empty((width,width),device=self.bank.device,dtype=torch.float16)
        offset=0;spans=[]
        for j,u in enumerate(directions):
            if j:
                rows=offset*batch;active=self.bank[:offset]
                high=self.scratch[0][:rows]
                xhat,invstd=cache['ln_caches'][j-1]
                ln_half_kernel[(rows,)](active,xhat,invstd,high,batch,width,
                    triton.next_power_of_2(width),enable_fp_fusion=False,num_warps=4)
                weight=model.blocks[j-1].weight
                self.wh.copy_(weight)
                half_gemm_residual[(triton.cdiv(rows,BM),triton.cdiv(width,BN))](
                    high,self.wh,active,cache['gelu_derivs'][j],rows,
                    batch,width,model.res_scale,BM,BN,BK,
                    num_warps=4,num_stages=3,enable_fp_fusion=False)
            end=offset+ranks[j]
            self.bank[offset:end].copy_(u.T[:,None,:].expand(-1,batch,-1))
            spans.append((offset,end));offset=end
        active=self.bank[:offset]
        if self.compiled:torch._dynamo.mark_dynamic(active,0)
        du=self.normalize(active,*cache['head_ln'])
        dz=(du.reshape(-1,width)@model.head.weight.T).reshape(offset,batch,-1)
        return [dz[lo:hi].permute(1,0,2) for lo,hi in spans]


class HalfHFDOptimizer(c.HFDOptimizer):
    def __init__(self,model,config,seed,mode='split_bf16',compiled=True,emulate_cpu=False):
        super().__init__(model,config,seed)
        self.credit=GPUCredit(model,config,seed,HalfTransport(mode,compiled,emulate_cpu))



def offline_compile():
    from triton.compiler import ASTSource
    from triton.backends.compiler import GPUTarget
    target=GPUTarget('cuda',86,32)
    kernel=triton.compile(ASTSource(half_gemm_residual,
        {'H':'*fp16','WH':'*fp16','T':'*fp32','D':'*fp32','M':'i32'},
        constexprs={'B':128,'W':512,'SCALE':.5,'TM':BM,'TN':BN,'TK':BK}),
        target=target,options={'num_warps':4,'num_stages':3,'enable_fp_fusion':False})
    assert 'mma.sync' in kernel.asm['ptx'] and kernel.asm['cubin']
    triton.compile(ASTSource(ln_half_kernel,
        {'T':'*fp32','X':'*fp32','S':'*fp32','H':'*fp16'},
        constexprs={'B':128,'W':512,'BLOCK':512}),
        target=target,options={'num_warps':4,'enable_fp_fusion':False})
    print('PASS: sm86 FP16 Tensor Core and normalization kernels compile; shared bytes',kernel.metadata.shared)


from hfd_graph_core import GraphHFDOptimizer


class HalfGraphHFDOptimizer(GraphHFDOptimizer):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.transport=HalfTransport()
