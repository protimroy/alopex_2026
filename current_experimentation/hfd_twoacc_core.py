"""Two-accumulator variant of the validated three-product Tensor Core GEMM."""
import torch
import triton
import triton.language as tl
import hfd_final_core as c
from hfd_gpu_core import GPUTransport,GPUCredit
from hfd_triton_core import ln_split_kernel,weight_split_kernel

BM=32
BN=64
BK=32


@triton.jit
def twoacc_gemm_residual(H,L,WH,WL,T,D,M,B:tl.constexpr,W:tl.constexpr,
                         SCALE:tl.constexpr,TM:tl.constexpr,TN:tl.constexpr,TK:tl.constexpr):
    rows=tl.program_id(0)*TM+tl.arange(0,TM)
    cols=tl.program_id(1)*TN+tl.arange(0,TN)
    ks=tl.arange(0,TK)
    p0=tl.zeros((TM,TN),tl.float32)
    p1=tl.zeros((TM,TN),tl.float32)
    for block in range(triton.cdiv(W,TK)):
        k=block*TK+ks
        ai=rows[:,None]*W+k[None,:]
        bi=cols[None,:]*W+k[:,None]
        am=(rows[:,None]<M)&(k[None,:]<W)
        bm=(cols[None,:]<W)&(k[:,None]<W)
        ah=tl.load(H+ai,am,other=0)
        al=tl.load(L+ai,am,other=0)
        bh=tl.load(WH+bi,bm,other=0)
        bl=tl.load(WL+bi,bm,other=0)
        # Combine the small correction products in one FP32 accumulator.
        # Same real-arithmetic expression, different floating-point reduction order.
        p0=tl.dot(ah,bh,p0)
        p1=tl.dot(ah,bl,p1)
        p1=tl.dot(al,bh,p1)
    mask=(rows[:,None]<M)&(cols[None,:]<W)
    pos=rows[:,None]*W+cols[None,:]
    old=tl.load(T+pos,mask,other=0)
    derivative=tl.load(D+(rows[:,None]%B)*W+cols[None,:],mask,other=0)
    update=((p0+p1)*derivative)*SCALE
    tl.store(T+pos,old+update,mask)


class TwoAccumulatorTransport(GPUTransport):
    def __init__(self,mode='split_bf16',compiled=True,emulate_cpu=False):
        if mode!='split_bf16' or emulate_cpu:raise ValueError('Fused GEMM requires CUDA split_bf16')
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
                          for d in [torch.bfloat16,torch.bfloat16]]
            self.wh=torch.empty((width,width),device=self.bank.device,dtype=torch.bfloat16)
            self.wl=torch.empty_like(self.wh)
        offset=0;spans=[]
        for j,u in enumerate(directions):
            if j:
                rows=offset*batch;active=self.bank[:offset]
                high,low=[t[:rows] for t in self.scratch]
                xhat,invstd=cache['ln_caches'][j-1]
                ln_split_kernel[(rows,)](active,xhat,invstd,high,low,batch,width,
                    triton.next_power_of_2(width),enable_fp_fusion=False,num_warps=4)
                weight=model.blocks[j-1].weight
                weight_split_kernel[(triton.cdiv(weight.numel(),1024),)](
                    weight,self.wh,self.wl,weight.numel(),1024,enable_fp_fusion=False)
                twoacc_gemm_residual[(triton.cdiv(rows,BM),triton.cdiv(width,BN))](
                    high,low,self.wh,self.wl,active,cache['gelu_derivs'][j],rows,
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


class TwoAccumulatorOptimizer(c.HFDOptimizer):
    def __init__(self,model,config,seed,mode='split_bf16',compiled=True,emulate_cpu=False):
        super().__init__(model,config,seed)
        self.credit=GPUCredit(model,config,seed,TwoAccumulatorTransport(mode,compiled,emulate_cpu))


def offline_compile():
    from triton.compiler import ASTSource
    from triton.backends.compiler import GPUTarget
    from hfd_triton_core import offline_compile as compile_previous
    compile_previous()
    sig={n:'*bf16' for n in ['H','L','WH','WL']}
    sig.update({'T':'*fp32','D':'*fp32','M':'i32'})
    constants={'B':128,'W':512,'SCALE':.5,'TM':BM,'TN':BN,'TK':BK}
    kernel=triton.compile(ASTSource(twoacc_gemm_residual,sig,constexprs=constants),
        target=GPUTarget('cuda',86,32),
        options={'num_warps':4,'num_stages':3,'enable_fp_fusion':False})
    assert 'mma.sync' in kernel.asm['ptx'],'Tensor Core instruction missing'
    assert kernel.asm['cubin']
    print('Compiled two-accumulator GEMM for sm86; shared memory bytes:',kernel.metadata.shared,flush=True)
