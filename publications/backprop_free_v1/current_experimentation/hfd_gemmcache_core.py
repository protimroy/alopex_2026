"""Cache-local tile ordering for tangent GEMMs; unchanged arithmetic."""
import torch
import triton
import triton.language as tl
from hfd_indexed_core import IndexedTransport,ln_indexed_kernel
from hfd_tiles_core import SELECTED,CONFIGS
from hfd_primal_core import PrimalGraphHFDOptimizer
GROUP=8

@triton.jit
def cache_gemm(H,WH,T,D,I,M,B:tl.constexpr,W:tl.constexpr,
                       SCALE:tl.constexpr,TM:tl.constexpr,TN:tl.constexpr,TK:tl.constexpr,GROUP:tl.constexpr):
    pid=tl.program_id(0)
    nm=tl.cdiv(M,TM);nn=tl.cdiv(W,TN)
    group=pid//(GROUP*nn);first=group*GROUP
    size=tl.minimum(nm-first,GROUP)
    within=pid%(GROUP*nn)
    pm=first+within%size;pn=within//size
    rows=pm*TM+tl.arange(0,TM)
    cols=pn*TN+tl.arange(0,TN)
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


def launch(high,weight,active,derivative,indices,rows,batch,width,scale,index):
    tm,tn,tk,warps,stages=CONFIGS[index]
    cache_gemm[(triton.cdiv(rows,tm)*triton.cdiv(width,tn),)](
        high,weight,active,derivative,indices,rows,batch,width,scale,tm,tn,tk,GROUP,
        num_warps=warps,num_stages=stages,enable_fp_fusion=False)


class CacheTransport(IndexedTransport):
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


class CacheGraphHFDOptimizer(PrimalGraphHFDOptimizer):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.transport=CacheTransport()


def offline_compile():
    from triton.compiler import ASTSource
    from triton.backends.compiler import GPUTarget
    for tm,tn,tk,warps,stages in CONFIGS:
        kernel=triton.compile(ASTSource(cache_gemm,
            {'H':'*fp16','WH':'*fp16','T':'*fp32','D':'*fp32','I':'*i64','M':'i32'},
            constexprs=dict(B=16,W=512,SCALE=.5,TM=tm,TN=tn,TK=tk,GROUP=GROUP)),
            target=GPUTarget('cuda',86,32),
            options=dict(num_warps=warps,num_stages=stages,enable_fp_fusion=False))
        assert kernel.asm['cubin'] and 'mma.sync' in kernel.asm['ptx']
    print('PASS: cache-ordered GEMMs compile for all eight existing tile configurations.')


def mapping_check():
    # Verify bijective coverage, including short final groups and masked tiles.
    for rows in [7,65]+list(range(256,7937,256)):
        for tm,tn,*_ in CONFIGS:
            nm=triton.cdiv(rows,tm);nn=triton.cdiv(512,tn);seen=[]
            for pid in range(nm*nn):
                first=(pid//(GROUP*nn))*GROUP;size=min(nm-first,GROUP)
                within=pid%(GROUP*nn);seen.append((first+within%size,within//size))
            assert len(set(seen))==nm*nn
            assert set(seen)=={(m,n) for m in range(nm) for n in range(nn)}
    print('PASS: tile mapping covers every output exactly once, including tails.')
