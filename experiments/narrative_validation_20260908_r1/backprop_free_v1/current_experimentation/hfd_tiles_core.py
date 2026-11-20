"""Launch-geometry tuning for single-product sample16 transport only."""
import torch
import triton
from hfd_indexed_core import IndexedTransport,ln_indexed_kernel,indexed_gemm_residual
from hfd_credit_core import CreditGraphHFDOptimizer

# Fixed bounded candidate set: shape reuse, reduction tile, and pipeline depth.
CONFIGS=[(32,64,32,4,3),(64,64,32,4,3),(32,128,32,4,3),
         (64,128,32,4,3),(64,64,64,4,3),(64,128,64,4,3),
         (32,64,32,4,2),(64,128,32,8,3)]
SELECTED={}


def launch(high,weight,active,derivative,indices,rows,batch,width,scale,index):
    tm,tn,tk,warps,stages=CONFIGS[index]
    indexed_gemm_residual[(triton.cdiv(rows,tm),triton.cdiv(width,tn))](
        high,weight,active,derivative,indices,rows,batch,width,scale,tm,tn,tk,
        num_warps=warps,num_stages=stages,enable_fp_fusion=False)


class TileTransport(IndexedTransport):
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


class TileGraphHFDOptimizer(CreditGraphHFDOptimizer):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.transport=TileTransport()


def offline_compile():
    from triton.compiler import ASTSource
    from triton.backends.compiler import GPUTarget
    for index,(tm,tn,tk,warps,stages) in enumerate(CONFIGS):
        kernel=triton.compile(ASTSource(indexed_gemm_residual,
            {'H':'*fp16','WH':'*fp16','T':'*fp32','D':'*fp32','I':'*i64','M':'i32'},
            constexprs={'B':16,'W':512,'SCALE':.5,'TM':tm,'TN':tn,'TK':tk}),
            target=GPUTarget('cuda',86,32),options={'num_warps':warps,'num_stages':stages,'enable_fp_fusion':False})
        assert 'mma.sync' in kernel.asm['ptx'] and kernel.asm['cubin']
        print('Compiled',index,CONFIGS[index],'shared bytes',kernel.metadata.shared)
