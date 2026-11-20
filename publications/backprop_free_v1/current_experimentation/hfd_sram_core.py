"""Two-accumulator GEMM with two pipeline stages; all arithmetic unchanged."""
import torch
import triton
import hfd_final_core as c
from hfd_gpu_core import GPUCredit
from hfd_triton_core import ln_split_kernel,weight_split_kernel
from hfd_twoacc_core import TwoAccumulatorTransport,twoacc_gemm_residual,BM,BN,BK


class LowSharedTransport(TwoAccumulatorTransport):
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
                    num_warps=4,num_stages=2,enable_fp_fusion=False)
            end=offset+ranks[j]
            self.bank[offset:end].copy_(u.T[:,None,:].expand(-1,batch,-1))
            spans.append((offset,end));offset=end
        active=self.bank[:offset]
        if self.compiled:torch._dynamo.mark_dynamic(active,0)
        du=self.normalize(active,*cache['head_ln'])
        dz=(du.reshape(-1,width)@model.head.weight.T).reshape(offset,batch,-1)
        return [dz[lo:hi].permute(1,0,2) for lo,hi in spans]


class LowSharedOptimizer(c.HFDOptimizer):
    def __init__(self,model,config,seed,mode='split_bf16',compiled=True,emulate_cpu=False):
        super().__init__(model,config,seed)
        self.credit=GPUCredit(model,config,seed,LowSharedTransport(mode,compiled,emulate_cpu))


def offline_compile():
    from triton.compiler import ASTSource
    from triton.backends.compiler import GPUTarget
    sig={n:'*bf16' for n in ['H','L','WH','WL']}
    sig.update({'T':'*fp32','D':'*fp32','M':'i32'})
    constants={'B':128,'W':512,'SCALE':.5,'TM':BM,'TN':BN,'TK':BK}
    for stages in [3,2]:
        kernel=triton.compile(ASTSource(twoacc_gemm_residual,sig,constexprs=constants),
            target=GPUTarget('cuda',86,32),
            options={'num_warps':4,'num_stages':stages,'enable_fp_fusion':False})
        assert 'mma.sync' in kernel.asm['ptx'] and kernel.asm['cubin']
        print('Compiled sm86 stages',stages,'generic shared bytes',kernel.metadata.shared,flush=True)
