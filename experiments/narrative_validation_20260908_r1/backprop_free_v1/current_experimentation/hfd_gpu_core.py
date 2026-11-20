"""GPU transport backend for frozen HFD-JP. No reverse-mode credit.

Canonical modules remain unchanged. split_bf16 is an explicitly approximate
numerical backend; it requires a new numerical audit, not a new estimator.
"""
import torch
import hfd_final_core as c


def normalize(tangent,xhat,invstd):
    # Channel-major [K,B,W] keeps every growing prefix contiguous for GEMM.
    return invstd[None]*(tangent-tangent.mean(-1,keepdim=True)
        -xhat[None]*(tangent*xhat[None]).mean(-1,keepdim=True))


def accumulate(active,delta,derivative,scale):
    active.add_(delta*derivative[None]*scale)
    return active


def split(x):
    high=x.to(torch.bfloat16)
    low=(x-high.float()).to(torch.bfloat16)
    return high,low


class GPUTransport:
    def __init__(self,mode='split_bf16',compiled=True,emulate_cpu=False):
        if mode not in ['fp32','split_bf16']:raise ValueError(mode)
        self.mode=mode;self.compiled=compiled;self.emulate_cpu=emulate_cpu
        self.bank=None
        self.normalize=torch.compile(normalize,fullgraph=True) if compiled else normalize
        self.accumulate=torch.compile(accumulate,fullgraph=True) if compiled else accumulate
        # Keep dtype round trips outside compiler fusion. Compiling this split
        # can elide the materialized BF16 rounding needed to define the low part.
        self.split=split

    def _mm(self,a,b):
        if a.is_cuda:return torch.mm(a,b,out_dtype=torch.float32)
        if not self.emulate_cpu:raise RuntimeError('split_bf16 requires CUDA; CPU emulation is test-only')
        return a.float()@b.float()

    def linear(self,x,weight):
        shape=x.shape;flat=x.reshape(-1,shape[-1])
        if self.mode=='fp32':return (flat@weight.T).reshape(*shape[:-1],weight.shape[0])
        xh,xl=self.split(flat);wh,wl=self.split(weight)
        # Keep GEMM outputs and their sum FP32. Casting a BF16 GEMM result to
        # FP32 afterward would already have lost the extra precision.
        out=self._mm(xh,wh.T)
        out.add_(self._mm(xh,wl.T)).add_(self._mm(xl,wh.T))
        return out.reshape(*shape[:-1],weight.shape[0])

    @torch.no_grad()
    def __call__(self,model,cache,directions):
        if any(u.ndim!=2 for u in directions):raise ValueError('Frozen JP shared directions required')
        batch=cache['logits'].shape[0];ranks=[u.shape[1] for u in directions]
        shape=(sum(ranks),batch,model.width)
        if self.bank is None or self.bank.shape!=shape or self.bank.device!=cache['logits'].device:
            self.bank=torch.empty(shape,device=cache['logits'].device,dtype=torch.float32)
        offset=0;spans=[]
        for j,u in enumerate(directions):
            if j:
                active=self.bank[:offset]
                if self.compiled:torch._dynamo.mark_dynamic(active,0)
                du=self.normalize(active,*cache['ln_caches'][j-1])
                da=self.linear(du,model.blocks[j-1].weight)
                if self.compiled:torch._dynamo.mark_dynamic(da,0)
                self.accumulate(active,da,cache['gelu_derivs'][j],model.res_scale)
            end=offset+ranks[j]
            self.bank[offset:end].copy_(u.T[:,None,:].expand(-1,batch,-1))
            spans.append((offset,end));offset=end
        active=self.bank[:offset]
        if self.compiled:torch._dynamo.mark_dynamic(active,0)
        du=self.normalize(active,*cache['head_ln'])
        # The tiny output projection stays full FP32 in both modes.
        dz=(du.reshape(-1,model.width)@model.head.weight.T).reshape(offset,batch,-1)
        return [dz[lo:hi].permute(1,0,2) for lo,hi in spans]


class GPUCredit(c.SparseForwardCredit):
    def __init__(self,model,config,seed,transport):
        super().__init__(model,config,seed)
        if config['estimator']!='control_variate' or config.get('correction',True):
            raise ValueError('This backend is restricted to frozen predictor-only HFD-JP')
        self.transport=transport

    @torch.no_grad()
    def gradients(self,images,targets):
        cache=c.primal_cache(self.model,images,targets)
        directions=self.directions(len(targets))
        measurements=self.transport(self.model,cache,directions)
        credits=self.decode(cache,directions,measurements)
        return cache['logits'],c.gradients_from_hidden_credit(self.model,cache,credits)


class GPUHFDOptimizer(c.HFDOptimizer):
    def __init__(self,model,config,seed,mode='split_bf16',compiled=True,emulate_cpu=False):
        # Inherit the reference actuator and guard; replace only transport.
        super().__init__(model,config,seed)
        self.credit=GPUCredit(model,config,seed,GPUTransport(mode,compiled,emulate_cpu))
