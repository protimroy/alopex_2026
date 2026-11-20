"""Fuse old-prior credit scaling and local derivative products, FP32 throughout."""
import torch
import triton
import triton.language as tl
import hfd_final_core as c
from hfd_indexed_core import IndexedGraphHFDOptimizer


@triton.jit
def scale_credit_inplace(P,S,D,N:tl.constexpr,W:tl.constexpr,RES:tl.constexpr,BLOCK:tl.constexpr):
    i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK);mask=i<N
    prediction=tl.load(P+i,mask,other=0)
    scale=tl.load(S+i//W,mask,other=0)
    derivative=tl.load(D+i,mask,other=0)
    # Preserve the three original FP32 multiplication stages and their order.
    value=((scale*prediction)*derivative)*RES
    tl.store(P+i,value,mask)


@torch.no_grad()
def local_gradients_and_learn(model,credit,cache,directions,measurements,indices,emulate_cpu=False):
    if credit.kind!='control_variate' or credit.config.get('correction',True):
        raise ValueError('Old-prior prediction requires correction=False')
    scale=cache['head_ln'][1];gz=cache['lossgrad'];local=[]
    # Materialize every prediction from the OLD priors, before modifying any A.
    for i,(prior,derivative) in enumerate(zip(credit.priors,cache['gelu_derivs'])):
        prediction=gz@prior.T
        res=1. if i==0 else model.res_scale
        if emulate_cpu:
            if prediction.is_cuda:raise ValueError('CPU emulation is test-only')
            prediction.copy_(((scale*prediction)*derivative)*res)
        else:
            if not prediction.is_cuda:raise RuntimeError('Local CUDA GPU required')
            scale_credit_inplace[(triton.cdiv(prediction.numel(),256),)](
                prediction,scale,derivative,prediction.numel(),model.width,res,256,
                num_warps=4,enable_fp_fusion=False)
        local.append(prediction)
    sampled_scale=scale.index_select(0,indices)
    for prior,u,jvp in zip(credit.priors,directions,measurements):
        observed=(jvp/sampled_scale[:,:,None]).mean(0)
        prior.add_(u@(observed-u.T@prior),alpha=credit.config.get('prior_rate',1.))
    batch=cache['logits'].shape[0];grads=[]
    for ga,inp in zip(local,cache['local_inputs']):
        grads.extend((ga.T@inp/batch,ga.mean(0)))
    grads.extend((gz.T@cache['uhead']/batch,gz.mean(0)))
    return grads


class CreditGraphHFDOptimizer(IndexedGraphHFDOptimizer):
    def _body(self):
        cache=c.primal_cache(self.model,self.static_images,self.static_targets)
        measurements=self.transport(self.model,cache,self.static_directions,self.static_indices)
        self.last_grads=local_gradients_and_learn(self.model,self.credit,cache,
            self.static_directions,measurements,self.static_indices)
        self.actuator.apply(self.last_grads)
        self.logits=cache['logits']


def offline_compile():
    from triton.compiler import ASTSource
    from triton.backends.compiler import GPUTarget
    for res in [1.,.5]:
        kernel=triton.compile(ASTSource(scale_credit_inplace,
            {'P':'*fp32','S':'*fp32','D':'*fp32'},
            constexprs={'N':7*33,'W':33,'RES':res,'BLOCK':256}),
            target=GPUTarget('cuda',86,32),options={'num_warps':4,'enable_fp_fusion':False})
        assert kernel.asm['cubin']
    print('PASS: FP32 credit-product kernel compiles for sm86, input/residual variants.')
