"""Batch prior prediction/learning across layers, retaining old-prior semantics."""
import torch
import triton
import hfd_final_core as c
from hfd_credit_core import scale_credit_inplace
from hfd_tiles_core import TileGraphHFDOptimizer


@torch.no_grad()
def batched_gradients_and_learn(model,credit,prior_bank,cache,directions,measurements,indices,emulate_cpu=False):
    if credit.kind!='control_variate' or credit.config.get('correction',True):
        raise ValueError('Batched predictor requires correction=False')
    layers=prior_bank.shape[0];gz=cache['lossgrad'];scale=cache['head_ln'][1]
    # All layer predictions are materialized before any prior-bank mutation.
    predictions=torch.bmm(gz.unsqueeze(0).expand(layers,-1,-1),prior_bank.transpose(1,2))
    for i,derivative in enumerate(cache['gelu_derivs']):
        prediction=predictions[i];res=1. if i==0 else model.res_scale
        if emulate_cpu:
            if prediction.is_cuda:raise ValueError('CPU emulation is test-only')
            prediction.copy_(((scale*prediction)*derivative)*res)
        else:
            if not prediction.is_cuda:raise RuntimeError('Local CUDA GPU required')
            scale_credit_inplace[(triton.cdiv(prediction.numel(),256),)](
                prediction,scale,derivative,prediction.numel(),model.width,res,256,
                num_warps=4,enable_fp_fusion=False)
    frames=torch.stack(directions)
    sampled_scale=scale.index_select(0,indices)
    observed=(torch.stack(measurements)/sampled_scale[None,:,:,None]).mean(1)
    residual=observed-torch.bmm(frames.transpose(1,2),prior_bank)
    prior_bank.add_(torch.bmm(frames,residual),alpha=credit.config.get('prior_rate',1.))
    batch=len(gz);grads=[]
    for ga,inp in zip(predictions.unbind(0),cache['local_inputs']):
        grads.extend((ga.T@inp/batch,ga.mean(0)))
    grads.extend((gz.T@cache['uhead']/batch,gz.mean(0)))
    return grads


class BatchedGraphHFDOptimizer(TileGraphHFDOptimizer):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        if len(set(self.credit.ranks))!=1:raise ValueError('Equal per-layer ranks required')
        self.prior_bank=torch.stack(self.credit.priors)
        # Canonical state snapshots/diagnostics continue to reference live priors.
        self.credit.priors=list(self.prior_bank.unbind(0))

    def _body(self):
        cache=c.primal_cache(self.model,self.static_images,self.static_targets)
        measurements=self.transport(self.model,cache,self.static_directions,self.static_indices)
        self.last_grads=batched_gradients_and_learn(self.model,self.credit,self.prior_bank,
            cache,self.static_directions,measurements,self.static_indices)
        self.actuator.apply(self.last_grads)
        self.logits=cache['logits']
