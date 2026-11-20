"""CUDA Graph replay of validated fused-v2 credit and tensor-controlled Adam.

Directions are generated outside capture with the original private RNG.
"""
import time
import torch
import hfd_final_core as c
from hfd_fused_core import FusedTransport


class TensorControlledAdam(c.CoordinateHFDAdam):
    def __init__(self,model):
        super().__init__(model)
        device=next(model.parameters()).device
        self.controls=torch.empty(4,device=device,dtype=torch.float32)
        self.host_controls=torch.empty(4,dtype=torch.float32,pin_memory=device.type=='cuda')

    @torch.no_grad()
    def set_controls(self,step,lr):
        self.step_num=step
        self.host_controls.copy_(torch.tensor([lr,1-self.beta1**step,1-self.beta2**step,
                                               1-lr*self.weight_decay],dtype=torch.float32))
        # Synchronous tiny upload: the pinned source is safe to reuse next step.
        self.controls.copy_(self.host_controls,non_blocking=False)

    @torch.no_grad()
    def apply(self,grads):
        lr,bc1,bc2,decay=self.controls.unbind()
        for p,g,m,v in zip(self.params,grads,self.m,self.v):
            if self.weight_decay and p.ndim>1:p.mul_(decay)
            m.mul_(self.beta1).add_(g,alpha=1-self.beta1)
            v.mul_(self.beta2).addcmul_(g,g,value=1-self.beta2)
            # Tensor LR cannot be passed as addcdiv_'s Python scalar value.
            # This equivalent expression is audited for FP32 rounding changes.
            p.add_(-lr*((m/bc1)/((v/bc2).sqrt()+self.eps)))


class GraphHFDOptimizer:
    def __init__(self,model,config,seed,mode='split_bf16',compiled=True,emulate_cpu=False,
                 replay=True):
        if mode!='split_bf16' or emulate_cpu:raise ValueError('CUDA graph backend uses fused-v2 split_bf16')
        if config['estimator']!='control_variate' or config.get('correction',True):raise ValueError('Frozen JP required')
        model.requires_grad_(False)
        self.model=model;self.credit=c.SparseForwardCredit(model,config,seed)
        self.transport=FusedTransport(mode,compiled)
        self.actuator=TensorControlledAdam(model)
        self.use_replay=replay;self.graph=None;self.initialized=False
        self.steps=0;self.setup_seconds=0.

    def _body(self):
        cache=c.primal_cache(self.model,self.static_images,self.static_targets)
        measurements=self.transport(self.model,cache,self.static_directions)
        credits=self.credit.decode(cache,self.static_directions,measurements)
        self.last_grads=c.gradients_from_hidden_credit(self.model,cache,credits)
        self.actuator.apply(self.last_grads)
        self.logits=cache['logits']

    @torch.no_grad()
    def prepare(self,images,targets):
        if self.initialized:return
        if not images.is_cuda:raise RuntimeError('Local CUDA GPU required')
        start=time.perf_counter()
        self.static_images=images.clone();self.static_targets=targets.clone()
        rng=self.credit.rng.get_state()
        self.static_directions=[u.clone() for u in self.credit.directions(len(targets))]
        self.credit.rng.set_state(rng)
        self.actuator.set_controls(1,.001)
        if self.use_replay:
            state=list(self.model.parameters())+self.actuator.m+self.actuator.v+self.credit.priors
            snapshots=[t.clone() for t in state]
            current=torch.cuda.current_stream(images.device)
            warm=torch.cuda.Stream(device=images.device);warm.wait_stream(current)
            with c.forward_only_guard(),torch.cuda.stream(warm):
                for _ in range(3):self._body()
            current.wait_stream(warm)
            for tensor,snapshot in zip(state,snapshots):tensor.copy_(snapshot)
            self.graph=torch.cuda.CUDAGraph()
            with c.forward_only_guard(),torch.cuda.graph(self.graph):self._body()
            for tensor,snapshot in zip(state,snapshots):tensor.copy_(snapshot)
            torch.cuda.synchronize(images.device)
        self.actuator.step_num=0
        self.initialized=True;self.setup_seconds=time.perf_counter()-start

    @torch.no_grad()
    def step(self,images,targets,lr):
        with c.forward_only_guard():
            self.prepare(images,targets)
            if images.shape!=self.static_images.shape or targets.shape!=self.static_targets.shape:
                raise ValueError('CUDA Graph requires the fixed captured batch shape; no silent recapture')
            if images.device!=self.static_images.device or images.dtype!=self.static_images.dtype:
                raise ValueError('Captured image device/dtype mismatch')
            if targets.device!=self.static_targets.device or targets.dtype!=self.static_targets.dtype:
                raise ValueError('Captured target device/dtype mismatch')
            self.static_images.copy_(images);self.static_targets.copy_(targets)
            fresh=self.credit.directions(len(targets))
            for fixed,new in zip(self.static_directions,fresh):fixed.copy_(new)
            self.steps+=1;self.actuator.set_controls(self.steps,lr)
            if self.use_replay:self.graph.replay()
            else:self._body()
            assert all(p.grad is None and not p.requires_grad for p in self.model.parameters())
            return self.logits
