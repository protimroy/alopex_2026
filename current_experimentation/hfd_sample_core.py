"""Experimental HFD-JP: subsampled examples for prior measurement only.

No reverse-mode credit. Full-batch predictions precede every prior update.
"""
import torch
import hfd_final_core as c
from hfd_half_core import HalfGraphHFDOptimizer


def measurement_cache(cache,indices):
    return {
        'logits':cache['logits'].index_select(0,indices),
        'ln_caches':[(x.index_select(0,indices),s.index_select(0,indices)) for x,s in cache['ln_caches']],
        'head_ln':tuple(t.index_select(0,indices) for t in cache['head_ln']),
        'gelu_derivs':[t.index_select(0,indices) for t in cache['gelu_derivs']],
    }


@torch.no_grad()
def decode_and_learn(credit,cache,directions,measurements,indices):
    if credit.kind!='control_variate' or credit.config.get('correction',True):
        raise ValueError('Subsampled prior learning requires correction=False')
    scale=cache['head_ln'][1]
    # Materialize credit for every training example using the OLD priors.
    credits=[scale*(cache['lossgrad']@prior.T) for prior in credit.priors]
    sampled_scale=scale.index_select(0,indices)
    for prior,u,jvp in zip(credit.priors,directions,measurements):
        observed=(jvp/sampled_scale[:,:,None]).mean(0)
        prior.add_(u@(observed-u.T@prior),alpha=credit.config.get('prior_rate',1.))
    return credits


class SampleGraphHFDOptimizer(HalfGraphHFDOptimizer):
    def __init__(self,*args,measurement_examples=16,**kwargs):
        super().__init__(*args,**kwargs)
        if measurement_examples<1:raise ValueError('Positive measurement sample size required')
        self.measurement_examples=measurement_examples
        device=next(self.model.parameters()).device
        # Independent stream: do not change canonical direction RNG consumption.
        seed=args[2] if len(args)>2 else kwargs['seed']
        self.sample_rng=torch.Generator(device=device).manual_seed(seed+314159)

    @torch.no_grad()
    def prepare(self,images,targets):
        if not self.initialized:
            if self.measurement_examples>len(targets):raise ValueError('Measurement count exceeds batch')
            self.static_indices=torch.arange(self.measurement_examples,device=images.device)
        super().prepare(images,targets)

    def _body(self):
        cache=c.primal_cache(self.model,self.static_images,self.static_targets)
        sampled=measurement_cache(cache,self.static_indices)
        measurements=self.transport(self.model,sampled,self.static_directions)
        credits=decode_and_learn(self.credit,cache,self.static_directions,measurements,self.static_indices)
        self.last_grads=c.gradients_from_hidden_credit(self.model,cache,credits)
        self.actuator.apply(self.last_grads)
        self.logits=cache['logits']

    @torch.no_grad()
    def step(self,images,targets,lr):
        with c.forward_only_guard():
            self.prepare(images,targets)
            if images.shape!=self.static_images.shape or targets.shape!=self.static_targets.shape:
                raise ValueError('Fixed training batch required')
            if self.measurement_examples<len(targets):
                fresh=torch.randperm(len(targets),device=images.device,generator=self.sample_rng)[:self.measurement_examples]
                self.static_indices.copy_(fresh)
            return super().step(images,targets,lr)
