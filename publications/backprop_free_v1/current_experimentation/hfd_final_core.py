"""Forward-only HFD reference components. No oracle or training-on-import code.

The candidate is frozen by hfd_final_cifar10.py only after calibration.
Coordinate primitives below preserve the audited v1 mathematical implementation.
"""
import contextlib
import math
from unittest.mock import patch
import torch
import torch.nn as nn
import torch.nn.functional as F
WIDTH=512
HIDDEN_STAGES=7
RES_SCALE=.5
LABEL_SMOOTHING=.05
WEIGHT_DECAY=.01
TANGENT_DTYPE=torch.bfloat16
SQRT_2=math.sqrt(2.)
SQRT_2PI=math.sqrt(2.*math.pi)


@contextlib.contextmanager
def forward_only_guard():
    """Reject reverse-mode, VJP and retained-gradient APIs during genuine HFD."""
    def prohibited(*args, **kwargs):
        raise RuntimeError('Final HFD attempted prohibited reverse-mode credit')
    entries = [(torch.Tensor,'backward'),(torch.Tensor,'retain_grad'),
               (torch.Tensor,'register_hook'),(torch.autograd,'backward'),
               (torch.Tensor,'register_post_accumulate_grad_hook'),
               (torch.autograd,'grad'),(nn.Module,'register_backward_hook'),
               (nn.Module,'register_full_backward_hook'),
               (nn.Module,'register_full_backward_pre_hook'),
               (nn.modules.module,'register_module_full_backward_hook'),
               (nn.modules.module,'register_module_full_backward_pre_hook'),
               (torch.func,'vjp'),(torch.func,'jacrev'),(torch.func,'grad'),
               (torch.func,'grad_and_value'),
               (torch.autograd.functional,'vjp'),(torch.autograd.functional,'jacobian')]
    with contextlib.ExitStack() as stack:
        for obj,name in entries:
            if hasattr(obj,name): stack.enter_context(patch.object(obj,name,prohibited))
        stack.enter_context(torch.no_grad())
        yield

class ResidualMLP(nn.Module):
    def __init__(self, width=WIDTH, hidden_stages=HIDDEN_STAGES, res_scale=RES_SCALE):
        super().__init__()
        self.width = width
        self.hidden_stages = hidden_stages
        self.res_scale = res_scale

        self.inp = nn.Linear(3072, width)
        self.blocks = nn.ModuleList([
            nn.Linear(width, width) for _ in range(hidden_stages - 1)
        ])
        self.head = nn.Linear(width, 10)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.inp.weight)
        nn.init.zeros_(self.inp.bias)
        for block in self.blocks:
            nn.init.xavier_uniform_(block.weight, gain=0.7)
            nn.init.zeros_(block.bias)
        nn.init.xavier_uniform_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, images):
        x = images.flatten(1)
        a = self.inp(x)
        h = F.gelu(a)
        for block in self.blocks:
            u = F.layer_norm(h, (self.width,))
            a = block(u)
            h = h + self.res_scale * F.gelu(a)
        uhead = F.layer_norm(h, (self.width,))
        return self.head(uhead)

def parameter_count(model):
    return sum(p.numel() for p in model.parameters())

def gelu_prime(x):
    return (
        0.5 * (1.0 + torch.erf(x / SQRT_2))
        + x * torch.exp(-0.5 * x * x) / SQRT_2PI
    )

def ln_cache(x, eps=1e-5):
    mean = x.mean(dim=-1, keepdim=True)
    xc = x - mean
    var = (xc * xc).mean(dim=-1, keepdim=True)
    invstd = torch.rsqrt(var + eps)
    xhat = xc * invstd
    return xhat, invstd

def ln_jvp(dx, xhat, invstd):
    # dx [B,K,W], xhat [B,W], invstd [B,1]
    mean_dx = dx.mean(dim=-1, keepdim=True)
    mean_xhat_dx = (xhat[:, None, :] * dx).mean(dim=-1, keepdim=True)
    return invstd[:, None, :] * (
        dx - mean_dx - xhat[:, None, :] * mean_xhat_dx
    )

def linear_flat_jvp(x, weight):
    shape = x.shape
    out = x.reshape(-1, shape[-1]) @ weight.T
    return out.reshape(*shape[:-1], weight.shape[0])

@torch.no_grad()
def primal_cache(model, images, targets):
    x = images.flatten(1)

    local_inputs = []
    preacts = []
    gelu_derivs = []
    ln_caches = []

    a = model.inp(x)
    h = F.gelu(a)
    local_inputs.append(x)
    preacts.append(a)
    gelu_derivs.append(gelu_prime(a))

    for block in model.blocks:
        xhat, invstd = ln_cache(h)
        ln_caches.append((xhat, invstd))
        a = block(xhat)
        h = h + model.res_scale * F.gelu(a)
        local_inputs.append(xhat)
        preacts.append(a)
        gelu_derivs.append(gelu_prime(a))

    xhat_head, invstd_head = ln_cache(h)
    logits = model.head(xhat_head)

    p = F.softmax(logits, dim=-1)
    q = torch.full_like(p, LABEL_SMOOTHING / 10.0)
    q[torch.arange(len(targets), device=targets.device), targets] += 1.0 - LABEL_SMOOTHING

    # Per-example dL/dlogits BEFORE minibatch averaging.
    lossgrad = p - q

    return {
        "local_inputs": local_inputs,
        "preacts": preacts,
        "gelu_derivs": gelu_derivs,
        "ln_caches": ln_caches,
        "head_ln": (xhat_head, invstd_head),
        "uhead": xhat_head,
        "logits": logits,
        "lossgrad": lossgrad,
    }

class CyclicCoordinateSchedule:
    def __init__(self, width, K_list, seed):
        self.width = width
        self.K_list = list(K_list)
        self.perms = []
        self.offsets = []
        for li, K in enumerate(self.K_list):
            g = torch.Generator(device="cpu").manual_seed(seed + 15000 + li)
            self.perms.append(torch.randperm(width, generator=g))
            self.offsets.append(0)

    def next(self, device):
        rows_list = []
        for li, K in enumerate(self.K_list):
            perm = self.perms[li]
            off = self.offsets[li]
            end = off + K
            if end <= self.width:
                rows = perm[off:end]
            else:
                rows = torch.cat((perm[off:], perm[: end - self.width]))
            self.offsets[li] = end % self.width
            rows_list.append(rows.to(device, non_blocking=True))
        return rows_list

def birth_coordinate_tangent(gelu_deriv, rows, scale=1.0):
    B, W = gelu_deriv.shape
    K = rows.numel()
    out = torch.zeros((B, K, W), device=gelu_deriv.device, dtype=TANGENT_DTYPE)
    vals = (gelu_deriv[:, rows] * scale).to(TANGENT_DTYPE)
    idx = rows.view(1, K, 1).expand(B, K, 1)
    return out.scatter(2, idx, vals.unsqueeze(-1))

@torch.no_grad()
def coordinate_directional_derivatives(model, cache, rows_list):
    """Return per-example dL/da along each selected coordinate direction."""
    L = model.hidden_stages
    K_list = [r.numel() for r in rows_list]

    active = birth_coordinate_tangent(cache["gelu_derivs"][0], rows_list[0], 1.0)
    spans = [(0, K_list[0])]
    total = K_list[0]

    for j in range(1, L):
        xhat, invstd = cache["ln_caches"][j - 1]

        # Keep LN algebra in FP32, cast to BF16 for the large GEMM on CUDA.
        du = ln_jvp(active.float(), xhat, invstd).to(TANGENT_DTYPE)
        da = linear_flat_jvp(du, model.blocks[j - 1].weight.to(TANGENT_DTYPE))

        active = (
            active
            + model.res_scale
            * cache["gelu_derivs"][j][:, None, :].to(TANGENT_DTYPE)
            * da
        )

        new = birth_coordinate_tangent(
            cache["gelu_derivs"][j], rows_list[j], model.res_scale
        )
        active = torch.cat((active, new), dim=1)

        spans.append((total, total + K_list[j]))
        total += K_list[j]

    xhat_head, invstd_head = cache["head_ln"]
    duhead = ln_jvp(active.float(), xhat_head, invstd_head).to(TANGENT_DTYPE)
    dz = linear_flat_jvp(duhead, model.head.weight.to(TANGENT_DTYPE))

    dl_all = (cache["lossgrad"][:, None, :].to(dz.dtype) * dz).sum(dim=-1).float()
    return [dl_all[:, lo:hi] for lo, hi in spans]

class CoordinateHFDAdam:
    def __init__(self, model, betas=(0.9, 0.999), eps=1e-8, weight_decay=WEIGHT_DECAY):
        self.model = model
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.step_num = 0

        self.params = []
        for layer in [model.inp] + list(model.blocks):
            self.params.extend((layer.weight, layer.bias))
        self.params.extend((model.head.weight, model.head.bias))

        self.m = [torch.zeros_like(p) for p in self.params]
        self.v = [torch.zeros_like(p) for p in self.params]

    @torch.no_grad()
    def step(self, grads, lr):
        self.step_num += 1
        t = self.step_num
        b1, b2 = self.beta1, self.beta2
        bc1 = 1.0 - b1**t
        bc2 = 1.0 - b2**t

        for p, g, m, v in zip(self.params, grads, self.m, self.v):
            if self.weight_decay and p.ndim > 1:
                p.mul_(1.0 - lr * self.weight_decay)

            m.mul_(b1).add_(g, alpha=1.0 - b1)
            v.mul_(b2).addcmul_(g, g, value=1.0 - b2)

            p.addcdiv_(m / bc1, (v / bc2).sqrt().add_(self.eps), value=-lr)

def cosine_lr(base_lr, step, total_steps):
    if total_steps <= 1:
        return base_lr
    frac = (step - 1) / (total_steps - 1)
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * frac))

@torch.no_grad()
def hfd_parameter_gradients(model, cache, rows_list, dls):
    B = cache["logits"].shape[0]
    W = model.width
    grads = []

    for layer, inp, rows, dl in zip(
        [model.inp] + list(model.blocks),
        cache["local_inputs"],
        rows_list,
        dls,
    ):
        K = rows.numel()
        ghat = torch.zeros((B, W), device=inp.device, dtype=torch.float32)
        ghat[:, rows] = dl.float() * (W / K)

        gw = ghat.T @ inp.float() / B
        gb = ghat.mean(dim=0)
        grads.extend((gw, gb))

    # Exact local readout gradient; no backprop through hidden layers.
    gz = cache["lossgrad"].float()
    uhead = cache["uhead"].float()
    grads.extend((gz.T @ uhead / B, gz.mean(dim=0)))
    return grads


def hadamard(width, device):
    if width < 1 or width & (width-1):
        raise ValueError('Structured directions require power-of-two width')
    h=torch.ones(1,1,device=device)
    while len(h)<width:
        h=torch.cat((torch.cat((h,h),1),torch.cat((h,-h),1)),0)
    return h/math.sqrt(width)


@torch.no_grad()
def hidden_directional_jacobians(model, cache, directions):
    """JVP of logits wrt post-activation hidden states; no reverse transport.

    Directions: [W,r] shared across examples or [B,W,r] independent.
    Output per stage: [B,r,C]. All channels share the single primal cache.
    """
    batch=cache['logits'].shape[0]
    def birth(u):
        t=u.T.unsqueeze(0).expand(batch,-1,-1) if u.ndim==2 else u.transpose(1,2)
        return t.to(TANGENT_DTYPE)
    active=birth(directions[0])
    spans=[(0,active.shape[1])]
    for j in range(1,model.hidden_stages):
        xhat,invstd=cache['ln_caches'][j-1]
        du=ln_jvp(active.float(),xhat,invstd).to(TANGENT_DTYPE)
        da=linear_flat_jvp(du,model.blocks[j-1].weight.to(TANGENT_DTYPE))
        active=active+model.res_scale*cache['gelu_derivs'][j][:,None,:].to(TANGENT_DTYPE)*da
        new=birth(directions[j])
        spans.append((active.shape[1],active.shape[1]+new.shape[1]))
        active=torch.cat((active,new),1)
    du=ln_jvp(active.float(),*cache['head_ln']).to(TANGENT_DTYPE)
    dz=linear_flat_jvp(du,model.head.weight.to(TANGENT_DTYPE)).float()
    return [dz[:,lo:hi] for lo,hi in spans]


@torch.no_grad()
def gradients_from_hidden_credit(model,cache,credits):
    batch=cache['logits'].shape[0]
    grads=[]
    for i,(credit,inp,deriv) in enumerate(zip(credits,cache['local_inputs'],cache['gelu_derivs'])):
        ga=credit*deriv*(1. if i==0 else model.res_scale)
        grads.extend((ga.T@inp/batch,ga.mean(0)))
    gz=cache['lossgrad']
    grads.extend((gz.T@cache['uhead']/batch,gz.mean(0)))
    return grads


class SparseForwardCredit:
    """Experimental estimators, none containing an oracle dependency.

    coordinate: original shared coordinate estimator at preactivations.
    orthogonal: fresh shared signed-Hadamard hidden-state directions.
    independent: per-example independently signed orthogonal hidden directions.
    control_variate: learned common downstream Jacobian plus an unbiased
        signed-Hadamard residual correction. Predictor state is UPDATED AFTER
        decoding, so the current random sketch cannot leak into its own prior.

    The common Jacobian predictor uses head inverse standard deviation s_b as
    an available primal feature: J_b ~= s_b A_i. A_i is fitted from JVP outputs,
    never from a hidden-gradient target. No claim is made that this model is exact.
    """
    def __init__(self,model,config,seed):
        self.model=model
        self.config=dict(config)
        self.kind=config['estimator']
        if self.kind not in ['coordinate','orthogonal','independent','control_variate']:
            raise ValueError(self.kind)
        self.ranks=list(config.get('K',[config.get('rank',16)]*model.hidden_stages))
        if len(self.ranks)!=model.hidden_stages or any(not 0<r<=model.width for r in self.ranks):
            raise ValueError('Invalid forward rank')
        device=model.inp.weight.device
        self.rng=torch.Generator(device=device).manual_seed(seed+271828)
        self.schedule=CyclicCoordinateSchedule(model.width,self.ranks,seed)
        self.H=hadamard(model.width,device) if self.kind!='coordinate' else None
        self.priors=[torch.zeros(model.width,model.head.out_features,device=device) for _ in self.ranks]

    @torch.no_grad()
    def directions(self,batch):
        width=self.model.width
        device=self.model.inp.weight.device
        result=[]
        for rank in self.ranks:
            if self.kind=='independent':
                # Each example has an orthonormal frame. Conditional on the
                # common column set, independent signs give E[U_b U_b^T]=r/W I.
                rows=torch.randperm(width,device=device,generator=self.rng)[:rank]
                signs=2*torch.randint(0,2,(batch,width,1),device=device,generator=self.rng).float()-1
                result.append(self.H[:,rows].unsqueeze(0)*signs)
            else:
                rows=torch.randperm(width,device=device,generator=self.rng)[:rank]
                signs=2*torch.randint(0,2,(width,),device=device,generator=self.rng).float()-1
                result.append(self.H[:,rows]*signs[:,None])
        return result

    @torch.no_grad()
    def decode(self,cache,directions,measurements,update_prior=True):
        credits=[]
        gz=cache['lossgrad']
        scale=cache['head_ln'][1]  # Known primal feature [B,1], not reverse credit.
        for i,(u,jvp) in enumerate(zip(directions,measurements)):
            d=(jvp*gz[:,None,:]).sum(-1)
            if self.kind=='independent':
                gh=(self.model.width/u.shape[-1])*torch.bmm(u,d.unsqueeze(-1)).squeeze(-1)
            elif self.kind=='orthogonal':
                gh=(self.model.width/u.shape[-1])*(d@u.T)
            elif self.kind=='control_variate':
                prior=self.priors[i]
                prediction=scale*(gz@prior.T)
                residual=d-prediction@u
                gh=prediction
                if self.config.get('correction',True):
                    gh=gh+(self.model.width/u.shape[-1])*(residual@u.T)
                if update_prior:
                    # Normalize before averaging to fit the conditional Jacobian.
                    observed=(jvp/scale[:,:,None]).mean(0)
                    prior.add_(u@(observed-u.T@prior),alpha=self.config.get('prior_rate',1.))
            else:
                raise ValueError(self.kind)
            credits.append(gh)
        return credits

    @torch.no_grad()
    def gradients(self,images,targets):
        cache=primal_cache(self.model,images,targets)
        if self.kind=='coordinate':
            rows=self.schedule.next(images.device)
            dls=coordinate_directional_derivatives(self.model,cache,rows)
            grads=hfd_parameter_gradients(self.model,cache,rows,dls)
        else:
            directions=self.directions(len(targets))
            measurements=hidden_directional_jacobians(self.model,cache,directions)
            credits=self.decode(cache,directions,measurements)
            grads=gradients_from_hidden_credit(self.model,cache,credits)
        return cache['logits'],grads


class SamplingCorrectedAdam(CoordinateHFDAdam):
    """Coordinate-only ablation: remove idealized 1/p inflation of ghat^2.

    Under uniform sampling of a fixed gradient, E[ghat^2]=g^2/p. Multiplying
    the squared observation by p addresses that inflation. This is not a proof
    of conditional unbiasedness during adaptive fixed-cyclic training.
    """
    def __init__(self,model,ranks):
        super().__init__(model)
        self.scales=[p for r in ranks for p in [r/model.width]*2]+[1.,1.]

    @torch.no_grad()
    def step(self,grads,lr):
        self.step_num+=1
        for p,g,m,v,prob in zip(self.params,grads,self.m,self.v,self.scales):
            if p.ndim>1:p.mul_(1-lr*self.weight_decay)
            m.mul_(self.beta1).add_(g,alpha=1-self.beta1)
            v.mul_(self.beta2).addcmul_(g,g,value=(1-self.beta2)*prob)
            p.addcdiv_(m/(1-self.beta1**self.step_num),
                       (v/(1-self.beta2**self.step_num)).sqrt().add_(self.eps),value=-lr)


class HFDOptimizer:
    """Strict reference optimizer. Pass the calibration-frozen configuration.

    Call under forward_only_guard() in the training driver; each step also
    enters the guard so standalone callers receive the same protection.
    """
    def __init__(self,model,config,seed):
        model.requires_grad_(False)
        self.model=model
        self.credit=SparseForwardCredit(model,config,seed)
        if config.get('second_moment')=='sampling_corrected':
            if config['estimator']!='coordinate':raise ValueError('Sampling correction is coordinate-only')
            self.actuator=SamplingCorrectedAdam(model,self.credit.ranks)
        else:
            self.actuator=CoordinateHFDAdam(model)

    def step(self,images,targets,lr):
        with forward_only_guard():
            logits,grads=self.credit.gradients(images,targets)
            self.actuator.step(grads,lr)
            assert all(p.grad is None and not p.requires_grad for p in self.model.parameters())
            return logits
