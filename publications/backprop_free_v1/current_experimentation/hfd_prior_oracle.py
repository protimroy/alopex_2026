"""REVERSE-MODE DIAGNOSTICS ONLY. Never imported by a genuine HFD optimizer."""
import math
import torch
import torch.nn.functional as F
import hfd_final_core as c

LAYERS=[0,7,15,23,31]


def oracle_batch(model,x,y,layers):
    h=F.gelu(model.inp(x.flatten(1)));hidden=[h]
    for block in model.blocks:
        h=h+model.res_scale*F.gelu(block(F.layer_norm(h,(model.width,))))
        hidden.append(h)
    logits=model.head(F.layer_norm(h,(model.width,)))
    chosen=[hidden[i] for i in layers];jac=[[] for _ in layers]
    for cls in range(10):
        grads=torch.autograd.grad(logits[:,cls].sum(),chosen,retain_graph=cls<9)
        for dst,g in zip(jac,grads):dst.append(g.detach())
    cache=c.primal_cache(model,x,y)
    result=[]
    for layer,parts in zip(layers,jac):
        feature=F.layer_norm(hidden[layer].detach(),(model.width,))
        generator=torch.Generator(device=x.device).manual_seed(424242+layer)
        projection=(2*torch.randint(0,2,(model.width,3),device=x.device,generator=generator).float()-1)/math.sqrt(model.width)
        q=torch.cat([torch.ones(len(x),1,device=x.device),torch.tanh(feature@projection)],1)
        result.append({'jacobian':torch.stack(parts,-1),'q':q,'scale':cache['head_ln'][1],
                       'gz':cache['lossgrad'],'inp':cache['local_inputs'][layer],
                       'derivative':cache['gelu_derivs'][layer],'images':x.detach(),'targets':y.detach()})
    return result


@torch.no_grad()
def ridge_fit(x,y):
    # Identical relative ridge for shared and conditional controls; solve in FP64.
    x=x.double();y=y.double();gram=x.T@x
    ridge=1e-3*(gram.trace()/gram.shape[0]).clamp_min(1e-12)
    return torch.linalg.solve(gram+ridge*torch.eye(gram.shape[0],device=x.device,dtype=x.dtype),x.T@y).float()


@torch.no_grad()
def fit_predictors(data):
    g=(data['jacobian']*data['gz'][:,None,:]).sum(-1)
    x=data['scale']*data['gz']
    conditional=(data['q'][:,:,None]*x[:,None,:]).flatten(1)
    return {'fresh_mean':(data['jacobian']/data['scale'][:,:,None]).mean(0),
            'shared_credit_fit':ridge_fit(x,g),'conditional_credit_fit':ridge_fit(conditional,g)}


@torch.no_grad()
def predictions(data,prior,fit):
    x=data['scale']*data['gz']
    return {'oracle':(data['jacobian']*data['gz'][:,None,:]).sum(-1),
            'persistent':data['scale']*(data['gz']@prior.T),
            'fresh_mean':data['scale']*(data['gz']@fit['fresh_mean'].T),
            'shared_credit_fit':x@fit['shared_credit_fit'],
            'conditional_credit_fit':(data['q'][:,:,None]*x[:,None,:]).flatten(1)@fit['conditional_credit_fit']}


@torch.no_grad()
def parameter_grads(data,hidden,layer,res_scale=.5):
    ga=hidden*data['derivative']*(1. if layer==0 else res_scale)
    return ga.T@data['inp']/len(ga),ga.mean(0)


@torch.no_grad()
def shadow_update(p,g,m,v,step,lr):
    mn=m*.9+g*.1;vn=v*.999+g.square()*.001
    delta=(-lr)*((mn/(1-.9**step))/((vn/(1-.999**step)).sqrt()+1e-8))
    if p.ndim>1:delta=delta+((p*(1-lr*.01))-p)
    return delta
