"""ORACLE DIAGNOSTIC ONLY: check frozen BF16 transport at new model shapes."""
import torch
import torch.nn.functional as F
import hfd_final_core as c
import hfd_final_support as s
from hfd_final_oracle_diagnostics import capture


def audit(width,depth,images,targets,device='cuda'):
    s.seed_all(1519)
    model=c.ResidualMLP(width,depth).to(device)
    images,targets=images.to(device),targets.to(device)
    logits,_,hidden=capture(model,images)
    F.cross_entropy(logits,targets,label_smoothing=.05).backward()  # DIAGNOSTIC ONLY
    cache=c.primal_cache(model,images,targets)
    estimator=c.SparseForwardCredit(model,{'estimator':'control_variate','rank':16,'correction':False},1519)
    directions=estimator.directions(len(targets))
    measured=c.hidden_directional_jacobians(model,cache,directions)
    layers=[]
    for i,(h,u,m) in enumerate(zip(hidden,directions,measured)):
        expected=(h.grad*len(targets))@u
        actual=(m*cache['lossgrad'][:,None,:]).sum(-1)
        layers.append({'layer':i,**s.comparison(actual,expected)})
    minimum=min(r['cosine'] for r in layers)
    maximum=max(r['relative_error'] for r in layers)
    return {'role':'one-batch reverse-mode diagnostic only; no parameter updates',
            'width':width,'hidden_stages':depth,'batch_size':len(targets),'seed':1519,
            'tangent_dtype':str(c.TANGENT_DTYPE),'layers':layers,
            'minimum_cosine':minimum,'maximum_relative_error':maximum,
            'passed':minimum>.999 and maximum<.01,
            'thresholds':{'minimum_cosine_exclusive':.999,'maximum_relative_error_exclusive':.01}}
