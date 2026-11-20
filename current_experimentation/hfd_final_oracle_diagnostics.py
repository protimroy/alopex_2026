"""REVERSE-MODE RESEARCH DIAGNOSTICS ONLY. This module is not HFD training.

Provides exact-actuator/full-rank trajectory anchors and off-policy estimator,
parameter-geometry, spectrum, temporal-persistence and shadow-Adam diagnostics.
"""
import copy
import json
import math
import statistics
import torch
import torch.nn.functional as F
import hfd_final_core as c
import hfd_final_support as s


def adam(model,lr=.001):
    return torch.optim.AdamW([
        {'params':[p for p in model.parameters() if p.ndim>1],'weight_decay':.01},
        {'params':[p for p in model.parameters() if p.ndim==1],'weight_decay':0.},
    ],lr=lr,betas=(.9,.999),eps=1e-8)


def capture(model,images):
    a=model.inp(images.flatten(1));a.retain_grad()
    h=F.gelu(a);h.retain_grad()
    preacts=[a];hidden=[h]
    for block in model.blocks:
        a=block(F.layer_norm(h,(model.width,)));a.retain_grad()
        h=h+model.res_scale*F.gelu(a);h.retain_grad()
        preacts.append(a);hidden.append(h)
    logits=model.head(F.layer_norm(h,(model.width,)))
    return logits,preacts,hidden


def anchors(device='cuda',tiny=False):
    s.seed_all(1519)
    width,stages,batch,steps=(8,3,4,5) if tiny else (512,7,16,8)
    models=[c.ResidualMLP(width,stages).to(device) for _ in range(3)]
    models[1].load_state_dict(models[0].state_dict());models[2].load_state_dict(models[0].state_dict())
    models[2].requires_grad_(False)
    exact_act=c.CoordinateHFDAdam(models[0]);reference=adam(models[1])
    full_act=c.CoordinateHFDAdam(models[2])
    if not tiny:
        loader,_=s.loaders(1519,batch=batch)
        batches=iter(loader)
    original_dtype=c.TANGENT_DTYPE;c.TANGENT_DTYPE=torch.float32
    records=[]
    for step in range(steps):
        if tiny: images,targets=torch.randn(batch,3,32,32),torch.randint(0,10,(batch,))
        else: images,targets=next(batches)
        images,targets=images.to(device),targets.to(device)
        before=[torch.cat([p.detach().flatten() for p in model.parameters()]) for model in models]
        lr=c.cosine_lr(.001,step+1,steps+1)  # Last checked update remains nonzero.
        for model in models[:2]:
            model.zero_grad(set_to_none=True)
            F.cross_entropy(model(images),targets,label_smoothing=.05).backward()
        exact_act.step([p.grad for p in models[0].parameters()],lr)
        for pg in reference.param_groups:pg['lr']=lr
        reference.step()
        with c.forward_only_guard():
            cache=c.primal_cache(models[2],images,targets)
            rows=[torch.arange(width,device=device) for _ in range(stages)]
            dls=c.coordinate_directional_derivatives(models[2],cache,rows)
            grads=c.hfd_parameter_gradients(models[2],cache,rows,dls)
            full_act.step(grads,lr)
        after=[torch.cat([p.detach().flatten() for p in model.parameters()]) for model in models]
        records.append({'step':step+1,'oracle_actuator_update':s.comparison(after[0]-before[0],after[1]-before[1]),
                        'oracle_actuator_parameters':s.comparison(after[0],after[1]),
                        'full_forward_update':s.comparison(after[2]-before[2],after[1]-before[1]),
                        'full_forward_parameters':s.comparison(after[2],after[1])})
    # Audit every new JVP output channel, not just its contraction with CE.
    model=models[1];model.zero_grad(set_to_none=True)
    logits,acts,hidden=capture(model,images)
    jacobians=[[] for _ in hidden]
    for cls in range(10):
        gs=torch.autograd.grad(logits[:,cls].sum(),hidden,retain_graph=True)
        for j,g in enumerate(gs):jacobians[j].append(g.detach())
    exact=[torch.stack(xs,-1) for xs in jacobians]
    cache=c.primal_cache(model,images,targets)
    jvp_checks={}
    for kind in ['orthogonal','independent','control_variate']:
        credit=c.SparseForwardCredit(model,{'estimator':kind,'rank':min(16,width)},1519)
        directions=credit.directions(batch)
        for dtype in ([torch.float32] if tiny else [torch.float32,torch.bfloat16]):
            c.TANGENT_DTYPE=dtype
            measured=c.hidden_directional_jacobians(model,cache,directions)
            comparisons=[]
            for u,j,meas in zip(directions,exact,measured):
                expected=torch.einsum('wr,bwc->brc',u,j) if u.ndim==2 else torch.einsum('bwr,bwc->brc',u,j)
                comparisons.append(s.comparison(meas,expected))
            jvp_checks[kind+'_'+str(dtype)]=comparisons
    c.TANGENT_DTYPE=original_dtype
    # Delta subtraction is more sensitive than parameter trajectories in FP32.
    passed=(max(r['oracle_actuator_parameters']['relative_error'] for r in records)<1e-5
            and max(r['oracle_actuator_update']['relative_error'] for r in records)<.005
            and max(r['full_forward_parameters']['relative_error'] for r in records)<1e-4
            and max(r['full_forward_update']['relative_error'] for r in records)<.01
            and min(x['cosine'] for checks in jvp_checks.values() for x in checks)>.999)
    result={'role':'oracle diagnostics, not genuine HFD','passed':passed,'tiny_test':tiny,
            'width':width,'stages':stages,'batch_size':batch,'full_rank':width,
            'full_rank_used_only_for_sanity_check':True,'trajectory':records,'new_jvp_audits':jvp_checks,
            'thresholds':{'actuator_parameter_relative_error':1e-5,'actuator_update_relative_error':.005,
                          'full_forward_parameter_relative_error':1e-4,'full_forward_update_relative_error':.01,
                          'minimum_jvp_cosine':.999}}
    if not tiny:s.save('anchor_diagnostics.json',result)
    assert passed, 'Actuator/full-forward anchor or new JVP audit failed; stop research training'
    return result


class ShadowAdam:
    def __init__(self,params,scales=None):
        self.m=[torch.zeros_like(p) for p in params];self.v=[torch.zeros_like(p) for p in params];self.t=0
        self.scales=scales or [1.]*len(params)

    @torch.no_grad()
    def update(self,grads,params):
        self.t+=1;out=[]
        for m,v,g,p,scale in zip(self.m,self.v,grads,params,self.scales):
            m.mul_(.9).add_(g,alpha=.1);v.mul_(.999).addcmul_(g,g,value=.001*scale)
            delta=-.001*(m/(1-.9**self.t))/((v/(1-.999**self.t)).sqrt()+1e-8)
            if p.ndim>1:delta=delta-.001*.01*p
            out.append(delta)
        return out


@torch.no_grad()
def spectrum(g,previous=None):
    _,sv,vh=torch.linalg.svd(g,full_matrices=False)
    energy=sv.square();total=energy.sum().clamp_min(1e-20)
    result={'energy_top16':(energy[:16].sum()/total).item(),
            'energy_top32':(energy[:32].sum()/total).item(),
            'participation_rank':(total.square()/energy.square().sum().clamp_min(1e-20)).item(),
            'singular_values':sv.tolist(),
            'coordinate_energy_max_over_mean':(g.square().sum(0).max()/g.square().sum(0).mean().clamp_min(1e-20)).item()}
    if previous is not None:result['previous_basis16_captured_energy']=((g@previous).square().sum()/total).item()
    return result,vh[:16].T


def geometry(steps=64,warmup=200):
    device='cuda';s.seed_all(1519)
    loader,_=s.loaders(1519)
    batches=iter(loader)
    model=c.ResidualMLP().cuda();opt=adam(model)
    for _ in range(warmup):
        x,y=next(batches);x,y=x.cuda(),y.cuda()
        opt.zero_grad(set_to_none=True)
        F.cross_entropy(model(x),y,label_smoothing=.05).backward();opt.step()
    params=list(model.parameters())
    cases=['exact','coordinate','coordinate_moment_corrected','coordinate16','orthogonal','independent','control_variate',
           'learned_prior_only','oracle_current_linear','oracle_previous_linear','oracle_previous_subspace16']
    shadows={name:ShadowAdam(params) for name in cases}
    shadows['coordinate_moment_corrected']=ShadowAdam(params,[p for k in [64,4,4,4,4,16,40] for p in [k/512]*2]+[1.,1.])
    cv=c.SparseForwardCredit(model,{'estimator':'control_variate','rank':16},1519)
    independent=c.SparseForwardCredit(model,{'estimator':'independent','rank':16},1519)
    coords=c.CyclicCoordinateSchedule(512,[64,4,4,4,4,16,40],1519)
    coords16=c.CyclicCoordinateSchedule(512,[16]*7,1519)
    previous_linear=[torch.zeros(10,512,device=device) for _ in range(7)]
    previous_subspace=[None]*7
    records=[];spectra=[]
    for step in range(steps):
        x,y=next(batches);x,y=x.cuda(),y.cuda();opt.zero_grad(set_to_none=True)
        logits,acts,hidden=capture(model,x)
        F.cross_entropy(logits,y,label_smoothing=.05).backward()
        with torch.no_grad():
            exact=[p.grad.detach().clone() for p in params]
            gh=[h.grad.detach()*len(y) for h in hidden]
            cache=c.primal_cache(model,x,y)
            rows=coords.next(device)
            coordinate=c.hfd_parameter_gradients(model,cache,rows,[(a.grad*len(y))[:,r] for a,r in zip(acts,rows)])
            rows16=coords16.next(device)
            coordinate16=c.hfd_parameter_gradients(model,cache,rows16,[(a.grad*len(y))[:,r] for a,r in zip(acts,rows16)])
            directions=cv.directions(len(y))
            measurements=c.hidden_directional_jacobians(model,cache,directions)
            prior=[cache['head_ln'][1]*(cache['lossgrad']@p.T) for p in cv.priors]
            cv_credit=cv.decode(cache,directions,measurements)
            ortho=[(512/16)*(g@u)@u.T for g,u in zip(gh,directions)]
            iu=independent.directions(len(y))
            ind=[(512/16)*torch.bmm(u,torch.einsum('bwr,bw->br',u,g).unsqueeze(-1)).squeeze(-1) for g,u in zip(gh,iu)]
            features=cache['lossgrad']*cache['head_ln'][1]
            gram=features.T@features
            ridge=1e-6*gram.trace().clamp_min(1e-12)/10
            current_linear=[torch.linalg.solve(gram+ridge*torch.eye(10,device=device),features.T@g) for g in gh]
            predicted_previous=[features@p for p in previous_linear]
            projected_previous=[torch.zeros_like(g) if u is None else (g@u)@u.T for g,u in zip(gh,previous_subspace)]
            estimates={'exact':exact,'coordinate':coordinate,'coordinate_moment_corrected':coordinate,'coordinate16':coordinate16}
            coordinate_hidden=[torch.zeros_like(g).scatter(1,r[None,:].expand(len(y),-1),g[:,r]*(512/len(r))) for g,r in zip(gh,rows)]
            coordinate16_hidden=[torch.zeros_like(g).scatter(1,r[None,:].expand(len(y),-1),g[:,r]*32) for g,r in zip(gh,rows16)]
            hidden_estimates={'coordinate':coordinate_hidden,'coordinate_moment_corrected':coordinate_hidden,
                              'coordinate16':coordinate16_hidden}
            for name,credit in [('orthogonal',ortho),('independent',ind),('control_variate',cv_credit),
                                ('learned_prior_only',prior),('oracle_current_linear',[features@p for p in current_linear]),
                                ('oracle_previous_linear',predicted_previous),('oracle_previous_subspace16',projected_previous)]:
                estimates[name]=c.gradients_from_hidden_credit(model,cache,credit)
                hidden_estimates[name]=credit
            updates={name:shadows[name].update(gs,params) for name,gs in estimates.items()}
            if step%8==0 or step==steps-1:
                record={'step':step+1,'cases':{}}
                true_grad=torch.cat([g.flatten() for g in exact]);true_update=torch.cat([g.flatten() for g in updates['exact']])
                for name,gs in estimates.items():
                    if name=='exact':continue
                    record['cases'][name]={'parameter_gradient':s.comparison(torch.cat([g.flatten() for g in gs]),true_grad),
                        'post_adam_update':s.comparison(torch.cat([g.flatten() for g in updates[name]]),true_update),
                        'hidden_credit':[s.comparison(a,b) for a,b in zip(hidden_estimates[name],gh)],
                        'layers':[{'layer':i,'gradient':s.comparison(gs[2*i],exact[2*i]),
                                   'update':s.comparison(updates[name][2*i],updates['exact'][2*i])} for i in range(8)]}
                records.append(record)
                layer_spectra=[]
                for i,g in enumerate(gh):
                    hs,basis=spectrum(g,previous_subspace[i]);ps,_=spectrum(exact[2*i])
                    layer_spectra.append({'layer':i,'hidden':hs,'parameter':ps})
                    previous_subspace[i]=basis
                spectra.append({'step':step+1,'layers':layer_spectra})
                print('geometry',step+1,{k:round(v['post_adam_update']['cosine'],3) for k,v in record['cases'].items()},flush=True)
            previous_linear=current_linear
        opt.step()
    tail=records[len(records)//2:]
    aggregate={name:{'mean_update_cosine':statistics.mean(r['cases'][name]['post_adam_update']['cosine'] for r in tail),
                     'mean_gradient_relative_error':statistics.mean(r['cases'][name]['parameter_gradient']['relative_error'] for r in tail)} for name in cases if name!='exact'}
    result={'role':'oracle instrumentation; not final HFD','seed':1519,'warmup_adamw_steps':warmup,
            'measured_steps':steps,'ranks':{'coordinate':[64,4,4,4,4,16,40],'other_forward_estimators':[16]*7},
            'records':records,'spectra':spectra,'tail_aggregate':aggregate,
            'limitations':['Shadow Adam moments are evaluated along the same exact-gradient trajectory, not independent training trajectories.',
                           'Oracle linear/subspace estimates use reverse-mode information and are representational diagnostics only.',
                           'Orthogonal/independent projections use exact hidden gradients here to isolate sketch geometry; separate JVP audits validate transport.',
                           'The learned Jacobian prior and its residual correction are computed from genuine forward JVP measurements.']}
    s.save('geometry_diagnostics.json',result)
    return result
