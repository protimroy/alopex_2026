"""Calibration-only tracking/objective/expressivity audit; oracle fits are NOT HFD."""
import argparse
import copy
import gc
import hashlib
import json
from pathlib import Path
import statistics
import torch
from torch.utils.data import DataLoader,Subset
import hfd_batched as backend
import hfd_prior_oracle as oracle

g=backend.g
SEEDS=[1519,1520]
STAGES=[0,5,20]
FIT_N=1024
EVAL_N=512


def identity():
    r=backend.identity()
    r['sources'].update({n:hashlib.sha256((Path(__file__).parent/n).read_bytes()).hexdigest()
                        for n in ['hfd_prior_diagnostic.py','hfd_prior_oracle.py']})
    r.update(experiment='calibration_prior_diagnosis',seeds=SEEDS,epochs=20,stages=STAGES,
             layers=oracle.LAYERS,fit_examples=FIT_N,heldout_examples=EVAL_N,
             conditional_features='constant plus 3 fixed tanh Rademacher projections of layer-normalized hidden state',
             relative_ridge=.001,shadow_lr=.001,official_test_used=False)
    r['success_criterion']='Diagnostic only: no algorithm selected by this run'
    return r


def provenance():
    p=g.s.ROOT/'hfd_batched_results/audit.json';a=json.loads(p.read_text());expected=backend.identity()
    if not torch.cuda.is_available():expected['gpu']=a['identity']['gpu']
    assert a['passed'] and a['identity']==expected
    for n,h in a['identity']['sources'].items():
        assert hashlib.sha256((Path(__file__).parent/n).read_bytes()).hexdigest()==h,n
    assert a['parent_audit_sha256']==backend.provenance()


def checkpoint_name(seed,epoch):return g.s.OUT/f'calibration_{seed}_epoch{epoch}.pt'


def save_checkpoint(opt,seed,epoch):
    path=checkpoint_name(seed,epoch)
    value={'identity':identity(),'seed':seed,'epoch':epoch,'model':opt.model.state_dict(),
           'priors':[p.detach().clone() for p in opt.credit.priors],
           'm':[p.detach().clone() for p in opt.actuator.m],'v':[p.detach().clone() for p in opt.actuator.v],
           'steps':opt.steps,'purpose':'diagnostic snapshot only, not mid-training resume'}
    value['training_credit']='forward-only sampled HFD with runtime guard; no oracle training'
    tmp=path.with_suffix('.pt.tmp');torch.save(value,tmp);tmp.replace(path)


def prepare():
    provenance()
    for seed in SEEDS:
        if checkpoint_name(seed,20).exists():
            for epoch in STAGES:
                saved=torch.load(checkpoint_name(seed,epoch),map_location='cpu',weights_only=True)
                assert saved['identity']==identity()
            print('Reusing completed calibration trajectory',seed,flush=True);continue
        g.s.seed_all(seed);train,validation=g.s.loaders(seed,calibration=True)
        model=g.c.ResidualMLP(512,32).cuda();opt=backend.make('hfd_graph',model,seed)
        save_checkpoint(opt,seed,0);curve=[];step=0
        for epoch in range(1,21):
            for x,y in train:
                step+=1;x,y=x.cuda(non_blocking=True),y.cuda(non_blocking=True)
                logits=opt.step(x,y,g.c.cosine_lr(.001,step,20*len(train)))
                if not torch.isfinite(logits).all():raise FloatingPointError('Nonfinite calibration logits')
            metrics=g.s.evaluate(model,validation,'cuda');curve.append({'epoch':epoch,**metrics})
            g.s.save(f'calibration_{seed}_progress.json',{'identity':identity(),'curve':curve})
            if epoch in STAGES:save_checkpoint(opt,seed,epoch)
            print('Calibration HFD',seed,epoch,metrics,flush=True)
        del model,opt,logits,train,validation;gc.collect();torch.cuda.empty_cache()


def collect(model,dataset,count,seed):
    indices=torch.randperm(len(dataset),generator=torch.Generator().manual_seed(seed))[:count]
    loader=DataLoader(Subset(dataset,indices.tolist()),batch_size=128,shuffle=False,num_workers=0)
    pieces=[{} for _ in oracle.LAYERS];labels=[]
    for x,y in loader:
        labels.extend(y.tolist())
        values=oracle.oracle_batch(model,x.cuda(),y.cuda(),oracle.LAYERS)
        for dest,row in zip(pieces,values):
            for key,tensor in row.items():dest.setdefault(key,[]).append(tensor)
    assert len(set(labels))==10,'Diagnostic subset must include all classes'
    return [{key:torch.cat(value) for key,value in row.items()} for row in pieces],{
        'subset_positions_sha256':g.s.digest([indices]),'class_counts':[labels.count(i) for i in range(10)]}


def flat(xs):return torch.cat([x.flatten() for x in xs])


@torch.no_grad()
def score_layer(data,prior,fit,layer,snapshot,model):
    pred=oracle.predictions(data,prior,fit);params=list(model.parameters())[2*layer:2*layer+2]
    moments=list(zip(snapshot['m'][2*layer:2*layer+2],snapshot['v'][2*layer:2*layer+2]))
    rows=[]
    # Compare updates at the actual training minibatch size, never at size512.
    for lo in range(0,len(data['gz']),128):
        chunk={k:v[lo:lo+128] for k,v in data.items()}
        gradients={name:oracle.parameter_grads(chunk,value[lo:lo+128],layer) for name,value in pred.items()}
        updates={name:tuple(oracle.shadow_update(p,grad,m,v,snapshot['steps']+1,.001)
                  for p,grad,(m,v) in zip(params,gs,moments)) for name,gs in gradients.items()}
        truth=flat(gradients['oracle']);exact_update=flat(updates['oracle']);row={}
        original=[p.detach().clone() for p in params]
        baseline_loss=torch.nn.functional.cross_entropy(model(chunk['images']),chunk['targets'],label_smoothing=.05).item()
        for name in pred:
            update=flat(updates[name])
            row[name]={'hidden':g.s.comparison(pred[name][lo:lo+128],pred['oracle'][lo:lo+128]),
                'parameter_gradient':g.s.comparison(flat(gradients[name]),truth),
                'adam_update':g.s.comparison(update,exact_update),
                'first_order_loss_change':torch.dot(truth,update).item(),
                'update_l2':update.norm().item()}
            try:
                for p,initial,delta in zip(params,original,updates[name]):p.copy_(initial+delta)
                trial_loss=torch.nn.functional.cross_entropy(model(chunk['images']),chunk['targets'],label_smoothing=.05).item()
            finally:
                for p,initial in zip(params,original):p.copy_(initial)
            row[name]['baseline_smoothed_loss']=baseline_loss
            row[name]['one_layer_trial_smoothed_loss']=trial_loss
            row[name]['one_layer_actual_loss_change']=trial_loss-baseline_loss
        rows.append(row)
    return rows


def analyze():
    provenance();results=[]
    for seed in SEEDS:
        train,validation=g.s.loaders(seed,calibration=True,clean_train=True,workers=0)
        for epoch in STAGES:
            name=f'diagnostic_{seed}_epoch{epoch}.json';path=g.s.OUT/name
            if path.exists():
                old=json.loads(path.read_text());assert old['identity']==identity()
                assert old['checkpoint_sha256']==hashlib.sha256(checkpoint_name(seed,epoch).read_bytes()).hexdigest()
                results.append(old);continue
            snapshot=torch.load(checkpoint_name(seed,epoch),map_location='cuda',weights_only=True)
            assert snapshot['identity']==identity()
            model=g.c.ResidualMLP(512,32).cuda();model.load_state_dict(snapshot['model']);model.requires_grad_(True)
            fitted,fit_meta=collect(model,train.dataset,FIT_N,seed+12345)
            heldout,eval_meta=collect(model,validation.dataset,EVAL_N,seed+54321)
            layers=[]
            for layer,fit_data,eval_data in zip(oracle.LAYERS,fitted,heldout):
                fit=oracle.fit_predictors(fit_data)
                scores=score_layer(eval_data,snapshot['priors'][layer],fit,layer,snapshot,model)
                layers.append({'layer':layer,'heldout_batches':scores})
            result={'identity':identity(),'seed':seed,'epoch':epoch,'layers':layers,'fit_subset':fit_meta,'heldout_subset':eval_meta,
                    'checkpoint_sha256':hashlib.sha256(checkpoint_name(seed,epoch).read_bytes()).hexdigest(),
                    'oracle_controls_only':True}
            g.s.save(name,result);results.append(result);print('Diagnosed',seed,epoch,flush=True)
            del snapshot,model,fitted,heldout,fit_data,eval_data;gc.collect();torch.cuda.empty_cache()
    summary=[]
    for epoch in STAGES:
        for layer in oracle.LAYERS:
            batches=[b for r in results if r['epoch']==epoch for l in r['layers'] if l['layer']==layer for b in l['heldout_batches']]
            means={name:{metric:statistics.mean(b[name][metric]['cosine'] for b in batches)
                         for metric in ['hidden','parameter_gradient','adam_update']}
                   for name in ['persistent','fresh_mean','shared_credit_fit','conditional_credit_fit']}
            for name in means:
                means[name]['one_layer_actual_loss_change']=statistics.mean(b[name]['one_layer_actual_loss_change'] for b in batches)
            summary.append({'epoch':epoch,'layer':layer,'mean_cosines':means})
    g.s.save('prior_diagnosis.json',{'identity':identity(),'status':'complete','results':results,'summary':summary,
        'scope':'Off-policy oracle-fitted controls on disjoint calibration examples, selected layers. No official test use, no algorithm winner selected.',
        'interpretation':'Fresh mean vs persistent probes tracking/measurement/distribution error; shared credit fit vs fresh mean probes fitting objective; conditional vs shared credit fit probes this fixed feature family. First-order loss change is a directional derivative. Actual loss changes are temporary single-layer interventions, not full-network training trajectories.'})
    print('Saved prior_diagnosis.json')


def check():
    torch.set_num_threads(2);torch.manual_seed(1519)
    model=g.c.ResidualMLP(16,3);x=torch.randn(8,3072);y=torch.arange(8)%10
    data=oracle.oracle_batch(model,x,y,[0,1,2])
    reference=torch.autograd.grad(torch.nn.functional.cross_entropy(model(x),y,label_smoothing=.05),list(model.parameters()))
    for layer,d in enumerate(data):
        hidden=(d['jacobian']*d['gz'][:,None,:]).sum(-1)
        got=oracle.parameter_grads(d,hidden,layer)
        for a,b in zip(got,reference[2*layer:2*layer+2]):torch.testing.assert_close(a,b,rtol=1e-4,atol=1e-6)
    # Held-out synthetic conditioning check tests the fitter without test-label leakage.
    def synthetic(n):
        q=torch.cat([torch.ones(n,1),torch.randn(n,3)],1);gz=torch.randn(n,10);scale=torch.rand(n,1)+.5
        jac=torch.einsum('bp,pwc->bwc',q,basis)*scale[:,:,None]
        return {'q':q,'gz':gz,'scale':scale,'jacobian':jac}
    basis=torch.randn(4,16,10);fit=oracle.fit_predictors(synthetic(512));test=synthetic(128)
    pred=oracle.predictions(test,torch.zeros(16,10),fit)
    error=(pred['conditional_credit_fit']-pred['oracle']).norm()/pred['oracle'].norm()
    assert error<.01,error
    assert error<(pred['shared_credit_fit']-pred['oracle']).norm()/pred['oracle'].norm()
    before=g.s.digest(model.parameters())
    snapshot={'m':[torch.zeros_like(p) for p in model.parameters()],
              'v':[torch.zeros_like(p) for p in model.parameters()],'steps':0}
    scored=score_layer(data[0],torch.zeros(16,10),oracle.fit_predictors(data[0]),0,snapshot,model)
    assert scored and g.s.digest(model.parameters())==before,'Trial update did not restore parameters'
    print('PASS: oracle local reconstruction matches backprop; disjoint synthetic conditional fit validated. Diagnostic code only.')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('command',choices=['check','prepare','analyze'])
    args=parser.parse_args();g.base.verify_frozen();g.c.TANGENT_DTYPE=torch.float32
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    g.s.OUT=g.s.ROOT/'hfd_prior_diagnostic_results';g.s.OUT.mkdir(exist_ok=True)
    if args.command=='check':check();return
    if not torch.cuda.is_available():raise RuntimeError('Local CUDA GPU required')
    try:globals()[args.command]()
    except Exception as exc:
        g.s.save(args.command+'_failure.json',{'identity':identity(),'error':str(exc)});raise


if __name__=='__main__':main()
