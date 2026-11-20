"""Manual exact-direction lookahead experiment, refill-inclusive fair timing."""
import argparse
import copy
import gc
import hashlib
import json
from pathlib import Path
import time
import torch
import hfd_directions as previous
import hfd_half as half
import hfd_graph as graph_driver
from hfd_directions_core import DirectionGraphHFDOptimizer
from hfd_lookahead_core import LookaheadGraphHFDOptimizer

g=previous.g
BASE_IDENTITY=previous.identity
BASE_MAKE=previous.make


def identity():
    value=BASE_IDENTITY()
    value['sources'].update({n:hashlib.sha256((Path(__file__).parent/n).read_bytes()).hexdigest()
                            for n in ['hfd_lookahead.py','hfd_lookahead_core.py']})
    value.update(backend='sample16_direction_lookahead8',lookahead=8,
                 rng_policy='canonical producer sequence; producer advances eight frames per refill; queued frames consumed once in order')
    return value


def provenance():
    path=g.s.ROOT/'hfd_directions_results/audit.json';r=json.loads(path.read_text());expected=BASE_IDENTITY()
    if not torch.cuda.is_available():expected['gpu']=r['identity']['gpu']
    assert r['passed'] and r['identity']==expected
    for n,h in r['identity']['sources'].items():
        assert hashlib.sha256((Path(__file__).parent/n).read_bytes()).hexdigest()==h,n
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make(method,model,seed=1519):
    if method=='hfd_graph':return LookaheadGraphHFDOptimizer(model,g.base.EXPECTED,seed)
    if method=='hfd_previous':return DirectionGraphHFDOptimizer(model,g.base.EXPECTED,seed)
    return BASE_MAKE(method,model,seed)


def check():
    previous.check();provenance()
    model=g.c.ResidualMLP(32,3);cfg={**g.base.EXPECTED,'rank':4}
    producer=g.c.SparseForwardCredit(model,cfg,1519);ref=g.c.SparseForwardCredit(model,cfg,1519)
    queue=[]
    for t in range(25):
        if not queue:queue=[producer.directions(128) for _ in range(8)]
        got=queue.pop(0);expected=ref.directions(128)
        assert all(torch.equal(a,b) for a,b in zip(got,expected))
        if not queue:assert torch.equal(producer.rng.get_state(),ref.rng.get_state())
    print('PASS: CPU queue order across refill boundaries. CUDA RNG graph capture remains unverified.')


def parity(checkpoint=None):
    data=g.load_batches(batch=128,count=4);g.s.seed_all(1519)
    model=g.c.ResidualMLP(512,32).cuda()
    if checkpoint:model.load_state_dict(torch.load(checkpoint,map_location='cuda',weights_only=True)['model'])
    old=DirectionGraphHFDOptimizer(model,g.base.EXPECTED,1519)
    new=LookaheadGraphHFDOptimizer(copy.deepcopy(model),g.base.EXPECTED,1519)
    before=g.s.digest(graph_driver.state(new));rng=new.credit.rng.get_state().clone();srng=new.sample_rng.get_state().clone()
    new.prepare(*data[0])
    assert g.s.digest(graph_driver.state(new))==before
    assert torch.equal(new.credit.rng.get_state(),rng) and torch.equal(new.sample_rng.get_state(),srng)
    rows=[]
    with g.c.forward_only_guard():
        for t in range(25):
            x,y=data[t%4];lr=[.001,.0004,0.,.0008][t%4]
            old.step(x,y,lr);new.step(x,y,lr)
            assert all(torch.equal(a,b) for a,b in zip(old.static_directions,new.static_directions)),('direction mismatch',t)
            assert torch.equal(old.static_indices,new.static_indices)
            assert torch.equal(old.sample_rng.get_state(),new.sample_rng.get_state())
            assert all(torch.equal(a,b) for a,b in zip(graph_driver.state(old),graph_driver.state(new))),('state mismatch',t)
            assert torch.equal(old.logits,new.logits)
            boundary=new.cursor==new.lookahead
            if boundary:assert torch.equal(old.credit.rng.get_state(),new.credit.rng.get_state()),('producer RNG mismatch',t)
            rows.append({'step':t+1,'state_exact':True,'directions_exact':True,'queue_cursor':new.cursor,
                         'refills':new.refills,'producer_rng_checked':boundary})
    assert new.refills==4
    return {'rows':rows,'capture_state_preserved':True,
            'checkpoint_sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest() if checkpoint else None}


def audit():
    g.s.save('audit.json',{'identity':identity(),'passed':False})
    parent=provenance();checkpoint=g.s.ROOT/'hfd_jp_fp32_depth_results/depth32_hfd_1523_final.pt'
    if not checkpoint.exists():raise FileNotFoundError(checkpoint)
    cases=[parity()];gc.collect();torch.cuda.empty_cache();cases.append(parity(checkpoint))
    g.s.save('audit.json',{'identity':identity(),'passed':True,'cases':cases,'parent_audit_sha256':parent,
        'scope':'Exact consumed frames, sample sequence, logits and optimizer state; four refills per case. Producer RNG equality checked at exhaustion boundaries.'})
    print('PASS: CUDA lookahead exact parity across four refills at initialization and trained checkpoint.')


def require_audit():
    a=g.base.read('audit.json');assert a['passed'] and a['identity']==identity()
    assert a['parent_audit_sha256']==provenance()


def profile():
    require_audit();data=g.load_batches();g.s.seed_all(1519)
    model=g.c.ResidualMLP(512,32).cuda();opt=make('hfd_graph',model)
    for t in range(3):opt.step(*data[t],.001)
    # Full optimizer steps include refill events. No trace repair if exporter fails.
    torch.cuda.synchronize();before_refills=opt.refills
    try:
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA],
                                    record_shapes=False,profile_memory=False) as prof:
            for t in range(16):opt.step(*data[t%4],.001)
            torch.cuda.synchronize()
        prof.export_chrome_trace(str(g.s.OUT/'lookahead_trace.json'))
        trace=json.loads((g.s.OUT/'lookahead_trace.json').read_text());kernels={}
        for event in trace['traceEvents']:
            if event.get('cat')=='kernel':
                duration=event.get('dur',0)
                if duration<0:raise ValueError('Negative kernel duration')
                name=event['name'];kernels[name]=kernels.get(name,0)+duration/1000
        if not kernels:raise ValueError('No CUDA kernel events')
        result={'status':'complete','kernel_ms_by_name':kernels,'total_kernel_ms':sum(kernels.values())}
    except (ValueError,RuntimeError) as exc:
        result={'status':'invalid','error':str(exc)}
    result.update(identity=identity(),profiled_steps=16,refills=opt.refills-before_refills,
                  scope='Profile includes real queue refills and training. Kernel time is not wall-clock speed; invalid profiles supply no timing conclusions.')
    g.s.save('kernel_profile.json',result)
    print('Kernel profile:',result['status'])


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['check','audit','benchmark','profile'])
    p.add_argument('--steps',type=int,default=128);args=p.parse_args()
    if args.steps<8 or args.steps%8:p.error('--steps must be a positive multiple of eight, at least eight')
    g.base.verify_frozen();g.c.TANGENT_DTYPE=torch.float32
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    g.s.OUT=g.s.ROOT/'hfd_lookahead_results';g.s.OUT.mkdir(exist_ok=True)
    try:
        if args.command=='check':check();return
        if not torch.cuda.is_available():raise RuntimeError('Local CUDA GPU required')
        if args.command=='audit':audit()
        elif args.command=='profile':profile()
        else:
            half.identity=identity;half.make=make;half.require_audit=require_audit;half.benchmark(args)
    except Exception as exc:
        g.s.save(args.command+'_failure.json',{'identity':identity(),'error':str(exc)});raise


if __name__=='__main__':main()
