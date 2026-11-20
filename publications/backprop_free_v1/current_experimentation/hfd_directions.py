"""Exact-RNG direction fusion and phase timing against sampled HFD and AdamW."""
import argparse
import copy
import gc
import hashlib
import json
from pathlib import Path
import statistics
import time
import torch
import hfd_sample as sample
import hfd_half as half
import hfd_graph as graph
from hfd_sample_core import SampleGraphHFDOptimizer
from hfd_directions_core import DirectionGraphHFDOptimizer,fill_frames,offline_compile

g=sample.g
BASE_IDENTITY=sample.identity
BASE_MAKE=sample.make


def identity():
    r=BASE_IDENTITY()
    r['sources'].update({n:hashlib.sha256((Path(__file__).parent/n).read_bytes()).hexdigest()
                        for n in ['hfd_directions.py','hfd_directions_core.py']})
    r['backend']='sample16_fused_directions_exact_rng'
    return r


def provenance():
    p=g.s.ROOT/'hfd_sample_results/audit.json';a=json.loads(p.read_text());expected=BASE_IDENTITY()
    if not torch.cuda.is_available():expected['gpu']=a['identity']['gpu']
    assert a['passed'] and a['identity']==expected,'Sample16 audit stale or failed'
    for n,h in a['identity']['sources'].items():
        assert hashlib.sha256((Path(__file__).parent/n).read_bytes()).hexdigest()==h,n
    return hashlib.sha256(p.read_bytes()).hexdigest()


def make(method,model,seed=1519):
    if method=='hfd_graph':return DirectionGraphHFDOptimizer(model,g.base.EXPECTED,seed)
    if method=='hfd_previous':return SampleGraphHFDOptimizer(model,g.base.EXPECTED,seed)
    return BASE_MAKE(method,model,seed)


def check():
    provenance();torch.set_num_threads(2)
    model=g.c.ResidualMLP(32,3);cfg={**g.base.EXPECTED,'rank':4}
    a=g.c.SparseForwardCredit(model,cfg,1519);b=g.c.SparseForwardCredit(model,cfg,1519)
    buffers=[torch.empty(32,4) for _ in b.ranks]
    for _ in range(10):
        expected=a.directions(128);fill_frames(b,buffers,emulate_cpu=True)
        assert all(torch.equal(x,y) for x,y in zip(expected,buffers))
        assert torch.equal(a.rng.get_state(),b.rng.get_state())
    offline_compile()
    print('PASS: CPU direction values and RNG states exactly match canonical sequence. CUDA audit pending.')


def parity(checkpoint=None):
    data=g.load_batches(batch=128,count=4);g.s.seed_all(1519)
    model=g.c.ResidualMLP(512,32).cuda()
    if checkpoint:model.load_state_dict(torch.load(checkpoint,map_location='cuda',weights_only=True)['model'])
    old=SampleGraphHFDOptimizer(model,g.base.EXPECTED,1519)
    new=DirectionGraphHFDOptimizer(copy.deepcopy(model),g.base.EXPECTED,1519)
    before=g.s.digest(graph.state(new));rng=new.credit.rng.get_state().clone();srng=new.sample_rng.get_state().clone()
    new.prepare(*data[0])
    assert g.s.digest(graph.state(new))==before
    assert torch.equal(new.credit.rng.get_state(),rng) and torch.equal(new.sample_rng.get_state(),srng)
    rows=[]
    with g.c.forward_only_guard():
        for t in range(12):
            x,y=data[t%4];lr=[.001,.0004,0.,.0008][t%4]
            old.step(x,y,lr);new.step(x,y,lr)
            assert all(torch.equal(a,b) for a,b in zip(old.static_directions,new.static_directions))
            assert torch.equal(old.static_indices,new.static_indices)
            assert torch.equal(old.credit.rng.get_state(),new.credit.rng.get_state())
            assert torch.equal(old.sample_rng.get_state(),new.sample_rng.get_state())
            # Arithmetic is unchanged: require bitwise state equivalence, not a relaxed tolerance.
            assert all(torch.equal(a,b) for a,b in zip(graph.state(old),graph.state(new))),t
            assert torch.equal(old.logits,new.logits)
            rows.append({'step':t+1,'state_exact':True,'directions_exact':True,'sampling_exact':True})
    return {'rows':rows,'warmup_state_preserved':True,
            'checkpoint_sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest() if checkpoint else None}


def audit():
    g.s.save('audit.json',{'identity':identity(),'passed':False})
    parent=provenance();checkpoint=g.s.ROOT/'hfd_jp_fp32_depth_results/depth32_hfd_1523_final.pt'
    if not checkpoint.exists():raise FileNotFoundError(checkpoint)
    cases=[parity()];gc.collect();torch.cuda.empty_cache();cases.append(parity(checkpoint))
    g.s.save('audit.json',{'identity':identity(),'passed':True,'cases':cases,'parent_audit_sha256':parent,
        'scope':'Exact directions, RNG, sampled indices and full optimizer state versus sample16; initialization and trained checkpoint'})
    print('PASS: exact CUDA direction/RNG/state parity, fresh subsets, changing/zero LR, trained checkpoint.')


def require_audit():
    a=g.base.read('audit.json');assert a['passed'] and a['identity']==identity()
    assert a['parent_audit_sha256']==provenance()


def profile(args):
    require_audit();data=g.load_batches();summaries={}
    for method in ['hfd_previous','hfd_graph']:
        gc.collect();torch.cuda.empty_cache();g.s.seed_all(1519)
        model=g.c.ResidualMLP(512,32).cuda();opt=DirectionGraphHFDOptimizer(model,g.base.EXPECTED,1519)
        for i in range(3):opt.step(*data[i],.001)
        names=['sampling','input_copies','directions','controls','graph_replay']
        events=[[torch.cuda.Event(enable_timing=True) for _ in range(6)] for _ in range(args.steps)]
        host={n:[] for n in names}
        torch.cuda.synchronize();start=time.perf_counter()
        with torch.no_grad(),g.c.forward_only_guard():
            for t in range(args.steps):
                def original_directions():
                    fresh=opt.credit.directions(128)
                    for dst,src in zip(opt.static_directions,fresh):dst.copy_(src)
                actions=[opt.sample_indices,lambda:opt.copy_inputs(*data[t%4]),
                         opt.fill_directions if method=='hfd_graph' else original_directions,
                         lambda:opt.update_controls(.001),opt.replay_body]
                events[t][0].record()
                for i,(name,action) in enumerate(zip(names,actions)):
                    before=time.perf_counter();action();host[name].append((time.perf_counter()-before)*1000)
                    events[t][i+1].record()
        torch.cuda.synchronize();elapsed=time.perf_counter()-start
        summaries[method]={'instrumented_wall_ms_per_step':elapsed*1000/args.steps,
            'host_mean_ms':{n:statistics.mean(v) for n,v in host.items()},
            'stream_interval_mean_ms':{n:statistics.mean(e[i].elapsed_time(e[i+1]) for e in events) for i,n in enumerate(names)}}
        del opt,model,events
    g.s.save('phase_profile.json',{'identity':identity(),'steps':args.steps,'methods':summaries,
        'scope':'Instrumented attribution, not benchmark speed. CUDA event intervals can include stream idle time waiting for host submissions; host and stream intervals overlap and must not be added.'})
    print(json.dumps(summaries,indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['check','audit','benchmark','profile'])
    p.add_argument('--steps',type=int,default=100);args=p.parse_args()
    if args.steps<1:p.error('--steps must be positive')
    g.base.verify_frozen();g.c.TANGENT_DTYPE=torch.float32
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    g.s.OUT=g.s.ROOT/'hfd_directions_results';g.s.OUT.mkdir(exist_ok=True)
    try:
        if args.command=='check':check();return
        if not torch.cuda.is_available():raise RuntimeError('Local CUDA GPU required')
        if args.command=='audit':audit()
        elif args.command=='profile':profile(args)
        else:
            half.identity=identity;half.make=make;half.require_audit=require_audit;half.benchmark(args)
    except Exception as exc:
        g.s.save(args.command+'_failure.json',{'identity':identity(),'error':str(exc)});raise


if __name__=='__main__':main()
