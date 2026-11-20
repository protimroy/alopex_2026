"""Manual W=512 middle-coordinate bandwidth experiment; never trains on import.

Commands: check-schedule, audit, run, summarize. Default run: four controlled
budgets, one middle-only reshuffle ablation, and a matched 20-epoch AdamW.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time

import torch
import torch.nn.functional as F
import validate_coordinate_hfd as v

OUT = v.ROOT / 'hfd_cifar10_bandwidth_results'
ARMS = {
    'k4': dict(K=[64,4,4,4,4,16,40], schedule='fixed'),
    'k8': dict(K=[64,8,8,8,8,16,40], schedule='fixed'),
    'k16': dict(K=[64,16,16,16,16,16,40], schedule='fixed'),
    'k32': dict(K=[64,32,32,32,32,16,40], schedule='fixed'),
    'k16_reshuffle': dict(K=[64,16,16,16,16,16,40], schedule='middle_reshuffle'),
    'adamw': dict(K=None, schedule=None),
    'high264': dict(K=[64,32,32,32,32,32,40], schedule='fixed'),
}
DEFAULT_ARMS = ['k4','k8','k16','k32','k16_reshuffle','adamw']


class MiddleReshuffleSchedule(v.c.CyclicCoordinateSchedule):
    """Reshuffle only layers 1–4 at complete cycles; all other layers stay fixed.

Divisibility avoids duplicates at boundaries. The initial permutations and first
complete cycle match the fixed schedule exactly. Local generators do not affect
initialization, augmentation, or minibatch ordering.
"""
    def __init__(self, width, K_list, seed):
        super().__init__(width, K_list, seed)
        self.generators = {}
        self.calls = 0
        for li in range(1,5):
            if width % K_list[li]:
                raise ValueError('Middle reshuffle requires K to divide width')
            g = torch.Generator().manual_seed(seed + 15000 + li)
            assert torch.equal(torch.randperm(width, generator=g), self.perms[li])
            self.generators[li] = g

    def next(self, device):
        if self.calls:
            for li, g in self.generators.items():
                if self.offsets[li] == 0:
                    self.perms[li] = torch.randperm(self.width, generator=g)
        self.calls += 1
        return super().next(device)


def check_schedule():
    # No CUDA operations or reverse-mode credit in these mechanical checks.
    torch.manual_seed(17)
    before = torch.random.get_rng_state().clone()
    K = ARMS['k16']['K']
    fixed = v.c.CyclicCoordinateSchedule(512, K, 1523)
    shuffled = MiddleReshuffleSchedule(512, K, 1523)
    repeat = MiddleReshuffleSchedule(512, K, 1523)
    histories = [[] for _ in K]
    for step in range(96):
        a, b, c = fixed.next('cpu'), shuffled.next('cpu'), repeat.next('cpu')
        for li in range(7):
            assert torch.equal(b[li], c[li]), 'Schedule is not reproducible'
            assert len(b[li].unique()) == K[li], 'Duplicate coordinates in a step'
            if step < 32 or li not in range(1,5):
                assert torch.equal(a[li], b[li]), 'Unintended schedule change'
            histories[li].append(b[li])
    for li in range(1,5):
        cycles = [torch.cat(histories[li][i:i+32]) for i in [0,32,64]]
        assert all(len(c.unique()) == 512 for c in cycles)
        assert not torch.equal(cycles[0], cycles[1])
    assert torch.equal(before, torch.random.get_rng_state()), 'Global RNG changed'
    result = {'passed':True,'steps':96,'middle_layers':[1,2,3,4],
              'unique_coordinates_per_step':True,'complete_coverage_per_cycle':True,
              'first_cycle_matches_fixed':True,'other_layers_unchanged':True,
              'reproducible':True,'global_rng_unchanged':True}
    v.save('schedule_checks.json',result)
    print(json.dumps(result,indent=2))


def audit():
    train, _ = v.loaders(1523, batch_size=32)
    images, targets = next(iter(train))
    images, targets = images.cuda(), targets.cuda()
    v.c.set_seed(1523)
    model = v.c.ResidualMLP().cuda()
    cache = v.c.primal_cache(model,images,targets)
    logits, acts = v.c.forward_capture_for_audit(model,images)
    F.cross_entropy(logits,targets,label_smoothing=.05).backward()  # ONE AUDIT BATCH ONLY
    results = {}
    for name, spec in ARMS.items():
        if spec['K'] is None:
            continue
        factory = MiddleReshuffleSchedule if spec['schedule']=='middle_reshuffle' else v.c.CyclicCoordinateSchedule
        rows = factory(512,spec['K'],999).next('cuda')
        dls = v.c.coordinate_directional_derivatives(model,cache,rows)
        layers=[]
        for li, (a, row, dl) in enumerate(zip(acts,rows,dls)):
            exact = (a.grad * len(targets))[:,row]
            layers.append({'layer':li,'K':len(row),
                'cosine':F.cosine_similarity(exact.flatten(),dl.flatten(),dim=0).item(),
                'relative_error':((dl-exact).norm()/exact.norm()).item()})
        results[name] = {'layers':layers,'min_cosine':min(x['cosine'] for x in layers),
                         'max_relative_error':max(x['relative_error'] for x in layers)}
        results[name]['passed'] = results[name]['min_cosine'] > .999
        print(name,json.dumps(results[name]),flush=True)
    passed = all(r['passed'] for r in results.values())
    v.save('audit.json',{'passed':passed,'reverse_mode_batches':1,'tangent_dtype':str(v.c.TANGENT_DTYPE),
                         'configuration':ARMS,'arms':results,'provenance':provenance()})
    assert passed, 'JVP audit failed; do not train'


def provenance():
    paths = [Path(__file__),Path(v.__file__),Path(v.c.__file__)]
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def run(names):
    audited = json.loads((OUT/'audit.json').read_text())
    assert audited['passed'] and audited['configuration']==ARMS
    assert audited['provenance']==provenance(), 'Code changed after audit; rerun audit'
    assert json.loads((OUT/'schedule_checks.json').read_text())['passed']
    selected_lr = json.loads((v.ROOT/'hfd_cifar10_results'/'selection.json').read_text())['selected_lr']
    v.save('protocol.json',{'seed':1523,'epochs':20,'batch_size':128,'width':512,
        'hfd_lr':.006,'adamw_lr':selected_lr,'lr_schedule':'20-epoch cosine from initialization',
        'arms':ARMS,'default_arms':DEFAULT_ARMS,'provenance':provenance(),
        'primary_endpoint':'final online augmented smoothed training CE',
        'interpretation':'Exploratory one-seed bandwidth intervention; test curves descriptive. More K changes sparsity, refresh and Adam input statistics together. A monotonic response supports bandwidth sensitivity, not a uniquely identified mechanism.',
        'high264_note':'Optional proposed high arm also increases layer 5; compare to k32 (248 probes) to isolate that extra change.',
        'reshuffle_note':'Only layers 1–4 reshuffle after each 32-step complete cycle. Others retain the original fixed cyclic schedule. No within-batch wrap duplicates.',
        'hardware':{'gpu':torch.cuda.get_device_name(),'pytorch':torch.__version__,'tf32':False}})
    for name in names:
        spec=ARMS[name]
        method='adamw' if name=='adamw' else 'hfd'
        lr=selected_lr if method=='adamw' else .006
        path=OUT/(name+'.json')
        if path.exists():
            r=json.loads(path.read_text())
            assert r['arm']==spec and r['provenance']==provenance()
            assert r['seed']==1523 and r['epochs']==20 and r['steps']==7800 and r['lr']==lr
            assert not r['nan_or_divergence'] and (OUT/(name+'_final.pt')).exists()
            print('Keeping completed arm',name,flush=True)
            continue
        progress=OUT/(name+'_progress.json')
        if progress.exists():
            progress.rename(OUT/(name+f'_interrupted_progress_{time.time_ns()}.json'))
        factory = MiddleReshuffleSchedule if spec['schedule']=='middle_reshuffle' else None
        r=v.train(method,1523,20,lr,name,K_list=spec['K'],schedule_factory=factory)
        r.update(arm=spec,provenance=provenance())
        v.save(name+'.json',r)


def summarize():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    runs={name:json.loads((OUT/(name+'.json')).read_text()) for name in ARMS if (OUT/(name+'.json')).exists()}
    if not runs:
        raise SystemExit('No completed arms. Run the audit and sweep first.')
    for field in ['initial_parameters_sha256','first_augmented_batch_sha256']:
        assert len({r[field] for r in runs.values()})==1, f'Matched-run check failed: {field}'
    for name,r in runs.items():
        assert r['arm']==ARMS[name] and r['epochs']==20 and len(r['curve'])==20
    bundle={'experiment':'coordinate_hfd_middle_bandwidth_w512','status':'complete' if all(n in runs for n in DEFAULT_ARMS) else 'partial',
        'missing_default_arms':[n for n in DEFAULT_ARMS if n not in runs],
        'protocol':json.loads((OUT/'protocol.json').read_text()),
        'audit':json.loads((OUT/'audit.json').read_text()),
        'schedule_checks':json.loads((OUT/'schedule_checks.json').read_text()),'runs':runs,
        'notes':'One seed; no aggregate SD or causal identification of refresh alone. HFD training uses the existing strict reverse-mode guard. Train accuracy is online and augmented, not clean final-checkpoint fit. Do not compare to a different cosine horizon as an equal-epoch control.'}
    v.save('paste_back_results.json',bundle)
    lines=['# W=512 middle-bandwidth sweep', '',
           '| Arm | Probes | Train CE | Train accuracy (%) | Test accuracy (%) | Train seconds | Peak MiB |',
           '| --- | --- | --- | --- | --- | --- | --- |']
    fig,axes=plt.subplots(1,3,figsize=(15,4),layout='constrained')
    for name,r in runs.items():
        budget=sum(r['arm']['K']) if r['arm']['K'] else 'backprop'
        lines.append(f"| {name} | {budget} | {r['final_train_loss']:.4f} | {100*r['final_train_accuracy']:.2f} | {100*r['final_test_accuracy']:.2f} | {r['training_only_seconds']:.1f} | {r['peak_vram_mb']:.1f} |")
        for ax,key,label in zip(axes,['train_loss','train_accuracy','test_accuracy'],['Online train CE','Online train accuracy','Test accuracy']):
            ax.plot([x['epoch'] for x in r['curve']],[x[key] for x in r['curve']],label=name)
            ax.set(xlabel='Epoch',ylabel=label);ax.grid(alpha=.2)
    axes[-1].legend(fontsize=8)
    fig.savefig(OUT/'learning_curves.png',dpi=180)
    lines.extend(['',bundle['notes'],'','Missing default arms: '+', '.join(bundle['missing_default_arms']),
                  '', 'Primary controlled comparison: k4 → k8 → k16 → k32 (248 probes). high264 additionally increases layer 5. k16_reshuffle changes only middle-layer order.',
                  '', '![Curves](learning_curves.png)'])
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines[:5+len(runs)]))
    print('Saved',OUT/'paste_back_results.json')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['check-schedule','audit','run','summarize'])
    parser.add_argument('--arms',nargs='+',choices=list(ARMS),default=DEFAULT_ARMS)
    args=parser.parse_args()
    OUT.mkdir(exist_ok=True)
    v.OUT=OUT
    if args.command=='check-schedule':
        check_schedule();return
    if args.command=='summarize':
        summarize();return
    assert torch.cuda.is_available(),'CUDA required; run this command manually on the RTX 3080'
    torch.set_num_threads(6)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    v.c.TANGENT_DTYPE=torch.bfloat16
    if args.command=='audit': audit()
    else: run(args.arms)


if __name__=='__main__': main()
