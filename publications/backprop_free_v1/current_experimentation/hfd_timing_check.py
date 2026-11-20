"""Interleaved resident-batch timing: separate from the scientific training runs."""
import contextlib
import statistics
import time
import torch
import torch.nn.functional as F
import validate_coordinate_hfd as v

assert torch.cuda.is_available()
torch.set_num_threads(6)
torch.backends.cuda.matmul.allow_tf32 = False
v.c.set_seed(1523)
loader, _ = v.loaders(1523)
images, targets = next(iter(loader))
images, targets = images.cuda(), targets.cuda()
models = {m:v.c.ResidualMLP().cuda() for m in ['hfd','adamw']}
models['adamw'].load_state_dict(models['hfd'].state_dict())
models['hfd'].requires_grad_(False)
opts = {'hfd':v.c.CoordinateHFDAdam(models['hfd']),
        'adamw':torch.optim.AdamW([
            {'params':[p for p in models['adamw'].parameters() if p.ndim>1], 'weight_decay':.01},
            {'params':[p for p in models['adamw'].parameters() if p.ndim==1], 'weight_decay':0.},
        ], lr=.001, betas=(.9,.999), eps=1e-8)}
schedule = v.c.CyclicCoordinateSchedule(512, v.c.K_LIST, 1523)

def steps(method, count):
    model, opt = models[method], opts[method]
    guard = v.forbid_reverse_mode() if method=='hfd' else contextlib.nullcontext()
    with guard:
        for _ in range(count):
            if method=='hfd':
                cache = v.c.primal_cache(model, images, targets)
                rows = schedule.next('cuda')
                dls = v.c.coordinate_directional_derivatives(model, cache, rows)
                opt.step(v.c.hfd_parameter_gradients(model, cache, rows, dls), .006)
            else:
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(model(images),targets,label_smoothing=.05)
                loss.backward()
                opt.step()

for method in models: steps(method,10)
records=[]
for trial in range(5):
    order = ['hfd','adamw'] if trial%2==0 else ['adamw','hfd']
    record={'trial':trial+1,'order':order,'steps_per_method':100}
    for method in order:
        torch.cuda.synchronize()
        t=time.perf_counter()
        steps(method,100)
        torch.cuda.synchronize()
        record[method+'_seconds']=time.perf_counter()-t
    record['hfd_over_adamw_ratio']=record['hfd_seconds']/record['adamw_seconds']
    records.append(record)
    print(record,flush=True)
result={'batch_size':128,'warmup_steps_per_method':10,'trials':records,
        'hfd_mean_step_ms':statistics.mean(r['hfd_seconds'] for r in records)*10,
        'adamw_mean_step_ms':statistics.mean(r['adamw_seconds'] for r in records)*10,
        'median_paired_wall_clock_ratio':statistics.median(r['hfd_over_adamw_ratio'] for r in records),
        'note':'Alternating order across five trials on one resident augmented CIFAR batch. Includes optimizer compute and Python dispatch; excludes data loading, evaluation, metrics, finite checks and checkpointing. Shared GPU contention can still vary. These updates are excluded from scientific training results.'}
v.save('interleaved_timing.json',result)
