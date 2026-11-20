"""Common notebook API; supports HFD, repaired FS-2T, historical v48, and explicit AdamW control."""
from dataclasses import dataclass,asdict,replace
from pathlib import Path
import hashlib,json,random,time
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader,Subset
from torchvision import datasets,transforms
import hfd_final_core as c
import hfd_final_support as support
import probe_v48_core as probe

ROOT=Path(__file__).resolve().parents[2]

@dataclass(frozen=True)
class RunConfig:
    branch:str='hfd'
    dataset:str='cifar10'
    width:int=512
    depth:int=32
    batch:int=128
    seed:int=1519
    epochs:int=5
    max_steps:int=100
    workers:int=2
    allow_download:bool=False
    device:str='cuda'
    fs2t_lr:float=.05
    adamw_lr:float=.001


def native_config(branch):
    if branch=='hfd':return RunConfig()
    if branch in ('fs2t','adamw'):return matched_data_config(branch)
    if branch=='probe':return RunConfig(branch='probe',dataset='mnist',width=1024,depth=8,batch=256)
    raise ValueError(branch)


def matched_data_config(branch):
    # Same data, dimensions, batch and horizon; native activations/actuators differ.
    return RunConfig(branch=branch,dataset='cifar10',width=512,depth=7,batch=128)


def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)


def configure_gpu():
    c.TANGENT_DTYPE=torch.float32
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False


def validate_hfd():
    import hfd_gemmcache as backend
    path=ROOT/'hfd_gemmcache_results/audit.json';audit=json.loads(path.read_text())
    expected=backend.identity()
    if not torch.cuda.is_available():expected['gpu']=audit['identity']['gpu']
    if not audit['passed'] or audit['identity']!=expected:raise RuntimeError('Latest HFD audit failed/stale')
    if audit['parent_audit_sha256']!=backend.provenance():raise RuntimeError('Parent HFD audit changed')
    backend.g.base.verify_frozen()
    return backend


def create_optimizer(cfg):
    seed_all(cfg.seed);configure_gpu()
    if cfg.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('Local CUDA GPU required')
    if cfg.branch=='hfd':
        if cfg.dataset!='cifar10':raise ValueError('Audited HFD input is CIFAR-10; no silent input adaptation')
        backend=validate_hfd();model=c.ResidualMLP(cfg.width,cfg.depth).to(cfg.device)
        opt=backend.make('hfd_graph',model,cfg.seed)
    elif cfg.branch in ('fs2t','adamw'):
        if cfg.dataset!='cifar10':raise ValueError('Matched repaired FS-2T uses the CIFAR HFD architecture')
        model=c.ResidualMLP(cfg.width,cfg.depth).to(cfg.device)
        if cfg.branch=='fs2t':
            from fs2t_core import FS2TOptimizer,FS2TConfig
            opt=FS2TOptimizer(model,FS2TConfig(seed=cfg.seed,lr=cfg.fs2t_lr,label_smoothing=.05))
        else:
            if cfg.device=='cuda':
                from hfd_adamw_systems import AdamWSystem
                opt=AdamWSystem(model,replay=True,fused=True)
            else:
                opt=torch.optim.AdamW([{'params':[p for p in model.parameters() if p.ndim>1],'weight_decay':.01},
                                       {'params':[p for p in model.parameters() if p.ndim==1],'weight_decay':0.}],
                                      lr=cfg.adamw_lr,betas=(.9,.999),eps=1e-8)
                opt.model=model
    elif cfg.branch=='probe':
        probe.DEVICE=cfg.device
        model=probe.ResidualTanhMLP([cfg.width]*cfg.depth,input_dim=3072 if cfg.dataset=='cifar10' else 784).to(cfg.device)
        model.requires_grad_(False)
        opt=probe.V43FastStartDepthTrainer(model,'paired_v48',hidden_mode='roundrobin',head_mode='full_corr')
    else:raise ValueError(cfg.branch)
    return model,opt


def step(cfg,opt,x,y,step_index,epoch,total_steps):
    if cfg.branch=='adamw':
        # REVERSE-MODE BASELINE ONLY, outside either forward-only training path.
        if hasattr(opt,'optimizer'):
            logits=opt.step(x,y,c.cosine_lr(cfg.adamw_lr,step_index+1,total_steps))
            return dict(loss=F.cross_entropy(logits,y,label_smoothing=.05).item(),
                        accuracy=(logits.argmax(-1)==y).float().mean().item(),logical_probe_evaluations=0,jvp_channels=0)
        for group in opt.param_groups:group['lr']=c.cosine_lr(cfg.adamw_lr,step_index+1,total_steps)
        opt.zero_grad(set_to_none=True);logits=opt.model(x)
        loss=F.cross_entropy(logits,y,label_smoothing=.05);loss.backward();opt.step()
        return dict(loss=loss.item(),accuracy=(logits.argmax(-1)==y).float().mean().item(),
                    logical_probe_evaluations=0,jvp_channels=0)
    with c.forward_only_guard():
        if cfg.branch=='hfd':
            logits=opt.step(x,y,c.cosine_lr(.001,step_index+1,total_steps))
            return dict(loss=F.cross_entropy(logits,y,label_smoothing=.05).item(),
                        accuracy=(logits.argmax(-1)==y).float().mean().item(),
                        logical_probe_evaluations=0,jvp_channels=16*cfg.depth)
        if cfg.branch=='fs2t':
            logits=opt.step(x,y,c.cosine_lr(cfg.fs2t_lr,step_index+1,total_steps))
            return dict(loss=F.cross_entropy(logits,y,label_smoothing=.05).item(),
                        accuracy=(logits.argmax(-1)==y).float().mean().item(),
                        logical_probe_evaluations=opt.last_counts['perturbed_forwards'],jvp_channels=0)
        before=opt.forward_evals
        loss,acc=opt.step(x.flatten(1),y,epoch,cfg.epochs,step_index)
        return dict(loss=loss,accuracy=acc,logical_probe_evaluations=opt.forward_evals-before-1,jvp_channels=0)


def loaders(cfg):
    data=ROOT/'current_experimentation/data'
    if cfg.dataset=='cifar10':
        cls=datasets.CIFAR10;norm=transforms.Normalize((.4914,.4822,.4465),(.2470,.2435,.2616))
        tf=transforms.Compose([transforms.RandomCrop(32,padding=4),transforms.RandomHorizontalFlip(),transforms.ToTensor(),norm])
    elif cfg.dataset=='mnist':
        cls=datasets.MNIST;norm=torch.nn.Identity();tf=transforms.ToTensor()
    else:raise ValueError(cfg.dataset)
    train=cls(data,train=True,download=cfg.allow_download,transform=tf)
    clean=cls(data,train=True,download=False,transform=transforms.Compose([transforms.ToTensor(),norm]))
    labels=torch.as_tensor(train.targets);gen=torch.Generator().manual_seed(1519);tr=[];va=[]
    for label in range(10):
        ids=(labels==label).nonzero().flatten();ids=ids[torch.randperm(len(ids),generator=gen)]
        va.extend(ids[:500].tolist());tr.extend(ids[500:].tolist())
    seed_all(cfg.seed)
    return (DataLoader(Subset(train,tr),batch_size=cfg.batch,shuffle=True,drop_last=True,
                       generator=torch.Generator().manual_seed(cfg.seed),num_workers=cfg.workers,
                       worker_init_fn=support.seed_worker,pin_memory=cfg.device=='cuda'),
            DataLoader(Subset(clean,va),batch_size=512,shuffle=False,num_workers=cfg.workers),
            dict(split_seed=1519,train=len(tr),validation=len(va),official_test_used=False,
                 split_sha256=support.digest([torch.tensor(tr),torch.tensor(va)])))


@torch.no_grad()
def evaluate(cfg,model,loader):
    correct=count=0;loss=0.
    for x,y in loader:
        x,y=x.to(cfg.device),y.to(cfg.device)
        logits=model(x.flatten(1) if cfg.branch=='probe' else x)
        # Unsmoothed validation CE has a common definition across branches.
        loss+=F.cross_entropy(logits,y,reduction='sum').item()
        correct+=(logits.argmax(-1)==y).sum().item();count+=len(y)
    return dict(validation_accuracy=correct/count,validation_ce=loss/count)


def train(cfg):
    model,opt=create_optimizer(cfg);tr,va,split=loaders(cfg)
    total=min(cfg.max_steps,cfg.epochs*len(tr));history=[];steps=0;batch_hasher=hashlib.sha256()
    output=ROOT/'backprop_free_pair_results'/f'{cfg.branch}_{time.time_ns()}'
    output.mkdir(parents=True)
    manifest=dict(config=asdict(cfg),split=split,initial_sha256=support.digest(model.parameters()),
                  scope='Notebook calibration workflow; not a new validated final result',
                  sources={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')})
    manifest['reverse_mode_baseline']=cfg.branch=='adamw'
    if cfg.branch=='fs2t':manifest['fs2t_config']=asdict(opt.cfg)
    if cfg.branch=='hfd':manifest['hfd_identity']=validate_hfd().identity()
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2))
    for epoch in range(1,cfg.epochs+1):
        if cfg.device=='cuda':torch.cuda.synchronize()
        start=time.perf_counter();loss=acc=0.;n=probes=channels=0
        for x,y in tr:
            if steps>=total:break
            batch_digest=support.digest([x,y]);batch_hasher.update(batch_digest.encode())
            if steps==0:manifest['first_batch_sha256']=batch_digest
            x,y=x.to(cfg.device),y.to(cfg.device)
            row=step(cfg,opt,x,y,steps,epoch,total);steps+=1;n+=1
            loss+=row['loss'];acc+=row['accuracy'];probes+=row['logical_probe_evaluations'];channels+=row['jvp_channels']
            if not np.isfinite(loss):raise FloatingPointError('Nonfinite training loss')
        if cfg.device=='cuda':torch.cuda.synchronize()
        seconds=time.perf_counter()-start
        result=dict(epoch=epoch,steps=steps,train_loss=loss/max(n,1),train_accuracy=acc/max(n,1),
                    training_seconds=seconds,ms_per_step=1000*seconds/max(n,1),
                    logical_probe_evaluations=probes,jvp_channels_summed_over_steps=channels,
                    **evaluate(cfg,model,va))
        history.append(result);print(result,flush=True)
        (output/'history.json').write_text(json.dumps(history,indent=2))
        if steps>=total:break
    manifest['all_training_batches_sha256']=batch_hasher.hexdigest()
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2))
    torch.save(model.state_dict(),output/'model.pt')
    return dict(output=str(output),history=history,manifest=manifest)
