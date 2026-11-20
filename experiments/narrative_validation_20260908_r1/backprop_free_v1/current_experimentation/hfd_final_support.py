"""Data, metrics and artifact utilities; no credit-assignment implementation."""
import hashlib
import json
import random
from pathlib import Path
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader,Subset
from torchvision import datasets,transforms

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'hfd_final_results'
DATA=Path(__file__).parent/'data'
MEAN=(.4914,.4822,.4465)
STD=(.2470,.2435,.2616)


def save(name,value):
    OUT.mkdir(exist_ok=True)
    path=OUT/name
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False))
    tmp.replace(path)


def seed_all(seed):
    random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def seed_worker(worker):
    seed=torch.initial_seed()%2**32
    random.seed(seed);torch.manual_seed(seed)


def digest(tensors):
    h=hashlib.sha256()
    for t in tensors: h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def sources():
    names=['hfd_final_core.py','hfd_final_support.py','hfd_final_cifar10.py',
           'hfd_final_oracle_diagnostics.py']
    return {name:hashlib.sha256((Path(__file__).parent/name).read_bytes()).hexdigest() for name in names}


def loaders(seed,calibration=True,batch=128,clean_train=False,workers=4):
    normalize=[transforms.ToTensor(),transforms.Normalize(MEAN,STD)]
    train_tf=transforms.Compose(([] if clean_train else [transforms.RandomCrop(32,padding=4),transforms.RandomHorizontalFlip()])+normalize)
    eval_tf=transforms.Compose(normalize)
    train=datasets.CIFAR10(DATA,train=True,download=False,transform=train_tf)
    if calibration:
        labels=torch.tensor(train.targets)
        g=torch.Generator().manual_seed(1519)
        ti,vi=[],[]
        for label in range(10):
            idx=torch.where(labels==label)[0]
            idx=idx[torch.randperm(len(idx),generator=g)]
            vi.extend(idx[:500].tolist());ti.extend(idx[500:].tolist())
        evaluation=Subset(datasets.CIFAR10(DATA,train=True,download=False,transform=eval_tf),vi)
        train=Subset(train,ti)
        save('calibration_split.json',{'seed':1519,'train_indices':ti,'validation_indices':vi})
    else:
        evaluation=datasets.CIFAR10(DATA,train=False,download=False,transform=eval_tf)
    common=dict(num_workers=workers,persistent_workers=workers>0,
                pin_memory=torch.cuda.is_available(),worker_init_fn=seed_worker)
    return (DataLoader(train,batch_size=batch,shuffle=not clean_train,drop_last=not clean_train,
                       generator=torch.Generator().manual_seed(seed),**common),
            DataLoader(evaluation,batch_size=512,shuffle=False,
                       generator=torch.Generator().manual_seed(seed+100000),**common))


@torch.no_grad()
def evaluate(model,loader,device):
    sums=torch.zeros(4,device=device,dtype=torch.float64)
    for images,targets in loader:
        images,targets=images.to(device),targets.to(device)
        logits=model(images)
        sums[0]+=F.cross_entropy(logits,targets,reduction='sum')
        sums[1]+=F.cross_entropy(logits,targets,reduction='sum',label_smoothing=.05)
        sums[2]+=(logits.argmax(-1)==targets).sum();sums[3]+=len(targets)
    loss,smooth,correct,n=sums.tolist()
    return dict(loss=loss/n,smoothed_loss=smooth/n,accuracy=correct/n)


def sync(device):
    if str(device).startswith('cuda'):torch.cuda.synchronize()


def comparison(a,b):
    a=a.detach().float().flatten();b=b.detach().float().flatten()
    return {'cosine':F.cosine_similarity(a,b,dim=0).item(),
            'relative_error':((a-b).norm()/b.norm().clamp_min(1e-20)).item(),
            'norm_ratio':(a.norm()/b.norm().clamp_min(1e-20)).item()}
