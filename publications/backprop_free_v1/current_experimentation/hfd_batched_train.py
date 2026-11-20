"""Retrain audited batched HFD and matched AdamW: 50 epochs, three paired seeds."""
import argparse
import hashlib
import json
from pathlib import Path
import torch
import hfd_batched as backend
import hfd_fair as fair

g=backend.g
SOURCE=g.s.ROOT/'hfd_batched_results'
DESTINATION=g.s.ROOT/'hfd_batched_training_results'


def validate():
    audit=json.loads((SOURCE/'audit.json').read_text())
    benchmark=json.loads((SOURCE/'benchmark.json').read_text())
    expected=backend.identity()
    if not torch.cuda.is_available():expected['gpu']=audit['identity']['gpu']
    assert audit['passed'] and audit['identity']==expected==benchmark['identity'],'Stale/failed batched audit or benchmark'
    for name,digest in expected['sources'].items():
        assert hashlib.sha256((Path(__file__).parent/name).read_bytes()).hexdigest()==digest,name
    assert audit['parent_audit_sha256']==backend.provenance()
    assert benchmark['best_hfd']=='hfd_graph','Batched HFD was not selected by timing'
    assert benchmark['best_adamw'] in ['adamw_fused','adamw_graph']
    return audit,benchmark


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true',help='Validate sources and saved evidence without training')
    args=parser.parse_args()
    g.base.verify_frozen();g.c.TANGENT_DTYPE=torch.float32
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    audit,benchmark=validate()
    if args.check:
        print('PASS: audited batched HFD, tile selection, optimized AdamW selection and source hashes.')
        print('Training: W512/L32/B128, rank16, 16 measured examples, 50 epochs, seeds1523/1524/1525.')
        return
    if not torch.cuda.is_available():raise RuntimeError('Local CUDA GPU required')
    manifest={'backend_identity':audit['identity'],
        'trainer_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'audit_sha256':hashlib.sha256((SOURCE/'audit.json').read_bytes()).hexdigest(),
        'benchmark_sha256':hashlib.sha256((SOURCE/'benchmark.json').read_bytes()).hexdigest(),
        'epochs':50,'seeds':g.base.SEEDS,'scope':'Final-epoch paired validation; no test-based model/epoch selection; interrupted seed runs restart'}
    g.s.OUT=DESTINATION;DESTINATION.mkdir(exist_ok=True)
    for name,value in [('training_manifest.json',manifest),('benchmark.json',benchmark)]:
        path=DESTINATION/name
        if path.exists():assert json.loads(path.read_text())==value,'Existing training evidence differs: '+name
        else:g.s.save(name,value)
    fair.identity=backend.identity;fair.make=backend.make;fair.require_audit=validate
    fair.train()


if __name__=='__main__':main()
