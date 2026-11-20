"""Manual CUDA depth validation of frozen HFD-JP with FP32 tangent transport.

Numerical variant, not a new estimator. Canonical and BF16 artifacts are read-only.
"""
import argparse
import contextlib
import hashlib
import io
import json
from pathlib import Path
import torch
import hfd_final_core as c
import hfd_final_support as s
import hfd_jp_scaling as base

OUT=s.ROOT/'hfd_jp_fp32_depth_results'
ORIGINAL_SOURCES=base.scaling_sources
ORIGINAL_PROVENANCE=base.provenance
ORIGINAL_REPORT=base.report
BF16_RESULTS=s.ROOT/'hfd_jp_scaling_results'


def sources():
    return {**ORIGINAL_SOURCES(),Path(__file__).name:hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


def provenance(case):
    return {**ORIGINAL_PROVENANCE(case),'tangent_dtype':'torch.float32',
            'cuda_matmul_allow_tf32':False,'cudnn_allow_tf32':False}


def configure():
    base.verify_frozen()
    c.TANGENT_DTYPE=torch.float32
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    s.OUT=OUT;s.OUT.mkdir(parents=True,exist_ok=True)
    base.scaling_sources=sources
    base.provenance=provenance
    base.report=report


def audit_cases(cases):
    # Oracle import is confined to numerical diagnostics, never training.
    from hfd_jp_scaling_oracle import audit
    for case in cases:
        name=f'audit_{case}.json';identity=provenance(case)
        if (s.OUT/name).exists():
            old=base.read(name)
            assert old['identity']==identity,'Stale FP32 diagnostic provenance'
            if old.get('passed'):print('Keeping',name,flush=True);continue
        s.seed_all(1519)
        loader,_=s.loaders(1519,calibration=True,batch=8)
        images,targets=next(iter(loader))
        paired={}
        try:
            for label,dtype in [('bf16',torch.bfloat16),('fp32',torch.float32)]:
                c.TANGENT_DTYPE=dtype
                # audit resets the model seed, so both precisions see identical weights.
                paired[label]=audit(*base.CASES[case],images,targets)
            result={**paired['fp32'],'identity':identity,'paired_precision_audit':paired,
                'batch_sha256':s.digest([images,targets]),
                'fp32_relative_error_under_1e_minus4':paired['fp32']['maximum_relative_error']<1e-4,
                'interpretation':'A precision comparison at initialization; it does not establish training quality or exclude error later in training.'}
        except torch.cuda.OutOfMemoryError as exc:
            result={'identity':identity,'passed':False,'failure_type':'OutOfMemoryError',
                    'error':str(exc),'paired_precision_audit':paired}
        finally:c.TANGENT_DTYPE=torch.float32
        s.save(name,result);print(name,json.dumps(result),flush=True)


def report():
    with contextlib.redirect_stdout(io.StringIO()):
        ORIGINAL_REPORT()
    path=s.OUT/'hfd_jp_scaling_results.json'
    result=json.loads(path.read_text())
    result['numerical_variant']={'name':'HFD-JP v1.0 / FP32 tangents',
        'tangent_dtype':str(c.TANGENT_DTYPE),'cuda_matmul_allow_tf32':False,
        'cudnn_allow_tf32':False,'estimator_changed':False,
        'reference_note':'Canonical row uses historical BF16 transport. New depth runs use FP32 transport; they are not unchanged-precision replications.',
        'depth64_gate':'Depth32 must complete all three pairs with mean AdamW-minus-HFD gap <=5 pp.'}
    result['cases']={k:v for k,v in result['cases'].items() if k in ['canonical','depth32','depth64']}
    historical={}
    for depth in [32,64]:
        p=BF16_RESULTS/f'audit_depth{depth}.json'
        if p.exists():historical[p.name]=json.loads(p.read_text())
    result['historical_bf16_audits']=historical
    s.save(path.name,result)
    report_path=s.OUT/'REPORT.md'
    lines=report_path.read_text().splitlines()
    lines=[line for line in lines if not any(line.startswith('| '+case+' |') for case in ['depth16','width1024','width2048'])]
    lines[0]='# HFD-JP v1.0: FP32 tangent depth validation'
    lines[1:1]=['','Numerical variant: FP32 tangents; TF32 disabled for both methods. Canonical reference used BF16.',
                'Estimator, rank, optimizer, seeds and schedule are unchanged.']
    report_path.write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines),flush=True)


def depth64_gate():
    report()
    record=base.read('hfd_jp_scaling_results.json')['cases']['depth32']
    if record['status']!='complete' or not record.get('minimum_passed'):
        raise RuntimeError('Depth64 training requires three completed FP32 depth32 pairs with mean gap <=5 pp. No threshold relaxation or automatic redesign.')


def check():
    base.check()
    assert c.TANGENT_DTYPE==torch.float32
    assert not torch.backends.cuda.matmul.allow_tf32
    assert provenance('depth32')['tangent_dtype']=='torch.float32'
    assert Path(__file__).name in sources()
    assert s.OUT!=base.CANONICAL and s.OUT!=BF16_RESULTS
    print('PASS: isolated FP32 protocol, provenance and canonical implementation checks.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['check','audit','preflight','run','report'])
    parser.add_argument('--cases',nargs='+',choices=['depth32','depth64'],default=['depth32'])
    args=parser.parse_args();configure()
    if args.command=='check':check()
    elif args.command=='report':report()
    else:
        if not torch.cuda.is_available():raise RuntimeError('Local CUDA GPU required; no CPU fallback')
        if args.command=='audit':audit_cases(args.cases)
        elif args.command=='preflight':base.instrument('preflight',args.cases)
        else:
            for case in sorted(set(args.cases)):
                if case=='depth64':depth64_gate()
                base.run([case])


if __name__=='__main__':main()
