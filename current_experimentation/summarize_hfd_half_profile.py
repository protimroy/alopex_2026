"""Summarize existing traces without rerunning CUDA or altering audited sources."""
import hashlib
import json
import math
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def summarize_trace(path):
    evidence={'path':str(path.relative_to(ROOT))}
    if not path.exists():
        return {**evidence,'status':'missing'}
    raw=path.read_bytes()
    evidence['sha256']=hashlib.sha256(raw).hexdigest()
    try:
        trace=json.loads(raw)
        kernels={};launches={}
        for event in trace['traceEvents']:
            if event.get('cat')=='kernel':
                duration=event.get('dur')
                if not isinstance(duration,(int,float)) or not math.isfinite(duration) or duration<0:
                    raise ValueError('Invalid kernel duration')
                name=event.get('name','unnamed')
                kernels[name]=kernels.get(name,0.)+duration/1000
            elif event.get('cat') in ['cuda_runtime','cuda_driver']:
                name=event.get('name','')
                if 'launch' in name.lower():launches[name]=launches.get(name,0)+1
        if not kernels:raise ValueError('No CUDA kernel events recorded')
        total=sum(kernels.values())
        gemm=sum(v for k,v in kernels.items() if 'half_gemm_residual' in k)
        normalization=sum(v for k,v in kernels.items() if 'ln_half_kernel' in k)
        return {**evidence,'status':'complete','total_kernel_ms':total,
                'hfd_gemm_ms':gemm,'hfd_ln_half_ms':normalization,
                'hfd_gemm_fraction':gemm/total if total else None,
                'hfd_ln_half_fraction':normalization/total if total else None,
                'kernel_ms_by_name':kernels,'host_launch_api_counts':launches}
    except (ValueError,KeyError,TypeError) as exc:
        return {**evidence,'status':'invalid','error':str(exc)}


def main():
    out=ROOT/'hfd_half_results'
    benchmark=json.loads((out/'benchmark.json').read_text())
    audit=json.loads((out/'audit.json').read_text())
    if not audit['passed'] or audit['identity']!=benchmark['identity']:
        raise RuntimeError('Audit and benchmark identities do not match')
    methods={m:summarize_trace(out/f'{m}_trace.json')
             for m in ['hfd_graph','adamw_fused','adamw_graph']}
    result={'identity':benchmark['identity'],'methods':methods,
            'status':'complete' if all(v['status']=='complete' for v in methods.values()) else 'partial',
            'scope':'Existing trace summary only. Invalid traces are not repaired or used. Kernel durations are not wall-clock benchmark timings.',
            'summarizer_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    destination=out/'profile_summary.json'
    if destination.exists():
        previous=destination.read_bytes()
        archive=out/('profile_summary_'+hashlib.sha256(previous).hexdigest()[:12]+'.json')
        if not archive.exists():archive.write_bytes(previous)
    temporary=destination.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(result,indent=2,allow_nan=False));temporary.replace(destination)
    for method,values in methods.items():print(method,values['status'],values.get('error',''))
    print('Saved',destination)


if __name__=='__main__':main()
