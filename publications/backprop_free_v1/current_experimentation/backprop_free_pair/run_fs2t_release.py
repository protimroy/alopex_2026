"""Manual repaired FS-2T audit and paired calibration run; no test-set selection."""
import argparse,hashlib,json,sys,time
from pathlib import Path
from dataclasses import replace
SRC=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(SRC));sys.path.insert(0,str(Path(__file__).parent))
import torch
import paired_workflow as w

OUT=w.ROOT/'fs2t_release_results'

def identity():
    names=['fs2t_core.py','fs2t_audit.py','paired_workflow.py','run_fs2t_release.py']
    return dict(version='FS-2T repair r1',sources={n:hashlib.sha256(Path(__file__).with_name(n).read_bytes()).hexdigest() for n in names},
                torch=torch.__version__)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['check','audit','compare'])
    p.add_argument('--steps',type=int,default=390)
    p.add_argument('--seeds',type=int,nargs='+',default=[1519,1520])
    args=p.parse_args()
    if args.steps<1:p.error('--steps must be positive')
    OUT.mkdir(exist_ok=True);w.configure_gpu()
    if args.command in ('check','audit'):
        from fs2t_audit import run
        device='cpu' if args.command=='check' else 'cuda'
        if device=='cuda' and not torch.cuda.is_available():raise RuntimeError('Local CUDA required')
        path=OUT/f'audit_{device}.json'
        path.write_text(json.dumps(dict(identity=identity(),passed=False),indent=2))
        try:
            result=run(device);result['identity']=identity();path.write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
        except Exception as exc:
            path.write_text(json.dumps(dict(identity=identity(),passed=False,error=str(exc)),indent=2));raise
        return
    if not torch.cuda.is_available():raise RuntimeError('Matched training must run on local CUDA')
    a=json.loads((OUT/'audit_cuda.json').read_text())
    if not a['passed'] or a['identity']!=identity():raise RuntimeError('Rerun CUDA audit for current sources')
    report=dict(identity=identity(),scope='Paired calibration at equal steps; not final quality validation or sensor-only isolation',
                steps=args.steps,seeds=args.seeds,runs=[],pairs=[])
    path=OUT/f'matched_{time.time_ns()}.json'
    for seed in args.seeds:
        paired=[]
        for branch in ['hfd','fs2t','adamw']:
            cfg=replace(w.matched_data_config(branch),seed=seed,max_steps=args.steps,epochs=20)
            result=w.train(cfg);report['runs'].append(result);paired.append(result)
            path.write_text(json.dumps(report,indent=2))
            import gc
            gc.collect();torch.cuda.empty_cache()
        for key in ['initial_sha256','first_batch_sha256','all_training_batches_sha256']:
            assert len({r['manifest'][key] for r in paired})==1,('Unmatched comparison',key)
        assert len({r['manifest']['split']['split_sha256'] for r in paired})==1
        accuracies={r['manifest']['config']['branch']:r['history'][-1]['validation_accuracy'] for r in paired}
        report['pairs'].append(dict(seed=seed,accuracy=accuracies,
            hfd_gap_pp=100*(accuracies['adamw']-accuracies['hfd']),fs2t_gap_pp=100*(accuracies['adamw']-accuracies['fs2t'])))
        path.write_text(json.dumps(report,indent=2))
    report['status']='complete';path.write_text(json.dumps(report,indent=2));print('Saved',path)

if __name__=='__main__':main()
