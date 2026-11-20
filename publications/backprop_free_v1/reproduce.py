#!/usr/bin/env python3
"""Verify the release, or run a frozen recipe in a new isolated working copy."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
MANIFEST = 'publication_manifest.json'
RECIPES = ('cpu', 'hfd-quality', 'hfd-depth32', 'hfd-systems', 'fs2t-matched')


def sha(path):
    with path.open('rb') as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
        return h.hexdigest()


def verify():
    manifest = json.loads((ROOT / MANIFEST).read_text())
    failures = []
    for name, expected in manifest['files'].items():
        path = ROOT / name
        if not path.is_file() or sha(path) != expected:
            failures.append(name)
    extras = [str(p.relative_to(ROOT)) for p in ROOT.rglob('*')
              if p.is_file() and '__pycache__' not in p.parts
              and p.suffix != '.pyc' and p.name != MANIFEST
              and str(p.relative_to(ROOT)) not in manifest['files']]
    if failures or extras:
        raise RuntimeError(f'Freeze mismatch. Changed/missing: {failures}; untracked: {extras}')
    print(f"Verified {len(manifest['files'])} frozen files", flush=True)
    return manifest


def commands(recipe, steps, seeds):
    src = 'current_experimentation/'
    fs = src + 'backprop_free_pair/run_fs2t_release.py'
    specs = {
        'cpu': [[src+'hfd_final_cifar10.py', 'check'], [fs, 'check']],
        'hfd-quality': [[src+'hfd_final_cifar10.py', c] for c in ['check','validate','report']],
        'hfd-depth32': [[src+'hfd_jp_fp32_depth.py', c, '--cases', 'depth32']
                        for c in ['check','audit','preflight','run','report']],
        'hfd-systems': [[src+'hfd_gemmcache.py', c] for c in ['check','audit','benchmark','profile']],
        'fs2t-matched': [[fs,'check'], [fs,'audit'], [fs,'compare','--steps',str(steps),
                                                   '--seeds', *map(str,seeds)]],
    }
    return [[sys.executable, *a] for a in specs[recipe]]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    subs = p.add_subparsers(dest='command', required=True)
    subs.add_parser('verify')
    run = subs.add_parser('run')
    run.add_argument('recipe', choices=RECIPES)
    run.add_argument('--workdir', required=True, type=Path, help='New directory outside the frozen release')
    run.add_argument('--data', type=Path, help='Existing directory containing cifar-10-batches-py')
    run.add_argument('--checkpoint', type=Path, help='Trusted local trained depth32 HFD checkpoint for systems audit')
    run.add_argument('--steps', type=int, default=390, help='FS-2T matched calibration horizon')
    run.add_argument('--seeds', type=int, nargs='+', default=[1519,1520], help='Calibration seeds only')
    run.add_argument('--dry-run', action='store_true')
    args = p.parse_args()
    manifest = verify()
    if args.command == 'verify':
        return
    if args.steps < 1 or len(set(args.seeds)) != len(args.seeds):
        p.error('Positive steps and distinct seeds required')
    if args.recipe == 'fs2t-matched' and any(s in [1523,1524,1525] for s in args.seeds):
        p.error('1523/1524/1525 are reserved holdout seeds, not calibration seeds')
    work = args.workdir.expanduser().resolve()
    if work == ROOT or ROOT in work.parents or work.exists():
        p.error('--workdir must be new and outside the release')
    data = args.data.expanduser().resolve() if args.data else None
    if args.recipe != 'cpu' and (data is None or not (data/'cifar-10-batches-py').is_dir()):
        p.error('GPU recipes require --data with existing CIFAR-10 data; no automatic download')
    ck = args.checkpoint.expanduser().resolve() if args.checkpoint else None
    if args.recipe == 'hfd-systems' and (ck is None or not ck.is_file()):
        p.error('Systems audit requires --checkpoint from a trusted depth32 HFD run')
    cmds = commands(args.recipe,args.steps,args.seeds)
    print('Working directory:', work)
    for cmd in cmds:
        print(shlex.join(cmd), flush=True)
    if args.dry_run:
        return
    # Copy only manifest entries. Never recursively copy user data or prior work directories.
    work.mkdir(parents=True)
    for name in [*manifest['files'], MANIFEST]:
        target = work/name
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(ROOT/name,target)
    if data:
        (work/'current_experimentation/data').symlink_to(data,target_is_directory=True)
    if ck:
        dst=work/'hfd_jp_fp32_depth_results/depth32_hfd_1523_final.pt'
        dst.parent.mkdir(exist_ok=True)
        dst.symlink_to(ck)
    removed=[]
    # Historical drivers skip complete runs. Remove only copied outputs for the selected rerun.
    patterns = {'hfd-quality': ['hfd_final_results/final_*.json',
                               'hfd_final_results/hfd_final_results.json','hfd_final_results/REPORT.md'],
                'hfd-depth32': ['hfd_jp_fp32_depth_results/depth32_*.json',
                                'hfd_jp_fp32_depth_results/audit_depth32.json',
                                'hfd_jp_fp32_depth_results/preflight_depth32.json',
                                'hfd_jp_fp32_depth_results/hfd_jp_scaling_results.json',
                                'hfd_jp_fp32_depth_results/REPORT.md']}
    for pattern in patterns.get(args.recipe,[]):
        for path in work.glob(pattern):
            removed.append(str(path.relative_to(work)));path.unlink()
    record=dict(recipe=args.recipe,release_sha256=sha(ROOT/MANIFEST),commands=cmds,
                removed_copied_outputs=removed,checkpoint_sha256=sha(ck) if ck else None,
                status='running',steps=[])
    logdir=work/'reproduction_logs';logdir.mkdir()
    journal=logdir/'run.json'
    journal.write_text(json.dumps(record,indent=2))
    env=os.environ.copy()
    env['PYTHONDONTWRITEBYTECODE']='1'
    env.setdefault('MPLCONFIGDIR',str(work/'matplotlib_cache'))
    # Default cache is outside the immutable release.
    env.setdefault('TRITON_CACHE_DIR',str(work/'triton_cache'))
    for i,cmd in enumerate(cmds):
        started=time.monotonic()
        with (logdir/f'{i+1:02d}.log').open('w') as log:
            process=subprocess.Popen(cmd,cwd=work,env=env,stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT,text=True,bufsize=1)
            for line in process.stdout:
                print(line,end='',flush=True);log.write(line);log.flush()
            code=process.wait()
        record['steps'].append(dict(command=cmd,returncode=code,seconds=time.monotonic()-started))
        if code:
            record['status']='failed';journal.write_text(json.dumps(record,indent=2))
            raise SystemExit(code)
        journal.write_text(json.dumps(record,indent=2))
    record['status']='complete';journal.write_text(json.dumps(record,indent=2))
    print('Recipe completed. New outputs and logs:', work)


if __name__ == '__main__':
    main()
