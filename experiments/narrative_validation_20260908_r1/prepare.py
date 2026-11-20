"""Prepare the manual runner from its bundled frozen archive. No training/downloads."""
from pathlib import Path
import argparse,hashlib,json,zipfile
ROOT=Path(__file__).resolve().parent
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--data',type=Path,required=True,help='Existing parent of cifar-10-batches-py')
p.add_argument('--checkpoint',type=Path,required=True,help='Trusted depth32_hfd_1523_final.pt')
a=p.parse_args();data=a.data.expanduser().resolve();checkpoint=a.checkpoint.expanduser().resolve()
if not (data/'cifar-10-batches-py').is_dir():p.error('Existing CIFAR-10 data required')
if not checkpoint.is_file():p.error('Existing trained depth32 checkpoint required for trajectory audit')
archive=ROOT/'frozen/backprop_free_v1.zip'
expected=json.loads((ROOT/'protocol.json').read_text())['archive_sha256']
if hashlib.sha256(archive.read_bytes()).hexdigest()!=expected:raise RuntimeError('Frozen archive checksum mismatch')
with zipfile.ZipFile(archive) as z:
    manifest=json.loads(z.read('backprop_free_v1/publication_manifest.json'))
    for name,h in manifest['files'].items():
        if hashlib.sha256(z.read('backprop_free_v1/'+name)).hexdigest()!=h:raise RuntimeError('Inner file changed: '+name)
    target=ROOT/'backprop_free_v1'
    if not target.exists():
        for name in z.namelist():
            resolved=(ROOT/name).resolve()
            if ROOT not in resolved.parents:raise RuntimeError('Unsafe archive member')
        z.extractall(ROOT)
    else:
        for name,h in manifest['files'].items():
            if name.endswith(('.py','.ipynb')) and hashlib.sha256((target/name).read_bytes()).hexdigest()!=h:
                raise RuntimeError('Working source changed: '+name)
for dest,source in [(target/'current_experimentation/data',data),(target/'hfd_jp_fp32_depth_results/depth32_hfd_1523_final.pt',checkpoint)]:
    if dest.exists() or dest.is_symlink():
        if dest.resolve()!=source:raise RuntimeError('Existing path differs: '+dest.name)
    else:dest.symlink_to(source,target_is_directory=source.is_dir())
print('PASS: frozen sources verified; local data and trusted checkpoint linked. No GPU work launched.')
