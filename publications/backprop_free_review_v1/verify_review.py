"""Verify listed review artifacts and the unchanged inner frozen ZIP; stdlib only."""
from pathlib import Path
import hashlib,json,zipfile
ROOT=Path(__file__).resolve().parent
manifest=json.loads((ROOT/'REVIEW_MANIFEST.json').read_text())
for name,expected in manifest['files'].items():
    path=ROOT/name
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
        raise RuntimeError('Changed or missing artifact: '+name)
with zipfile.ZipFile(ROOT/'frozen/backprop_free_v1.zip') as z:
    inner=json.loads(z.read('backprop_free_v1/publication_manifest.json'))
    for name,expected in inner['files'].items():
        if hashlib.sha256(z.read('backprop_free_v1/'+name)).hexdigest()!=expected:
            raise RuntimeError('Changed inner frozen artifact: '+name)
print('PASS:',len(manifest['files']),'review files and',len(inner['files']),'inner frozen files verified')
