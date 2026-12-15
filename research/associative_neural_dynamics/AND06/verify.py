import csv, math, json, hashlib, platform
from pathlib import Path
import numpy as np
p=Path(__file__).resolve().parent
def read(n):
 with (p/n).open(newline='') as f: return list(csv.DictReader(f))
r,s=read('reference_summary.csv'),read('summary.csv')
assert len(r)==len(s)==33
for a,b in zip(r,s):
 assert a['arm']==b['arm']
 for k in a:
  if k!='arm': assert math.isclose(float(a[k]),float(b[k]),rel_tol=1e-7,abs_tol=1e-10),(k,a,b)
rows=read('results.csv'); checks=read('checks.csv'); pairs=read('paired.csv')
assert len(rows)==528 and len(checks)==16 and len(pairs)==30
assert len({(r['seed'],r['arm'],r['angle']) for r in rows})==528
assert {int(r['seed']) for r in rows}==set(range(50500,50516))
for r in checks:
 assert float(r['oracle_anchor_error'])<1e-10 and float(r['readout_replay_error'])<1e-10 and float(r['finite_diff_error'])<1e-8
 assert int(r['jac_rank'])==640 and int(r['quadratic_rank'])==int(r['feature_rank'])==40
pair={(r['a'],r['b'],r['metric']):r for r in pairs}
for a,b,m,k in [('joint','readout',.0458984375,16),('linear_adam','readout',.03662109375,16),('linear_adam','joint',-.00439453125,4),('lift_adam','readout',.0458984375,16),('lift_adam','joint',.00537109375,10)]:
 q=pair[a,b,'acc']; assert math.isclose(float(q['median']),m,abs_tol=1e-12) and int(q['positive'])==k
original={'run.py':'30722a4d00b2460027a60c91d4777345b40f4f7fdd14cff64825ac0bae35732f','results.csv':'84ccef7d5e01d3bbf72ad5ff8b8d11bb9168e6c0f765231d1918f0021d014b61','summary.csv':'d7f6750b18a848e2f4a150032f8b370d90832bda436e498909080e2ad7a5a796','checks.csv':'a17214e3669e0a780f400a2de0fe6d9803855ad23fea60dcf5c536263c531c41','paired.csv':'6594985519e4396d7a0b6986e181d2c1bae2e4f65ba9774073c0b14a4371e7fd'}
hashes={n:hashlib.sha256((p/n).read_bytes()).hexdigest() for n in original}
assert hashes['run.py']==original['run.py']
record={'python':platform.python_version(),'numpy':np.__version__,'rows':528,'summary_rows':33,'checks_rows':16,'paired_rows':30,'local_checkpoint_replay_max_error':0,'local_checkpoint_archive_sha256':'2b3e23df934ff29de3f71049761b8e77504426e77b99f69aacc96f55bf997784','ci_reconstructs_checkpoints_from_seeds':True,'ci_does_not_read_original_checkpoint_archive':True,'comparison':'all selected summary fields at all angles and five primary paired accuracy contrasts matched, numerical tolerance; same seed rerun, not independent replication','original':original,'generated':hashes,'exact_hash_match':{k:hashes[k]==v for k,v in original.items()}}
(p/'reproduction.json').write_text(json.dumps(record,indent=2)+'\n')
print(record)
