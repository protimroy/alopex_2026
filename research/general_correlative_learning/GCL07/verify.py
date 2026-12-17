import csv, math, hashlib, json, platform
from pathlib import Path
import numpy as np
import scipy
p=Path(__file__).parent
def read(name):
    with (p/name).open(newline='') as f:
        return list(csv.DictReader(f))
a,b=read('reference_summary.csv'),read('summary.csv')
assert len(a)==len(b)==56
for expected,actual in zip(a,b):
    assert expected.keys()==actual.keys()
    for key in expected:
        if key in ('method','rho','n','sign_success','top4_success'):
            assert expected[key]==actual[key], (key,expected,actual)
        else:
            assert math.isclose(float(expected[key]),float(actual[key]),rel_tol=1e-7,abs_tol=1e-10), (key,expected,actual)
rows=read('results.csv')
assert len(rows)==896
assert len({(r['rho'],r['n'],r['seed'],r['method']) for r in rows})==896
assert {int(r['seed']) for r in rows}==set(range(50800,50816))
ref,act=read('reference_analytic.csv'),read('analytic.csv')
assert len(ref)==len(act)==4
for expected,actual in zip(ref,act):
    for key in expected:
        if key in ('rho','trace_rank','one_trace_rank'):
            assert expected[key]==actual[key]
        elif key in ('null_residual','population_recovery_error'):
            assert float(actual[key]) < 1e-10
        else:
            assert math.isclose(float(expected[key]),float(actual[key]),rel_tol=1e-7,abs_tol=1e-10)
record={'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__,'rows':896,'summary_rows':56,'analytic_rows':4,'comparison':'all original summary/analytic cells passed; same seeds, numerical tolerance, not an independent scientific replication','files':{n:hashlib.sha256((p/n).read_bytes()).hexdigest() for n in ('run.py','results.csv','summary.csv','analytic.csv','reference_summary.csv','reference_analytic.csv')}}
(p/'reproduction.json').write_text(json.dumps(record,indent=2)+'\n')
print(record)
