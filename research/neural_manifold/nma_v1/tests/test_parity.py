import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import csv,unittest,sys
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from nma import Config,ManifoldALOPEX
from nma.data import load
class Tests(unittest.TestCase):
    def test_frozen_parity(self):
        with (Path(__file__).parent/'mech37_reference_hashes.csv').open() as f:rows=list(csv.DictReader(f))
        with threadpool_limits(limits=1):
            for row in rows:
                d=int(row['depth']);seed=int(row['seed']);X,V,T,y,yv,yt=load('digits',seed)
                m=ManifoldALOPEX(X.shape[1],10,seed,Config(widths=(64,)*(d-1)+(32,)),deterministic=row['arm']=='normmean')
                batches=np.random.default_rng(seed+10000).integers(len(X),size=(400,64));cal=np.random.default_rng(seed+20000).permutation(len(X))[:512]
                for t,ids in enumerate(batches):m.step(X[ids],y[ids],1-.75*t/399,(X[cal],y[cal]) if t==0 else None)
                self.assertEqual(m.weight_hash(),row['param_hash'],(d,seed,row['arm']))
                self.assertEqual(m.fail,0);self.assertEqual(m.calibration_examples,512)
    def test_zero_signal_finite(self):
        c=Config(widths=(8,4));m=ManifoldALOPEX(3,2,42,c);x=np.zeros((64,3),'f');y=np.arange(64)%2
        m.step(x,y,1.,(x,y));self.assertTrue(all(np.isfinite(w).all() for w in m.W))
    def test_no_exact_gradient_in_candidate(self):
        import ast
        import nma.learner as module
        tree=ast.parse(Path(module.__file__).read_text());names={n.id for n in ast.walk(tree) if isinstance(n,ast.Name)}
        self.assertFalse(names & {'exact','torch','jax','autograd','Baseline'})
if __name__=='__main__':unittest.main()
