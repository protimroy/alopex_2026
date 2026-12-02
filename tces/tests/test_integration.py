"""Reference integration checks: fixtures only, no optimizer candidate evaluation."""
import unittest
import numpy as np
from tces.src.estimators import Factors, QueryBudget, estimate, stream
from tces.src.perturbations import allocation, frame_variance
from tces.src.temporal_memory import lag_action


class Integration(unittest.TestCase):
    def test_allocations_replay_and_accounting(self):
        for m,n,k,K,kg in [(3,5,3,17,12),(3,3,3,20,10),(5,7,2,18,14),(5,7,2,8,0)]:
            w=np.zeros((m,n)); g=stream(1,1,0).normal(size=w.shape)
            u,v=np.eye(m)[:,:k],np.eye(n)[:,:k]
            calls=[]
            def f(x):
                calls.append(1); return np.sum(g*x)+.5*np.sum(x*x)
            results=[]
            for _ in range(2):
                q=QueryBudget(f,2*K)
                result=estimate(w,u,v,K,kg,.01,q,stream(1,3,0)).dense()
                results.append(result); self.assertEqual(q.used,2*K)
                with self.assertRaises(RuntimeError): estimate(w,u,v,K,kg,.01,q,stream(1,3,0))
                self.assertEqual(q.used,2*K)
            np.testing.assert_array_equal(*results)
            self.assertEqual(len(calls),4*K)
            if m==n==k:
                # Two complete frames plus remainder; full coverage without remainder exact.
                q=QueryBudget(f,36)
                np.testing.assert_allclose(estimate(w,u,v,18,10,.01,q,stream(1,3,0)).dense(),g,atol=1e-12)
        self.assertEqual(allocation(3,5,3,17,12),(12,5))
        self.assertEqual(allocation(3,3,3,20,10),(20,0))
        self.assertEqual(frame_variance(4,64),0.)
        self.assertAlmostEqual(frame_variance(4,19),3*13/19**2)
        with self.assertRaises(ValueError): allocation(3,5,3,10,10)
        q=QueryBudget(lambda x: 0.,1)
        with self.assertRaises(RuntimeError): q.slope(np.zeros((1,1)),Factors(np.ones((1,1)),np.ones((1,1))),.1)
        self.assertEqual(q.used,0)

    def test_actual_zo_matrix_free_and_paired_rng(self):
        m,n=4,5; w=np.zeros((m,n)); u,v=np.eye(m)[:,:2],np.eye(n)[:,:2]
        a,b=[],[]
        for t in range(9):
            g=stream(8,1,t).normal(size=w.shape)+stream(8,2,t).normal(size=w.shape)
            for arm,history in [(1,a),(2,b)]:
                # Fixed common batch; independent probe streams.
                q=QueryBudget(lambda x: np.sum(g*x)+.5*np.sum(x*x),16)
                history.append(estimate(w,u,v,8,0,.02,q,stream(8,3,t,arm)))
                self.assertEqual(q.used,16)
            np.testing.assert_array_equal(g,stream(8,1,t).normal(size=w.shape)+stream(8,2,t).normal(size=w.shape))
        for side,dim in [('left',m),('right',n)]:
            aa=np.array([x.dense() for x in a]); bb=np.array([x.dense() for x in b])
            if side=='right': aa,bb=aa.transpose(0,2,1),bb.transpose(0,2,1)
            q=stream(8,4,0).normal(size=(dim,2))
            for lag in (0,1,4,8):
                t=len(a)-lag
                for mode in ('ma','sm'):
                    for weights in (np.ones(t)/t,(-1.)**np.arange(t)/t):
                        ac,bc,ap,bp=aa[lag:],bb[lag:],aa[:t],bb[:t]
                        if mode=='sm':
                            ac,bc,ap,bp=[np.einsum('t,tij->ij',weights,x)[None] for x in (ac,bc,ap,bp)]; ww=np.ones(1)
                        else: ww=weights
                        x=ac@bp.transpose(0,2,1)+bc@ap.transpose(0,2,1)
                        dense=np.einsum('t,tij->ij',ww,(x+x.transpose(0,2,1))/4)
                        np.testing.assert_allclose(lag_action(a,b,lag,q,side,mode,weights),dense@q,atol=1e-10)

    def test_ma_sm_noise_and_alternation(self):
        # Actual rank-one directional measurements, equivalent to noiseless central
        # differences on a linear objective. Only evaluator subtracts known g.
        rng=stream(9,3,0); R,T,K,m,n=3000,16,4,3,4
        g=np.zeros((m,n)); g[0,0]=1
        def err():
            z=rng.normal(size=(R,T,K,m,1))*rng.normal(size=(R,T,K,1,n))
            return np.mean(np.sum(z*g,axis=(-2,-1))[...,None,None]*z,axis=2)-g
        a,b=err(),err()
        ma=np.mean(a@b.transpose(0,1,3,2),axis=1)
        sm=a.mean(1)@b.mean(1).transpose(0,2,1)
        risk=lambda x: np.mean(np.sum(x*x,axis=(-2,-1)))
        ratio=risk(ma)/risk(sm)
        print(f'isolated noise-noise mean-square MA/SM: {ratio:.3f} (T={T})')
        # Compare full estimated operators under persistent and alternating gradients.
        # Sign-multiply a fixed-gradient ZO estimator to obtain the actual linear
        # ZO estimate for a sign-flipped gradient with the same probes.
        aa,bb=a+g,b+g
        sign=(-1.)**np.arange(T)
        for alternating in (False,True):
            x,y=(aa*sign[None,:,None,None],bb*sign[None,:,None,None]) if alternating else (aa,bb)
            target=(-1. if alternating else 1.)*(g@g.T)
            ac,bp=x[:,1:],y[:,:-1]
            ma=np.mean(ac@bp.transpose(0,1,3,2),axis=1)
            sm=ac.mean(1)@bp.mean(1).transpose(0,2,1)
            # An even number of paired observations eliminates uniform-window leakage.
            ac,bp=ac[:,:14],bp[:,:14]; ma=np.mean(ac@bp.transpose(0,1,3,2),axis=1)
            sm=ac.mean(1)@bp.mean(1).transpose(0,2,1)
            demod=(-1.)**np.arange(14)
            dm=(ac*demod[None,:,None,None]).mean(1)@(bp*demod[None,:,None,None]).mean(1).transpose(0,2,1)
            if alternating:
                self.assertLess(abs(ma[:,0,0].mean()+1),.10)
                self.assertLess(abs(sm[:,0,0].mean()),.10)
                self.assertLess(abs(dm[:,0,0].mean()+1),.10)
                self.assertLess(risk(dm-target),risk(ma-target))
            else:
                self.assertLess(risk(sm-target),risk(ma-target))
            print(f'full operator MSE alternating={alternating}: MA={risk(ma-target):.4f}, SM={risk(sm-target):.4f}, demod={risk(dm-target):.4f}')
        self.assertTrue(10<ratio<24)
        # Exact alternating sequence: matched-pair operator retains negative sign,
        # unmodulated smoothed means cancel; demodulated windows recover it.
        seq=[Factors(np.array([[(-1.)**i],[0.],[0.]]),np.array([[1.],[0.],[0.],[0.]])) for i in range(9)]
        q=np.eye(m); target=np.diag([-1.,0.,0.]); ww=(-1.)**np.arange(8)/8
        np.testing.assert_allclose(lag_action(seq,seq,1,q),target)
        np.testing.assert_allclose(lag_action(seq,seq,1,q,mode='sm'),0.)
        np.testing.assert_allclose(lag_action(seq,seq,1,q,mode='sm',weights=ww),target)

    def test_sm_shared_batch_overlap(self):
        # Scalar rank-one Gaussian probes, two independent halves, shared batch.
        rng=stream(29,3,0); R,T,K=20000,8,16
        batch=1+rng.normal(0,2,(R,T))
        def half():
            a=rng.normal(size=(R,T,K)); b=rng.normal(size=(R,T,K))
            return batch*np.mean(a*a*b*b,axis=-1)
        a,b=half(),half()
        ma=(a[:,1:]*b[:,:-1]+b[:,1:]*a[:,:-1]).mean(1)/2
        sm=(a[:,1:].mean(1)*b[:,:-1].mean(1)+b[:,1:].mean(1)*a[:,:-1].mean(1))/2
        disjoint=(a[:,4:].mean(1)*b[:,:4].mean(1)+b[:,4:].mean(1)*a[:,:4].mean(1))/2
        for x,target in [(ma,1.),(sm,1+4*6/49),(disjoint,1.)]:
            self.assertLess(abs(x.mean()-target),6*x.std(ddof=1)/np.sqrt(R))
        print(f'shared-batch lag-one MA={ma.mean():.4f}, overlapping SM={sm.mean():.4f}, disjoint SM={disjoint.mean():.4f}')

    def test_reusable_scv_dcp_hcv(self):
        m,n,k,K=4,5,2,12; w=np.zeros((m,n)); g=stream(19,1,0).normal(size=w.shape)
        u,v=np.eye(m)[:,:k],np.eye(n)[:,:k]
        def f(x): return np.sum(g*x)+.5*np.sum(x*x)
        outputs=[]
        for method in ('scv','dcp'):
            q=QueryBudget(f,2*K)
            outputs.append(estimate(w,u,v,K,k*k,.01,q,stream(19,3,0),method=method).dense())
            self.assertEqual(q.used,2*K)
        np.testing.assert_allclose(*outputs,atol=1e-11)
        prior=Factors(g,np.eye(n)); q=QueryBudget(f,2*K)
        np.testing.assert_allclose(estimate(w,u,v,K,0,.01,q,stream(19,3,0),method='hcv',prior=prior).dense(),g,atol=1e-11)
        self.assertEqual(q.used,2*K)
        def fail(x): raise ArithmeticError('simulated objective failure')
        q=QueryBudget(fail,2)
        with self.assertRaises(ArithmeticError): q.slope(w,prior,.01)
        self.assertEqual(q.used,1)
        with self.assertRaises(RuntimeError): q.slope(w,prior,.01)
        self.assertEqual(q.used,1)

    def test_cubic_bias_variance(self):
        rng=stream(10,3,0); N=30000; b=2.; omega=1e-4; sigma=.01
        d=256; optimum=(omega**2/(4*b*b))**(1/6)
        risks=[]
        for radius in (sigma*np.sqrt(d),sigma,optimum):
            w=np.zeros((1,1)); z=Factors(np.ones((1,1)),np.ones((1,1)))
            def loss(x): return float(x[0,0]+b*x[0,0]**3+rng.normal(0,omega))
            q=QueryBudget(loss,2*N)
            errors=np.array([q.slope(w,z,radius)-1 for _ in range(N)])
            theory=b*b*radius**4+omega**2/(2*radius**2)
            x=errors**2; self.assertLess(abs(x.mean()-theory),6*x.std(ddof=1)/np.sqrt(N)+1e-12)
            self.assertEqual(q.used,2*N); risks.append((radius,theory,x.mean()))
        print('cubic (radius, exact MSE, sampled MSE):',risks)
        self.assertLess(risks[2][2],min(risks[0][2],risks[1][2]))

if __name__=='__main__': unittest.main(verbosity=2)
