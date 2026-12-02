"""TC-R00-U: CPU reference checks, not candidate optimization."""
import unittest
import numpy as np

N = 16000
M, P, K = 5, 7, 2
D = (M + 2) * (P + 2)


def probes(rng, n, q, m, p):
    return rng.normal(size=(n,q,m,1))*rng.normal(size=(n,q,1,p))


def project(z):
    p = np.zeros_like(z)
    p[..., :K, :K] = z[..., :K, :K]
    return p


def dot(x,z):
    return np.sum(x*z, axis=(-2,-1))


def norm2(x):
    return dot(x,x)


def frame(rng, n, q):
    # Independent signed Hadamard rotations; k=2 in this reference.
    h = np.array([[1.,1.],[1.,-1.]])/np.sqrt(2)
    a = rng.choice([-1.,1.],size=(n,K,1))*h
    b = rng.choice([-1.,1.],size=(n,K,1))*h
    f = np.einsum('nip,njq->npqij',a,b).reshape(n,K*K,K,K)
    ix = np.argsort(rng.random((n,K*K)),axis=1)[:,:q]
    z = np.zeros((n,q,M,P))
    z[:,:,:K,:K] = K*f[np.arange(n)[:,None],ix]
    return z


def estimate(g,z,noise=0):
    return np.mean((dot(g[:,None],z)+noise)[...,None,None]*z,axis=1)


def complement_risk(g):
    return ((D-K*(K+2)-1)*(norm2(g[:,:K,K:])+norm2(g[:,K:,:K]))
            +(D-K*K-1)*norm2(g[:,K:,K:]))


class TestEstimators(unittest.TestCase):
    def check_mean(self, x, target):
        # MC uncertainty, independent repetitions, six-SE tolerance.
        self.assertLessEqual(abs(x.mean()-target),6*x.std(ddof=1)/np.sqrt(len(x))+1e-10)

    def test_frame_and_scv_dcp(self):
        rng = np.random.default_rng(821)
        g = np.broadcast_to(rng.normal(size=(M,P)),(N,M,P))
        pg = project(g); qg = g-pg; eg = norm2(pg)[0]; qe = 6
        for family,q in [('gaussian',2),('frame',2),('frame',4)]:
            with self.subTest(family=family,q=q):
                if family=='gaussian':
                    zg=np.zeros((N,q,M,P)); zg[:,:,:K,:K]=probes(rng,N,q,K,K)
                    v=((K+2)**2-1)/q
                else:
                    zg=frame(rng,N,q); v=K*K/q-1
                if family=='frame':
                    gram=np.einsum('nqij,nrij->nqr',zg,zg)
                    np.testing.assert_allclose(gram,np.broadcast_to(K*K*np.eye(q),gram.shape),atol=1e-12)
                ze=probes(rng,N,qe,M,P); zq=ze-project(ze)
                for nu in [0.,.3]:
                    h=estimate(g,zg,rng.normal(0,nu,(N,q)))
                    T=v*eg+nu**2*K*K/q
                    alpha=eg/(eg+T)
                    noise=rng.normal(0,nu,(N,qe))
                    scv=h+np.mean((dot(g[:,None]-alpha*h[:,None],ze)+noise)[...,None,None]*zq,axis=1)
                    dcp=h+estimate(g,zq,noise)
                    base=T+(complement_risk(g)[0]+nu**2*(M*P-K*K))/qe
                    leak=(D-(K+2)**2)*((1-alpha)**2*eg+alpha**2*T)/qe
                    self.check_mean(norm2(h-pg),T)
                    self.check_mean(norm2(scv-g),base+leak)
                    self.check_mean(norm2(dcp-g),base)
                    if family=='frame' and q==K*K and nu==0:
                        np.testing.assert_allclose(h,pg,atol=1e-12)
                        np.testing.assert_allclose(scv,dcp,atol=1e-12)
                    for est in [scv,dcp]:
                        for i,j in [(0,0),(0,K),(K,0),(K,K)]:
                            self.check_mean((est-g)[:,i,j],0.)

    def test_hcv_minibatch_noise(self):
        rng=np.random.default_rng(822); q=8; tau=.4; nu=.2
        mean=rng.normal(size=(M,P)); prior=mean.copy()
        g=mean+rng.normal(0,tau,(N,M,P)); z=probes(rng,N,q,M,P)
        h=prior+estimate(g-prior,z,rng.normal(0,nu,(N,q)))
        batch_noise=M*P*tau**2
        target=batch_noise+(D-1)*batch_noise/q+nu**2*M*P/q
        self.check_mean(norm2(h-mean),target)
        self.check_mean(norm2(h-g),target-batch_noise)

    def test_curvature_identity(self):
        rng=np.random.default_rng(823); q=8; d=M*P; eta=.01
        g=rng.normal(size=(M,P)); h=estimate(np.broadcast_to(g,(N,M,P)),probes(rng,N,q,M,P))
        # SPD Hessian with a rotated spike; exact quadratic at origin.
        u=rng.normal(size=d); u/=np.linalg.norm(u)
        H=np.eye(d)+20*np.outer(u,u)
        x=h.reshape(N,d); gv=g.ravel(); e=x-gv
        risk=np.einsum('ni,ij,nj->n',e,H,e)
        loss=-eta*(x@gv)+.5*eta**2*np.einsum('ni,ij,nj->n',x,H,x)
        prediction=-eta*norm2(g)+.5*eta**2*(gv@H@gv+risk)
        self.check_mean(loss-prediction,0.)

if __name__=='__main__':
    unittest.main(verbosity=2)
