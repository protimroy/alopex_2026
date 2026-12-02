"""TC-R00-U mathematical fixtures; no candidate policies or calibration."""
import unittest
import numpy as np

N = 24000


def haar(rng, n, d):
    q, r = np.linalg.qr(rng.normal(size=(n, d, d)))
    return q * np.where(np.diagonal(r, axis1=-2, axis2=-1) < 0, -1., 1.)[:, None, :]


def dot(a, b):
    return np.sum(a*b, axis=(-2, -1))


def outer(a, b):
    return a[..., :, None]*b[..., None, :]


def project(z, u, v):
    return u @ (u.T @ z @ v) @ v.T


def query(rng, w, g, z, step, obs=0.):
    # Exact quadratic with identity Hessian, gradient g at w.
    def loss(x):
        dx = x-w
        return dot(g, dx)+.5*dot(dx, dx)
    return (loss(w+step*z)-loss(w-step*z)+rng.normal(0, obs, z.shape[:-2])-rng.normal(0, obs, z.shape[:-2]))/(2*step)


class TestEdgeCases(unittest.TestCase):
    def mc(self, x, target):
        x = np.asarray(x)
        np.testing.assert_array_less(np.abs(x.mean(axis=0)-target), 6*x.std(axis=0, ddof=1)/np.sqrt(len(x))+1e-10)

    def test_rotated_three_blocks(self):
        rng=np.random.default_rng(9001); m,n,k=5,7,2
        a=haar(rng,1,m)[0]; b=haar(rng,1,n)[0]; u,v=a[:,:k],b[:,:k]
        z=outer(rng.normal(size=(N,m)),rng.normal(size=(N,n)))
        q=z-project(z,u,v)
        np.testing.assert_allclose(project(q,u,v),0.,atol=1e-12)
        for i,j in [(0,k),(k,0),(k,k)]:
            g=outer(a[:,i],b[:,j]); e=dot(g,q)[:,None,None]*q-g
            c=(m+2)*(n+2)-(k*k if i==k and j==k else k*(k+2))-1
            self.mc(dot(e,e),c); self.mc(e,0.)

    def test_haar_non_power_two(self):
        rng=np.random.default_rng(9002); k=12; n=12000
        a,b=haar(rng,n,k),haar(rng,n,k)
        np.testing.assert_allclose(a.transpose(0,2,1)@a,np.broadcast_to(np.eye(k),(n,k,k)),atol=1e-12)
        self.mc(a[:,0,0],0.); self.mc(a[:,0,0]**2,1/k)
        z=outer(a[:,:,0],b[:,:,0]).reshape(n,k*k)*k
        self.mc(z,0.); self.mc(z[:,0,None]*z,np.eye(k*k)[0])

    def test_finite_difference_noise_and_scaling(self):
        rng=np.random.default_rng(9003); m,n,k=5,7,2; ds=k*k; d=m*n; sigma=.01; obs=.004
        u,v=np.eye(m)[:,:k],np.eye(n)[:,:k]
        w=rng.normal(size=(m,n)); g=rng.normal(size=(m,n)); pg=project(g,u,v)
        f=np.array([outer(u[:,i],v[:,j]) for i in range(k) for j in range(k)])
        z=outer(rng.normal(size=(N,m)),rng.normal(size=(N,n))); q=z-project(z,u,v)
        sg=sigma*np.sqrt(d); sq=sigma*np.sqrt(d/(d-ds)); te=obs**2/(2*sigma**2)
        self.mc(dot(sigma*z,sigma*z),sigma**2*d); self.mc(dot(sq*q,sq*q),sigma**2*d)
        np.testing.assert_allclose(query(rng,w,g,q,sq),dot(g,q),atol=1e-10)
        for step in [sg,sigma]:
            gf=np.broadcast_to(f,(N,ds,m,n)); s=query(rng,w,g,gf,step,obs)
            h=np.sum(s[...,None,None]*gf,axis=1); T=ds*obs**2/(2*step**2)
            self.mc(dot(h-pg,h-pg),T)
            leak=dot(h-pg,z)[:,None,None]*q
            self.mc(dot(leak,leak),((m+2)*(n+2)-(k+2)**2)*T)
            alpha=dot(pg,pg)/(dot(pg,pg)+T)
            self.assertTrue(0<alpha<1)
        self.mc((query(rng,w,g,z,sigma,obs)-dot(g,z))**2,te)
        self.mc((query(rng,w,g,q,sq,obs)-dot(g,q))**2,obs**2/(2*sq**2))

    def test_shared_batch_temporal_statistics(self):
        rng=np.random.default_rng(9004); n=80000; g=np.array([[1.,0.],[0.,0.]])
        zeta=np.zeros((n,2,2,2)); zeta[:,:,0,0]=rng.normal(0,2,(n,2)); zeta[:,:,1,1]=rng.normal(0,3,(n,2))
        batch=g+zeta; a=batch+rng.normal(0,.7,batch.shape); b=batch+rng.normal(0,.7,batch.shape)
        cross=lambda x,y: x@y.swapaxes(-1,-2)
        self.mc(cross(a[:,0],b[:,0]),np.diag([5.,9.]))
        self.mc(cross(a[:,1],b[:,0]),g@g.T)
        num=(a[:,1,0,0]*b[:,0,0,0]+b[:,1,0,0]*a[:,0,0,0])/2
        den0=a[:,0,0,0]*b[:,0,0,0]; den1=a[:,1,0,0]*b[:,1,0,0]
        self.assertAlmostEqual(num.mean()/np.sqrt(den0.mean()*den1.mean()),.2,delta=.02)
        num_all=(dot(a[:,1],b[:,0])+dot(b[:,1],a[:,0]))/2
        self.assertAlmostEqual(num_all.mean()/np.sqrt(dot(a[:,0],b[:,0]).mean()*dot(a[:,1],b[:,1]).mean()),1/14,delta=.02)

    def test_anisotropic_population_risk(self):
        rng=np.random.default_rng(9005); m=n=3; g=np.zeros((m,n)); g[0,0]=1.
        batch=np.broadcast_to(g,(N,m,n)).copy(); batch[:,1,1]=rng.normal(0,3,N)
        z=outer(rng.normal(size=(N,m)),rng.normal(size=(N,n))); risks=[]
        for idx in [0,1]:
            p=np.eye(m)[:,idx:idx+1]; q=z-project(z,p,p)
            h=project(batch,p,p)+dot(batch,q)[:,None,None]*q
            err=dot(h-g,h-g); target=9+((m+2)*(n+2)-2)*(9 if idx==0 else 1)
            self.mc(err,target); risks.append(err.mean())
        self.assertGreater(risks[0],risks[1])

    def test_allocation_and_curvature_boundaries(self):
        rng=np.random.default_rng(9006); m=3; g=rng.normal(size=(m,m)); eye=np.eye(m)
        z=outer(rng.normal(size=(N,m)),rng.normal(size=(N,m)))
        self.mc(dot(dot(g,z)[:,None,None]*z-g,dot(g,z)[:,None,None]*z-g),((m+2)**2-1)*dot(g,g))
        np.testing.assert_allclose(z-project(z,eye,eye),0.)
        # K_e=0 only valid as unbiased when complement is empty or gradient is captured.
        u=eye[:,:1]; self.assertGreater(dot(g-project(g,u,u),g-project(g,u,u)),0.)
        e=np.array([1.,0.]); self.assertGreater(e@np.diag([2.,1.])@e,0.); self.assertLess(e@np.diag([-2.,1.])@e,0.)

if __name__=='__main__':
    unittest.main(verbosity=2)
