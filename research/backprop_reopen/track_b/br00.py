"""B-R00: CPU-only mathematical gate, not a performance benchmark.

Run: python research/backprop_reopen/track_b/br00.py
No dependencies, no archive changes, no training-data access.
B-R01 is blocked pending review of this gate. All thresholds below are
synthetic identity/regression checks, not performance promotion thresholds.
"""
import math
import random
import unittest
from dataclasses import dataclass

def dot(a, b):
    return math.fsum(x*y for x, y in zip(a, b))

def norm(a):
    return math.sqrt(dot(a, a))

def loss(x, h):
    return 0.5 * math.fsum(k*v*v for k, v in zip(h, x))

def grad(x, h):
    return [k*v for k, v in zip(h, x)]

def step(x, d, phi):
    return [v-math.exp(phi)*w for v, w in zip(x, d)]

def polyak(mu, L):
    root = math.sqrt(L) + math.sqrt(mu)
    return 4/root**2, ((math.sqrt(L)-math.sqrt(mu))/root)**2

@dataclass
class Controller:
    variant: str
    gamma: float = 0.99
    alpha: float = 0.001
    floor: float = 1e-30
    noise_floor: float = 0.0  # fixed ex ante; not an oracle estimate
    phi_min: float = -20.0
    phi_max: float = 5.0
    mean: float = 0.0
    second: float = 0.0

    def __post_init__(self):
        if self.variant not in {"B0", "B1", "B2"}:
            raise ValueError("unknown controller")
        if not 0 <= self.gamma < 1 or self.alpha < 0 or self.floor <= 0:
            raise ValueError("invalid controller configuration")
        if self.noise_floor < 0 or self.phi_min > self.phi_max:
            raise ValueError("invalid floor or bounds")

    def observe(self, phi, old_g, displacement, fresh_g):
        # old_g, displacement and noise_floor are known before fresh_g.
        # This method returns the log LR for the NEXT optimizer step.
        c = dot(fresh_g, displacement)
        if self.variant == "B0":
            self.mean = self.gamma*self.mean + (1-self.gamma)*c
            self.second = self.gamma*self.second + (1-self.gamma)*c*c
            signal = self.mean / max(math.sqrt(self.second), self.floor)
        else:
            scale = norm(old_g)
            if self.variant == "B2":
                scale = max(scale, self.noise_floor)
            normalized = c / (scale*norm(displacement)+self.floor)
            self.mean = self.gamma*self.mean + (1-self.gamma)*normalized
            signal = self.mean
        delta = -self.alpha*math.tanh(signal)
        return min(self.phi_max, max(self.phi_min, phi+delta)), signal

class BR00(unittest.TestCase):
    def test_polyak_conventions(self):
        eta, beta = polyak(1., 1000.)
        rho = (math.sqrt(1000)-1)/(math.sqrt(1000)+1)
        self.assertAlmostEqual(beta, rho*rho)
        self.assertAlmostEqual(eta/(1-beta), 1/math.sqrt(1000))
        for h in (1., 1000.):
            discriminant = (1+beta-eta*h)**2-4*beta
            self.assertAlmostEqual(discriminant, 0., places=12)
        g, v = 3., -2.
        m = (1-beta)*v
        self.assertAlmostEqual(eta*(beta*v+g),
                               eta/(1-beta)*(beta*m+(1-beta)*g))

    def test_one_step_hypergradient(self):
        x, h = [1.2, -0.4], [1., 40.]
        g = grad(x, h)
        # Fixed directions emulate SGD, non-EMA HB, and AdamW with decay.
        dirs = [g, [g[0]+.9*.3, g[1]-.9*.5],
                [g[0]/3+.01*x[0], g[1]/9+.01*x[1]]]
        phi, eps = math.log(.02), 1e-5
        for d in dirs:
            y = step(x, d, phi)
            s = [b-a for a,b in zip(x,y)]
            numeric = (loss(step(x,d,phi+eps),h)-
                       loss(step(x,d,phi-eps),h))/(2*eps)
            self.assertAlmostEqual(numeric, dot(grad(y,h),s), places=8)

    def test_decay_lag(self):
        # Controlled geometric signal, not a closed-loop trajectory.
        rho = (math.sqrt(1000)-1)/(math.sqrt(1000)+1)
        for gamma in (.90,.99):
            raw = Controller("B0", gamma=gamma)
            pre = Controller("B1", gamma=gamma)
            for t in range(500):
                x = rho**t
                _, a = raw.observe(0., [x], [-x], [rho*x])
                _, b = pre.observe(0., [x], [-x], [rho*x])
            self.assertLess(abs(a), .1)
            # Exact finite-horizon EMA includes startup and denominator floor.
            expected = -rho*(1-gamma)*math.fsum(
                gamma**(499-i)/(1+pre.floor/rho**(2*i))
                for i in range(500))
            self.assertAlmostEqual(b, expected, places=12)
            self.assertGreater(abs(b), .9)

    def test_predictable_normalization_scaling(self):
        signals = []
        for scale in (1e-5, 1., 1e5):
            c = Controller("B1", gamma=0.)
            _, sig = c.observe(0., [scale], [-.1*scale], [.9*scale])
            signals.append(sig)
        for sig in signals:
            self.assertAlmostEqual(sig, -.9, places=10)

    def test_noise_amplification_and_floor(self):
        rng = random.Random(20261201)
        errors = [rng.gauss(0., .01) for _ in range(4096)]
        for variant, bound in (("B1", 100.), ("B2", .01)):
            c = Controller(variant, gamma=0., noise_floor=1.)
            signals = [c.observe(0., [1e-4], [-1e-4], [e])[1]
                       for e in errors]
            rms = math.sqrt(math.fsum(x*x for x in signals)/len(signals))
            self.assertLess(abs(rms/bound-1), .08)
            self.assertLess(abs(math.fsum(signals)/len(signals)), .08*bound)

    def test_meta_step_bound_and_direction(self):
        for variant in ("B0","B1","B2"):
            c = Controller(variant, gamma=0., alpha=.001)
            phi, _ = c.observe(0., [1.], [-1.], [1.])
            self.assertGreater(phi, 0.)
            self.assertLessEqual(phi, .001)
            phi, _ = c.observe(0., [1.], [-1.], [-1.])
            self.assertLess(phi, 0.)
            self.assertGreaterEqual(phi, -.001)
            self.assertEqual(c.observe(c.phi_max,[1.],[-1.],[1.])[0], c.phi_max)
            self.assertEqual(c.observe(c.phi_min,[1.],[-1.],[-1.])[0], c.phi_min)

    def test_zero_displacement(self):
        for variant in ("B0","B1","B2"):
            c = Controller(variant)
            self.assertEqual(c.observe(0., [0.], [0.], [1.]), (0.,0.))

if __name__ == "__main__":
    unittest.main(verbosity=2)
