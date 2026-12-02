"""Float64 reference rank-factor probes and orthogonal frames."""
import numpy as np


def rotation(k, rng):
    if k < 1:
        raise ValueError('positive frame dimension required')
    if k & (k-1) == 0:
        h = np.ones((1, 1))
        while len(h) < k:
            h = np.block([[h, h], [h, -h]])
        return rng.choice([-1., 1.], k)[:, None]*h[:, rng.permutation(k)]/np.sqrt(k)
    q, r = np.linalg.qr(rng.normal(size=(k, k)))
    return q*np.where(np.diag(r) < 0, -1., 1.)


def allocation(m, n, k, budget, guided):
    if not (1 <= k <= min(m, n) and 1 <= budget and 0 <= guided <= budget):
        raise ValueError('invalid allocation')
    if guided == 0:
        return 0, budget
    if k*k == m*n:
        return budget, 0
    if guided == budget:
        raise ValueError('nonempty complement requires exploration')
    return guided, budget-guided


def frame(u, v, count, rng):
    """Tile independent complete frames plus an independent partial frame."""
    k = u.shape[1]
    if count < 0 or k != v.shape[1] or k < 1:
        raise ValueError('invalid frame')
    while count:
        a, b = u@rotation(k, rng), v@rotation(k, rng)
        q = min(count, k*k)
        for ij in rng.permutation(k*k)[:q]:
            i, j = divmod(int(ij), k)
            yield np.sqrt(k)*a[:, i], np.sqrt(k)*b[:, j]
        count -= q


def frame_variance(k, count):
    """Relative noiseless MSE of the count-weighted tiled estimator."""
    if count < 1:
        raise ValueError('positive count required')
    r = count % (k*k)
    return r*(k*k-r)/count**2
