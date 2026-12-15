"""Rebuild the VRA-12A inputs required by VRA-13A, 16A and 17A from seeds."""
from pathlib import Path
import numpy as np
import reference as r

out = Path(__file__).parent
seeds = np.arange(49010, 49026)
trajectory = r.run(seeds, .02, r.T, record=True)
history = trajectory["history"]
rotated = np.roll(history.reshape(-1, 100, len(seeds)), 50, axis=1).reshape(history.shape)
np.savez(out / "input_states.npz", seeds=seeds, actual_scores=history, rotated_scores=rotated,
         actual_checkpoints=np.stack(list(trajectory["checkpoints"].values())))

def first_passage(arm):
    w, x, _, _, rng = r.init(seeds)
    selected = np.zeros_like(w)
    pending = np.ones(len(seeds), dtype=bool)
    for score in history:
        u = np.stack([g.random(r.D) for g in rng])
        if arm == "bp":
            w -= .15 * r.grad(w)
        elif arm == "actual":
            x *= np.where(u < 1/(1+np.exp(-score[:, None])), 1., -1.)
            w += .02*x
        else:
            g = r.grad(w)
            p = (1 + np.abs(np.tanh(score/2)))/2
            x = np.where(g == 0, np.where(u < .5, 1., -1.),
                         -np.sign(g)*np.where(u < p[:, None], 1., -1.))
            w += .02*x
        hit = pending & (r.model(w)[2].mean(1) <= .1)
        selected[hit] = w[hit]
        pending[hit] = False
        if not pending.any():
            return selected
    raise RuntimeError(f"{arm} failed to reach CE threshold")

np.savez(out / "matched_states.npz", seeds=seeds,
         **{arm+"_matched": first_passage(arm) for arm in ("actual", "stochgrad", "bp")})
