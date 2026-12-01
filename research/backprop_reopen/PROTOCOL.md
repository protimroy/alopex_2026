# Reopened backpropagation research — B-R00 gate and B-R01 draft

Status: B-R00 implementation committed; execution and review required.
This directory is independent of frozen Phoenix v2 and all archival experiments.
Do not modify archival results or authorize new neural-network runs through this gate.

## B-R00 (CPU, float64, standard library)

Run `python research/backprop_reopen/track_b/br00.py`.

For a base optimizer with fixed direction d_t (including decay if it is
scaled by the controlled LR), use phi=log(eta), s_t=-eta_t*d_t and
c_t=dot(g_{t+1},s_t). This is the one-step stop-state hypergradient.
Observe only after the next gradient arrives and apply the result to the
next step; no extra gradient evaluations. No eligibility trace beyond
the correlation EMA in these arms. This is NOT a differentiation through
the optimizer trajectory.

B0: EMA raw correlation / RMS raw correlation, with a numerical denominator
floor (not epsilon injected into the recurrence).
B1: normalize using prior gradient norm times executed displacement norm
before EMA. Both are predictable given the past.
B2: B1 with an ex-ante gradient-norm floor; its value is supplied by the
synthetic test, not inferred from oracle gradients.
All arms use a bounded -alpha*tanh(signal) log-LR update.
Synthetic gate tests: Polyak non-EMA/EMA equivalence, finite-difference
hypergradient for fixed SGD/HB/AdamW-like directions, decay-lag regression
with startup correction, rescaling, noise amplification/floor, sign/bounds,
and zero displacement from reset state. These are mathematical unit tests,
not closed-loop optimization experiments. The AdamW-like direction is a
fixed proxy, not a full AdamW implementation.

## B-R01 draft — not authorized until B-R00 passes

First run 20D diagonal and rotated SPD quadratics (mu=1, L=1000);
expand kappa and dimension only after the primary gate. Use common paired
initial states and exogenous noise draws; evaluate true objective
read-only. Separate noiseless and noisy conditions. Include fixed
SGD, non-EMA Heavy-Ball and AdamW (decay policy explicit), B0/B1/B2 wrappers,
Baydin HD, and applicable implemented/verified Chu/Gao, Mechanic and Prodigy
references. Do not treat methods with different backbones as interchangeable.
Freeze baseline implementations, tuning budgets and dev/confirmation seeds
before running confirmation. Include normalized memoryless HD and B1 without
tanh as ablations to isolate normalization versus saturation/EMA.

Use eta_HB=4/(sqrt(L)+sqrt(mu))^2 and beta_HB=((sqrt(L)-sqrt(mu))/
(sqrt(L)+sqrt(mu)))^2 (equivalently eta_EMA=eta_HB/(1-beta_HB)).
Start at 0.1x, 1x and 10x reference LR; keep these strata separate. A 10x
start can diverge before slow controller recovery: define safety handling
identically across adaptive comparators and log all failures. For AdamW
choose alpha conservatively below 1-beta2, not as a claimed theorem.
Controller bounds must be shared where meaningful; never use oracle
curvature to tune a candidate that claims automatic LR adaptation.
Oracle LR multipliers are benchmark initialization, not deployable tuning.

Proposed endpoints (require review before confirmation): first crossing
of relative true objective 1e-6, right-censored at 10,000 gradient calls;
report failures, gradient/forward calls, elapsed time and restricted mean
calls-to-target, with 20 paired confirmation seeds. At oracle 1x, test
non-inferiority (no more than 10% degradation proposed) rather than demand
superiority; finite-horizon superiority is not ruled out by stationary
asymptotic minimax theory. At off-oracle starts test >=5% improvement versus
strongest applicable tuned adaptive baseline, with paired uncertainty.
No pooling across noise strata or LR strata to hide failure. Report
meta-update activity, LR trajectory, signal variance, clipping fraction,
and target attainment. Include a diagnostic for loss of underdamped HB
acceleration. Exact thresholds, noise scale, tuning protocol, and baseline
implementations must be locked before B-R01 confirmation; this is a draft.

## A1-R00 (separate gate, no implementation here)

Raw passive scalar correlation with executed displacement is signed
loss-gated momentum. Test objective rescaling, LR rescaling and inter-batch
loss difficulty offsets (including artificial additive offsets that do not
change gradients), shuffled-loss controls, loss-ratio and gradient alignment
controls. Use matched step magnitude and tuned momentum. Pure passive
correlation cannot bootstrap from zero displacement, so do not label it
a standalone ALOPEX optimizer without explicit actuation/bootstrap.
Same-batch replay is a paid control, not zero-extra-pass passive feedback.

## A2-R00 (separate gate, no implementation here)

Gaussian one-sided residual r(z)=(L(theta+sigma*z)-L(theta))/sigma-g^T*z.
Under appropriate smoothness/integrability, Stein identities imply
E[z*r(z)]=grad L_smoothed(theta)-g, and
E[(zz^T-I)*r(z)]/sigma=E[H(theta+sigma*z)].
First is a smoothing correction, not necessarily an optimizer acceleration
or flatness benefit. Second is a smoothed Hessian estimator; variance depends
on geometry, norm and estimator. Compare to SAM/smoothing and HVP/line
search, account for every objective/gradient call; use low-dimensional
quadratic gate before proposing any matrix-free structured estimator.

All MNIST counterfactuals use identical checkpoint and a documented
baseline optimizer state (shared-trajectory shadow buffer or replay).
Compare actual baseline direction, norm-matched direction, and nonnegative
bounded 1D line search. Diagnostic oracle never affects candidate updates;
report its cost separately. No MNIST run until its own mechanism gate passes.
