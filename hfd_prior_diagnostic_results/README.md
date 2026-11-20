# Calibration prior diagnosis — oracle controls, not a new HFD algorithm

Run manually on the local GPU:

```bash
python current_experimentation/hfd_prior_diagnostic.py check
python current_experimentation/hfd_prior_diagnostic.py prepare
python current_experimentation/hfd_prior_diagnostic.py analyze
```

`prepare` trains the audited batched HFD backend on the existing 45k calibration
training split for 20 epochs, seeds1519/1520, preserving the rank16/sample16 setup.
It saves model, persistent priors, moments and step count at epochs0/5/20.
The genuine HFD step retains the forward-only runtime guard. Oracle code is
never called by the training path. Completed compatible seed trajectories are
reused; interrupted trajectories restart. These diagnostic checkpoints do not
support mid-run resume of the lookahead queue.

`analyze` temporarily uses reverse-mode Jacobian targets, isolated in
`hfd_prior_oracle.py`. It investigates hidden stages0/7/15/23/31. For each seed
and fixed epoch it fits controls on 1024 randomly selected clean calibration
training examples, then scores 512 separate clean calibration-validation examples.
Both subsets are shuffled before selection to avoid the split's class-grouped
ordering. Class counts and subset-position hashes are recorded. The official
test set and final-validation seeds1523–1525 are not used.

Four predictors are compared against exact hidden credit:

1. The persistent prior from forward-only training.
2. A fresh mean of normalized oracle Jacobians on the fit subset, matching the
   original prior's measurement target.
3. A shared matrix fitted directly for hidden-credit fidelity using ridge
   regression on scale * lossgrad.
4. A conditional ridge fit using a constant plus three fixed tanh projections
   of the layer-normalized hidden activation. It contains the shared feature
   model as a special case. The same relative ridge0.001 applies to both fits;
   the small linear systems are solved in FP64.

Only the first predictor is genuine HFD. The other fits consume oracle labels;
they are diagnostic controls and cannot be reported as forward-only algorithms.
The conditional result does not prove that its predictor can be learned efficiently
from sparse JVPs. Conversely, failure of three fixed features does not rule out
activation conditioning more broadly.

For each held-out batch128, the report records hidden-credit and reconstructed
parameter-gradient cosine/error/norm ratio, plus optimizer-update fidelity using
identical saved HFD moments and a fixed diagnostic LR0.001. That LR remains
nonzero at epoch20 deliberately; it is not the completed schedule's next LR.
It records first-order loss change and an actual temporary one-layer update's
smoothed loss change. Every trial starts from and restores the same parameters.
These are off-policy one-layer interventions, not full-network training curves
for the oracle variants or AdamW's own optimizer trajectory.

Interpretation:

- Fresh mean vs persistent: tracking/measurement error and possible augmented
  versus clean-data distribution mismatch; not proof of temporal staleness alone.
- Shared credit fit vs fresh mean: mismatch between Jacobian averaging and the
  hidden-credit fitting objective.
- Conditional vs shared credit fit on held-out examples: evidence about this
  small conditional feature family's expressivity.

No variant is selected automatically from these diagnostics. No accuracy
criterion is relaxed. Original optimized sources and final-test results remain
unchanged. This experiment diagnoses the remaining quality gap, not GPU speed.

CPU checks passed: oracle local reconstruction agrees with reverse-mode parameter
gradients; a synthetic conditional fit generalizes to separate examples; trial
updates restore model parameters. CUDA diagnostics remain unrun here.

Send `prior_diagnosis.json` from this folder. Individual stage/seed results and
calibration curves are retained alongside it for review.
