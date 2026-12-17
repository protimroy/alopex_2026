# SCALE-A1/A2 and A3/A4 — cross-fit geometry and online basis transfer
Decision: retain RC1 and unpromoted cap32 candidate; offline passive direct-logit basis passes geometry screen, online cached implementation FAILS learning gate. No general scaling-law claim, no basis promotion, no BP integration or Noise adaptation. Prioritize sustained cap32 benchmark (SCALE-P1) and only targeted credit-transport diagnostic if it changes the decision.

## A1/A2: 6 fresh trajectories; 576 diagnostic rows
Original SCALE-P0 worker, verified frozen RC1 SHA256 a8abb493f217902da3dc6ee8e7607719e7a20db4ef92db72288e0e86e07c8ef1, four tanh hidden layers width 64/128/256 (final half), compensated rank cap32 (min half rank,32), 800 updates, seeds 440200/440201. All six finite, zero solver failures. CIFAR original 45k/5k split; no official test evaluation. Fit 1/4/16/64 nested minibatches of 64 distinct training examples at fixed final weights, evaluate on 64 disjoint validation batches (4096 examples). Exact gradients used only after training. Fit pooled Gram and mean-gradient oracle, pre/postactivation PCA and passive direct-logit regression. Cross-fit means descriptive. Random expectation k/d. Split-half mean-gradient cross-product estimates signed and not clipped; disjoint without-replacement sampling has finite-population dependence (not exactly independent population draws); not a precise SNR estimator.

| Width | L1 k90 at 1/4/16/64 fit batches | L2 k90 at 64 | L3 k90 at 64 | L4 k90 at 64 | L1 held-out k90 using fit eigenvectors |
|---|---|---:|---:|---:|---:|
|64|11.5/23.5/34/40|20.5|9|8|45.5|
|128|13/32/56/72|33|12|9|89|
|256|13.5/38.5/80.5/122.5|52.5|11.5|9|174.5|
Rank continues increasing with diagnostic sample size. Later layers compressible in tested 10-class tanh MLPs; no universal law. Estimated mean-gradient energy fraction ranges 1.58–5.01% across 24 layer-checkpoints; noise vs useful per-example structure not distinguished.

Width256 held-out pooled credit energy (%), 64 fit batches:
| Basis | L1 | L2 | L3 | L4 |
|---|---:|---:|---:|---:|
| Current |26.09|30.99|34.00|71.15|
| Preact PCA |27.93|33.02|36.34|57.16|
| Postact PCA |30.30|34.47|37.09|58.02|
| Passive logit |55.03|74.95|82.81|97.04|
| Pooled oracle |60.74|84.21|92.15|96.90|
Passive wins vs current 24/24 layer-checkpoints across widths. Across widths128/256, 64 vs 1 fit batches passive pooled improvement +25.27/+31.94 pp L1/L2, 4/4 gains >=5pp at both layers; estimated split-half mean capture improves +38.77/+35.82 pp. PASS offline gate. Preact PCA +1.38/+1.39 pp; postact +4.00/+2.78 pp; both FAIL. Width256 passive with 16 batches L1/L2/L3/L4 capture 48.54/68.03/76.23/96.90%; choose 16 for bounded online screen, no claim optimal. The oracle fitted on pooled training gradients is not an upper bound on held-out capture. Offline fits at identical frozen weights, not streaming.

## A3/A4 online screen
Fresh paired seeds 440300–440302 width256, 800 updates, cap32 compensated. Three arms: cap32 reference; cache16 preactivation PCA; cache16 passive direct-logit. Only first three layers change at steps 200/400/600; same final basis, same initial calibration. Reuse original forward results from last 16 batches including refresh step; no additional forward pass. Cache spans changing weights; actual online basis stale, unlike frozen fit. Exact gradients after training only. Nine runs, 36 layer diagnostic rows, zero solver failures, all 3 paired initialization hashes identical. CPU times include caching and refresh, exclude metric/diagnostic. Gate predeclared mean CE improvement >=.01, >=2/3 paired wins and <=20% overhead.
| Arm | Val CE | Acc % | CPU s | Mean capture L1/L2/L3/L4 % |
|---|---:|---:|---:|---|
| Cap32 |1.710682|41.2533|5.699279|25.34/29.85/34.49/73.02|
| Cache PCA |1.708111|41.4267|5.708462|26.06/31.78/36.45/72.66|
| Cache logit |1.714831|40.8067|5.847988|34.47/52.51/55.50/72.66|
Passive +.004149 CE worse, 1/3 wins, +2.61% time: FAIL. PCA -.002571 CE, 3/3 wins but below .01 practical threshold: no promotion. Offline geometry advantage transfers partially to online coverage but not training performance; coverage is measured on different final model states, no causal decomposition. Need distinguish projection energy rho, within-subspace estimated-credit alignment, stochastic actuator orientation and coordinate basis rotations, step magnitude/curvature, moment transport and staleness. No further automatic basis sweep. Sustained cap32 confirmation is not completed. All experiments CPU, short horizon, small seeds, inherited settings, validation only. Full source and results packaged with dependencies, requires original CIFAR archive.