# BIA-MECH-26 — close cheap activation-manifold maintenance
**Decision: PROMOTE reuse64_200 within the bounded MECH25 learner.** All preregistered MECH24 maintenance gates pass at both depths. Close maintenance optimization for this configuration; no additional refresh sweep. Keep full512_100 as historical reference. This is a cost/quality trade-off, not a quality improvement or a claim of general neural-training competitiveness.

## Protocol and design
48 runs (6 paired seeds 260000–260005, 4/8 hidden layers, rank50, 400 steps, batch64, seed-specific stratified Digits 80/20 splits). 240 curve rows, 6912 layer diagnostics. MECH25 compact feedback gamma=.50 fixed; basis algorithm, initial 512 examples, transport, current-credit Bia-inspired sampler, scalar Bia normalization, head SGD and schedules unchanged. Only calibration source (512 separate examples versus ordinary batch64) and refresh cadence (100/200) change. Primary reuse64_200, secondary reuse64_100 if primary fails, full512_200 cadence control. Original MECH24 gates retained in advance. Sequential one-thread CPU, randomized within depth/seed arm order, no exact gradient in learner; exact diagnostics excluded from timing. Initial streaming invocation unavailable, reran bounded synchronous seed blocks; all 48 exported.

## Results (mean across six seeds)
| Depth | Arm | Final CE | Accuracy % | Weight credit capture % | Projected credit cosine % | Extra calibration examples | Maintenance ms | Total s |
|---|---|---:|---:|---:|---:|---:|---:|---:|
|4|full512_100|.141071|96.2037|87.8821|95.6879|2048|13.316|.325978|
|4|reuse64_100|.141585|96.2500|87.3989|95.0239|512|12.120|.318847|
|4|full512_200|.144309|96.0648|85.3425|93.7071|1024|7.595|.316711|
|4|reuse64_200|.144900|96.1574|84.9459|93.4073|512|8.520|.313491|
|8|full512_100|.178465|95.6019|82.1503|91.3344|2048|27.755|.643097|
|8|reuse64_100|.182146|95.3704|81.9111|90.5822|512|23.514|.601983|
|8|full512_200|.186148|95.5093|80.1701|88.7152|1024|15.494|.599232|
|8|reuse64_200|.183325|95.3241|79.8527|88.3036|512|10.433|.612067|

## Primary gate (reuse64_200 vs full512_100)
4/8 layers: mean paired CE delta +.003829/+ .004861 (descriptive 95% percentile bootstrap [.002299,.005608]/[.001014,.009207]); 6/6 and 6/6 within +.02; mean capture loss 2.936/2.298 pp (<=3pp, narrow pass at depth4); extra calibration examples reduction 75% both; aggregate mean maintenance reduction 36.02%/62.41% (>=30% both). Median maintenance reduction 62.35%/58.95%; 5/6 and 6/6 individual timing wins. Mean whole-loop savings 3.83%/4.83%, exploratory, not formal runtime evidence. Projected weight cosine drops 2.28/3.03pp on own training trajectories; not causal fixed-state decomposition. Secondary reuse64_100 has better coverage but fails aggregate maintenance gate (8.98%/15.28% savings). Cadence control full512_200: capture losses 2.540/1.980pp and mean maintenance savings 42.96%/44.18%; CE differences +.003238/+.007684. Control shows cadence materially contributes; reuse removes separate refresh forwards but cannot guarantee less measured time than every alternative on this tiny CPU workload (depth4 full512_200 mean maintenance faster than reuse64_200). No post-hoc switch to another arm.

## Working configuration and scope
Initialize credit-aware U on 512 examples. At step200 reuse already-computed minibatch64; preactivation PCA in non-final hidden layers and direct-logit credit covariance in final hidden; transport G/C across refresh; compact gamma=.50; per-example credit, local outer product and Bia-inspired actuator unchanged. For the tested 400-step schedule one post-initial refresh. No extrapolation to longer or more nonstationary training, larger models, nonlinear manifolds, or different datasets. Covariance/eigendecomposition, regression and feedback solves remain. Basis maintenance was only about 4% of baseline whole-loop time; further maintenance tuning not priority. Separate next work: profile existing compact feedback computation without modifying promoted settings. Same Digits dataset reused, six seeds, fresh splits not independent external validation, timings noisy, no formal noninferiority or overall superiority vs BP. Existing actuator remains current-credit Bia-inspired, not paper-faithful historical Bia.

Artifacts: bia_mech26.py, bia_mech26_protocol.md, bia_mech26_results.csv, bia_mech26_curves.csv, bia_mech26_layers.csv, bia_mech26_run.log. Report/protocol and reproducibility code/data where synced; raw layer data retained locally.