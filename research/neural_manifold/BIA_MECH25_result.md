# BIA-MECH-25 — Compact feedback fidelity through depth
**Decision: PROMOTE compact fixed gamma .50 over .04 within the current hybrid rank50 learner.** Expanded observation (rect125) fails its incremental quality gate. Full observation is a cost/quality diagnostic only. No changes to preactivation update manifold, Bia sampler, head SGD, or manifold refresh policy. No extra dedicated probes or calibration forwards. This is confirmation on fresh initialization/data-split seeds within the same Digits dataset, not external validation.

## Design
48 runs (six paired seeds 250000–250005, depth4/8, 400 steps, rank50, batch64); 6912 layer/checkpoint records. MECH24 full512 hybrid retained. Compact .04 and .50 use identical U for observation and credit. Rect125 observes V=[U, top residual postactivation PCA directions], with m=1.25k; full observation V=I. Fit compact next preactivation target using a=hV, b=z_next U_next with intercept, same EMA ridge moments, and transport G/C across basis changes. Return q_l=((v F^T V^T) elementwise phi') U. Extra observation does not expand credit messages or update coordinates. Oracles exact adjacent affine maps with same observation/update geometry, diagnostic only. See frozen protocol. CPU times exclude exact diagnostic calculations; no accelerator or FLOP-matched claim.

## Results (means across six seeds)
| Depth | Arm | CE | Accuracy | Weight credit cosine | Activation cosine | CPU seconds | G+C bytes |
|---:|---|---:|---:|---:|---:|---:|---:|
|4|compact04|.171713|95.3704%|.906747|.90822|.316945|25464|
|4|compact50|.151751|95.8796%|.956479|.95690|.324947|25464|
|4|rect125|.148554|95.7870%|.965512|.96548|.350366|35896|
|4|rectfull|.154152|95.8333%|.966065|.96669|.418891|77176|
|8|compact04|.224666|93.8426%|.832691|.82636|.604599|59784|
|8|compact50|.184285|94.8611%|.909999|.91112|.620002|59784|
|8|rect125|.196499|94.5370%|.905934|.90996|.679243|83784|
|8|rectfull|.204300|93.8889%|.904775|.90760|.787730|178056|

Compact50 vs .04 paired mean CE difference depth4 -.019962 (6/6 wins; descriptive bootstrap 95% interval [-.032072,-.009435]); depth8 -.040381 (5/6 wins; [-.062260,-.016323]). Depth8 projected weight cosine gain .077308. Total runtime ratios 1.0253/1.0255; same G+C bytes. All predefined compact promotion gates pass. Fixed gamma .5 reduces mean age (stationary normalized EMA idealization) from 24 to 1 update. Existing Bia scalar normalization EMA unchanged. Improvement is faster feedback tracking, not a novel forget gate or restored historical Bia.

Rect125 vs compact50: depth4 -.003197 CE, 6/6 wins; depth8 +.012214 CE, 1/6 wins (bootstrap [.001643,.022431]); G+C 1.40x and runtime 1.08/1.10x; extra basis stored 33280/74240 bytes respectively (including duplicated U columns in implementation). Depth8 teacher-forced activation cosine .93780 compact50, .94780 rect125, .95479 rectfull, but recursively propagated .91112/.90996/.90760. Exact same-state rectangular oracle .97858 vs exact compact .97669 on rect125 trajectory, and .98128 vs .97698 on full observation trajectory. Thus omitted local input geometry can be improved modestly but does not automatically improve recursive credit or learning. Separate training trajectories do not prove an additive causal error decomposition. Full-observation identity is treated as implicit in reported basis byte proxy although implementation materializes it; G+C counts are actual arrays, not total memory.

Depth8 learned projected weight NMSE .43404 -> .28658 with compact50; compact oracle activation alignment .97596 on compact50 trajectory. Remaining gap persists; do not add adaptive forgetting or another observation-rank sweep. Next priority after promoting fixed .50 is to quantify and reduce feedback computation overhead (existing solve cost) without losing fidelity. No claim of overall superiority vs BP, no fully forward-only claim, and current-credit Bia-inspired actuator is not paper-faithful historical ALOPEX-B.

## Reproducibility and caveats
`bia_mech25.py`, `bia_mech25_protocol.md`, `bia_mech25_results.csv`, `bia_mech25_curves.csv`, `bia_mech25_layers.csv`. Small CPU models, one dataset used repeatedly, six paired seeds, per-seed stratified test splits. Reference exact gradients excluded from learner. Timings are exploratory and exclude diagnostic oracles, not a formal systems benchmark. No new task or unapproved optimizer changes.