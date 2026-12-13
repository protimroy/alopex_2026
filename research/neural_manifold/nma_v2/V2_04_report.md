# V2-04 — Factorized FFN correlative feedback
Decision: FAIL learned regression promotion; retain identity+exact attention as diagnostic baseline, not a new correlative algorithm. V1 frozen; no automatic MLP port. 21 completed runs, three fresh seeds 452030–452032, 600 updates, 16,640 parameters, exact terminal and exact local block parameter VJPs. Identity and regression arms use exact attention VJP; regression replaces only interblock FFN derivative. Rank16 compresses residual correction only; full identity preserved. Oracle context16 projects exact context credit. Separate validation/test generators, 2048 each. All within-seed init hashes match. P0 SHA256 eda4b298357e99f98512ed3f3da03061c738f06ef5a03eff55f0f35430e7bc74.

| Arm | Mean test acc | Median first95 step | Median training CPU s |
|---|---:|---:|---:|
| Exact |100%|200|2.736|
| Oracle context16 |100%|300|2.751|
| Passive query exact terminal |52.604%|not reached|2.587|
| Identity |100%|300|3.269|
| Full ridge |100%|300|2.677|
| Compact ridge16 |100%|300|2.662|
| Shuffled compact |100%|300|2.762|

All non-passive arms solve every seed (test CE reported 0); identity, full, compact, shuffle first95 steps 300/200/300. No step gain versus identity, fails >=20% gate. Median paired CPU ratios full/identity .708, compact/identity .655, compact/full .937 (fails <=.90 gate). Fixed order identity first each process, startup/warmup confound; no runtime advantage claim. Exact first95 steps 300/200/200. No statistical equivalence claim. Shuffling does not establish all correlation is irrelevant, but no incremental endpoint or checkpoint benefit in tested setting. Comparison against passive query simultaneously changes token support and feature rule. No entirely gradient-free candidate, novelty claim, actuation change, or MLP rerun. Close tested FFN regression mechanism, do not tune; future investigation requires distinct hypothesis, task where identity feedback fails and meaningful access constraint.

Data integrity: 21 unique endpoint records recovered from run.log; 102/126 detailed curve rows survived file exports; missing curves for seed452031 passive_query and oracle_context16, seed452032 ridge16 and shuffle16. No imputation. verified_results.csv authoritative endpoint export, available_curves.csv partial. Reproduce python run04.py SEED from clean directory. Timing excludes evaluation, single-thread CPU, fixed order, not independently warmed; no GPU or matched-quality speed claim. GitHub decision report only; local bundle contains source, protocol, log and exports.