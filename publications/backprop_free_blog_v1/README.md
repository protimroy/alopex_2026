# Backprop-free optimization — blog release v1

This is the publication entry point and branch-point registry. The frozen algorithm archive is unchanged; the verified narrative report supersedes its older experimental-status statements. A code freeze is not a claim of competitive quality.

## Start here

1. Extract `backprop_free_v1.zip` into a fresh working directory.
2. Follow its `REPRODUCE.md` for dependencies and run `python reproduce.py verify` from the extracted release root.
3. Open the three notebooks below. Preserve the entire extracted source tree: the GPU implementation imports earlier systems modules.
4. Extract `narrative_verified.zip` separately for the latest report, detailed checks, and original narrative results. Its verification script also requires the original experiment workspace/checkpoints; this evidence ZIP alone is not a self-contained verification environment.

## Frozen branch points

| Branch | Notebook within extracted release | Source authority | Status |
|---|---|---|---|
| HFD-JP v1.0 reference | `current_experimentation/backprop_free_pair/05_hfd_jp_v1_reference.ipynb` | `current_experimentation/hfd_final_core.py` | Biased prior-only forward-credit predictor plus AdamW actuator. Canonical W512/H7 minimum quality criterion passed; not AdamW parity. |
| HFD-JP GPU systems snapshot | `current_experimentation/backprop_free_pair/01_hfd_latest.ipynb` | `current_experimentation/hfd_gemmcache.py`, `hfd_gemmcache_core.py`, and their frozen dependencies | Sampled measurements and optimized kernels/graphs. Latest W512/H32 result: 57.86% versus 62.99%, gap 5.127 pp; minimum criterion failed. Resident-step timing 5.203 versus 2.104 ms, 2.473×. |
| ALOPEX v43-FS-2T repair r1 | `current_experimentation/backprop_free_pair/06_probe_fs2t_repaired.ipynb` | `current_experimentation/backprop_free_pair/fs2t_core.py` and `fs2t_audit.py` | Probe-based C/S learning, repaired common-rank/aligned refresh implementation. CPU/CUDA math checks and short real-data pilot; no final matched competitiveness result. S transport under basis refresh remains heuristic. |

The HFD reference and GPU snapshot are separate configurations. Do not combine shallow reference accuracy with optimized deep-model timing into one claimed operating point. The two conceptual branches are derivative-based HFD and probe-based FS-2T; the GPU snapshot is an implementation/configuration branch of HFD.

## Blog authority and reading order

- `VERIFIED_REPORT.md`: latest checked outcomes, statistical limits and timing correction.
- `LINEAGE.md`: algorithm ancestry; historical early HFD is distinct from later HFD-JP. Historical attribution is not executable replication.
- Inside the algorithm archive: `ALGORITHMS.md`, `DECISIONS.md`, and `demo/` provide equations, intuition and teaching material. Apply the latest verified evidence and limits when writing the blog.
- `narrative_verified.zip`: detailed verification JSON, original experiment report/results and prediction files. All six final model checkpoints match historical batched checkpoints exactly; do not count them as new independent seed outcomes.

The original archive's README says GPU full training and FS-2T GPU/pilot results were missing. Those statements describe its earlier packaging date and are superseded by the new report. Its older 2.509× timing is historical; the fresh session measures 2.473×. The benchmark completed, although its 5% improvement target over the preceding HFD kernel did not pass.

## What is not a branch-point algorithm

`02_probe_mlp_latest.ipynb`, `03_probe_latest_cnn_extension.ipynb`, and `04_probe_v43_fs_2t.ipynb` are historical references. In particular, the original v43 FS-2T notebook is not the repaired reference. The newly built forward-CS reconstruction is a sensor-control experiment, not recovered HFD v0.1 and not a validated replacement for either branch. Intermediate GPU kernels remain dependencies/history, not separate promoted algorithms.

## Development policy

Keep this archive immutable. Extract working copies, record the parent archive SHA-256 and branch name, and give algorithm changes new version names. Keep prior-state timing, measurement/update ordering, probe/JVP definitions and reverse-mode guards explicit. Re-audit numerical changes and validate estimator changes using calibration data before final evaluation. Benchmark both methods with comparable systems optimizations; distinguish resident-step timing from end-to-end and fixed-compute quality.

Agents/harnesses, post-training and continual learning are future directions, not demonstrated capabilities. Exact JVP HFD requires derivative access; this result does not validate opaque verifier-only optimization.

`MANIFEST.json` provides file hashes for this outer release. It is an integrity record, not an external execution attestation.
