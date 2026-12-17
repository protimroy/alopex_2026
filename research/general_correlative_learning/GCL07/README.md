# GCL-07 executable evidence

See [scientific report](../GCL07_theory.md). The experiment was already executed in the research runtime (16 seeds, 896 estimator rows). The code and original aggregate results are preserved here; original raw CSV SHA-256: 6ef973508b2f6957c40f847a8ed06d9932f12cc789c805491bd6a43e766083f4. The reference CSVs are from that run. Original source SHA-256: c7adb67ab5008f830f7a73d4024c7dfca6427c31eef7f30723c381a29f6d6caf.

The narrowly scoped GitHub workflow reproduces the same seeds and validates against the original 56 summary and four analytic rows before committing generated per-seed CSVs and reproduction metadata. Results are a seeded rerun, not an independent experiment; floating-point differences may change byte hashes. It runs on changes to this script or its workflow only, not on generated results. No manual download or user execution is required.

Optional local reproduction: Python 3.13.5, NumPy 2.3.5, SciPy 1.17.0; run the script then verify.py. The script writes results in its own directory. Do not run new parameter sweeps: the stationary identification branch is closed.
