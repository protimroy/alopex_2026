# Reproduction, without overwriting the freeze

Use a Python environment with PyTorch/CUDA, torchvision and Triton. The repository's working interpreter is `current_experimentation/.venv/bin/python`; use that as `python` below, or activate that environment first. `environment.json` records available package versions, while each archived GPU record carries its own identity. No cross-platform install lock is claimed. CUDA drivers and available memory must support the workload. Data and large model checkpoints are intentionally excluded from the archive.

Run from the extracted release root (`publications/backprop_free_v1` in this repository). Work directories in the examples are new siblings. Each recipe rejects an existing destination and stops on its first failed command. It prints and logs the exact child commands. Use a new work directory for each attempt; a failure never changes this release's evidence.

## 1. Verify and run both CPU audits

```bash
python reproduce.py verify
python reproduce.py run cpu --workdir ../runs/cpu-01
```

These checks include HFD JVP/local reconstruction/actuator anchors and the repaired FS-2T estimator, basis, sign, update ordering, accounting and reverse-mode guard. Diagnostic oracle code may use reverse mode; genuine HFD/FS-2T training does not. CPU correctness is not GPU correctness or real-data quality.

## 2. Set the data directory

`--data` takes the parent of `cifar-10-batches-py`, normally the original repository's `current_experimentation/data`. Supply an absolute path. The working copy links that data directory and never downloads automatically. If needed, download CIFAR-10 once using torchvision's `datasets.CIFAR10(root=..., train=True, download=True)` and the corresponding test dataset before running the recipes. Use the same dataset checksum-verified by torchvision; do not substitute synthetic data.

## 3. Reproduce canonical HFD quality

```bash
python reproduce.py run hfd-quality --workdir ../runs/hfd-quality-01 --data /path/to/cifar-data
```

Runs the frozen W512/H7 reference and matched AdamW for 50 epochs each at seeds1523/1524/1525, then regenerates the report. This is full training, not a smoke test. The recipe removes only **working-copy** `final_*.json` outputs so the historical driver's cache cannot count archived runs as a fresh reproduction. It keeps the frozen candidate and calibration decision unchanged; it does not tune or reselect on the official test set.

New output: `../runs/hfd-quality-01/hfd_final_results/hfd_final_results.json`. Compare final-epoch accuracy, paired gaps, sample standard deviations (ddof1), and the unchanged ≤5 pp/≤2 pp thresholds. Small floating-point/platform differences can change stochastic trajectories; a valid reproduction reports differences rather than forcing equality.

## 4. Reproduce the FP32 depth result (optional, expensive)

```bash
python reproduce.py run hfd-depth32 --workdir ../runs/hfd-depth32-01 --data /path/to/cifar-data
```

Runs fresh depth32 check, numerical audit, preflight and all three training pairs. Copied depth32 run/audit/preflight records are removed before execution. Depth64 is not selected and its quality gate is not relaxed. This produces the trained `hfd_jp_fp32_depth_results/depth32_hfd_1523_final.pt` needed for a later trained-state systems audit. A new checkpoint need not match the historical checkpoint byte-for-byte; the new audit records its actual hash.

## 5. Re-audit and benchmark the latest GPU snapshot

```bash
python reproduce.py run hfd-systems --workdir ../runs/hfd-systems-01 --data /path/to/cifar-data --checkpoint /path/to/depth32_hfd_1523_final.pt
```

Runs check → audit → benchmark → profile. The checkpoint must be trusted local PyTorch data. Benchmarks compare HFD and the fastest of the included optimized AdamW paths on the same GPU and batches. Report medians, absolute ms difference, ratio, repeat variability, configuration and dtype. These are resident-step timings, excluding the normal data-loading pipeline, not end-to-end training times or fixed-compute quality.

The inherited audit chain is tied to the recorded RTX3080 and frozen source identities. Another GPU/software identity can be rejected by provenance gates. This wrapper deliberately does not rewrite those identities or bypass a failing audit; porting the systems snapshot needs a separately audited release. A fresh last-stage audit validates current local kernels against its reference; it does not rerun every historical parent experiment.

## 6. Run the repaired modern pair's calibration pilot

```bash
python reproduce.py run fs2t-matched --workdir ../runs/fs2t-pilot-01 --data /path/to/cifar-data --steps 390 --seeds 1519 1520
```

Runs FS-2T CPU and CUDA audits, then HFD/FS-2T/AdamW on W512/H7/B128 with the same model, initial parameter hashes, all augmented minibatch hashes and train/validation split. Uses 45k/5k held-out training examples; the official test set is excluded. HFD uses the latest systems backend, not canonical full-minibatch BF16 reference. Native gains/actuators differ and are untuned for this comparison. It is an **equal-step calibration pilot**, not equal-compute validation or an isolated comparison of measurement mechanisms.

FS-2T performs 65 full model calls per step here; expect it to be much slower than HFD. The CLI refuses the reserved holdout seeds1523–1525 for this calibration recipe. Outputs: `fs2t_release_results/matched_*.json`, per-run `backprop_free_pair_results/`, and `reproduction_logs/`. Do not claim a repaired FS-2T competitive result before these runs exist. Selecting a new variant from them would require a new freeze and an untouched holdout protocol.

## Inspect before execution

Append `--dry-run` to a recipe to verify the release, prerequisites and print commands without copying files or launching experiments. Notebooks default to non-training execution; enable their explicit flags only in a working copy. `05` embeds the reference core; `01` and `06` require companion files and should be opened from this full archive.

The manifest verifies the original release, not a used working directory: experiments intentionally create and change outputs in working copies. Keep the release ZIP and its SHA256 sidecar to identify exactly what you ran. No checkpoints, datasets, machine credentials or environment secrets are included.
