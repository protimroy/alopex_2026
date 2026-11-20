# CUDA Graph replay of HFD-JP fused v2

This tests launch overhead on the validated three-accumulator, three-stage,
32×64×32 fused-v2 transport. It does not use the unsuccessful tuned, two-accumulator
or reduced-buffering variants. The transport kernels and estimator are unchanged.

## Captured work

The graph records the primal calculation, forward JVP transport, old-prior credit
decode, prior update, local parameter reconstruction and Adam tensor updates.
It reads fixed-address input, target, direction and optimizer-coefficient buffers.
Warmup occurs on a side stream; parameters, moments and priors are restored
before/after capture. Capture must not consume a real training step.

Fresh directions use the original private generator **outside** capture on
every step, and are copied to fixed buffers. Thus no reliance is placed on
captured `randperm` behavior. The audit verifies exact directions and generator
states against an independent instance of the original sampler.

The host step counter continues to advance normally. Learning rate, bias
corrections and weight-decay factor are uploaded to a four-element GPU buffer
before each replay. The tiny upload is synchronous to avoid reusing a pinned
CPU buffer before its previous transfer finishes. This overhead is included
in timing. Python scalars are not accidentally frozen inside capture.

Tensor-controlled Adam uses the same equations and moments, but expressing the
learning-rate multiplication with a tensor changes the FP32 operation sequence
relative to the reference `addcdiv_`. CPU tests against reference Adam passed
24 updates with changing and zero LR (maximum relative update error <1e-6).
The GPU audit also compares the original optimizer, equivalent eager execution,
and graph replay to separate this numerical adjustment from graph execution.

All model parameters remain `requires_grad=False`. The existing forward-only
runtime guard is used during warmup, capture and replay calls. No oracle or
reverse-mode credit path is introduced. Fixed input shape is required; no
silent graph recapture or batch reduction occurs. Returned logits share a
persistent graph buffer, so clone them if retaining across later steps.

Reference: [PyTorch CUDA Graph semantics](https://docs.pytorch.org/docs/main/notes/cuda.html).

## Run locally

```bash
source current_experimentation/.venv/bin/activate
python current_experimentation/hfd_graph.py check
python current_experimentation/hfd_graph.py audit
python current_experimentation/hfd_graph.py benchmark
python current_experimentation/hfd_graph.py profile
```

Only `check` uses CPU. The other commands require your local CUDA GPU. No GPU
capture, audit, or training was launched during implementation.

The audit verifies:

- Warmup/capture preserve initial parameters, moments, priors and RNG state.
- Directions are fresh and exactly match the original sampler each step.
- Different batches/labels are copied into the graph inputs.
- Changing LR, including zero LR, and Adam bias correction work over replays.
- Priors and moments continue evolving rather than freezing at capture time.
- Graph versus equivalent eager update/logit/prior/moment relative errors <1e-4.
- Update error versus original fused-v2 optimizer <.02 and prior error <.01.
- Initialization, an existing trained checkpoint if present, and batch128 work.

These are replay correctness checks, not 50-epoch accuracy evidence. The audit
is marked incomplete before work starts and only passes after all cases finish.
Capture failure or OOM is recorded explicitly, with no silent eager fallback.

The benchmark uses five methods and five rotated rounds:

- `reference`: original FP32 HFD.
- `previous`: validated fused-v2 HFD with its original actuator.
- `capture_eager`: graph-compatible buffers and tensor actuator, run eagerly.
- `candidate`: the same calculation using CUDA Graph replay.
- `adamw`: matched AdamW.

All full-step timings include directions, input copies and coefficient uploads.
Resident calibration batches are used; loading/evaluation are excluded.
Warmup, compilation and capture costs are reported separately; they are not
included in steady-state throughput. The graph's retained pool can increase
memory, which is measured. Every method starts with matched weights and data.

`profile` compares the two eager controls and graph execution. It also writes
`launch_summary.json`, counting host launch APIs across four steps. CUDA Graphs
reduce host submissions; they do not remove the GPU kernels or reduce HFD's
quadratic-in-depth arithmetic. Profiling itself adds overhead, so use the
unprofiled benchmark for speed claims.

## Optional quality validation

```bash
python current_experimentation/hfd_graph.py train
```

Requires a passing replay audit and speedups over both eager controls. It reuses
the existing three-seed, 50-epoch protocol, fixed batch128, rank16 and original
≤5 pp criterion in a separate directory. Capture is lazy on the first step and
its cost is included in full-run training time. Depth64 remains gated. Existing
source files and all earlier experimental artifacts remain unchanged.

Return `audit.json`, `benchmark.json`, `launch_summary.json`, and
`candidate_profile.txt` from `hfd_graph_results/`, or any `*_failure.json`.
