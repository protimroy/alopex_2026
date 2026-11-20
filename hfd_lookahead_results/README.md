# Captured eight-frame direction lookahead

This is a systems-only candidate on top of direction-fused sample16 HFD.
Rank16, measurement count16, training batch128, model, precision policy,
credit predictor and optimizer are unchanged. Existing source/result hashes
are preserved.

One captured refill produces eight future direction frames using the canonical
per-layer randperm/randint order and existing direction-fill kernel. Each frame
is consumed exactly once. Eight small copy graphs transfer the chosen frame
into the existing training graph's static buffers. Queue payload is 8 MiB at
depth32, width512, rank16; capture pools and metadata use additional memory.

The direction generator runs ahead of consumed steps. Its RNG state equals
the original generator at queue-exhaustion boundaries, not between them.
Queue contents/cursor and producer RNG would all be required for checkpoint
resume; this experimental driver does not implement training/checkpoint resume.
The independent example-sampling RNG still advances once per training step.

Run manually on the local GPU:

```bash
python current_experimentation/hfd_lookahead.py check
python current_experimentation/hfd_lookahead.py audit
python current_experimentation/hfd_lookahead.py benchmark
python current_experimentation/hfd_lookahead.py profile
```

CPU checks verify the canonical sequence across queue boundaries. CUDA audits
must verify capture leaves the model, priors, moments and initial RNG untouched,
then compare exact directions, logits, sample indices and optimizer state for
25 steps (four refills), both at initialization and a trained checkpoint.
Producer RNG equality is required at exhaustion boundaries. Private-generator
capture support is a CUDA-specific gate; failure blocks benchmarking.

The refill graph explicitly registers the custom generator, following PyTorch's
CUDA graph RNG requirements:
https://docs.pytorch.org/docs/main/notes/cuda.html
State snapshots/restoration occur outside capture.

Timing controls are current direction-fused sample16 HFD, lookahead HFD,
fused AdamW and graph-fused AdamW. Four rotated rounds use 128 timed steps each.
Every timed run includes 16 real eight-frame refills. A multiple-of-eight step
count prevents selectively excluding refill work. Warmup/capture is separate;
all steady-state RNG generation, copies, sampling and optimizer work is timed.
There is no background producer or excluded preprocessing phase.

The kernel profile covers 16 real steps including refills. It exports the raw
trace and `kernel_profile.json`; malformed or empty traces are marked invalid,
not repaired or treated as performance evidence. Profile timing is not benchmark
wall time. This profile identifies whether tangent GEMMs or other captured
operations dominate after reducing direction submission overhead.

Send `audit.json`, `benchmark.json`, and `kernel_profile.json` from this folder.
CPU checks and syntax validation passed during implementation; CUDA capture,
exact sequence preservation and speed remain to be tested locally.
