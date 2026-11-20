# Backprop-free optimization: frozen publication artifact v1

This release freezes **HFD-JP v1.0**, its latest audited **GPU systems snapshot**, and **ALOPEX v43-FS-2T repair r1**. “Frozen” means a versioned, hash-checked implementation and evidence set. It does not turn missing experiments into results.

| Entry point | Role | Evidence and permitted claim |
|---|---|---|
| [05_hfd_jp_v1_reference.ipynb](current_experimentation/backprop_free_pair/05_hfd_jp_v1_reference.ipynb) | Canonical HFD algorithm; standalone core | CIFAR-10 W512, 7 hidden stages: 57.79 ± 0.50% vs AdamW 60.93 ± 0.34%; minimum ≤5 pp passed, strong ≤2 pp not passed |
| [01_hfd_latest.ipynb](current_experimentation/backprop_free_pair/01_hfd_latest.ipynb) | GPU snapshot: sampled JVPs, fused kernels, CUDA graphs, cache-ordered GEMM | W512, 32 hidden stages, B128: 5.553 ms vs fastest matched AdamW 2.213 ms; 2.509×, +3.339 ms on RTX 3080. Short numerical audits passed; no new full training of this final kernel chain |
| [06_probe_fs2t_repaired.ipynb](current_experimentation/backprop_free_pair/06_probe_fs2t_repaired.ipynb) | Canonical modern probe reference | Common-rank, synchronous measurement, aligned refresh repairs; CPU estimator/implementation audit passed. GPU audit and matched CIFAR quality remain unmeasured |

The conceptual pair is HFD-JP ↔ FS-2T. There is **no completed matched empirical comparison of this pair** in this release. Historical v48 MLP, original v43 FS-2T, and v70 CNN notebooks remain for lineage; the original v43 notebook has a known refresh bug and is not the runnable repaired reference. The v70 CNN result is negative (42.264% vs 58.056% AdamW validation accuracy), not successful architecture transfer.

Open [00_publication_guide.ipynb](current_experimentation/backprop_free_pair/00_publication_guide.ipynb) for the notebook overview. Start with [REPRODUCE.md](REPRODUCE.md) for executable commands, [ALGORITHMS.md](ALGORITHMS.md) for the equations and intuition, and [DECISIONS.md](DECISIONS.md) for the evidence behind the choices. [demo/index.html](demo/index.html) is a standalone, offline educational interactive. [demo/spec.json](demo/spec.json) defines the intended teaching controls and limitations. [evidence.json](evidence.json) links claims to their source artifacts.

See [VALIDATION.md](VALIDATION.md) for the packaging checks and their limits.

## Freeze policy

`publication_manifest.json` hashes all included sources, notebooks, evidence, and documentation. `python reproduce.py verify` checks them without importing Torch. Experiments run in newly created working copies; the release is read-only by convention. Changes require a new release/version and new audits, rather than replacing evidence here. Package hashes are integrity checks, not an external signature or proof of authorship.

Archived numerical results have not been rerun during packaging. Local account paths in a few public audit records were redacted, with dependent audit hash references relinked; [provenance_redactions.json](provenance_redactions.json) records this transformation. Original source hashes and numerical values are unchanged. The original repository files remain untouched.

## Claim boundaries

HFD is forward-mode derivative learning, not gradient-free or an opaque-black-box optimizer. The winning predictor is biased and has no residual correction guarantee. Its reference uses all 128 examples for measurements; the systems snapshot measures 16 examples while updating from all 128. The systems timing cannot be attached to the reference accuracy as if they were one run.

FS-2T uses antithetic perturbations at independently addressable linear sites and requires a loss per example in this implementation. It does not demonstrate optimization of arbitrary remote APIs or aggregate-only verifier rewards. Its reference makes `1 + 2 K N_sites` full model calls per step, including the head. Neither branch has validated Transformer/SLM/LLM transfer in this artifact.

At depth 32, historical FP32 HFD-JP trained stably but missed the ≤5 pp quality gate (5.163 pp gap); depth 64 remained gated. Stability and competitiveness are separate claims. Fixed-compute quality, larger output spaces, and scaling of the optimized runtime ratio remain unmeasured.
