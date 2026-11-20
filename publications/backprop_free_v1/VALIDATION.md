# Release validation record

Packaging validation on 2026-09-08 used Python3.10 with Torch2.12.0+cu130 on CPU. The recorded RTX3080 experiments are archived evidence; they were not rerun while preparing this release.

- Canonical HFD CPU audits passed: exact-actuator and full-forward trajectory anchors, JVP channels, prior decoding order, guarded estimators and reporting fixtures.
- FS-2T CPU audits passed: eight steps spanning two refreshes, common head rank10, unchanged parameters during every site measurement, 136 expected forward calls in the tiny fixture, projected evidence, updated-C-squared scale, hook cleanup and reverse-mode rejection. FP64 full-basis probe credit relative error was 2.3730661e-9; Procrustes alignment error was 1.4901161e-7.
- The public, redacted audit records passed the existing latest-HFD provenance checks, including its inherited source and parent-audit chain. Source-hashed algorithm implementations were not changed.
- The publication guide and three primary notebook default executions passed with training flags disabled. Python sources and all notebook code cells compiled. These checks do not execute the known-bug historical FS-2T smoke run.
- Fresh-working-copy tests confirmed canonical quality and FP32 depth recipes remove copied completed-run caches, keep the freeze intact, link existing data, and reject an existing destination. Child GPU commands were replaced by assertions for these staging tests; no GPU training was performed.
- `node demo/check.js` passed analytic scalar-probe, filter recurrence, prior-order, state/count and measured-final-epoch fixtures. Browser JavaScript syntax passed. No browser rendering or accessibility audit was performed.
- Final archive membership and SHA256 integrity are checked separately at packaging completion. All included text was scanned for the local account path; public evidence uses `<REPO>` where necessary.

No FS-2T GPU quality result, latest-kernel full-training result, Transformer transfer, or fixed-compute superiority is asserted. Run the explicit recipes in REPRODUCE.md to obtain new local evidence.
