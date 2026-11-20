# HFD / FS-2T experimental review v2

**Verdict:** The verified HFD results support a bounded MLP/CIFAR research report. They do not establish AdamW parity, repaired FS-2T competitiveness, or demonstrated agent/LLM/continual-learning transfer.

Start with [LINEAGE.md](LINEAGE.md) or [00_lineage_guide.ipynb](00_lineage_guide.ipynb) for the corrected early-HFD versus HFD-JP identity. This revision changes historical attribution and teaching guidance, not the verified results or the inner frozen archive.

Read [REVIEW.md](REVIEW.md) for the publication assessment, missing evidence and statistical conclusions. [FUTURE_WORK.md](FUTURE_WORK.md) covers agents, harnesses, neural post-training and continual learning with explicit access assumptions and evaluation contracts.

Included:

- `frozen/backprop_free_v1.zip`: unchanged frozen notebooks, source, formulas, demonstrations and reproduction recipes; extract it before opening the notebooks.
- `frozen/v70_summary.csv`: the historical CNN per-seed data missing from the earlier aggregate-only package.
- [statistics/table.md](statistics/table.md), [per_seed.csv](statistics/per_seed.csv), [statistics.json](statistics/statistics.json) and [paired_gaps.svg](statistics/paired_gaps.svg): recomputed numbers and standalone figure.
- `review_statistics.py`: executable, read-only numerical review of the frozen ZIP plus the CNN supplement. No GPU or network access.
- `workspace_consistency.json`: 224 selected workspace sources/results matched to the freeze, accounting for public path redactions.
- `REVIEW_MANIFEST.json` and `verify_review.py`: integrity verification for this outer review package.

## Verify, extract and reproduce

From this directory:

```bash
python verify_review.py
python -m zipfile -e frozen/backprop_free_v1.zip extracted
python extracted/backprop_free_v1/reproduce.py verify
```

To recompute the statistical review using your existing environment with SciPy and matplotlib:

```bash
python review_statistics.py --out recomputed --plots
```

This review used SciPy1.15.3; plotting additionally uses matplotlib. Omit `--plots` if matplotlib is unavailable. The script asserts numeric consistency and writes new output under `recomputed/`; it does not rerun training or change the inner freeze. The outer verifier checks listed artifact files and permits additional local analysis outputs.

Use the extracted release's `REPRODUCE.md` for actual CPU/GPU experiment recipes. No GPU experiments were launched during this output review. Existing CPU and GPU audit results are verified as archived records, not misrepresented as independent replications.

## Reading the intervals

All main quality comparisons use three paired seeds. Reported95% Student-t intervals are exploratory and conditional on the fixed CIFAR test set and distributional assumptions. The original quality decision is still the predeclared **mean** AdamW-minus-HFD gap≤5 pp. An interval crossing that margin neither changes a recorded pass/fail nor demonstrates equivalence. See REVIEW.md for the exact sign-flip sensitivity check and missing image-level uncertainty.
