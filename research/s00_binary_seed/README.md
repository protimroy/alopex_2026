# S00 — One-shot binary gradient-seeding audit (v1)

Status: implementation candidate on an isolated research branch; no experimental result or S01 authorization. The December STOP decisions for ALOPEX-U and the archived optimizer programs remain intact.

## Question and scope

Can scalar correlative feedback extend the useful lifetime of one acquired gradient beyond deterministic directional reuse? This study is a mechanism audit, not a new optimizer release. S00-A verifies identities; S00-B screens controlled quadratics. S01 (full-batch MNIST) and S02 (minibatch CRN and compute-matched gradient baselines) are blocked pending review. No warmup, periodic gradients, or new decoupled variants.

## Frozen construction

All seeded arms share x1 = epsilon D0, D0 = -sign(g0), x0 = 0, ||g0||2 = 1. Zero signs are mapped deterministically to -1. Seed plane Q = orth([g0,D0]). The optimum is x* = -H^-1 g0. Objective is 0.5 (x-x*)^T H (x-x*). Float64, diagonal plus dense low-rank operators and Woodbury solve. No dense d-by-d matrices. Rank-one outlier u = cos(theta) D0/sqrt(d) + sin(theta) v_perp, with v_perp orthogonal to Q. Additional outliers are orthonormal, dense and orthogonal to Q and the tilted component. Q2/Q3 share the same underlying gradient, random draws and spectrum per seed; only tilt differs.

| Family | Geometry |
|---|---|
| Q0 | H=I, exact zero constrained optimum, no valid seed-plane escape |
| Q1 | diagonal log-spaced bulk, condition number 10 or 100; permuted independently per objective |
| Q2 | identity bulk plus r=1,4,16 outliers, kout=10,100,1000, theta=30,45 degrees |
| Q3 | matched Q2 spectrum, theta=75,85 degrees |

Full dimensions: 128, 1024, 12730. For r=1, rho=(1+kout cos(theta)^2)/(1+kout/d). Perfect alignment and coordinate-local outliers are deliberately excluded. Log rho, gradient fraction outside the seed plane at the ray minimum, and constrained minimum for every objective. Rank and tilt are not independent of the gradient-plane escape budget; interpret jointly.

## Calibration and controls

Nominal keep probability p0 calibrates T=epsilon ||g0||1/logit(p0), not the realized first loss difference. Actual initial probability differs at finite curvature and remains well-defined through overshoot. Candidate p0 grid: .51,.6,.75,.9,.99,.999. G-norm uses tau=||g0||1/logit(p0), divides loss differences by max(abs(previous signed step),1e-12). Its zero step is absorbing under exact feedback. G-matched and G-tuned use the raw loss difference. Each G arm updates orientation by the sign of the previous signed step before computing the next signed step. F2-stop permanently stops on positive loss difference; F2-reverse reverses direction on positive loss difference. No rollback. F1 follows the original binary seed.

| Arm | State and feedback |
|---|---|
| A | cold random direction, no gradient; first random step from x0, then binary feedback |
| B | seeded binary direction and own exact loss feedback |
| C | same seeded position as B; independent cold direction thereafter |
| D | same seeded position; independent donor B keep-probability sequence at matching h |
| F1 | frozen seed |
| F2-stop / F2-reverse | hard scalar brake / hard reversal |
| G-matched | scalar conditional-mean law, B temperature; not the expectation of B's full trajectory |
| G-tuned | same law, independently tuned temperature |
| G-norm | normalized slope law, independently tuned temperature |

A/C/G-tuned/G-norm choose their own nominal p0 on tuning seeds at B's selected epsilon. A uses a temperature scale estimated on the tuning set, not the evaluation gradient. C receives the seed cost and the seed loss difference but discards the direction. B and D share recipient perturbation random uniforms; donor objective and noise are independent. The donor bank is disjoint from both tuning and evaluation seeds and mapped one-to-one. F1/F2/G-matched retain B's seed length. This is a **shared-seed** comparison, not a claim of dominance over independently step-size-optimized algorithms.

## Tuning and evaluation

Tuning seeds 100–104; evaluation seeds 200–209; donor seeds 300–309. B selects epsilon and p0 by mean final objective fraction on the tuning seeds only. Epsilon grid uses tuning-set medians of the analytical exploitation optimum and the exploratory signal/curvature crossover evaluated at the ray minimum (nominal p=.75). Include factors around both scales and the 2.2x exploitation overshoot. These oracle-derived scales are offline experimental design, never adaptive evaluation-time gradient information. The exact initial gradient is available once in seeded arms; subsequent oracle quantities are diagnostics only.

The full run uses 64 post-seed updates; smoke uses 8 with reduced scenario coverage and B temperature grid. Log every step, with analysis horizons 1,2,4,8,16,32,64. A uses h+1 total updates from x0, matching all seeded arms. Objective evaluation counts include the initial and seed evaluations (h+2), gradient acquisitions are 0 for A and 1 for seeded arms. Diagnostic oracle and projected-loss computations are not optimizer evaluations; actual runtime includes both and must not be used as a matched-training-time claim.

## Metrics and decisions

Primary: normalized objective reduction at final horizon. Mechanistic: C_perp = L(P_parallel x_h)-L(x_h), and R = L_parallel* - L(x_h). Positive C_perp measures conditional net contribution of off-plane displacement; positive R certifies improvement beyond any seed-plane optimizer. Instantaneous/cumulative first-order descent is diagnostic only and not a discovery certificate. Log cumulative full-step curvature, p trajectory, step norm, seed overlap, and realized initial raw keep value. For deterministic controls seed_overlap is the signed normalized step projection, not binary Hamming overlap. For frozen controls p is a hypothetical feedback diagnostic, not an applied keep probability.

Screening rule (provisional): non-Q0 candidate, paired bootstrap 95% lower bound of B minus each control's normalized reduction > 0.01, positive lower bound for B normalized C_perp, positive lower bound for B minus D normalized C_perp. No automatic GO; bootstrap intervals are unadjusted descriptive screens across cases, not multiplicity-controlled confirmation. Require a predeclared neighboring parameter region and fresh confirmatory seeds before accepting S01. R is a strong secondary certificate, not required for screening. If the screen fails, archive or classify inconclusive under tested conditions rather than claim impossibility. Independently step-size-tuned competitors and compute-matched first-order controls are deferred; no engineering-competitiveness claim.

## Commands

From repository root, reuse the existing alopex-u environment; do not install or sync CUDA/Torch.

```bash
cd alopex-u
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
uv run --active --no-sync python ../research/s00_binary_seed/s00.py verify
uv run --active --no-sync python ../research/s00_binary_seed/s00.py smoke --out ../results/s00/smoke-001
# Only after reviewing verification and smoke:
uv run --active --no-sync python ../research/s00_binary_seed/s00.py full --out ../results/s00/full-001
```

Use fresh output directories. S00-A executes first in every mode, and asserts exact finite enumeration moments/curvature, ramp bifurcation, matrix-free optimum and outlier geometry, rank-one rho, Q0 endpoint negative control, temperature through overshoot, state/count invariants, and exact self-yoking as a unit identity only. Actual experiment yoking uses independent donors.

Outputs: trajectory.csv (streamed per scenario), tuning.csv, summary.json, metadata.json (version, source hash, git SHA, seed sets, environment, gate). A complete run requires all four outputs; partial trajectory files are not evidence. Do not commit large raw files without review.

Implementation validation status: source committed; execution pending in the existing environment. No benchmark result is claimed.
