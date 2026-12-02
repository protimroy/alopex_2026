# One-Shot Gradient Seeding in Binary Correlative Optimization: Dimensional and Spectral Limits

*Research post-mortem · December 2026 · Editorial draft, not publicly released*

## Abstract

Can scalar correlative feedback extend the useful lifetime of a single exact gradient? We study a fixed-radius binary keep/flip rule inspired by ALOPEX, seeded once with the sign of an exact gradient and subsequently driven only by objective differences. The rule has collinear conditional drift and a fixed persistence–exploration energy budget. On quadratic objectives, its stochastic exploration incurs an exact curvature penalty relative to a deterministic conditional-mean step. We evaluate 117 combinations of dimension and curvature using ten paired evaluation seeds and ten mechanisms (11,700 trajectories). Seven configurations pass a multi-control screening gate, all on low-rank misaligned curvature at dimensions 128 or 1,024. None passes at dimension 12,730. Retrospective exact-ray comparisons show that all seven outperform optimal binary-direction reuse, but none passes the stronger continuous-gradient-ray criterion. Endpoint decomposition shows that these apparent improvements primarily arise from beneficial off-plane displacements, not in-plane reconstruction of the continuous gradient. The gains fail to offset the initial sign-quantization disadvantage. We terminate this weight-space optimization direction while retaining the bounded mechanistic evidence.

## 1. Motivation and scope

ALOPEX originated in adaptive visual receptive-field measurement (Harth and Tzanakou, 1974). Its motivation is particularly natural when only a scalar measurement is available. The question in this study is narrower: after a neural optimizer has already acquired a gradient, is a global scalar feedback rule a useful way of extending that information without further backward passes?

We isolate a specific binary global keep/flip mechanism. It is not a claim about every historical ALOPEX variant, every black-box algorithm, or the general possibility of learning from scalar feedback. SPSA and MeZO provide relevant alternatives in settings where gradient acquisition is expensive or unavailable; neither is directly benchmarked in S00.

## 2. The mechanism

Let L be the loss, w the parameter vector, and d its dimension. Obtain one exact gradient g_0 and set

$$D_0=-\operatorname{sign}(g_0),\qquad w_1=w_0+\epsilon D_0.$$

After observing the objective difference from the preceding step, use

$$p_t=\sigma(-\Delta L_t/T),\qquad D_{t+1,i}=D_{t,i}\xi_{t,i},$$

where the flips are conditionally independent and each \(\xi_{t,i}\) equals +1 with probability \(p_t\), and -1 otherwise. The next displacement is \(\epsilon D_{t+1}\). Temperature is fixed within a trajectory and calibrated by the first-order drop, not the realized loss difference:

$$T=\frac{\epsilon\|g_0\|_1}{\operatorname{logit}(p_0^{\rm nominal})}.$$

This remains positive even when the initial step overshoots. At finite curvature, the nominal and actual keep probabilities differ.

## 3. Exact structural results

### 3.1 Conditional-mean collinearity

Let \(m_t=2p_t-1\). Conditional on the available history \(\mathcal F_t\),

$$\mathbb E[D_{t+1}\mid\mathcal F_t]=m_tD_t,$$
$$\operatorname{Cov}(D_{t+1}\mid\mathcal F_t)=(1-m_t^2)I.$$

Thus the next conditional mean can preserve or reverse the previous direction but cannot explicitly steer orthogonally to it. A realized stochastic trajectory need not be collinear. Its subsequent feedback can select for useful stochastic directions, and its state can implicitly retain history. What is absent is a separate coordinate-wise confidence accumulator.

### 3.2 Persistence–exploration conservation

Writing \(D_{t+1}=m_t D_t+\eta_t\), the conditional expected squared norms are \(dm_t^2\) and \(d(1-m_t^2)\). Hence

$$m_t^2+(1-m_t^2)=1.$$

The total squared step norm is always \(\epsilon^2d\). When \(p_t=1/2\), coherent drift vanishes but random exploration remains full-radius. The mechanism does not independently cool exploration or shrink the update magnitude.

### 3.3 The curvature tax

For a quadratic objective with Hessian H and pre-update gradient g, the expected loss change is exactly

$$
\mathbb E[\Delta L\mid\mathcal F_t]=
\epsilon m_tg^\top D_t+
\frac{\epsilon^2m_t^2}{2}D_t^\top HD_t+
\frac{\epsilon^2(1-m_t^2)}{2}\operatorname{tr}(H).
$$

The deterministic displacement \(\epsilon m_tD_t\) has the same conditional mean. The stochastic rule's excess expected loss relative to this displacement is

$$\frac{\epsilon^2(1-m_t^2)}2\operatorname{tr}(H).$$

For positive-semidefinite H the penalty is nonnegative; on a general smooth objective the analogous expression is a local second-order approximation. This is a one-step penalty, not a bound excluding longer-horizon exploratory benefits.

### 3.4 A deterministic feedback trap

Replacing stochastic flips with the deterministic conditional-mean rule is a useful control, but its raw-feedback temperature must be tuned independently. On a downhill linear ramp with directional slope \(-c\), the normalized positive step length follows

$$x_{t+1}=\tanh(\lambda x_t),\qquad \lambda=\epsilon c/(2T).$$

For \(0<\lambda<1\), steps decay exponentially to zero; at \(\lambda=1\), \(x_t\sim\sqrt{3/(2t)}\); for \(\lambda>1\) a positive initial step approaches a positive fixed point. The normalized-feedback variant divides the objective change by the previous step magnitude and removes the raw-step-length feedback loop in the ideal ramp regime. The exact zero-step state remains absorbing in the implemented deterministic rule.

## 4. A scaling diagnostic, not an impossibility theorem

An isotropic unit probe has RMS cosine alignment \(1/\sqrt d\) with a fixed nonzero gradient. This is not a universal bound on zeroth-order estimators.

For a descent-aligned binary vector D in positive curvature, the optimal coherent ray step is

$$\epsilon_{\rm exploit}^*=\frac{|g^\top D|}{D^\top HD}.$$

Using a fixed orthogonal projector relative to the current direction, compare typical random orthogonal linear variation with the full expected stochastic curvature tax. Their crossover scale is

$$\epsilon_{\rm discover}=\frac{2\|g_\perp\|}{\sqrt{1-m^2}\operatorname{tr}(H)}.$$

With \(c=|\cos(D,g)|\), \(\chi=\|g_\perp\|/\|g\|\), and \(\rho_H=D^\top HD/\operatorname{tr}(H)\), the ratio is

$$\frac{\epsilon_{\rm exploit}^*}{\epsilon_{\rm discover}}=\frac{c\sqrt{1-m^2}}{2\chi\rho_H}\sqrt d.$$

This diagnostic compares two scales, not two optimal algorithms. Rare useful perturbations, structured exploration, changing curvature and feedback selection are not excluded. In the experiment the orthogonal component is evaluated relative to the initial seed plane and the crossover is used for offline step-size grid design. It is not adaptive oracle information supplied to the optimizer.

## 5. Experimental design

S00 uses noiseless positive-definite quadratics with a unit-norm initial gradient and matrix-free Hessian operators. Dimensions: 128, 1,024, 12,730. Q0 is isotropic; Q1 has bulk anisotropy; Q2 and Q3 have dense low-rank outliers with aligned (30°, 45°) or misaligned (75°, 85°) leading axes. Outlier ranks are 1, 4 and 16; ratios of additive outlier curvature to bulk curvature are 10, 100 and 1,000.

For rank one, \(H=I+\kappa uu^\top\), with \(u=\cos\theta\,D_0/\sqrt d+\sin\theta\,v_\perp\), where \(v_\perp\) is orthogonal to the seed plane. Higher-rank cases add dense orthogonal axes outside the span of the seed plane and first outlier. This construction avoids an aligned rank-one degeneracy, and means the extra axes do not change the exact seed-plane geometry.

There are five tuning seeds, ten evaluation seeds and ten separate donor seeds. The ten arms are cold ALOPEX (A), seeded binary ALOPEX (B), identical parameter initialization with cold state (C), independently yoked keep probabilities (D), frozen direction (F1), hard stop and hard reversal (F2), deterministic raw-feedback controls with matched and independently tuned temperatures, and a step-normalized deterministic control (G-norm). Controls share B's selected seed step length. This is a shared-initialization mechanism test, not a fully independently optimized algorithm competition.

The horizon is 64 updates after the seed step, i.e. 65 updates from the initial point. B records 66 objective evaluations including both initial and seed evaluations, and one gradient acquisition. Diagnostics are excluded from the optimizer budget. Q0 is a negative control for seed-plane escape.

The original screen requires a paired percentile bootstrap lower bound exceeding 1% of initial objective for B versus every control, positive lower bounds for the endpoint orthogonal contribution and its advantage over D. Intervals are unadjusted and descriptive; the 117 scenarios share evaluation seed identifiers and are not independent replications. No confirmatory seeds were used after screening.

## 6. What survives screening?

Seven of 117 scenarios pass. All are Q3, with nominal initial keep probability 0.999 (the upper tested boundary).

| Dimension | Q0 | Q1 | Q2 | Q3 |
|---:|---:|---:|---:|---:|
| 128 | 0/1 | 0/2 | 0/18 | 4/18 |
| 1,024 | 0/1 | 0/2 | 0/18 | 3/18 |
| 12,730 | 0/1 | 0/2 | 0/18 | 0/18 |

Across all geometries 110/117 have positive mean advantage over yoked feedback and 74/117 have a positive descriptive bootstrap lower bound. Positive mean net orthogonal contribution occurs in 28/117 cases. These findings are evidence of a candidate mechanism under screening, not independent confirmation of useful optimization or proof that feedback transfers to another objective.

## 7. The decisive benchmark: reuse the gradient without quantizing it

Let f_0=L(w_0) and \(v=-g_0\). For a positive-definite quadratic,

$$L(w_0+av)=f_0+a\,g_0^\top v+\frac12a^2v^\top Hv.$$

With f_0 and g_0 already known, evaluate one nonzero probe a. Its value determines

$$v^\top Hv=\frac{2[L(w_0+av)-f_0-a\,g_0^\top v]}{a^2}.$$

Then take \(a^*=-g_0^\top v/(v^\top Hv)\). In exact arithmetic the ray minimizer follows from one extra objective probe; a separate endpoint evaluation verifies its loss. Numerical cancellation requires a suitable probe scale. This benchmark is not an inaccessible Hessian oracle in the deterministic quadratic setting. It can be implemented with the information already acquired and one extra probe. A general nonlinear line search does not have a universal one-to-three-evaluation guarantee.

The retrospective analysis computes the exact ray minima from known quadratic geometry. It is not a timed run of the probe implementation; the evaluation-count comparison is analytical.

All entries below are percentage points of initial objective; positive values favor B.

| d | r | kappa | theta | B vs binary ray | B vs raw ray | B vs seed-plane optimum |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | 1 | 100 | 75° | +5.79 | -5.18 | -31.45 |
| 128 | 1 | 1000 | 85° | +7.53 | -2.04 | -28.31 |
| 128 | 4 | 100 | 75° | +8.26 | -2.71 | -28.98 |
| 128 | 4 | 1000 | 85° | +4.46 | -5.12 | -31.38 |
| 1024 | 1 | 100 | 75° | +1.90 | -9.15 | -35.65 |
| 1024 | 1 | 1000 | 85° | +4.15 | -5.50 | -31.98 |
| 1024 | 4 | 1000 | 85° | +3.55 | -6.10 | -32.59 |

All seven selected cases lose on mean to the continuous-gradient ray; five have entirely negative descriptive intervals, and two intervals include zero. None satisfies the 1% lower-bound threshold against the raw ray.

Importantly, outside this selected set eight of 117 scenarios have positive raw-ray mean advantage, three have positive unadjusted lower bounds, and one clears the 1% lower-bound threshold (Q2, dimension 128, rank 1, ratio 1,000, angle 45°). That case fails the original multi-control gate, including cold ALOPEX and initialization-only comparisons. No scenario passes both gates; none has positive mean seed-plane escape. This is not evidence of uniform inferiority at every geometry.

Selection for a favorable original screen can inflate apparent gains; it does not guarantee the direction of bias for a different raw-ray metric. Negative performance in the selected set supports the resource-allocation decision, while positive claims remain exploratory.

At d=12,730 the three recurrent Q3 spectral configurations show raw-ray gaps of -12.39, -9.28 and -9.53 percentage points respectively. Their binary-ray margins are -1.14, +0.55 and +0.29 points.

## 8. Where did the binary-ray advantage come from?

Let Q be an orthonormal basis for the span of g_0 and D_0, and define \(w_H^\parallel=w_0+QQ^\top(w_H-w_0)\). The advantage over the optimal binary ray telescopes exactly:

$$
\frac{L_D^*-L(w_H)}{L(w_0)}
=\frac{L_D^*-L(w_H^\parallel)}{L(w_0)}
+\frac{L(w_H^\parallel)-L(w_H)}{L(w_0)}.
$$

The first term compares the realized projected endpoint to the binary-ray optimum; it does not by itself prove that a specific quantization residual was recovered. The second measures the conditional contribution of the realized out-of-plane displacement, including cross-curvature interactions. Neither term is an independent causal effect.

| d | r | kappa | theta | In-plane | Out-of-plane |
|---:|---:|---:|---:|---:|---:|
| 128 | 1 | 100 | 75° | +0.43 | +5.37 |
| 128 | 1 | 1000 | 85° | -0.48 | +8.01 |
| 128 | 4 | 100 | 75° | +2.00 | +6.27 |
| 128 | 4 | 1000 | 85° | -0.34 | +4.80 |
| 1024 | 1 | 100 | 75° | +0.07 | +1.83 |
| 1024 | 1 | 1000 | 85° | -0.15 | +4.30 |
| 1024 | 4 | 1000 | 85° | +0.13 | +3.42 |

Off-plane contribution accounts for 76–108% of the mean binary-ray improvement (above 100% when in-plane contribution is negative). The result contradicts a purely in-plane recovery story. Binary perturbation and adaptive feedback can yield useful off-plane endpoint displacements in screening; however, the initial binary-ray disadvantage relative to the continuous ray is about 9.58–11.06 percentage points here, and the final gains do not close it.

The gap between the raw ray and the exact seed-plane optimum is 26.26–26.50 points across these candidates. This near invariance partly reflects the controlled construction: within each dimension and leading tilt/outlier pair, extra outlier axes are orthogonal to the seed plane. It is not independent evidence of a universal spectral law.

## 9. What the study establishes and what it does not

| Claim | Evidence |
|---|---|
| Conditional-mean collinearity and fixed-radius energy coupling | Exact for the specified binary rule |
| Curvature tax | Exact on quadratics; nonnegative for PSD curvature |
| Dimensionality–curvature squeeze | Scaling diagnostic, not impossibility theorem |
| Improvement over binary ray and beneficial off-plane displacement in seven candidates | Observed in screening; unconfirmed post-selection |
| Advantage over the continuous-gradient ray and all controls | No passing case in the completed screen |
| Compute competitiveness on neural networks | Not tested; no claim |

The full experiment did not compare against SPSA, MeZO or AdamW at matched compute. It does not establish that all correlative algorithms fail. Exact loss feedback on deterministic quadratics is a clean test of this mechanism, not a strict performance upper bound for every stochastic nonlinear objective. Only endpoint metrics were decomposed here; they do not identify causal mediation by a particular flip sequence.

## 10. Decision

Stop one-shot binary gradient seeding as a high-dimensional neural weight-space optimizer development direction. Cancel the independent confirmation, MNIST and minibatch CRN stages. Preserve both the positive screening observations and the stronger negative benchmark rather than continuing a sequence of cosmetic modifications.

A low-dimensional nonstationary controller with unavailable gradients poses a different problem. OC-R00 remains subject to its own predeclared gates and competing controllers. Physically constrained scalar-feedback substrates may also be relevant, but that is an untested hypothesis. Decoupling step size, directional memory and exploration would constitute a different mechanism and must be assessed against existing black-box methods rather than inherit claims from this experiment.

## Reproducibility and references

The internal archive contains the protocol, source, raw compressed trajectory, tuning and summary tables, source hashes, paired exact-ray audit and the paired endpoint decomposition. The audit reports 748,800 records and 11,700 unique trajectories with matching source hash. The original execution has not been independently replicated. The repository is currently private; a public reproducibility bundle must be deliberately selected and released before describing the data as publicly accessible.

- Harth, E., and Tzanakou, E. (1974). [Alopex: a stochastic method for determining visual receptive fields](https://pubmed.ncbi.nlm.nih.gov/4446379/). Vision Research 14, 1475–1482.
- Spall, J. C. (1992). [Multivariate stochastic approximation using a simultaneous perturbation gradient approximation](https://doi.org/10.1109/9.119632). IEEE Transactions on Automatic Control 37, 332–341.
- Malladi, S., et al. (2023). [Fine-Tuning Language Models with Just Forward Passes](https://arxiv.org/abs/2305.17333). NeurIPS.

Editorial release checklist: render equations and tables with the current Goku/Pro-Log pipeline; include accessible charts for pass counts, raw-ray comparisons, and endpoint decomposition; verify public evidence links; no novelty claim without separate literature review.