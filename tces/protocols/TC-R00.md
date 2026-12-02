# TC-R00 — Predictive temporal geometry for zeroth-order optimization

Status: REV1 REVIEW DRAFT — approved for mathematical unit tests and control-only calibration; NOT frozen for candidate evaluation. 2026-12-02.
Scope: independent correlative-learning branch; classical ALOPEX STOP decisions remain unchanged. No MNIST, LLM or H100 work until gates pass.

## 1. Claims and separation

H1: causal multi-lag statistics predict next-step gradient subspace capture better than calibrated single-/multi-timescale EMA and non-temporal controls.
H2: better geometry lowers next-step exact-derivative estimator MSE at matched objective-query budget, with estimator family held fixed.
H3: the mechanism improves closed-loop progress per query without material degradation on true nulls.
H4 (secondary): predictable residuals can improve acquisition or prediction. Distinguish which by comparing historical residual estimation.
No novelty claim until prior-art audit and strong controls are complete. No claim of general BBP improvement, unbiased finite-sigma gradients, or memory/throughput superiority.

## 2. Estimators and analytical checks

W,G in R^(m x n), U,V orthonormal k-column bases. P(X)=UU^T X VV^T, Q=I-P. Four orthogonal blocks G_11=P(G), G_10=P_U G(I-P_V), G_01=(I-P_U)G P_V, G_00=(I-P_U)G(I-P_V). Z=ab^T with independent standard Gaussian factors. s_sigma(Z)=[f(W+sigma Z)-f(W-sigma Z)]/(2 sigma). Exact directional derivative s=<G,Z> for local affine/quadratic deterministic objectives. Sigma, eta, sampling and update memory are independent. Each antithetic direction costs two objective evaluations.

Dense Gaussian baseline relative MSE (mn+1)/K. Rank-one baseline ((m+2)(n+2)-1)/K. All analytical MSEs below are for independent probes and exact derivatives conditional on pre-probe history; finite radii and stochastic observation noise require separate treatment.

Naive mixed covariance C=gamma I +(1-gamma)mn/k^2 P has eigenvalues gamma and lambda=gamma+(1-gamma)mn/k^2. Inverse C^-1 X = QX/gamma+PX/lambda. Do not use as a main arm: orthogonal leakage grows as 1/gamma; uncorrected mean has severe implicit preconditioning. Projecting a general dense matrix is not O((m+n)k); factorized rank-one projection is cheaper. Unit-test oracle example m=n=1024,k=16,K=256,gamma=.25: relative MSE naive ~16444.68, isotropic ~4112.01.

### SCV (stratified control variate)

Choose K_g,K_e independent, K_g+K_e=K. Guided Z_g=Uuv^T V^T with independent Gaussian k-vectors. H=(1/K_g)sum s_g Z_g. E H=PG; E||H-PG||^2=v||PG||^2, v=((k+2)^2-1)/K_g. Exploration independent full Z; estimator H + mean[(s_e-alpha <H,Z>)QZ]. Conditional complement mean QG, total unbiased. For alpha fixed from pre-probe history, optimal alpha=1/(1+v) in noiseless exact regime, NOT universal with measurement noise; use alpha fixed or estimated using calibration, not exploration outcomes.

Let D=(m+2)(n+2), c_11=D-(k+2)^2, c_10=c_01=D-k(k+2), c_00=D-k^2. Then exact squared error:
MSE_SCV = v||G_11||^2 + [ c_11((1-alpha)^2+alpha^2 v)||G_11||^2 + sum_(ij !=11)(c_ij-1)||G_ij||^2 ]/K_e.
Proof: Gaussian fourth moments give E[<A,Z>^2 ||QZ||^2]=sum c_ij||A_ij||^2; conditional complement mean QG; guided and complement errors orthogonal. Oracle example K_g=192,K_e=64: alpha=.3728155, MSE_rel=10314.48; even oracle SCV loses to isotropic. K_g>=k^2 is not sufficient. If additive measurement noise is independent, zero-mean with constant slope variances nu_g^2,nu_e^2, define T=v||PG||^2+nu_g^2 k^2/K_g. Replace guided MSE v||PG||^2 by T and the leakage term ((1-alpha)^2+alpha^2 v)||PG||^2 by (1-alpha)^2||PG||^2+alpha^2 T; add nu_e^2(mn-k^2)/K_e to complement MSE. Optimal alpha=||PG||^2/(||PG||^2+T) is then oracle-dependent; use a past-only calibrated shrinkage rule. Heteroskedastic/CRN noise requires empirical or separately derived corrections.

### DCP (direct complement probing)

Use same H; query Z_q=Q(ab^T)=ab^T-(P_Ua)(P_Vb)^T, rank at most 2. Estimator H + mean[s_sigma(Z_q) Z_q]. E[vec(Z_q)vec(Z_q)^T]=Q, hence unbiased in exact regime.
MSE_DCP = v||G_11||^2 + sum_(ij !=11)(c_ij-1)||G_ij||^2/K_e.
DCP removes SCV leakage but increases perturbation rank; not a free systems win. Independent additive slope noise adds guided/complement noise terms as above. Oracle MSE_rel=1.68229 in prior example. At K_g=0 use full isotropic estimator (not Q-only). At K_e=0 guided-only is biased unless G is captured, excluded from unbiased primary arms. At K_g,K_e>0 both estimates remain unbiased regardless of capture. Test rectangular shapes, rank-deficient gradients, orthogonal changes of basis, k=min(m,n) square degenerate case, sigma invariance on quadratics. Match both query budgets and separately realized perturbation Frobenius radius (sigma_g/sigma_e deterministic RMS scaling; divide by actual sigma used). Record finite-sigma distortions separately.

### HCV (historical control variate)

Pre-probe prediction M based only on past observations (EMA and multi-lag ridge, dense diagnostic and matched low-rank versions). Estimator M + mean[(s-<M,Z>)Z], unbiased exact conditional on history. MSE=(D-1)||G-M||^2/K. Measure prediction vs acquisition advantage. Compare SCV/DCP/HCV with same histories and memory constraints; also test uncorrected biased guided update separately, never conflate MSE with preconditioning. Optional P variant H+beta_perp H_perp, beta_perp in [.25,1], control-calibrated, identical base eta grids; report effective scale.

## 3. Memory mechanism and statistical validity

Stage A common externally generated trajectories, identical independent isotropic population measurements for all arms at each checkpoint; split halves A/B. No true gradient or future observation in policy, basis, predictor or allocation. Diagnostic gradient computed by evaluator only after choices logged. Separate seeds for calibration, heldout trajectories, and fresh evaluation probes.

Use sym cross-half products at lag zero and at lags 1,2,4,8. L_tau=1/4*(A_t B_(t-tau)^T + B_t A_(t-tau)^T + transposes), R_tau analogous with transpose on first factor. Aggregate trailing window/EMA. In open-loop with independent unbiased errors, cross moments remove expected additive noise bias, but finite variance may still dominate; do not claim universal BBP threshold or isotropic noise. Rank-one ES errors anisotropic. Do not call uncentered moment covariance without qualification.
For scalar direction D, uncentered cross-half persistence numerator average 0.5*(<A_t,D><B_prev,D>+<B_t,D><A_prev,D>); denominator sqrt(max(cross-energy_t,0)*max(cross-energy_prev,0)+delta). Treat ratio as noisy statistic, not unbiased correlation; can exceed [-1,1]. Do not interpret sign unless cross-energy exceeds control-calibrated uncertainty floor. Clip only for operational prediction, retain raw diagnostic values. Constant direction has persistence +1 at adequate SNR. Negative lag-one can imply predictable sign reversal; it does NOT imply low acquisition utility. Use separate signed prediction vs energy/capture scores.

Primary candidate G: construct low-rank bases from leading eigendirections of weighted symmetric lag operators. Primary G-magnitude (absolute eigenvalues of weighted signed lag operator; sign retained for prediction); G-positive (positive eigenvalues only) secondary. Uniform lag weights primary; no candidate-based selection during control-only calibration. Pair U,V selection with heldout capture metric; left/right marginal bases do not guarantee joint capture. Lag weights nonnegative sum one; preset uniform primary and lag-1 sensitivity; choose common window on control-only calibration grid. Add lag-zero cross-half E0 (critical control), shuffled-lag time-order null, capacity-matched multi-EMA bank, and regularized AR forecast HCV. All arms identical history length and observation budget in Stage A. Dense reference operators allowed only for small mathematical diagnostics; log actual memory/time. Later implicit factor/seed buffer cost includes K, number of lags and window; no O((m+n)k) guarantee until implemented/profiled.
In closed loop, past probe errors influence future W; cross-time independence fails in general even with split halves. Current half may be independent conditional on W/history, but historical error may correlate with G_t. Treat closed-loop products as adaptive statistics, not unbiased moments. Keep an independently acquired exploration/audit stream where feasible (counts against total budget); assess replay on exogenous trajectories and feedback-induced correlation separately.

## 4. Allocation

gamma=K_e/K. Discrete allocation grid gamma in {.125,.25,.5,.75,1}, with K_g,K_e integers and feasible split halves; full isotropic fallback at 1. In Stage A, use past-only cross-half estimates of per-block gradient energies, forecast next block fractions from calibrated persistence/history models; fit shrinkage and reliability thresholds on calibration seeds only. Evaluate predicted DCP/SCV MSE over grid, pick minimum with conservative fallback when forecast confidence inadequate. No oracle gradients for allocation. Same allocation rule for matched geometry arms; compare fixed allocation vs adaptive, separately. Oracle gamma* minimizes exact MSE given fixed S and same discrete feasible grid including isotropic fallback. Regret=MSE(chosen)-min_grid MSE, normalized by isotropic MSE. Isotropic Hessian is NOT temporal null: gradients on common trajectories can remain aligned. Require gamma->1 only statistically on explicitly independent rotationally invariant gradient stream if guided allocation is demonstrably worse in calibration; gate primary on observed MSE/progress degradation, not a universal gamma target. Record capture k^2/(mn) null expectation.

## 5. Experimental structure

R00-U: mathematical and Monte Carlo unit tests (no candidate ranking), exact formulas and noise terms, orthogonal basis invariance, null and oracle, replay/provenance. R00-A0: control-only calibration. R00-A: locked shared-history predictive audit. R00-B: closed loop only after A gate; all evaluations including monitoring, probes, line searches charged. R00-C: finite-sigma/non-smooth diagnostics; not pooled with exact-derivative primary results.

Provisional grids: m,n in {(16,16),(32,32),(32,64),(64,64)}, k in {2,4,8} feasible; K in {32,64,128,256}, history windows {8,16,32}, EMA beta {.5,.8,.9,.97}, lags {1,2,4,8}, T=256 checkpoints, burn-in 32. Calibration 12 seeds; heldout 40 independent trajectory seeds disjoint from calibration; actual IDs, exact generators, seed hashes, grids, primary configuration and costs frozen before unblinding. No Cartesian tournament required: control-only calibration selects a prespecified primary configuration plus sensitivity subset. Use shared random numbers where valid, independent halves, independent eval probes, float64 CPU reference. Statistical unit = trajectory seed; bootstrap paired seed contrasts stratified by environment, not steps/probes. Report estimates, paired 95% CIs, per-environment results and multiplicity-aware secondary comparisons. Equal tuning budget for all arms. Stop on provenance or leakage failure.

Environments: stationary linear gradient sanity; isotropic quadratic with both exogenous and closed-loop trajectories; anisotropic SPD quadratic; hidden low-rank gradient family; slowly rotating subspace; abrupt switch; alternating signed gradient; noisy stochastic smooth objective with SNR grid (empirical transition, not assumed BBP); heterogeneous slow/fast modes (correlation times ~50 and ~2, controlled energy); independent isotropic gradient stream true temporal null. Quantized staircase moved to C; no true-gradient MSE/cosine there, use objective progress and matched perturbation-scale field diagnostics. Time-varying objective benchmark f_t(W)=.5||W-A_t||^2 or SPD analogue; report dynamic regret against same-time optimum, not raw loss difference across changing objectives. Separate static vs dynamic results. Synthetic generators and amplitudes must be committed before freeze.

Stage A metrics: S_t selected with observations <=t, score against G_(t+1): capture ||P G||^2/||G||^2; exact matched-K estimator MSE (primary normalized by full rank-one MSE for same gradient); allocation regret defined above; gradient prediction residual energy for HCV. Zero gradient excluded from normalized metrics by fixed tolerance, report absolute errors/counts. Independent Monte Carlo evaluation validates analytical MSE; do not feed into policies. Primary test compares candidate geometry vs strongest calibration-selected baseline using same DCP estimator and same allocation; fixed allocation isolates geometry. SCV and HCV comparisons separate estimator contributions. Capture alone insufficient. Control-calibrate hypothesis family and freeze exact endpoint aggregation before A.

Arms: A dense Gaussian; B isotropic rank-one; C B+momentum; D fixed random basis; E raw energy; E0 cross-half lag-zero energy; F calibrated EMA with AdaSub-ZO-style projection (exact reference reproduction required before claims against AdaSub-ZO); F2 multi-timescale EMA; G magnitude-ranked signed lagged moment (primary); Gpos positive eigenvalues (secondary); I lag shuffle/capacity-matched random memory; oracle only diagnostic. Cross D/E/E0/F/F2/G with DCP fixed allocation primary and SCV secondary; HCV EMA/AR residual baselines; adaptive allocation ablations separately. Match basis dimensions, memory horizon, query budget, data, initial parameters and tuning. Include orthogonalized probes/Hadamard control where feasible, explicitly record probe law and its estimator error separately. No gradients available to deployable arms.

Stage B static objective progress: normalized loss-gap reduction per fixed evaluation budget and area under normalized loss gap; dynamic: cumulative same-time regret, recovery after shifts. Include first-order oracle as diagnostic not equal-cost competitor. Report total objective queries, sample evaluations, update time, memory, realized rank, failure rates. Candidate no-go if worse than strongest matched controls. Proposed gates (finalize on control calibration only): Stage A >=5% lower normalized MSE vs strongest adaptive history comparator, paired CI improvement >0, >=10% relative capture improvement on structured environments as secondary; Stage B >=15% progress vs isotropic and >=5% vs strongest adaptive control, paired CI >0; <=5% null degradation, predefine equivalence/noninferiority interval rather than treating nonsignificance as equivalence. No GO from isolated environment win, selected seeds or post-hoc rank. If estimator-only benefit without lag benefit, report estimator result and STOP temporal mechanism. No GPU/MLP until both gates. Systems overhead <=10% aspirational later, not established.

## 6. Finite sigma and literature

For smooth nonquadratic objectives, sweep sigma using normalized expected squared perturbation norm; compare mean field vs true gradient (cosine, norm, bias, local circulation/Jacobian antisymmetry if feasible). Cosine alone does not test conservativity. Use smooth quartic/nonseparable cases before staircase. On discontinuous objectives define finite-radius measurement target, no derivative unbiasedness assertion. Compare LOO-ROLL at matched evaluations in later systems stage, not mixed into R00.
Primary references:
- EGGROLL: https://proceedings.mlr.press/v306/sarkar26a.html
- EGGROLL, Unrolled / LOO-ROLL: https://arxiv.org/abs/2609.10980
- AdaSub-ZO: https://arxiv.org/abs/2610.15225
- TeZO: https://arxiv.org/abs/2501.19057 (explicitly structures perturbations over temporal dimension, not solely optimizer states)
- AdaLeZO: https://aclanthology.org/2026.findings-acl.1999/
- LOREN: https://arxiv.org/abs/2511.07971 (2025 preprint)
- ZO-Muon: https://arxiv.org/abs/2602.17155
- SGES: https://ijcai.org/proceedings/2020/205
ABSO citation unresolved; verify exact paper before including. Audit Guided ES, ASEBO, LM-CMA, temporal subspace identification, predictive control variates and randomized linear measurement baselines. This is a reference map, not exhaustive novelty audit.

## 7. Freeze requirements

Implement CPU mathematical tests, verify formulas against Monte Carlo with uncertainty, confirm exact generators, probe counts and seed isolation, implement and validate strong baselines, run control-only calibration, freeze configuration + source hashes + statistical plan + primary metric before candidate results. Keep calibration outputs distinct. Commit candidate execution only after review. No candidate results or experiments are claimed by this document.
