# Equations, intuition, and implementation contract

## One framework, two measurement mechanisms

Both branches turn **measurement → persistent credit → local parameter updates**. Their information access and actuators differ. HFD observes exact directional derivatives through differentiable suffixes; FS-2T observes finite changes in per-example losses. A small measurement does not identify an arbitrary high-dimensional gradient. Persistent state is an inductive assumption about useful, reusable structure, not a lossless decoder.

Notation: batch size B, hidden width W, q output classes, H hidden transformations, and N=H+1 optimized linear sites when the head is included. Use q for output size so it is not confused with FS-2T's correlation state C. Weight Θ_i has shape out_i × in_i; minibatch activations are row vectors. All ranks and clocks below refer to the implemented algorithms.

## HFD-JP v1.0

The network is a flattened residual MLP. Its stem is GELU of an affine transform, followed by H−1 residual transforms with scale α=0.5; the stem scale is 1. Each local input x_i is cached, including the model's LayerNorm transformations. The head normalizes the final hidden state before a 10-class linear map. LayerNorm affine parameters are absent. See `hfd_final_core.ResidualMLP` for the exact executable architecture.

For example b, let z_b be logits, e_b=softmax(z_b)−y_b^smooth, and s_b the final LayerNorm inverse standard deviation. e_b is **not** divided by B yet. HFD stores A_i ∈ R^(W×q), initially zero, at each hidden post-transform state. The direction generator uses the run seed +271828; shared signed Hadamard columns are selected without replacement. Power-of-two widths are required by this basis implementation.

**1. Predict current credit using the old state.**

\[
\widehat g_{i,b}=s_b A_{i,t} e_b.
\]

This is positive loss-gradient credit (the optimizer later subtracts). Think of A_i as a learned table mapping “which output needs correcting?” into “which hidden directions usually affect that output?” It is shared across examples, so it cannot represent every example-specific suffix Jacobian. The scalar s_b factors out a known final normalization scale; it is not full whitening.

**2. Measure a small set of hidden directions.**

Choose U_i ∈ R^(W×r) with orthonormal columns from a fresh signed normalized Hadamard basis, r=16. Forward analytic JVPs transport these directions through the suffix. The result M_i[b,k,c] is the derivative of logit c with respect to a unit change along U_i[:,k] at hidden site i. The measurements are of logits, not just one scalar loss. No finite-difference model probes or hidden VJP is used.

**3. Learn for future steps, after decoding the current step.**

\[
\bar M_i=\frac1B\sum_b M_i[b,:,:]/s_b,\qquad
A_{i,t+1}=A_{i,t}+\eta U_i(\bar M_i-U_i^\top A_{i,t}),\quad\eta=1.
\]

Shapes: M is B×r×q, M̄ is r×q, and the lifted correction is W×q. The subtraction asks “what did my current table predict along the measured directions?” The correction replaces those observed components. Measurements must not train a predictor and then be counted as independent evidence for that same step's prediction.

The historical config key `estimator='control_variate'` selects this implementation family, but `correction=False` means the current update uses **only the learned prior**. No unbiasedness or residual reconstruction guarantee applies. At initialization A=0 gives zero hidden loss credit on the first step; the head can still learn and weight decay can still act.

**4. Convert hidden credit to local parameter evidence.**

For preactivation a_i and cached input x_i,
\[
\delta_{i,b}=\alpha_i\,\mathrm{GELU}'(a_{i,b})\odot\widehat g_{i,b},\quad
G_i=\frac1B\sum_b\delta_{i,b}x_{i,b}^\top,\quad
G_{b_i}=\frac1B\sum_b\delta_{i,b}.
\]

The hidden-state derivative already includes the downstream residual paths. The multiplication above differentiates only this site's own affine/GELU map. The head uses the exact local softmax-cross-entropy derivative. This is local analytic algebra, not reverse traversal for hidden credit.

**5. Apply AdamW.**

\[
m_t=.9m_{t-1}+.1G_t,\quad v_t=.999v_{t-1}+.001G_t^2,
\]
\[
\Theta_{t+1}=(1-\gamma_t\lambda)\Theta_t
-\gamma_t\frac{m_t/(1-.9^t)}{\sqrt{v_t/(1-.999^t)}+10^{-8}}.
\]

γ starts at 0.001 with the frozen cosine schedule; matrix decay λ=.01, bias decay 0. Batch128, smoothing.05, rank16 at every hidden site. Parameters and moments FP32; canonical tangent GEMMs BF16. The systems snapshot uses FP32 tangent state with FP16 GEMM operands/FP32 accumulation and 16 sampled examples for measurements. That sampling is an estimator variant, not solely a kernel rewrite.

## ALOPEX v43-FS-2T repair r1

The implemented adapter visits every linear site, including the head, on every step. All measurements use unchanged θ_t and one matching activation cache; all parameter updates commit only after measurement is complete. No hidden gradients or JVPs are used.

**1. Probe consequences and estimate descent credit.**

At linear preactivation a_i, draw K=4 independent per-example Rademacher vectors ξ (entries ±1, **not** divided by √W). Set σ_i=max(10^−4, .03 RMS(a_i)), a scalar per site. Evaluate per-example losses with just this site perturbed:
\[
\widetilde g_{i,b}=\frac1K\sum_k
\frac{\ell_b(a_i-\sigma_i\xi_{kb})-\ell_b(a_i+\sigma_i\xi_{kb})}{2\sigma_i}\xi_{kb}.
\]

The sign is **descent**, the negative of HFD's gradient convention. Expected ξξᵀ=I makes the small-radius estimator point toward negative loss gradient for smooth objectives; finite radius and finite K introduce bias/variance. This implementation returns one loss per example and rejects aggregate-only losses. Perturbation access at each hidden site is required even if the suffix lacks derivatives.

**2. Project parameter evidence into a shared bilateral subspace.**

For each site use r_i=min(64,out_i,in_i), U_i[out_i,r_i], V_i[in_i,r_i], initially random orthonormal bases. C_i and S_i start at zero with shape r_i×r_i. Both bases must use the **same** rank, including the 10-output head. For zero-based site i, the private CPU basis generators use seeds 1000+17i for U and 1001+17i for V. The per-device probe generator uses run seed +7919.
\[
M_i=(\widetilde g_i U_i)^\top(x_i V_i)/B.
\]

This equals U_iᵀ( g̃_iᵀ x_i/B )V_i. Compression is of local parameter evidence, unlike HFD's output-to-hidden prior.

**3. Update fast correlation and slower scale.**
\[
C_t=\rho C_{t-1}+(1-\rho)M_t,\quad \rho=.95,
\]
\[
S_t=\nu S_{t-1}+(1-\nu)C_t^2,\quad \nu=.99,
\]
\[
P_t=\operatorname{clip}\left(C_t/(\sqrt{S_t}+10^{-8}),-.08,.08\right).
\]

S uses the **new C_t squared**, not M_t². There is no Adam-style bias correction. Clip is componentwise. C accumulates a direction supported over several observations; S changes its scale more slowly. These equations describe the implemented filter, not a convergence theorem.

**4. Add uncompressed transient credit.**

\[
f_i=\operatorname{clip}(\widetilde g_i/(\mathrm{RMS}(\widetilde g_i)+10^{-8}),-.08,.08),
\]
\[
\Delta\Theta_i=\gamma_t\left[U_iP_iV_i^\top+f_i^\top x_i/B\right],\qquad
\Delta b_i=\gamma_t\operatorname{mean}_b(f_i).
\]

Both component weights are 1. The plus sign applies descent evidence. The transient bypasses the persistent subspace; its rank is at most B, so “full rank” would be incorrect. The repaired matched adapter uses gain .05 with cosine decay and smoothing .05; it has no Adam moments or weight decay. These are frozen pilot settings, not a tuned competitive configuration. Model, initialization, examples and step horizon match the comparison, but actuators and gains differ deliberately.

**5. Refresh the basis every eight steps, before updating C/S on that step.**

Compute reduced QR candidates from g̃ᵀ(xV)/B and xᵀ(g̃U)/B. Align each candidate Q to its old basis B_old using Procrustes: if QᵀB_old=LΣRᵀ, use QLRᵀ. Blend .75 old + .25 aligned candidate, QR again, and align again. This prevents arbitrary QR signs or rotations from masquerading as a changed subspace.

Let R_U=U_oldᵀU_new and R_V=V_oldᵀV_new. Transport C←R_Uᵀ C R_V and S←|R_Uᵀ| S |R_V|, clamped nonnegative. C is the projection of the old represented operator into the new bases; components outside the new subspaces are lost. **The S rule is a retained heuristic, not exact covariance or second-moment transport.** No evidence here proves it optimal.

## Which “two timescales”?

| State | Recurrence / approximate window | Clock |
|---|---|---|
| HFD learned A | η=1 replaces measured projections; ideal expected contraction 1−r/W, about W/r=32 batches at W512 | Every batch; assumes isotropic directions and a fixed target for this intuition |
| HFD Adam m / v | .9 / .999 → about 10 / 1000 observations | Parameter updates |
| FS-2T C / S | .95 / .99 → about 20 / 100 observations; S observes C² | Every site every batch in repaired reference |
| FS-2T basis | Refresh every 8, blend .25 | Batch steps, not an EMA window |
| Historical v48 C / S | FastStart .90/.98, settle .95/.99; S observes raw evidence² | Site visits; rotating hidden site means roughly depth times as many batches |

1/(1−β) is a useful approximate window, not a hard cutoff. S's effective response also depends on C's filtering. FastStart/settle is a two-phase schedule, distinct from concurrent memory timescales.

## Work and memory accounting

HFD's persistent optimizer state includes **two parameter-sized Adam arrays** (2P), priors Σ_i W_i q, and direction/basis storage. A dense cached Hadamard matrix is W² entries; the release is not claiming all storage is sublinear. Activations, parameters, tangent banks, temporary parameter gradients, and CUDA graph buffers add memory beyond these counts.

For constant W, r and H hidden sites, transporting a newly injected direction through all later hidden transforms entails Σ_i(H−1−i)=H(H−1)/2 hidden suffix traversals. Leading dense tangent matrix work is approximately 2 S r W² H(H−1)/2 + 2 S r W q H FLOPs, excluding nonlinearities, normalization, the primal pass, local reconstruction, and actuator. S is measurement batch128 reference or16 systems. Fixed rank is not proof of linear depth cost or a constant runtime ratio at larger depth/output size.

FS-2T persistent state per site is out·r + in·r + 2r² FP32 values. Its current reference additionally materializes full parameter update matrices and activation caches. With independent probes, **1+2KN** full model evaluations occur each step: 65 for H7/K4, 265 for H32/K4. An implementation perturbing all sites in 1+2K calls would be a different estimator and is not included.

These formulas are operation/state counts, not measured GPU latency or peak memory. The demo must not turn them into hardware claims.
