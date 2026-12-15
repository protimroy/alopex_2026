# GCL-07 — Temporal identifiability and conflicting delayed consequences

Bounded follow-up to GCL-06; close stationary linear branch. Standard finite impulse-response system identification, no novelty claim. AND-06 pending independently; VRA closed.

## Theory
Stationary unit-variance scalar AR(1) x_t=rho*x_(t-1)+eta_t, |rho|<1, Q=1-rho². Scalar reward r_t=sum_{j=0}^16 h_j*x_(t-j)+xi_t, iid independent centered Gaussian noise variance sigma². Lag vector X_t, Gamma_ij=rho^|i-j|, c=E[X_t*r_t]=Gamma*h. Full population moments identify h for |rho|<1; at rho=1 constant random state only sum(h) identifiable. Given full exogenous design X, OLS conditional covariance sigma²*(X^T X)^(-1). With tag η_(t−j)/Q (variance 1/Q), the innovation correlations are z_j=sum_{k=0}^j rho^(j-k)*h_k; invert via h_0=z_0, h_j=z_j-rho*z_(j-1). Tag variance increases as rho approaches 1. Prewhitening both input/output with (1-rho B) yields white inputs and MA(1) noise. For lagged reward baseline filter F=1-(1-beta)B/(1-beta B), apply same filter to regressors and outcome to preserve linear model; errors colored, matched OLS consistent here, not generally efficient. Filtering reward only changes identification target. Not a universal criticism of RL baselines.

For m fixed truncated exponential traces e_t=W X_t, their retained cross moments are W Gamma h; rank <=m. Four rates .2,.5,.8,.95 produce rank4, nullity13 for 17 coefficients, one trace rank1, nullity16. Unit-norm v in null space gives identical retained moments for h and h+v (not necessarily identical distributions of full observations). No impossibility claim for adaptive traces, structured priors, other statistics or full histories.

## Protocol
h[3,8,12,13]=[1,-.8,.5,-.7], remaining zero, sum zero. sigma=.5, beta=.9; rho=0,.9,.99,.999. 16 seeds 50800–50815 paired across rho, stationary initialization, 4096 burn, nested N=4096/32768, same data per arm, seven estimators. True lag horizon and rho supplied where relevant; no sparsity regularization. 896 seed-method-budget-rho rows, 56 summary rows; 2,097,152 retained reward-time observations across rho/seeds, temporally dependent and paired, not independent. Fixed observations, not equal compute. Two subprocess attempts timed out; direct existing Python kernel execution with BLAS threads limited to one completed. No data from failures used.

## Results
Median relative coefficient L2 error at N32768:

| rho | condition Gamma | raw | covariance inverse | OLS | innovation deconv | prewhitening | naive baseline | matched baseline |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|0|1|.02388|.02388|.00674|.02388|.02388|.13117|.00690|
|.9|193.713|.99105|.02988|.01890|.02963|.02898|.16400|.01886|
|.99|3172.192|.96214|.06494|.06112|.06278|.06697|.22685|.06105|
|.999|33504.198|.99543|.19492|.19339|.18880|.19519|.31896|.19350|

OLS same-design population signal prediction RMSE .010391/.010548/.010484/.011089, despite rising coefficient errors; signal SD 1.542725/.917036/.330803/.106130. At rho=.999 N4096 OLS relative error .606355, top-four support exact 7/16; N32768 .193394 and 16/16. OLS signs of all four nonzero coefficients correct in all seeds/cells; raw signs 0/16 for each positive rho at N32768. Innovation deconv at rho=.999 has slightly lower median relative error but worse signal prediction RMSE .03565 vs .01109 and worse across-seed RMS coefficient error .20981 vs .20702. No advantage established. OLS conditional RMS median .00737/.02209/.07117/.22549 vs empirical seed RMS .00695/.02042/.06540/.20702 (different aggregation, descriptive). Population inverse max error 2.31e-13; innovation and matched-filter identity checks <1e-12; unit null-vector trace residual <=1.43e-16. No independent test trajectories; analytic population prediction risk.

## Literature and limits
https://arxiv.org/abs/2312.01072 (temporal credit assignment survey); https://pmc.ncbi.nlm.nih.gov/articles/PMC9105515/ (FIR/deconvolution); https://nl.mathworks.com/help/ident/ref/cra.html (prewhitening); https://arxiv.org/abs/2506.14598 (cascading traces, abstract-level relevance). Full executable report, code and CSVs in local cnd_gcl07.zip, not full upload to repo. Single exogenous stationary linear kernel, known support horizon, iid reward noise; no neural learning, generalization beyond stationary design, plasticity, or ALOPEX-specific advantage demonstrated. Close stationary temporal identification branch; do not run another generic sweep. Next independent control AND-06; Bia historical full recurrence unresolved.

At zero persistence the population inverse is the identity. Its estimate includes the sample Gram fluctuation (XᵀX/N − I)h. OLS removes this term by solving on the observed design. Its remaining noise depends on the sample inverse. This distinction explains the finite-sample difference even with white inputs.
