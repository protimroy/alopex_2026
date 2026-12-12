# ARCH-03-D1 — Transformer boundary credit support audit

Decision: retain MLP RC1 and archive P0 hybrid. Missing context-token credit is the dominant observed limitation on the synthetic retrieval task; not an actuation failure in this tested setting. Do not scale the current query-only port. Next investigate forward-informed attention routing; no candidate modification made.

Protocol: frozen P0 16,640-parameter Transformer, two blocks d32 heads2, context9, rank16, batch64, 600 updates, stochastic Bia and same head SGD, 3 fresh paired seeds 452000–452002, common independent evaluation seed 918274 (2,048 examples). 18 primary runs and 6 post-hoc token-support oracle runs. All 24 finite, no duplicate keys, identical initialization hashes within seed. Two direct P0 parity runs at seed 452000: exact and passive audit final hashes both match reference. Reference source SHA256 eda4b298357e99f98512ed3f3da03061c738f06ef5a03eff55f0f35430e7bc74. All arms compute exact diagnostic paths; timing not comparable or evidence of efficiency. Passive training updates use only original passive credit; oracle arms use exact credit explicitly. Exact within-block VJPs retained.

| Arm | Mean CE | Mean accuracy % |
|---|---:|---:|
| Full exact | 0.000000 | 100.00 |
| Exact query only | 1.007323 | 56.43 |
| Exact query rank16 PCA projected | 1.055889 | 53.71 |
| Passive query, exact terminal | 1.122436 | 50.24 |
| Original passive | 1.126347 | 49.77 |
| First block frozen, exact terminal | .972279 | 59.77 |
| Exact query + four key positions | 1.049975 | 54.80 |
| Exact query + four value positions | 0.000000 | 100.00 |

Full and query+value arms solve all three seeds; query+key loses query-only accuracy all three. Frozen first beats passive with exact terminal all three. Rank projection and passive estimation further degrade query-only training. Terminal exact vs projected effect small in this protocol. Endpoint contrasts not an additive causal decomposition because trajectories diverge. Key/value token labels are not the attention K/V derivative pathways; local VJP includes all QKV channels even under token masks. Value-position oracle does not prove that attention weights alone or V-only derivative credit suffice.

Shared-state credit measurements (15 observations, five steps x three seeds on original passive path). Query energy fractions at steps 0/99/199/299/599: 96.71/77.10/69.26/61.65/46.81%. Correct value-token energy: .41/8.90/13.66/16.32/26.31%. At step599 mean exact query parameter cosine .7143, projected query .5963, passive .3773. Mean across all 15: .8254/.7094/.5352 respectively. Expected Bia descent cosine full .9383, query .7609, projected .6477, passive .4846. Terminal projection mean energy .9719. Query-only boundary credit cannot encode off-diagonal token Jacobian terms; a passive regression estimates marginal observational dependencies, not conditional intervention derivatives. Credit support and estimation need separate analysis. Note shared-state cosine is a local metric, not guarantee of sustained loss improvement.

For a single attention head, with row conventions y_q=sum_j a_qj v_j, downstream row covector e, dV_j=a_qj e and dS_qj=a_qj <e,v_j-y_q>; key derivative dK_j=dS_qj q/sqrt(d_h), query derivative sum_j dS_qj k_j/sqrt(d_h). Context token input credit includes both value and score pathways plus normalization, projection, and residual effects. Attention weights alone are not credit. A structured approximate value routing could combine observed attention weights and learned feature-space maps, but must be tested against exact query+value and exact value-derivative pathway controls before adoption. No standalone fully correlative Transformer demonstrated.

Limits: tiny synthetic task, three seeds, same task/architecture/schedule, oracle token masks post-hoc, fixed embeddings, no independently tuned rates, shared-state diagnostics on one trajectory per seed, exact diagnostic computation throughout audit, no GPU or matched-compute study. Not a claim of general sufficiency of value positions in Transformers. No RC1 modifications or new candidate promotion.

Reproduce from clean directory: python audit.py SEED (seeds 452000–452002); python audit.py SEED query_plus_values query_plus_keys. Outputs are per-seed append-only; delete old CSVs for rerun. Aggregate with pandas concat across per-seed CSVs. parity.csv stores direct-run verification.