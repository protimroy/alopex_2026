# STOP decision — S00 binary gradient seeding

Date: 2026-12-02. Decision: STOP / archive. Authorized by research director's decision in the S00 review; this record does not authorize new optimizer experiments.

## Evidence and disposition

S00-A passed in the completed experiment. S00-B evaluated 117 geometries, 10 evaluation seeds per geometry, 10 arms, 64 post-seed updates (11,700 trajectories, 748,800 records). S00-C0 validated completeness, source hash, donor pairing, evaluation counts, and Q0 negative controls. Seven configurations passed the original descriptive screen, all Q3 at d=128 or 1024. None passed at d=12730. All seven beat the exact binary ray by the 1% lower-bound threshold; none beat the exact continuous-gradient ray by that threshold and all seven have negative mean continuous-ray advantage. Across all 117 scenarios, eight have positive continuous-ray mean, three have positive unadjusted bootstrap lower bounds, one exceeds the 1% lower-bound threshold (Q2, d=128, r=1, kout=1000, theta=45 degrees), but that case fails the original multi-control screen (notably A and C). No case passes both screens; no case has positive mean seed-plane escape. This does not establish uniform inferiority in all settings.

Endpoint decomposition of the seven candidates attributes 76–108% of the mean binary-ray advantage to conditional out-of-plane contribution. This revises the earlier hypothesis of in-plane sign-quantization recovery. The original continuous-ray gap exceeds these gains. No independent confirmation, multiplicity adjustment, causal mediation, or neural-network experiment has been performed.

On a noiseless SPD quadratic with initial loss and gradient already acquired, one additional objective probe along the raw gradient identifies the ray optimum exactly; a further evaluation verifies the chosen endpoint. S00 B used 66 objective evaluations including initial and seed values, plus one gradient acquisition. This establishes an evaluation-count disadvantage against an analytically implementable competitor in the tested quadratic setting; it is not a measured wall-clock comparison or a general nonlinear line-search guarantee.

## Binding scope

- S00-C1: cancelled, no fresh sweep.
- S01 (MNIST): cancelled.
- S02 (CRN / compute competitiveness): cancelled.
- No one-shot binary weight-space optimizer tuning or variants authorized.
- OC-R00 is a distinct low-dimensional nonstationary black-box falsification study; its own gates remain unchanged. Physically constrained substrates are an untested application hypothesis, not a funded or authorized continuation.
- Preserve the previous ALOPEX-U STOP and all frozen publication artifacts. Do not reinterpret this result as a theorem for all ALOPEX-family or zeroth-order methods.

## Archive

Keep source, protocol, full compressed trajectory, tuning, summary, metadata, paired ray audit and endpoint decomposition unchanged on research/s00-binary-seed-audit. Publication draft is PRO_LOG_DRAFT.md. Public release requires editorial/render review and a deliberate public evidence release; the underlying repository is private. No empirical claims of superiority/inferiority relative to SPSA, MeZO, AdamW or other methods not directly compared here.

Disposition: approved STOP; publication only. Independent replication of the original execution has not been performed. 
