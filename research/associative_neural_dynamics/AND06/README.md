# AND-06 — Representation learning versus implicit bias

Decision: CLOSE the synthetic quadratic branch. No correlative intervention or independent replication. VRA and stationary GCL remain closed. Reuse all 16 AND05 seeds 50500–50515. Direct seed reconstruction of X,V,T, base, joint and readout checkpoint arrays exactly matched archived states.npz (max error 0). The local run evaluated the saved checkpoints. CI reconstructs them from seeds, not the archive.

## Protocol and mechanism
Fixed initial network f(x)=((xA)*(xG))/sqrt(128) @ B, d=16,h=128,16 outputs. 32 old and 8 new random associations, exact anchor replay, Adam .01/.9/.999/1e-8, first both group mean vector squared errors <=.0009 (initial old <=.0004); max 1500. 32 tangent queries per old key at .5/.75/1 rad. Old-only cosine decoder. Primary .75. Frozen, readout, actual joint, full initial Jacobian linearized Adam and direct lifted quadratic Adam, both first competence and joint step count. Lift phi=(x_i²,sqrt(2)x_i x_j) has 136 coordinates; coefficient norm is symmetric-matrix Frobenius norm. All models lie in homogeneous quadratic function space; fixed and moving parameterizations impose different geometry. Linearized f=f0+J0 DeltaTheta, same reset Adam, not NTK gradient descent. Three endpoint oracles match actual joint changes at all 40 anchors: min lifted coefficient change, min readout change at fixed features, min Euclidean parameter change using J0. Oracle arms use actual endpoints, not independent forecasts. Taylor arm evaluates J0 times actual nonlinear parameter change, not retrained. No query labels used for training. Diagnostic threshold before numerical results: linearized gain retains >=75% of paired median joint/readout gain and absolute paired median gap <=1 pp. Not equivalence or compute-matched.

## Results at .75 radians
| Arm | Median accuracy | Hits/16 | Median steps | RMS drift | Joint relative output residual |
|---|---:|---:|---:|---:|---:|
| Frozen | .591797 | 0 | 0 | 0 | 1 |
| Readout | .489258 | 16 | 52.5 | .130733 | .460113 |
| Joint | .528809 | 16 | 48 | .107499 | 0 |
| Linearized Adam | .522949 | 16 | 49.5 | .106713 | .182444 |
| Linearized budget | .522949 | 5 | 48 | .107183 | .181184 |
| Lifted Adam | .530762 | 16 | 52.5 | .095917 | .817160 |
| Lifted budget | .529297 | 0 | 48 | .097866 | .822744 |
| Oracle lift | .557129 | 16 | not trained | .079640 | .673342 |
| Oracle readout | .502441 | 16 | not trained | .120729 | .509521 |
| Oracle NTK | .516602 | 16 | not trained | .111811 | .435960 |
| Actual Taylor | .516113 | 0 | not trained | .114605 | .190348 |

Paired median accuracy changes (10k seed bootstrap descriptive unadjusted): joint-readout +.045898 [.034180,.047852] all16; linearized-readout +.036621 [.032227,.041504] all16; linearized-joint -.004395 [-.007812,-.000488] 4 positive/12 negative. Retained gain 79.79%, diagnostic passes, but nonzero residual: linearized margin gap -.001040 [-.001613,-.000133]. Lift-readout +.045898 [.037109,.053711] all16; lift-joint +.005371 [-.010742,.015625], 10 positive/6 negative. Direct lift has comparable accuracy but different heldout outputs (relative residual .817). Oracle lift-joint +.029297 [.011719,.037109],14/16 higher; fixed readout oracle and tangent min-norm worse. Exact anchor match does not fix off-anchor function. Actual nonlinear coefficient displacement median norm ratio 1.34509 vs min lift. Taylor anchor residual .029869 RMS; not competent (0/16) even though heldout residual .190348. Finite feature interactions matter for details, not necessary for most aggregate gain. At equal joint steps only 5/16 linear and 0/16 lift hit, so do not call compute-matched. All trained first-hit models lose accessibility vs frozen at primary cohort median. No inference of mechanism equivalence, architecture benefit or superiority.

528 seed-arm-angle rows (540672 nested query evaluations, not independent); 16 checks, 33 summary, 30 paired rows. Local replay max exact error 0, max Jacobian discrepancy 4.441e-16, finite difference 4.765e-11, anchor oracle 2.776e-15, readout replay 8.743e-15; all ranks 40/40/640. First local subprocess timed out during full J rank SVD; used Gram rank and single-thread Python kernel, no outputs from failure used. The small cohort reuses AND05, no new seeds. Prior art: Jacot et al 2018 https://papers.nips.cc/paper/2018/hash/5a4be1fa34e62bb8a6ec6b91d2462f5a-Abstract.html ; Lee et al 2019 https://proceedings.neurips.cc/paper/2019/hash/0d1a9651497a38d8b1c3871c84528bd4-Abstract.html ; Chizat et al 2019 https://proceedings.neurips.cc/paper/2019/hash/ae614c557843b1df326cb29c57225459-Abstract.html . No novelty claim. Stop further quadratic sweeps. Next question should use independently motivated nonquadratic or real learned representations, not search for a positive ALOPEX result. No new optimizer.

## Scope of the lifted control

For fixed A and G the 16 outputs use the same 128 symmetric products, so the dictionary spans at most 128 of the 136 homogeneous quadratic coordinates. A direct lift permits all 136 × 16 = 2,176 coefficients to vary. This is a strict enlargement of a fixed dictionary. Joint training changes the dictionary. The dimension count alone does not prove strict containment for the union over learned dictionaries. Matching retrieval gains tests whether the lift suffices on this cohort, without establishing equivalent expressivity, cost or optimization paths.
