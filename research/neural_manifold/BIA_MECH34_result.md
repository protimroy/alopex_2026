# MECH-34 — credit manifold versus escape directions

Decision: existence demonstrated in two restricted realizable slices; systematic mismatch gate FAIL. Do not add an exploration controller on this evidence alone. This diagnostic does not establish saddle escape, flat-region traversal, barrier crossing, or Bia-specific benefit.

## Design
Frozen MECH33 reference stochastic learner (rank50 hybrid, reuse64_200, gamma .50), six fresh seeds 340000–340005, depth4/8, 400 updates, Digits. 12 training trajectories, 3 snapshots (0 after initialization, 100, 400), 3 layers, 108 cases, 540 direction records. Shared weight Hessian of mean CE restricted to incoming orthonormal bias + top 3 centered activation PCs, full outgoing width. Compare fit-batch minimum eigenvector in unrestricted outgoing slice, current U, orthogonal complement, random rank-matched U and complement. Confirmation uses separate 128 held-out examples (fit uses disjoint 128 held-out examples). Exact float64 Hessian recursion and shared-weight lifting, oracle diagnostic only. Finite symmetric CE changes at Frobenius radii .05/.20. Extra .001 radius numerical check added after initial run, reran same seeds (not new replications); absolute finite-difference curvature error median 1.23e-8, p95 1.22e-7, max 1.66e-6. Orthogonality checks pass.

## Results
Strict primary mismatch requires confirmed full and complement curvature below -1e-4, overlap <.25, inside confirmation curvature > .5 * outside curvature, and negative outside symmetric change at .20. 2/108 credit cases (2/72 post-init); 0/108 random cases. Post-init support: 0/6 depth4, 2/6 depth8, below required 4/6 each. Both strict cases last hidden layer of depth8. Across post-init cases, 34/72 complement fitted directions confirm negative curvature; only 4/72 additionally have directional linear term <= quadratic term at .20. 12/72 have negative complement curvature while the fitted in-manifold direction is nonnegative by the threshold; that is not a proof of PSD for the entire in-manifold Hessian on confirmation data.

| Depth / step | Median full-direction overlap in U | Random overlap | Median full curvature | Inside | Outside |
|---|---:|---:|---:|---:|---:|
| 4 / 0 | .68965 | .53311 | -.059616 | -.041771 | -.031865 |
| 4 / 100 | .41108 | .49383 | -.007784 | .000769 | -.002177 |
| 4 / 400 | .46133 | .49156 | .008450 | .007602 | .004389 |
| 8 / 0 | .71113 | .54972 | -.056414 | -.044322 | -.030104 |
| 8 / 100 | .45661 | .49575 | -.033980 | -.009457 | -.016807 |
| 8 / 400 | .55988 | .44077 | .027303 | .021819 | .003162 |

Strict examples, depth8 layer8:
- Seed340002 step100: projected gradient energy .849642, full min direction coverage .215629, confirmation full/inside/outside curvature -.042040/+.019650/-.032589, outside symmetric CE change -.000648 at radius .20, best sign -.000724. Directional linear term smaller than quadratic at .20. Random comparator outside +.014479. The best in-manifold sign actually reduces CE more (-.003023), illustrating that curvature is not synonymous with immediate improvement.
- Seed340001 step400: gradient energy .919911, full min direction coverage .166942, confirmation full/inside/outside curvature -.069788/+.021755/-.076568, outside symmetric CE change -.001450, best sign -.002989. Directional linear term smaller than quadratic at .20. Random complement -.036081. Best inside sign -.001115.

## Interpretation and limitations
First-order and curvature directions may diverge. But the cases are uncommon and the model is not established to be stationary (restricted gradient norms .260266/.137593). Random comparison is descriptive; only one random subspace per case. Hessian only a layer-local restricted slice, not full Hessian nor proof of saddle/escape or basin transition. No exploration update has been trained. Held-out diagnostic subsets now consumed, not independent final-test evidence. No basis/actuator changes. The theoretical possibility of exploring missing directions remains, but no broad failure or unique need for Bia is demonstrated. If future work is justified, isolate actual training stalls and test whether outside-manifold exploration causes durable progress over matched in-manifold and generic noise controls; no automatic new sweep.