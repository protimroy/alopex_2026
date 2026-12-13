# SCALE-P1 — first sustained paired result (partial)
Original four-run launch timed out without exported endpoints. CIFAR archive MD5 c58f30108f718f92721af3b95e74349a verified; original 45k/5k stratified split and train-only normalization. Seed 460100, width128, 4000 updates; stochastic RC1 half rank vs compensated cap32. Two concurrent single-thread processes, checkpoint every100, resumed at 500/2000/3000. Same initial hash, minibatch stream and 4000-step schedule; zero solver failures, both finite. Frozen learner SHA256 a8abb493f217902da3dc6ee8e7607719e7a20db4ef92db72288e0e86e07c8ef1.

| Arm | Validation CE | Accuracy | CPU s |
|---|---:|---:|---:|
| RC1 | 1.621324 | 45.14% | 38.270896 |
| Compensated cap32 | 1.627265 | 44.16% | 20.397866 |

Speedup 1.876x, CPU saving 46.70%, CE delta +.005941, accuracy delta -.98pp. First pair within fixed-step practical tolerances; no aggregate gate pass. At 2000 steps CE 1.665300/1.670542, accuracy 43.14/43.22%. Checkpoint writes/evaluation excluded from CPU timing; restarts and concurrency can affect timings. No uninterrupted checkpoint parity replay. No direct matched-time experiment, other seeds, width256, deterministic or tuned BP/DFA controls. No official test evaluation. Keep B-263 open, no promotion. Reproduce with checkpointed driver in local bundle; GitHub decision record only.