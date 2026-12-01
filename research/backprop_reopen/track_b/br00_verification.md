# B-R00 local verification — 2026-12-01

Execution environment: ChatGPT's isolated CPU Python runtime, not the user's workstation.
The locally executed source was matched by Git blob SHA to the committed source:
`fe4fd38eeae24ff29faac6748ac4ea6f66011dbd`
(code commit `dc143dd17f16dfba62a4cf5a2042edc0b7712abb`).

Command: `python /tmp/br00.py` (byte-identical copy).

7/7 unittest checks passed, 0.019 s reported by unittest.
The first hash-verified revision (blob 23dd15e2574536274f08a0e5cca09a7b2a42becc)
had 6/7 passing: the decay-lag reference omitted finite denominator epsilon.
The final reference is the exact finite-horizon EMA including the floor, not
a loosened tolerance. A separate lower bound on retained signal remains.

Controlled geometric signal at the 500th observation:

| gamma | B0 | B1 |
|---|---:|---:|
| 0.90 | -2.1437113679169198e-11 | -0.9374985091163204 |
| 0.99 | -0.03441388396684317 | -0.9323317332335705 |

Synthetic noise test, 4096 draws, seed 20261201, gradient noise SD .01,
previous gradient and displacement magnitudes .0001, B2 fixed ex-ante
gradient floor 1:

| Variant | RMS signal |
|---|---:|
| B1 | 99.06470645469915 |
| B2 | 0.009906470645469914 |

These are synthetic signal diagnostics, not optimizer performance, not
a demonstration of a deployable noise-floor estimator, and not authorization
to run MNIST. No actual closed-loop HB/AdamW implementation or B-R01
comparison has been executed. B-R01 protocol and baselines still require
freezing before confirmation.
