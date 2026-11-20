# W=512 middle-bandwidth sweep

| Arm | Probes | Train CE | Train accuracy (%) | Test accuracy (%) | Train seconds | Peak MiB |
| --- | --- | --- | --- | --- | --- | --- |
| k4 | 136 | 1.6003 | 46.79 | 48.75 | 155.5 | 247.2 |
| k8 | 152 | 1.6024 | 46.61 | 48.67 | 160.5 | 269.3 |
| k16 | 184 | 1.5956 | 46.68 | 48.63 | 169.4 | 312.8 |
| k32 | 248 | 1.5963 | 47.00 | 49.00 | 173.8 | 401.9 |
| k16_reshuffle | 184 | 1.5986 | 46.76 | 49.30 | 180.2 | 312.8 |
| adamw | backprop | 1.2608 | 60.24 | 57.24 | 120.0 | 78.4 |

One seed; no aggregate SD or causal identification of refresh alone. HFD training uses the existing strict reverse-mode guard. Train accuracy is online and augmented, not clean final-checkpoint fit. Do not compare to a different cosine horizon as an equal-epoch control.

Missing default arms: 

Primary controlled comparison: k4 → k8 → k16 → k32 (248 probes). high264 additionally increases layer 5. k16_reshuffle changes only middle-layer order.

![Curves](learning_curves.png)
