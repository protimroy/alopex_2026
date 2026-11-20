"""Build the compact v48 v43-faststart depth-feasibility notebook from v47."""
from __future__ import annotations

import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "alopex_bia_v47_coordinate_head_depth_law.ipynb"
TARGET = HERE / "alopex_bia_v48_faststart_depth_feasibility.ipynb"


def source(cell):
    return "".join(cell["source"])


def set_source(cell, value):
    cell["source"] = value.splitlines(keepends=True)


def replace_once(value: str, old: str, new: str, label: str) -> str:
    count = value.count(old)
    if count != 1:
        raise RuntimeError(f"{label}: expected one match, got {count}")
    return value.replace(old, new)


nb = json.loads(SOURCE.read_text())
for cell in nb["cells"]:
    cell["outputs"] = []
    cell["execution_count"] = None

set_source(
    nb["cells"][0],
    """# Alopex-B v48 — Scalable Hadamard-BIA FastStart Feasibility

v48 ports the **v43 fast-start identity** into the depth-stable system
validated in v47.  It is deliberately a short, one-seed feasibility pilot,
not a replacement for the v47 registered scaling law.

It preserves the defining v43 ingredients:

1. high-SNR, structured Hadamard antithetic hidden credit;
2. Alopex-B correlative memory rather than hidden gradients or Adam slots;
3. an aggressive early fast-start phase.

It imports only the depth lessons that were necessary to make that mechanism
work deeply: residual pre-normalized tanh blocks, one rotating hidden update
site per minibatch, per-layer raw-evidence scaling, a relative trust region,
and the v47 coordinate central-difference output head.  The run is therefore
**end-to-end gradient-free**, including the readout.
""",
)

config = source(nb["cells"][1])
config = replace_once(
    config,
    "import os, math, time, random, copy, json\nfrom typing import List\n",
    "import os, math, time, random, copy, json\nfrom pathlib import Path\nfrom typing import List\n",
    "imports",
)
config = replace_once(
    config,
    """# Rotate small Hadamard subsets: scaling is driven by selected sites, not width.
# The final block is cheaper because only the normalized head is replayed.
K_LAST = 64
K_EARLY = 32
PAIR_CHUNK = 16
""",
    """# v43-style high-SNR Hadamard FastStart.  The original v43 used K=1024
# at one hidden layer.  For deep residual nets we retain a large first-epoch
# Hadamard pass, but rotate it over one layer at a time; then settle to v47's
# stable small-probe schedule.
K_FAST_LAST = 256
K_FAST_EARLY = 128
K_LAST = 64
K_EARLY = 32
PAIR_CHUNK = 16
""",
    "probe schedule",
)
config = replace_once(
    config,
    """USE_FASTSTART_CORR = False
FASTSTART_EPOCHS = 2
FAST_RHO_CORR = 0.50
FAST_BETA_SCALE = 0.90
FAST_STEP_CLIP = 0.04
LR_HIDDEN_FAST = 8e-4
""",
    """# The first epoch uses v43's correlative-memory character and high-K
# signal; subsequent epochs use the conservative v47 settle regime.
USE_FASTSTART_CORR = True
FASTSTART_EPOCHS = 1
FAST_RHO_CORR = 0.90
FAST_BETA_SCALE = 0.98
FAST_STEP_CLIP = 0.04
LR_HIDDEN_FAST = 1e-3
""",
    "faststart memory",
)
config = replace_once(
    config,
    """# ============================================================
# v47 fixed-budget depth-law matrix
# ============================================================
DEPTHS = (1, 2, 4, 8)
SEEDS = (1523, 1701, 2027)
FORWARD_BUDGET = 600_000
MAX_BUDGET_EPOCHS = 80
CHECKPOINT_FRACTIONS = (0.25, 0.50, 0.75, 1.00)
RUN_HEADNAT = True
RUN_FULLCORR = True
RUN_ADAMW_CONTEXT = True
ADAMW_CONTEXT_EPOCHS = 32
RESULTS_V47_DIR = "./results_v47"
""",
    """# ============================================================
# Compact v48 feasibility matrix
# ============================================================
# A common update count keeps this v43 port short. One seed is sufficient for
# a go/no-go pilot; this is equal-step, not equal-compute, comparison.
DEPTHS = (1, 4, 8)
SEEDS = (1523,)
TRAIN_STEPS = 1_000
MAX_TRAIN_EPOCHS = 5
CHECKPOINT_STEPS = (250, 500, 750, 1_000)
RUN_HEADNAT = False
RUN_FULLCORR = True
RUN_ADAMW_CONTEXT = False
ADAMW_CONTEXT_EPOCHS = 0
RESULTS_V48_DIR = "./results_v48"
""",
    "matrix",
)
config = config.replace("# v47 strict readout intervention", "# v48 strict readout intervention")
set_source(nb["cells"][1], config)

trainer = source(nb["cells"][5])
trainer = trainer.replace("V45HadamardBIATrainer", "V43FastStartDepthTrainer")
trainer = trainer.replace("v45 corrected Alopex-BIA trainer", "v43 FastStart depth-stable Alopex-BIA trainer")
trainer = trainer.replace("Corrected Alopex-BIA trainer.", "v43 Hadamard-BIA FastStart, made depth-stable.")
trainer = replace_once(
    trainer,
    """        self.probe_offsets = [0 for _ in model.hidden_sizes]
        self.head_probe_dim = 1 << (NUM_CLASSES - 1).bit_length()
""",
    """        self.probe_offsets = [0 for _ in model.hidden_sizes]
        # v43's high-SNR estimator applies a fresh Rademacher sign to each
        # example and Hadamard row.  Retain that feature in the deep port.
        self.probe_gen = torch.Generator(device=DEVICE)
        self.probe_gen.manual_seed(torch.initial_seed() + 7919)
        self.head_probe_dim = 1 << (NUM_CLASSES - 1).bit_length()
""",
    "v43 per-example probe signs",
)
trainer = replace_once(
    trainer,
    """    def _sigma(self, h, epoch, epochs):
""",
    """    def _k_for_layer(self, layer_idx, epoch):
        if epoch <= FASTSTART_EPOCHS:
            return K_FAST_LAST if layer_idx == self.num_hidden - 1 else K_FAST_EARLY
        return self.k_last if layer_idx == self.num_hidden - 1 else self.k_early

    def _sigma(self, h, epoch, epochs):
""",
    "trainer dynamic K",
)
trainer = replace_once(
    trainer,
    """        K = self.k_last if layer_idx == self.num_hidden - 1 else self.k_early
""",
    """        K = self._k_for_layer(layer_idx, epoch)
""",
    "trainer K selection",
)
trainer = replace_once(
    trainer,
    """            dirs = dirs_all[start:start + kc]
            branch_plus = branch.unsqueeze(0) + sigma * dirs.unsqueeze(1)
            branch_minus = branch.unsqueeze(0) - sigma * dirs.unsqueeze(1)
""",
    """            base_dirs = dirs_all[start:start + kc]
            signs = torch.randint(
                0, 2, (kc, B, 1), device=DEVICE, generator=self.probe_gen,
                dtype=torch.int64,
            ).to(branch.dtype).mul_(2.0).sub_(1.0)
            dirs = base_dirs.unsqueeze(1) * signs
            branch_plus = branch.unsqueeze(0) + sigma * dirs
            branch_minus = branch.unsqueeze(0) - sigma * dirs
""",
    "v43 signed hidden probes",
)
trainer = replace_once(
    trainer,
    '            G_branch += torch.einsum("kb,kh->bh", q, dirs) / K\n',
    '            G_branch += torch.einsum("kb,kbh->bh", q, dirs) / K\n',
    "v43 signed credit projection",
)
trainer = trainer.replace("train_v45_bia", "train_v48_bia").replace('"v45_', '"v48_')
set_source(nb["cells"][5], trainer)

launchers = source(nb["cells"][6]).replace("v47", "v48").replace("V45HadamardBIATrainer", "V43FastStartDepthTrainer")
launchers = launchers.replace("# 5. Fixed-budget depth-law launchers", "# 5. Fixed-step depth-feasibility launchers")
launchers = launchers.replace("MAX_BUDGET_EPOCHS", "MAX_TRAIN_EPOCHS")
launchers = launchers.replace('"best_budget_fraction"', '"best_step_fraction"')
launchers = launchers.replace('"budget_fraction"', '"step_fraction"')
launchers = replace_once(
    launchers,
    """def v48_step_cost(depth, head_mode, global_step):
    layer_idx = depth - 1 - (global_step % depth)
    k = K_LAST if layer_idx == depth - 1 else K_EARLY
""",
    """def v48_step_cost(depth, head_mode, global_step, epoch):
    layer_idx = depth - 1 - (global_step % depth)
    if epoch <= FASTSTART_EPOCHS:
        k = K_FAST_LAST if layer_idx == depth - 1 else K_FAST_EARLY
    else:
        k = K_LAST if layer_idx == depth - 1 else K_EARLY
""",
    "launcher dynamic K",
)
launchers = replace_once(
    launchers,
    "    checkpoints = [int(FORWARD_BUDGET * fraction) for fraction in CHECKPOINT_FRACTIONS]\n",
    "    checkpoints = list(CHECKPOINT_STEPS)\n",
    "launcher checkpoints",
)
launchers = replace_once(
    launchers,
    """        for x, y in train_loader_v48:
            next_loss_cost, next_replay = v48_step_cost(depth, head_mode, global_step)
            if trainer.forward_evals + next_loss_cost > FORWARD_BUDGET:
                done = True
                break
            x, y = x.to(DEVICE), y.to(DEVICE)
""",
    """        for x, y in train_loader_v48:
            if global_step >= TRAIN_STEPS:
                done = True
                break
            _, next_replay = v48_step_cost(depth, head_mode, global_step, epoch + 1)
            x, y = x.to(DEVICE), y.to(DEVICE)
""",
    "fixed-step stopping",
)
launchers = replace_once(
    launchers,
    "            while checkpoint_index < len(checkpoints) and trainer.forward_evals >= checkpoints[checkpoint_index]:\n",
    "            while checkpoint_index < len(checkpoints) and global_step >= checkpoints[checkpoint_index]:\n",
    "step checkpoint trigger",
)
launchers = replace_once(
    launchers,
    '"step_fraction": checkpoints[checkpoint_index] / FORWARD_BUDGET,\n',
    '"step_fraction": checkpoints[checkpoint_index] / TRAIN_STEPS,\n',
    "checkpoint fraction",
)
launchers = replace_once(
    launchers,
    '"step_fraction": trainer.forward_evals / FORWARD_BUDGET,\n',
    '"step_fraction": global_step / TRAIN_STEPS,\n',
    "final step fraction",
)
launchers = replace_once(
    launchers,
    '        f"budget={summary[\'logical_forward_evals\'] / FORWARD_BUDGET:.3f}"\n',
    '        f"steps={summary[\'steps_completed\']}/{TRAIN_STEPS}"\n',
    "run summary",
)
set_source(nb["cells"][6], launchers)

matrix = source(nb["cells"][7]).replace("v47", "v48").replace(
    "Registered matrix: common seeds, depths, and fixed Alopex budget",
    "Registered matrix: 1,000 updates per depth",
)
set_source(nb["cells"][7], matrix)

analysis = source(nb["cells"][8]).replace("fixed-budget diagnostics", "fixed-step diagnostics").replace(
    'print("v47 coordinate-head fixed-budget depth law")',
    'print("v48 v43-faststart depth feasibility: 1,000 updates per depth")',
)
set_source(nb["cells"][8], analysis)

plots = source(nb["cells"][9]).replace("v47", "v48").replace("RESULTS_V47_DIR", "RESULTS_V48_DIR")
plots = replace_once(
    plots,
    'axes[0].set_title(f"Depth law at {FORWARD_BUDGET:,} logical loss evaluations")\n',
    'axes[0].set_title(f"Depth feasibility at {TRAIN_STEPS:,} updates per depth")\n',
    "plot title",
)
plots = replace_once(
    plots,
    '        "forward_budget": FORWARD_BUDGET,\n',
    '        "train_steps": TRAIN_STEPS,\n        "checkpoint_steps": CHECKPOINT_STEPS,\n',
    "saved step config",
)
plots = replace_once(
    plots,
    """        "k_last": K_LAST,
        "k_early": K_EARLY,
""",
    """        "k_fast_last": K_FAST_LAST,
        "k_fast_early": K_FAST_EARLY,
        "k_settle_last": K_LAST,
        "k_settle_early": K_EARLY,
        "faststart_epochs": FASTSTART_EPOCHS,
""",
    "saved config",
)
set_source(nb["cells"][9], plots)

TARGET.write_text(json.dumps(nb, indent=1) + "\n")
print(f"Wrote {TARGET}")
