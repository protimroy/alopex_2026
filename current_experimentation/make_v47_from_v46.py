"""Build v47 by replacing only the strict v46 readout estimator."""

from __future__ import annotations

import json
import re
import textwrap
from pathlib import Path


ROOT = Path(__file__).parent
SOURCE = ROOT / "alopex_bia_v46_depth_scaling_law.ipynb"
TARGET = ROOT / "alopex_bia_v47_coordinate_head_depth_law.ipynb"


def lines(text: str) -> list[str]:
    return textwrap.dedent(text).lstrip("\n").splitlines(keepends=True)


notebook = json.loads(SOURCE.read_text())
for item in notebook["cells"]:
    if item["cell_type"] == "code":
        item["execution_count"] = None
        item["outputs"] = []

notebook["cells"][0]["source"] = lines(
    """
    # Alopex-BIA v47: Coordinate-Head Fixed-Budget Depth Scaling Law

    v47 is a controlled continuation of v46.  It preserves the residual
    architecture, hidden perturbation engine, per-layer BIA state, correlative
    memory, raw-evidence RMS normalizer, relative trust region, depths, seeds,
    and fixed logical loss budget.

    The only algorithmic change is the strict end-to-end gradient-free readout.
    Instead of a denominator-normalized Hadamard logit estimate, v47 probes each
    of MNIST's ten logits with an antithetic coordinate central difference and
    uses the raw loss-difference coefficient.  The BIA denominator remains a
    diagnostic and exploration-scale record, but does not distort this
    low-dimensional output-credit estimate.

    The registered comparison therefore isolates whether readout estimator
    variance and controller distortion caused the v46 strict-head depth-8
    terminal collapse.
    """
)

config = "".join(notebook["cells"][1]["source"])
config = config.replace("K_HEAD = 16", "K_HEAD = NUM_CLASSES")
config = config.replace('RESULTS_V46_DIR = "./results_v46"', 'RESULTS_V47_DIR = "./results_v47"')
config = config.replace("# v46 fixed-budget depth-law matrix", "# v47 fixed-budget depth-law matrix")
config += """

# ============================================================
# v47 strict readout intervention
# ============================================================
HEAD_ESTIMATOR = "coordinate_central_difference_raw"
"""
notebook["cells"][1]["source"] = lines(config)

trainer = "".join(notebook["cells"][5]["source"])
replacement = r'''
    @torch.no_grad()
    def _head_corr_update(self, h_last, y):
        # Strictly gradient-free coordinate central differences in the 10-logit
        # output space.  This has no analytic output derivative and no autograd.
        W = self.model.head.weight.data
        b = self.model.head.bias.data
        logits = F.linear(h_last, W, b)
        sigma = torch.clamp(HEAD_SIGMA_REL * logits.detach().pow(2).mean().sqrt(), min=HEAD_SIGMA_MIN)
        dirs = torch.eye(NUM_CLASSES, device=DEVICE, dtype=logits.dtype)
        logits_plus = logits.unsqueeze(0) + sigma * dirs.unsqueeze(1)
        logits_minus = logits.unsqueeze(0) - sigma * dirs.unsqueeze(1)
        loss_plus = batched_smoothed_ce(logits_plus, y, LABEL_SMOOTHING)
        loss_minus = batched_smoothed_ce(logits_minus, y, LABEL_SMOOTHING)
        delta = loss_minus - loss_plus
        self.den_head = DEN_BETA * self.den_head + (1 - DEN_BETA) * delta.abs().mean().clamp_min(1e-8)

        # Coordinate central differences are already a direct low-variance
        # estimate.  Keep BIA den as a diagnostic, not a nonlinear controller.
        q = delta / (2.0 * sigma + AB_EPS)
        G_logits = torch.einsum("kb,kc->bc", q, dirs) / NUM_CLASSES
        B = h_last.shape[0]
        dW = G_logits.t().matmul(h_last) / B
        db = G_logits.mean(dim=0)
        rho_corr, beta_scale, step_clip, _ = self._epoch_params(999)
        self.C_head_w.mul_(rho_corr).add_(dW, alpha=(1-rho_corr))
        self.C_head_b.mul_(rho_corr).add_(db, alpha=(1-rho_corr))
        self.S_head_w.mul_(beta_scale).addcmul_(dW, dW, value=(1-beta_scale))
        self.S_head_b.mul_(beta_scale).addcmul_(db, db, value=(1-beta_scale))
        step_w = LR_HEAD_CORR * self.C_head_w / (self.S_head_w.sqrt() + AB_EPS)
        step_b = LR_HEAD_CORR * self.C_head_b / (self.S_head_b.sqrt() + AB_EPS)
        step_w = self._limit_step(W, step_w, step_clip)
        step_b = self._limit_step(b, step_b, step_clip)
        W += step_w
        b += step_b
        self.forward_evals += 2 * NUM_CLASSES
        self.credit_log.append({"layer": self.num_hidden, "site": "head", "K": NUM_CLASSES,
                                "sigma": float(sigma.item()), "den": float(self.den_head.item()),
                                "mean_abs_delta": float(delta.abs().mean().item()),
                                "branch_rms": float(h_last.pow(2).mean().sqrt().item()),
                                "eligibility": 1.0,
                                "G_h_rms": float(G_logits.pow(2).mean().sqrt().item()),
                                "G_a_rms": float(G_logits.pow(2).mean().sqrt().item()),
                                "dW_rms": float(dW.pow(2).mean().sqrt().item()),
                                "step_w_rms": float(step_w.pow(2).mean().sqrt().item()),
                                "weight_rms": float(W.pow(2).mean().sqrt().item()),
                                "relative_step": float((step_w.pow(2).mean().sqrt() / (W.pow(2).mean().sqrt() + AB_EPS)).item())})
'''
pattern = (
    r"    @torch\.no_grad\(\)\n"
    r"    def _head_corr_update\(self, h_last, y\):.*?"
    r"(?=    @torch\.no_grad\(\)\n"
    r"    def _hidden_corr_update_layer)"
)
trainer, count = re.subn(pattern, replacement.lstrip("\n"), trainer, flags=re.S)
if count != 1:
    raise RuntimeError(f"expected one strict-head replacement, got {count}")
notebook["cells"][5]["source"] = lines(trainer)

for index in (6, 7, 8, 9):
    text = "".join(notebook["cells"][index]["source"])
    text = text.replace("v46", "v47").replace("V46", "V47")
    notebook["cells"][index]["source"] = lines(text)

notebook["cells"][8]["source"] = lines(
    "".join(notebook["cells"][8]["source"]).replace(
        'print("Fixed-budget Alopex depth law")',
        'print("v47 coordinate-head fixed-budget depth law")',
    )
)

TARGET.write_text(json.dumps(notebook, indent=1) + "\n")
print(f"Wrote {TARGET}")
