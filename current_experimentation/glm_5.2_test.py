import math
import numpy as np
import torch
import torch.nn.functional as F


@torch.no_grad()
def softmax_ce_head_energy_components(head, h, y, num_classes=10):
    logits = head(h)
    per_sample = F.cross_entropy(logits, y, reduction="none")

    global_energy = per_sample.mean()
    class_energy = torch.empty(num_classes, device=h.device, dtype=per_sample.dtype)
    class_present = torch.zeros(num_classes, device=h.device, dtype=torch.bool)

    for c in range(num_classes):
        mask = y == c
        if mask.any():
            class_energy[c] = per_sample[mask].mean()
            class_present[c] = True
        else:
            class_energy[c] = global_energy.detach()

    return global_energy, class_energy, class_present


class AlopexBMultiScalarHeadOptimizer:
    def __init__(
        self,
        head,
        *,
        delta_weight=9e-4,
        delta_bias=9e-4,
        lam=0.5,
        beta=2.0,
        delta_decay=1.0,
        delta_min_frac=1.0,
        eps=1e-12,
    ):
        self.head = head
        self.delta_weight = float(delta_weight)
        self.delta_bias = float(delta_bias)
        self.lam = float(lam)
        self.beta = float(beta)
        self.delta_decay = float(delta_decay)
        self.delta_min_frac = float(delta_min_frac)
        self.eps = float(eps)

        self.t = 0
        self.adam_t = 0

        self.prev_global_E = None
        self.prev_class_E = None
        self.denom_global = None
        self.denom_class = None

        self.weight_sign = self._random_sign_like(head.weight)
        self.bias_sign = self._random_sign_like(head.bias)

        self.weight_guide = torch.zeros_like(head.weight)
        self.bias_guide = torch.zeros_like(head.bias)

        self.weight_m = torch.zeros_like(head.weight)
        self.weight_v = torch.zeros_like(head.weight)
        self.bias_m = torch.zeros_like(head.bias)
        self.bias_v = torch.zeros_like(head.bias)

    def _random_sign_like(self, x):
        return torch.empty_like(x).bernoulli_(0.5).mul_(2).sub_(1)

    def reset_temporal_loss(self):
        self.prev_global_E = None
        self.prev_class_E = None
        self.denom_global = None
        self.denom_class = None

    def reset_guidance(self):
        self.weight_guide.zero_()
        self.bias_guide.zero_()

    def reset_momentum(self):
        self.weight_m.zero_()
        self.weight_v.zero_()
        self.bias_m.zero_()
        self.bias_v.zero_()
        self.adam_t = 0

    def clone_memory(self):
        return {
            "weight_sign": self.weight_sign.clone(),
            "bias_sign": self.bias_sign.clone(),
            "weight_guide": self.weight_guide.clone(),
            "bias_guide": self.bias_guide.clone(),
            "weight_m": self.weight_m.clone(),
            "weight_v": self.weight_v.clone(),
            "bias_m": self.bias_m.clone(),
            "bias_v": self.bias_v.clone(),
            "t": self.t,
            "adam_t": self.adam_t,
        }

    def load_memory(self, state):
        self.weight_sign.copy_(state["weight_sign"])
        self.bias_sign.copy_(state["bias_sign"])
        self.weight_guide.copy_(state["weight_guide"])
        self.bias_guide.copy_(state["bias_guide"])
        self.weight_m.copy_(state["weight_m"])
        self.weight_v.copy_(state["weight_v"])
        self.bias_m.copy_(state["bias_m"])
        self.bias_v.copy_(state["bias_v"])
        self.t = int(state["t"])
        self.adam_t = int(state["adam_t"])
        self.reset_temporal_loss()

    def _temporal_signals(self, global_E, class_E, class_present, credit_mode, class_signal_mix):
        global_float = float(global_E.item())
        class_E = class_E.detach().float()
        class_present = class_present.detach()

        if self.prev_global_E is None:
            self.prev_global_E = global_float
            self.prev_class_E = class_E.clone()
            return {
                "initial_step": True,
                "global_E": global_float,
                "used_global": None,
                "used_class": None,
                "delta_global": np.nan,
                "denom_global": np.nan,
                "class_present": class_present,
            }

        delta_global = global_float - self.prev_global_E
        abs_delta_global = abs(delta_global)

        if self.denom_global is None:
            self.denom_global = abs_delta_global
        else:
            self.denom_global = self.lam * abs_delta_global + (1.0 - self.lam) * self.denom_global

        used_global = torch.tensor(
            delta_global / (self.denom_global + self.eps),
            device=class_E.device,
            dtype=class_E.dtype,
        )

        used_class = None
        if credit_mode in {"class", "class_global_mix"}:
            delta_class = class_E - self.prev_class_E
            abs_delta_class = delta_class.abs()

            if self.denom_class is None:
                self.denom_class = abs_delta_class.clone()
            else:
                self.denom_class = torch.where(
                    class_present,
                    self.lam * abs_delta_class + (1.0 - self.lam) * self.denom_class,
                    self.denom_class,
                )

            used_class = delta_class / (self.denom_class + self.eps)
            used_class = torch.where(
                class_present,
                used_class,
                used_global.expand_as(used_class),
            )

            if credit_mode == "class_global_mix":
                mix = float(class_signal_mix)
                used_class = mix * used_class + (1.0 - mix) * used_global.expand_as(used_class)

        self.prev_global_E = global_float
        self.prev_class_E = class_E.clone()

        return {
            "initial_step": False,
            "global_E": global_float,
            "used_global": used_global,
            "used_class": used_class,
            "delta_global": float(delta_global),
            "denom_global": float(self.denom_global),
            "class_present": class_present,
        }

    def _signals_for_head(self, used_global, used_class, credit_mode):
        if credit_mode in {"class", "class_global_mix"} and used_class is not None:
            return used_class.view(-1, 1), used_class
        return used_global, used_global

    @torch.no_grad()
    def _update_tensor(
        self,
        p,
        prev_sign,
        guide,
        adam_m,
        adam_v,
        delta_scale,
        used_signal,
        *,
        guidance_mode,
        guidance_rho=0.90,
        guidance_beta=None,
        guide_clip=3.0,
        adam_beta1=0.80,
        adam_beta2=0.99,
        adam_eps=1e-8,
        adam_score_clip=1.0,
        adam_weight_decay=0.0,
        hybrid_alpha=0.50,
    ):
        if guidance_beta is None:
            guidance_beta = self.beta

        old_sign = prev_sign.clone()
        frac = max(self.delta_min_frac, self.delta_decay ** self.t)

        stats = {
            "guide_mean": np.nan,
            "guide_abs_mean": np.nan,
            "guide_std": np.nan,
            "p_plus_mean": np.nan,
            "p_plus_abs_minus_half": np.nan,
            "adam_m_abs_mean": np.nan,
            "adam_v_mean": np.nan,
            "instant_score_abs_mean": np.nan,
            "adam_score_abs_mean": np.nan,
            "hybrid_score_abs_mean": np.nan,
            "adam_clip_rate": np.nan,
        }

        if used_signal is None:
            next_sign = self._random_sign_like(p)
            p_plus = None

        elif guidance_mode == "immediate":
            p_plus = torch.sigmoid(-guidance_beta * prev_sign * used_signal)
            next_sign = torch.where(
                torch.rand_like(p) < p_plus,
                torch.ones_like(p),
                -torch.ones_like(p),
            )

        elif guidance_mode == "eligibility":
            instant_plus_score = -prev_sign * used_signal
            guide.mul_(guidance_rho).add_(instant_plus_score, alpha=1.0 - guidance_rho)
            guide.clamp_(min=-guide_clip, max=guide_clip)

            p_plus = torch.sigmoid(guidance_beta * guide)
            next_sign = torch.where(
                torch.rand_like(p) < p_plus,
                torch.ones_like(p),
                -torch.ones_like(p),
            )

            gf = guide.float()
            stats["guide_mean"] = float(gf.mean().item())
            stats["guide_abs_mean"] = float(gf.abs().mean().item())
            stats["guide_std"] = float(gf.std(unbiased=False).item())

        elif guidance_mode in {"adamw_sign", "hybrid_sign"}:
            pseudo_grad = (prev_sign * used_signal).detach().float()
            instant_score = (-prev_sign * used_signal).detach().float()

            adam_m.mul_(adam_beta1).add_(pseudo_grad, alpha=1.0 - adam_beta1)
            adam_v.mul_(adam_beta2).addcmul_(pseudo_grad, pseudo_grad, value=1.0 - adam_beta2)

            bc1 = 1.0 - adam_beta1 ** max(self.adam_t, 1)
            bc2 = 1.0 - adam_beta2 ** max(self.adam_t, 1)

            m_hat = adam_m / max(bc1, self.eps)
            v_hat = adam_v / max(bc2, self.eps)

            adam_score = -m_hat / (v_hat.sqrt() + adam_eps)

            if guidance_mode == "hybrid_sign":
                raw_score = hybrid_alpha * instant_score + (1.0 - hybrid_alpha) * adam_score
            else:
                raw_score = adam_score

            stats["adam_clip_rate"] = float((raw_score.abs() > adam_score_clip).float().mean().item())

            score = raw_score.clamp(min=-adam_score_clip, max=adam_score_clip)
            p_plus = torch.sigmoid(guidance_beta * score)

            next_sign = torch.where(
                torch.rand_like(p) < p_plus,
                torch.ones_like(p),
                -torch.ones_like(p),
            )

            if adam_weight_decay:
                decay = max(0.0, 1.0 - delta_scale * frac * adam_weight_decay)
                p.mul_(decay)

            stats["adam_m_abs_mean"] = float(adam_m.float().abs().mean().item())
            stats["adam_v_mean"] = float(adam_v.float().mean().item())
            stats["instant_score_abs_mean"] = float(instant_score.abs().mean().item())
            stats["adam_score_abs_mean"] = float(adam_score.clamp(-adam_score_clip, adam_score_clip).abs().mean().item())
            stats["hybrid_score_abs_mean"] = float(score.abs().mean().item())

        else:
            raise ValueError(f"Unknown guidance_mode: {guidance_mode}")

        delta = delta_scale * frac * next_sign
        p.add_(delta)

        if p_plus is not None:
            pf = p_plus.float()
            stats["p_plus_mean"] = float(pf.mean().item())
            stats["p_plus_abs_minus_half"] = float((pf - 0.5).abs().mean().item())

        plus_rate = float((next_sign > 0).float().mean().item())
        same_rate = float((next_sign == old_sign).float().mean().item()) if used_signal is not None else np.nan

        prev_sign.copy_(next_sign)

        stats.update(
            {
                "active_count": int(p.numel()),
                "step_norm_sq": float(delta.float().square().sum().item()),
                "plus_rate": plus_rate,
                "same_rate": same_rate,
            }
        )
        return stats

    def _weighted_mean(self, updates, key):
        vals = [(u[key], u["active_count"]) for u in updates if not np.isnan(u[key])]
        if not vals:
            return np.nan
        total = sum(w for _, w in vals)
        return float(sum(v * w for v, w in vals) / max(total, 1))

    def _summarize_updates(self, updates):
        out = {
            "active_count": int(sum(u["active_count"] for u in updates)),
            "step_norm_l2": math.sqrt(sum(u["step_norm_sq"] for u in updates)),
        }

        for key in [
            "plus_rate",
            "same_rate",
            "guide_mean",
            "guide_abs_mean",
            "guide_std",
            "p_plus_mean",
            "p_plus_abs_minus_half",
            "adam_m_abs_mean",
            "adam_v_mean",
            "instant_score_abs_mean",
            "adam_score_abs_mean",
            "hybrid_score_abs_mean",
            "adam_clip_rate",
        ]:
            out[key] = self._weighted_mean(updates, key)

        return out

    @torch.no_grad()
    def step(
        self,
        h_signal,
        y_signal,
        *,
        credit_mode="global",
        class_signal_mix=1.0,
        guidance_mode="immediate",
        guidance_rho=0.90,
        guidance_beta=None,
        guide_clip=3.0,
        adam_beta1=0.80,
        adam_beta2=0.99,
        adam_eps=1e-8,
        adam_score_clip=1.0,
        adam_weight_decay=0.0,
        hybrid_alpha=0.50,
    ):
        global_E, class_E, class_present = softmax_ce_head_energy_components(
            self.head,
            h_signal,
            y_signal,
            num_classes=self.head.out_features,
        )

        temporal = self._temporal_signals(
            global_E,
            class_E,
            class_present,
            credit_mode,
            class_signal_mix,
        )

        if guidance_mode in {"adamw_sign", "hybrid_sign"} and not temporal["initial_step"]:
            self.adam_t += 1

        weight_signal, bias_signal = self._signals_for_head(
            temporal["used_global"],
            temporal["used_class"],
            credit_mode,
        )

        update_kwargs = dict(
            guidance_mode=guidance_mode,
            guidance_rho=guidance_rho,
            guidance_beta=guidance_beta,
            guide_clip=guide_clip,
            adam_beta1=adam_beta1,
            adam_beta2=adam_beta2,
            adam_eps=adam_eps,
            adam_score_clip=adam_score_clip,
            adam_weight_decay=adam_weight_decay,
            hybrid_alpha=hybrid_alpha,
        )

        weight_stats = self._update_tensor(
            self.head.weight,
            self.weight_sign,
            self.weight_guide,
            self.weight_m,
            self.weight_v,
            self.delta_weight,
            weight_signal,
            **update_kwargs,
        )

        bias_stats = self._update_tensor(
            self.head.bias,
            self.bias_sign,
            self.bias_guide,
            self.bias_m,
            self.bias_v,
            self.delta_bias,
            bias_signal,
            **update_kwargs,
        )

        self.t += 1

        updates = [weight_stats, bias_stats]

        if temporal["used_class"] is not None:
            present_values = temporal["used_class"][temporal["class_present"]].detach().float()
            class_signal_mean = float(present_values.mean().item())
            class_signal_std = float(present_values.std(unbiased=False).item())
            class_signal_min = float(present_values.min().item())
            class_signal_max = float(present_values.max().item())
        else:
            class_signal_mean = np.nan
            class_signal_std = np.nan
            class_signal_min = np.nan
            class_signal_max = np.nan

        return {
            "signal_loss": temporal["global_E"],
            "delta_e": temporal["delta_global"],
            "denom": temporal["denom_global"],
            "used_signal": (
                np.nan
                if temporal["used_global"] is None
                else float(temporal["used_global"].item())
            ),
            "class_signal_mean": class_signal_mean,
            "class_signal_std": class_signal_std,
            "class_signal_min": class_signal_min,
            "class_signal_max": class_signal_max,
            **self._summarize_updates(updates),
        }
```