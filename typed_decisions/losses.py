"""Soft-target KL divergence + optional Brier + optional ordinal expected-score MSE."""

from __future__ import annotations

import torch
import torch.nn as nn

from .heads import masked_log_softmax, masked_softmax


class TypedDecisionLoss(nn.Module):
    """Masked soft-label loss aligned directly with `LocalLLaMA/typed-decisions` metrics."""

    def __init__(self, brier_weight: float = 0.0, ordinal_weight: float = 0.0, eps: float = 1e-9):
        super().__init__()
        self.brier_weight = float(brier_weight)
        self.ordinal_weight = float(ordinal_weight)
        self.eps = float(eps)

    def forward(
        self,
        logits: torch.Tensor,
        gold_probs: torch.Tensor,
        q_type_ids: torch.Tensor,
        question_mask: torch.Tensor,
        option_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        opt_f = option_mask.float()
        q_f = question_mask.float()
        n_q = q_f.sum().clamp(min=1.0)

        g = gold_probs * opt_f
        log_p = masked_log_softmax(logits, option_mask, dim=-1)
        p = masked_softmax(logits, option_mask, dim=-1)

        # KL(g || p) = sum_c g_c * (log(g_c) - log(p_c)) for g_c > 0
        g_safe = torch.where(g > 0, g, torch.ones_like(g))
        kl_terms = torch.where(g > 0, g * (torch.log(g_safe.clamp(min=self.eps)) - log_p), torch.zeros_like(g))
        kl_per_q = kl_terms.sum(dim=-1) * q_f
        kl_loss = kl_per_q.sum() / n_q

        total = kl_loss
        stats: dict[str, float] = {"kl": float(kl_loss.detach().item())}

        if self.brier_weight > 0.0:
            brier_per_q = (((p - g) ** 2) * opt_f).sum(dim=-1) * q_f
            brier_loss = brier_per_q.sum() / n_q
            total = total + self.brier_weight * brier_loss
            stats["brier"] = float(brier_loss.detach().item())

        if self.ordinal_weight > 0.0:
            score_mask = question_mask & (q_type_ids == 2)
            if score_mask.any():
                c_dim = logits.size(-1)
                levels = torch.arange(c_dim, device=logits.device, dtype=logits.dtype).view(1, 1, c_dim)
                e_p = (p * levels * opt_f).sum(dim=-1)
                e_g = (g * levels * opt_f).sum(dim=-1)
                ord_sq = ((e_p - e_g) ** 2) * score_mask.float()
                ord_loss = ord_sq.sum() / score_mask.float().sum().clamp(min=1.0)
                total = total + self.ordinal_weight * ord_loss
                stats["ordinal_mse"] = float(ord_loss.detach().item())

        stats["total"] = float(total.detach().item())
        return total, stats
