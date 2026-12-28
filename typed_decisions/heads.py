"""Single-pass BilinearOptionPointer + CrossQuestionSetEncoder residual head.

Adapted from `structured-decision-layers/structured_decisions/heads.py` to be
completely self-contained, option-order invariant, and schema-general.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

NEG_INF = -1e9


def masked_log_softmax(logits: torch.Tensor, mask: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Numerically safe log-softmax over valid positions; masked entries return 0.0."""
    has_valid = mask.any(dim=dim, keepdim=True)
    safe_mask = torch.where(has_valid, mask, torch.ones_like(mask))
    masked_logits = logits.masked_fill(~safe_mask, NEG_INF)
    lsm = F.log_softmax(masked_logits, dim=dim)
    return torch.where(mask, lsm, torch.zeros_like(lsm))


def masked_softmax(logits: torch.Tensor, mask: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Numerically safe softmax over valid positions; masked entries return exact 0.0."""
    has_valid = mask.any(dim=dim, keepdim=True)
    safe_mask = torch.where(has_valid, mask, torch.ones_like(mask))
    masked_logits = logits.masked_fill(~safe_mask, NEG_INF)
    probs = F.softmax(masked_logits, dim=dim)
    return torch.where(mask, probs, torch.zeros_like(probs))


def _zero_init_linear(in_dim: int, out_dim: int) -> nn.Linear:
    lin = nn.Linear(in_dim, out_dim)
    nn.init.zeros_(lin.weight)
    nn.init.zeros_(lin.bias)
    return lin


class BilinearOptionPointer(nn.Module):
    """Order-invariant unary scorer over `(h_dec, h_opt, q_type_id)`."""

    def __init__(self, d_model: int, d_hidden: int = 256, dropout: float = 0.1):
        super().__init__()
        self.d_hidden = d_hidden
        self.q_type_emb = nn.Embedding(3, d_hidden)  # 0=noul, 1=choice, 2=score
        self.q_proj = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_hidden),
            nn.LayerNorm(d_hidden),
        )
        self.k_proj = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_hidden),
            nn.LayerNorm(d_hidden),
        )
        self.pair_mlp = nn.Sequential(
            nn.Linear(3 * d_hidden, d_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_hidden, 1),
        )

    def forward(
        self,
        h_dec: torch.Tensor,
        h_opt: torch.Tensor,
        q_type_ids: torch.Tensor,
        question_mask: torch.Tensor,
        option_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Return masked unary logits `[B, Q, C]`."""
        q_vec = self.q_proj(h_dec) + self.q_type_emb(q_type_ids.clamp(0, 2))
        q_vec = q_vec * question_mask.float().unsqueeze(-1)
        k_vec = self.k_proj(h_opt) * option_mask.float().unsqueeze(-1)

        q_exp = q_vec.unsqueeze(2).expand_as(k_vec)
        dot = (q_exp * k_vec).sum(dim=-1) / math.sqrt(self.d_hidden)
        mlp_in = torch.cat([q_exp, k_vec, q_exp * k_vec], dim=-1)
        mlp_score = self.pair_mlp(mlp_in).squeeze(-1)

        logits = dot + mlp_score
        return logits.masked_fill(~option_mask, NEG_INF)


class SharedOptionBottleneck(nn.Module):
    """Probability-aware, permutation-equivariant projection of `(h_dec, h_opt, u)` states."""

    def __init__(self, d_model: int, d_hidden: int = 256):
        super().__init__()
        self.w_opt = nn.Linear(d_model, d_hidden)
        self.w_dec = nn.Linear(d_model, d_hidden)
        self.w_u = nn.Linear(1, d_hidden)
        self.w_p = nn.Linear(1, d_hidden)
        self.norm_opt = nn.LayerNorm(d_hidden)
        self.w_pool = nn.Linear(2 * d_hidden, d_hidden)
        self.norm_q = nn.LayerNorm(d_hidden)

    def forward(
        self,
        unary_logits: torch.Tensor,
        h_dec: torch.Tensor,
        h_opt: torch.Tensor,
        option_mask: torch.Tensor,
        question_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(z_opt [B,Q,C,H], z_q [B,Q,H], base_probs [B,Q,C])`."""
        opt_f = option_mask.float()
        q_f = question_mask.float()

        base_probs = masked_softmax(unary_logits, option_mask, dim=-1)
        u_clean = torch.where(option_mask, unary_logits, torch.zeros_like(unary_logits)).clamp(-20.0, 20.0)
        n_opts = opt_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
        u_mean = (u_clean * opt_f).sum(dim=-1, keepdim=True) / n_opts
        u_centered = (u_clean - u_mean) * opt_f

        h_opt_clean = h_opt * opt_f.unsqueeze(-1)
        h_dec_clean = h_dec * q_f.unsqueeze(-1)

        z_opt = (
            self.w_opt(h_opt_clean)
            + self.w_dec(h_dec_clean).unsqueeze(2)
            + self.w_u(u_centered.unsqueeze(-1))
            + self.w_p(base_probs.unsqueeze(-1))
        )
        z_opt = self.norm_opt(z_opt) * opt_f.unsqueeze(-1)

        # Option-order-invariant pooling -> question summary
        z_prob = (base_probs.unsqueeze(-1) * z_opt).sum(dim=2)
        z_mean = z_opt.sum(dim=2) / n_opts
        z_q = self.norm_q(self.w_pool(torch.cat([z_prob, z_mean], dim=-1))) * q_f.unsqueeze(-1)
        return z_opt, z_q, base_probs


class CrossQuestionSetEncoder(nn.Module):
    """Permutation-equivariant bidirectional Transformer across parallel question slots."""

    def __init__(self, d_hidden: int = 256, n_heads: int = 4, n_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=d_hidden,
            nhead=n_heads,
            dim_feedforward=4 * d_hidden,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers, enable_nested_tensor=False)

    def forward(self, z_q: torch.Tensor, question_mask: torch.Tensor) -> torch.Tensor:
        has_any = question_mask.any(dim=1, keepdim=True)
        safe_mask = torch.where(has_any, question_mask, torch.ones_like(question_mask))
        out = self.encoder(z_q, src_key_padding_mask=~safe_mask)
        return out * question_mask.float().unsqueeze(-1)


class JointTypedDecisionHead(nn.Module):
    """Unary bilinear pointer + zero-initialized residual cross-question Set Transformer."""

    def __init__(
        self,
        d_model: int,
        d_hidden: int = 256,
        n_heads: int = 4,
        n_layers: int = 2,
        dropout: float = 0.1,
        use_cross_question: bool = True,
    ):
        super().__init__()
        self.use_cross_question = use_cross_question
        self.pointer = BilinearOptionPointer(d_model=d_model, d_hidden=d_hidden, dropout=dropout)

        if use_cross_question:
            self.bottleneck = SharedOptionBottleneck(d_model=d_model, d_hidden=d_hidden)
            self.set_encoder = CrossQuestionSetEncoder(
                d_hidden=d_hidden, n_heads=n_heads, n_layers=n_layers, dropout=dropout
            )
            self.delta_mlp = nn.Sequential(
                nn.Linear(2 * d_hidden, d_hidden),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            self.delta_out = _zero_init_linear(d_hidden, 1)

    def forward(
        self,
        h_dec: torch.Tensor,
        h_opt: torch.Tensor,
        q_type_ids: torch.Tensor,
        question_mask: torch.Tensor,
        option_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(logits [B, Q, C], unary_logits [B, Q, C])`."""
        unary_logits = self.pointer(h_dec, h_opt, q_type_ids, question_mask, option_mask)
        if not self.use_cross_question:
            return unary_logits, unary_logits

        z_opt, z_q, _ = self.bottleneck(unary_logits, h_dec, h_opt, option_mask, question_mask)
        z_ctx = self.set_encoder(z_q, question_mask)
        z_ctx_exp = z_ctx.unsqueeze(2).expand_as(z_opt)
        delta_h = self.delta_mlp(torch.cat([z_opt, z_ctx_exp], dim=-1))
        delta = self.delta_out(delta_h).squeeze(-1) * option_mask.float()
        logits = (unary_logits + delta).masked_fill(~option_mask, NEG_INF)
        return logits, unary_logits
