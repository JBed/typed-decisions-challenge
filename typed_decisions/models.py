"""Unified wrapper for bidirectional encoders and causal text trunks + LoRA soup merger."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn

from .config import BackboneKind, HeadConfig, LoRAConfigSpec, ModelConfig
from .heads import JointTypedDecisionHead

PREFERRED_LINEAR_SUFFIXES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
    # Qwen3.5 Gated DeltaNet / hybrid linear attention projections
    "in_proj_qkv",
    "in_proj_z",
    "in_proj_b",
    "in_proj_a",
    "out_proj",
)


def _dtype_from_str(dtype_str: str) -> torch.dtype:
    return {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }.get(dtype_str.lower(), torch.bfloat16)


def detect_lora_target_modules(trunk: nn.Module) -> list[str]:
    """Auto-detect linear projection leaf module names inside a transformer text trunk."""
    found: set[str] = set()
    for name, module in trunk.named_modules():
        if isinstance(module, nn.Linear):
            leaf = name.split(".")[-1]
            if leaf in PREFERRED_LINEAR_SUFFIXES:
                found.add(leaf)
    if found:
        return sorted(found)
    # Fallback for unusual architectures: skip norms/embeddings/lm_head
    fallback: set[str] = set()
    for name, module in trunk.named_modules():
        if isinstance(module, nn.Linear):
            leaf = name.split(".")[-1]
            if leaf not in ("lm_head", "embed_tokens", "classifier"):
                fallback.add(leaf)
    return sorted(fallback)


def extract_text_trunk(raw_model: nn.Module) -> nn.Module:
    """Extract only the text transformer trunk (drops unused vision towers & lm_head)."""
    # Multimodal Qwen3_5ForConditionalGeneration -> model.language_model
    inner = getattr(raw_model, "model", None)
    if inner is not None and hasattr(inner, "language_model"):
        trunk = inner.language_model
        # Release vision tower & lm_head references if present
        for attr in ("visual", "vision_tower", "lm_head"):
            if hasattr(raw_model, attr):
                delattr(raw_model, attr)
        if hasattr(inner, "visual"):
            delattr(inner, "visual")
        return trunk

    # Qwen3_5Model -> language_model
    if hasattr(raw_model, "language_model"):
        trunk = raw_model.language_model
        if hasattr(raw_model, "visual"):
            delattr(raw_model, "visual")
        return trunk

    # Standard CausalLM (Qwen3ForCausalLM, Qwen2ForCausalLM, etc.) -> .model
    if inner is not None and hasattr(raw_model, "lm_head"):
        delattr(raw_model, "lm_head")
        return inner

    # Pure encoder (ModernBertModel, AutoModel)
    return raw_model


def _infer_hidden_size(trunk: nn.Module, fallback_cfg: Any = None) -> int:
    cfg = getattr(trunk, "config", None) or fallback_cfg
    for obj in (cfg, getattr(cfg, "text_config", None)):
        if obj is not None and getattr(obj, "hidden_size", None) is not None:
            return int(obj.hidden_size)
    raise ValueError("Could not determine backbone hidden_size from config.")


class TypedDecisionModel(nn.Module):
    """Single-pass backbone + `JointTypedDecisionHead` returning all 5 question logits."""

    def __init__(
        self,
        backbone: nn.Module,
        d_model: int,
        head_config: HeadConfig,
        backbone_kind: BackboneKind = "causal",
        backbone_name: str = "custom",
        is_peft: bool = False,
    ):
        super().__init__()
        self.backbone = backbone
        self.d_model = d_model
        self.head_config = head_config
        self.backbone_kind = backbone_kind
        self.backbone_name = backbone_name
        self.is_peft = is_peft
        self.head = JointTypedDecisionHead(
            d_model=d_model,
            d_hidden=head_config.d_hidden,
            n_heads=head_config.n_heads,
            n_layers=head_config.n_layers,
            dropout=head_config.dropout,
            use_cross_question=head_config.use_cross_question,
        )

    @classmethod
    def from_model_config(cls, cfg: ModelConfig, device: torch.device | str | None = None) -> "TypedDecisionModel":
        from transformers import AutoConfig, AutoModel

        dtype = _dtype_from_str(cfg.dtype)
        raw_cfg = AutoConfig.from_pretrained(cfg.backbone_name, trust_remote_code=cfg.trust_remote_code)

        # Load text trunk cleanly with transformers
        load_kwargs: dict[str, Any] = {
            "trust_remote_code": cfg.trust_remote_code,
        }
        if cfg.dtype != "float32":
            load_kwargs["torch_dtype"] = dtype

        if cfg.backbone_kind == "encoder":
            trunk = AutoModel.from_pretrained(cfg.backbone_name, **load_kwargs)
            d_model = _infer_hidden_size(trunk, raw_cfg)
            if cfg.gradient_checkpointing and hasattr(trunk, "gradient_checkpointing_enable"):
                trunk.gradient_checkpointing_enable()
            model = cls(
                backbone=trunk,
                d_model=d_model,
                head_config=cfg.head,
                backbone_kind="encoder",
                backbone_name=cfg.backbone_name,
                is_peft=False,
            )
        else:
            raw_model = AutoModel.from_pretrained(cfg.backbone_name, **load_kwargs)
            trunk = extract_text_trunk(raw_model)
            d_model = _infer_hidden_size(trunk, raw_cfg)
            if hasattr(trunk, "config") and hasattr(trunk.config, "use_cache"):
                trunk.config.use_cache = False
            if cfg.gradient_checkpointing and hasattr(trunk, "gradient_checkpointing_enable"):
                trunk.gradient_checkpointing_enable()

            from peft import LoraConfig, get_peft_model

            targets = cfg.lora.target_modules or detect_lora_target_modules(trunk)
            lora_cfg = LoraConfig(
                r=cfg.lora.r,
                lora_alpha=cfg.lora.lora_alpha,
                lora_dropout=cfg.lora.lora_dropout,
                target_modules=targets,
                bias="none",
            )
            peft_trunk = get_peft_model(trunk, lora_cfg)
            model = cls(
                backbone=peft_trunk,
                d_model=d_model,
                head_config=cfg.head,
                backbone_kind="causal",
                backbone_name=cfg.backbone_name,
                is_peft=True,
            )

        if device is not None:
            model.backbone.to(device)
            model.head.to(device=device, dtype=torch.float32)
        return model

    def _run_backbone(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        kwargs: dict[str, Any] = {"input_ids": input_ids, "attention_mask": attention_mask}
        # Skip KV cache during training/single-pass scoring
        try:
            out = self.backbone(**kwargs, use_cache=False)
        except TypeError:
            out = self.backbone(**kwargs)
        return out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        dec_pos: torch.Tensor,
        opt_pos: torch.Tensor,
        q_type_ids: torch.Tensor,
        question_mask: torch.Tensor,
        option_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self._run_backbone(input_ids, attention_mask)  # [B, L, D]
        bsz, _, dim = hidden.shape
        n_q = dec_pos.size(1)
        n_c = opt_pos.size(2)

        dec_idx = dec_pos.unsqueeze(-1).expand(bsz, n_q, dim)
        h_dec = torch.gather(hidden, dim=1, index=dec_idx).float()  # [B, Q, D]

        opt_flat = opt_pos.view(bsz, n_q * n_c).unsqueeze(-1).expand(bsz, n_q * n_c, dim)
        h_opt = torch.gather(hidden, dim=1, index=opt_flat).view(bsz, n_q, n_c, dim).float()  # [B, Q, C, D]

        return self.head(h_dec, h_opt, q_type_ids, question_mask, option_mask)

    def save_checkpoint(self, save_dir: str | Path, extra_meta: dict[str, Any] | None = None) -> None:
        """Save trainable adapter/encoder weights, decision head, and metadata."""
        out = Path(save_dir)
        out.mkdir(parents=True, exist_ok=True)
        if self.is_peft:
            self.backbone.save_pretrained(str(out / "lora_adapter"))
        else:
            torch.save(self.backbone.state_dict(), out / "encoder_state.pt")
        torch.save(self.head.state_dict(), out / "decision_head.pt")
        meta = {
            "backbone_name": self.backbone_name,
            "backbone_kind": self.backbone_kind,
            "d_model": self.d_model,
            "is_peft": self.is_peft,
            "head_config": self.head_config.__dict__,
        }
        if extra_meta:
            meta.update(extra_meta)
        (out / "model_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    def load_checkpoint(self, load_dir: str | Path, map_location: str | torch.device = "cpu") -> dict[str, Any]:
        """Load saved adapter/encoder weights and decision head into an initialized model."""
        src = Path(load_dir)
        meta = json.loads((src / "model_meta.json").read_text(encoding="utf-8"))
        head_state = torch.load(src / "decision_head.pt", map_location=map_location, weights_only=True)
        self.head.load_state_dict(head_state, strict=True)
        if self.is_peft:
            from peft import set_peft_model_state_dict
            from safetensors.torch import load_file

            adapter_dir = src / "lora_adapter"
            sf_path = adapter_dir / "adapter_model.safetensors"
            bin_path = adapter_dir / "adapter_model.bin"
            if sf_path.exists():
                state = load_file(str(sf_path), device=str(map_location))
            else:
                state = torch.load(bin_path, map_location=map_location, weights_only=True)
            set_peft_model_state_dict(self.backbone, state)
        else:
            enc_state = torch.load(src / "encoder_state.pt", map_location=map_location, weights_only=True)
            self.backbone.load_state_dict(enc_state, strict=True)
        return meta


def average_checkpoint_soup(
    checkpoint_dirs: Sequence[str | Path],
    out_dir: str | Path,
    weights: Sequence[float] | None = None,
) -> Path:
    """Average LoRA adapters (or encoder weights) + decision heads into a single fast checkpoint."""
    dirs = [Path(d) for d in checkpoint_dirs]
    if not dirs:
        raise ValueError("checkpoint_dirs must be non-empty")
    if weights is None:
        w = [1.0 / len(dirs)] * len(dirs)
    else:
        s = sum(weights)
        w = [float(x) / s for x in weights]

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((dirs[0] / "model_meta.json").read_text(encoding="utf-8"))

    # Average decision head
    avg_head: dict[str, torch.Tensor] = {}
    for d, wi in zip(dirs, w):
        sd = torch.load(d / "decision_head.pt", map_location="cpu", weights_only=True)
        for k, v in sd.items():
            vf = v.float() * wi
            avg_head[k] = vf if k not in avg_head else avg_head[k] + vf
    torch.save(avg_head, out / "decision_head.pt")

    if meta.get("is_peft", False):
        from safetensors.torch import load_file, save_file

        adapter_out = out / "lora_adapter"
        adapter_out.mkdir(parents=True, exist_ok=True)
        # Copy adapter_config.json
        shutil.copy2(dirs[0] / "lora_adapter" / "adapter_config.json", adapter_out / "adapter_config.json")

        avg_adapter: dict[str, torch.Tensor] = {}
        first_dtype: dict[str, torch.dtype] = {}
        for d, wi in zip(dirs, w):
            sf_path = d / "lora_adapter" / "adapter_model.safetensors"
            bin_path = d / "lora_adapter" / "adapter_model.bin"
            if sf_path.exists():
                sd = load_file(str(sf_path), device="cpu")
            else:
                sd = torch.load(bin_path, map_location="cpu", weights_only=True)
            for k, v in sd.items():
                if k not in first_dtype:
                    first_dtype[k] = v.dtype
                vf = v.float() * wi
                avg_adapter[k] = vf if k not in avg_adapter else avg_adapter[k] + vf
        avg_adapter = {k: v.to(first_dtype[k]) for k, v in avg_adapter.items()}
        save_file(avg_adapter, str(adapter_out / "adapter_model.safetensors"))
    else:
        avg_enc: dict[str, torch.Tensor] = {}
        first_dtype = {}
        for d, wi in zip(dirs, w):
            sd = torch.load(d / "encoder_state.pt", map_location="cpu", weights_only=True)
            for k, v in sd.items():
                if k not in first_dtype:
                    first_dtype[k] = v.dtype
                if v.is_floating_point():
                    vf = v.float() * wi
                    avg_enc[k] = vf if k not in avg_enc else avg_enc[k] + vf
                elif k not in avg_enc:
                    avg_enc[k] = v.clone()
        avg_enc = {k: v.to(first_dtype[k]) if v.is_floating_point() else v for k, v in avg_enc.items()}
        torch.save(avg_enc, out / "encoder_state.pt")

    meta["soup_sources"] = [str(d) for d in dirs]
    meta["soup_weights"] = w
    (out / "model_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return out
