"""Configuration dataclasses, GPU auto-profiling, and reproducible seeding."""

from __future__ import annotations

import os
import random
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

import numpy as np
import torch

BackboneKind = Literal["encoder", "causal"]

DEFAULT_ENCODER_BACKBONE = "jhu-clsp/ettin-encoder-400m"
DEFAULT_CAUSAL_BACKBONE = "Qwen/Qwen3.5-4B"


@dataclass
class GPUProfile:
    name: str
    vram_gb: float
    dtype: str  # "bfloat16" or "float16"
    tier: str   # "large_80gb" or "standard_24gb"
    encoder_train_bs: int
    encoder_grad_accum: int
    encoder_eval_bs: int
    causal_4b_train_bs: int
    causal_4b_grad_accum: int
    causal_4b_eval_bs: int
    causal_9b_train_bs: int
    causal_9b_grad_accum: int
    causal_9b_eval_bs: int


def detect_gpu_profile() -> GPUProfile:
    """Detect available GPU and return tuned batch-sizing profile.

    On A100 80GB / RTX PRO 6000 96GB (vram >= 70 GB), leverages spare VRAM
    for larger train/eval micro-batches while holding effective batch size at 16.
    """
    if not torch.cuda.is_available():
        return GPUProfile(
            name="cpu",
            vram_gb=0.0,
            dtype="float32",
            tier="cpu",
            encoder_train_bs=2,
            encoder_grad_accum=1,
            encoder_eval_bs=4,
            causal_4b_train_bs=1,
            causal_4b_grad_accum=1,
            causal_4b_eval_bs=2,
            causal_9b_train_bs=1,
            causal_9b_grad_accum=1,
            causal_9b_eval_bs=1,
        )

    props = torch.cuda.get_device_properties(0)
    vram_gb = props.total_memory / (1024 ** 3)
    bf16_ok = torch.cuda.is_bf16_supported()
    dtype = "bfloat16" if bf16_ok else "float16"

    if vram_gb >= 70.0:
        return GPUProfile(
            name=props.name,
            vram_gb=round(vram_gb, 1),
            dtype=dtype,
            tier="large_80gb",
            encoder_train_bs=16,
            encoder_grad_accum=1,
            encoder_eval_bs=64,
            causal_4b_train_bs=8,
            causal_4b_grad_accum=2,
            causal_4b_eval_bs=32,
            causal_9b_train_bs=4,
            causal_9b_grad_accum=4,
            causal_9b_eval_bs=16,
        )
    return GPUProfile(
        name=props.name,
        vram_gb=round(vram_gb, 1),
        dtype=dtype,
        tier="standard_24gb",
        encoder_train_bs=8,
        encoder_grad_accum=2,
        encoder_eval_bs=32,
        causal_4b_train_bs=2,
        causal_4b_grad_accum=8,
        causal_4b_eval_bs=8,
        causal_9b_train_bs=1,
        causal_9b_grad_accum=16,
        causal_9b_eval_bs=4,
    )


@dataclass
class HeadConfig:
    d_hidden: int = 256
    n_heads: int = 4
    n_layers: int = 2
    dropout: float = 0.1
    use_cross_question: bool = True


@dataclass
class LoRAConfigSpec:
    r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: list[str] | None = None  # None -> auto-detect text-trunk linear projections


@dataclass
class ModelConfig:
    backbone_name: str = DEFAULT_CAUSAL_BACKBONE
    backbone_kind: BackboneKind = "causal"
    max_length: int = 1536
    dtype: str = "bfloat16"
    gradient_checkpointing: bool = True
    trust_remote_code: bool = False
    head: HeadConfig = field(default_factory=HeadConfig)
    lora: LoRAConfigSpec = field(default_factory=LoRAConfigSpec)


@dataclass
class TrainingConfig:
    epochs: int = 8
    train_batch_size: int = 8
    grad_accum: int = 2
    eval_batch_size: int = 32
    backbone_lr: float = 1e-4
    head_lr_mult: float = 5.0
    weight_decay: float = 0.05
    warmup_ratio: float = 0.1
    max_grad_norm: float = 1.0
    ema_decay: float = 0.995
    brier_weight: float = 0.0
    ordinal_weight: float = 0.0
    permute_questions: bool = True
    permute_options: bool = True
    use_tta: bool = True
    seed: int = 42
    n_splits: int = 5
    num_workers: int = 2
    log_every: int = 10

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PipelineConfig:
    output_dir: str = "outputs/typed_decisions"
    hf_repo_id: str = "Jbed/typed-decisions-joint"
    dataset_name: str = "LocalLLaMA/typed-decisions"
    dataset_config: str = "all"
    n_splits: int = 5
    seed: int = 42
    encoder_backbone: str = DEFAULT_ENCODER_BACKBONE
    causal_backbone: str = DEFAULT_CAUSAL_BACKBONE
    head: HeadConfig = field(default_factory=HeadConfig)
    lora: LoRAConfigSpec = field(default_factory=LoRAConfigSpec)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def default_training_config_for_backbone(
    backbone_name: str,
    backbone_kind: BackboneKind,
    gpu_profile: GPUProfile | None = None,
    seed: int = 42,
) -> TrainingConfig:
    """Return sensible, VRAM-aware training defaults for encoder, 4B, or 9B backbones."""
    prof = gpu_profile or detect_gpu_profile()
    lower = backbone_name.lower()

    if backbone_kind == "encoder":
        return TrainingConfig(
            epochs=10,
            train_batch_size=prof.encoder_train_bs,
            grad_accum=prof.encoder_grad_accum,
            eval_batch_size=prof.encoder_eval_bs,
            backbone_lr=3e-5,
            head_lr_mult=10.0,
            weight_decay=0.05,
            warmup_ratio=0.1,
            ema_decay=0.99,
            permute_questions=True,
            permute_options=True,
            use_tta=False,  # bidirectional encoder already attends across all 5 questions
            seed=seed,
        )

    is_9b = any(tag in lower for tag in ("9b", "8b", "12b", "14b"))
    if is_9b:
        return TrainingConfig(
            epochs=6,
            train_batch_size=prof.causal_9b_train_bs,
            grad_accum=prof.causal_9b_grad_accum,
            eval_batch_size=prof.causal_9b_eval_bs,
            backbone_lr=1e-4,
            head_lr_mult=5.0,
            weight_decay=0.05,
            warmup_ratio=0.1,
            ema_decay=0.99,
            permute_questions=True,
            permute_options=True,
            use_tta=True,
            seed=seed,
        )

    return TrainingConfig(
        epochs=6,
        train_batch_size=prof.causal_4b_train_bs,
        grad_accum=prof.causal_4b_grad_accum,
        eval_batch_size=prof.causal_4b_eval_bs,
        backbone_lr=1.5e-4,
        head_lr_mult=5.0,
        weight_decay=0.05,
        warmup_ratio=0.1,
        ema_decay=0.99,
        permute_questions=True,
        permute_options=True,
        use_tta=True,
        seed=seed,
    )


def seed_everything(seed: int) -> None:
    """Set RNG seeds for reproducible experiments."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
