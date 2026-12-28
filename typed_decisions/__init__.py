"""5-fold CV, single-checkpoint LoRA soup/refit, and 2-family ensemble pipeline for LocalLLaMA/typed-decisions."""

from .config import (
    GPUProfile,
    HeadConfig,
    LoRAConfigSpec,
    ModelConfig,
    PipelineConfig,
    TrainingConfig,
    detect_gpu_profile,
    seed_everything,
)
from .metrics import (
    compute_ece,
    evaluate_predictions,
    paired_case_bootstrap,
    rescore_predictions_jsonl,
    score_one,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "GPUProfile",
    "HeadConfig",
    "LoRAConfigSpec",
    "ModelConfig",
    "PipelineConfig",
    "TrainingConfig",
    "detect_gpu_profile",
    "seed_everything",
    "score_one",
    "compute_ece",
    "evaluate_predictions",
    "paired_case_bootstrap",
    "rescore_predictions_jsonl",
]
