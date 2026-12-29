"""kairos-lm: 3:1 Gated DeltaNet + Deep-Floored Event-Clock Role-Split Hybrid LMs."""

from .clock_ops import (
    HAS_FLA,
    DeepFlooredRoleSplitClock,
    HeadRMSNorm,
    RMSNorm,
    SwiGLU,
    chunked_ema_prev_scan,
    dekker_60_4_qk_pack,
    run_unmodified_gdn,
)
from .model import (
    VALID_ARMS,
    KairosConfig,
    KairosGDNLayer,
    KairosLM,
    KairosSoftmaxLayer,
    default_config,
)

__all__ = [
    "HAS_FLA",
    "VALID_ARMS",
    "DeepFlooredRoleSplitClock",
    "HeadRMSNorm",
    "KairosConfig",
    "KairosGDNLayer",
    "KairosLM",
    "KairosSoftmaxLayer",
    "RMSNorm",
    "SwiGLU",
    "chunked_ema_prev_scan",
    "default_config",
    "dekker_60_4_qk_pack",
    "run_unmodified_gdn",
]
