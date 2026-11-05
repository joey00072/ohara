"""Optimizers: MuonAdamW (Muon + AdamW), distributed Muon, QK-clip and the group builders."""

from .adamw import build_adamw
from .builders import build_adamh, build_muon_adamw, build_muonh_adamh
from .muon import (
    MAX_NS_STEPS,
    POLAR_EXPRESS_COEFFICIENTS,
    POLAR_EXPRESS_COEFFICIENTS_8,
    MuonAdamW,
    polar_express,
    polar_express_coefficients,
)
from .qk_clip import QKClip, QKClipTarget, max_attention_logits

__all__ = [
    "MAX_NS_STEPS",
    "POLAR_EXPRESS_COEFFICIENTS",
    "POLAR_EXPRESS_COEFFICIENTS_8",
    "MuonAdamW",
    "QKClip",
    "QKClipTarget",
    "build_adamh",
    "build_adamw",
    "build_muon_adamw",
    "build_muonh_adamh",
    "max_attention_logits",
    "polar_express",
    "polar_express_coefficients",
]
