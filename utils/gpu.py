"""GPU detection and training-parameter recommendations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


KnownGpu = Literal["T4", "P100", "V100", "L4", "A100", "RTX3090", "RTX4090", "CPU", "UNKNOWN"]


@dataclass(frozen=True)
class DeviceProfile:
    """Runtime profile used to tune training defaults."""

    device: str
    gpu_name: str
    known_gpu: KnownGpu
    total_memory_gb: float
    batch_size: int
    gradient_accumulation_steps: int
    mixed_precision: str
    num_workers: int


def _classify_gpu(name: str) -> KnownGpu:
    normalized = name.upper().replace(" ", "")
    if "T4" in normalized:
        return "T4"
    if "P100" in normalized:
        return "P100"
    if "V100" in normalized:
        return "V100"
    if "L4" in normalized:
        return "L4"
    if "A100" in normalized:
        return "A100"
    if "3090" in normalized:
        return "RTX3090"
    if "4090" in normalized:
        return "RTX4090"
    return "UNKNOWN"


def detect_device_profile() -> DeviceProfile:
    """Detect CUDA hardware and derive conservative training defaults."""
    try:
        import torch

        if not torch.cuda.is_available():
            return DeviceProfile("cpu", "CPU", "CPU", 0.0, 1, 8, "no", 2)
        props = torch.cuda.get_device_properties(0)
        name = props.name
        memory_gb = props.total_memory / (1024**3)
        known = _classify_gpu(name)
        if memory_gb >= 70:
            batch, accum = 16, 1
        elif memory_gb >= 40:
            batch, accum = 12, 1
        elif memory_gb >= 22:
            batch, accum = 8, 2
        elif memory_gb >= 14:
            batch, accum = 4, 4
        else:
            batch, accum = 2, 8
        bf16_supported = bool(getattr(torch.cuda, "is_bf16_supported", lambda: False)())
        mixed_precision = "bf16" if bf16_supported and known in {"A100", "RTX4090", "L4"} else "fp16"
        return DeviceProfile("cuda", name, known, memory_gb, batch, accum, mixed_precision, 4)
    except Exception:
        return DeviceProfile("cpu", "CPU", "CPU", 0.0, 1, 8, "no", 2)

