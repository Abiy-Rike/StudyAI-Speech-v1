"""Model export helpers for PyTorch, TorchScript, ONNX, and GGUF notes."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def export_pytorch(model: Any, output_path: str | Path) -> Path:
    """Save a PyTorch model state dictionary."""
    import torch

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), target)
    return target


def export_torchscript(model: Any, example_inputs: Any, output_path: str | Path) -> Path:
    """Export a model to TorchScript by tracing example inputs."""
    import torch

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    model.eval()
    traced = torch.jit.trace(model, example_inputs)
    traced.save(str(target))
    return target


def export_onnx(model: Any, example_inputs: Any, output_path: str | Path, opset_version: int = 17) -> Path:
    """Export a model to ONNX."""
    import torch

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    model.eval()
    torch.onnx.export(model, example_inputs, str(target), opset_version=opset_version)
    return target


def gguf_supported(model_family: str) -> bool:
    """Return whether this project can export the model family to GGUF directly."""
    return model_family.lower() in {"whisper"} 

