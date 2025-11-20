#!/usr/bin/env python3
"""
Simple smoke-test to ensure CUDA + bitsandbytes work on the local RTX 3080.
"""

from __future__ import annotations

import sys

import torch


def fail(message: str) -> None:
    print(f"[FAIL] {message}")
    sys.exit(1)


def main() -> None:
    print(f"torch version: {torch.__version__}")
    if not torch.cuda.is_available():
        fail("torch.cuda.is_available() returned False. Install CUDA-enabled PyTorch.")

    device = torch.device("cuda")
    device_name = torch.cuda.get_device_name(device)
    capability = torch.cuda.get_device_capability(device)
    total_mem_gb = torch.cuda.get_device_properties(device).total_memory / (1024**3)
    print(
        f"CUDA device: {device_name} (compute {capability[0]}.{capability[1]}, "
        f"{total_mem_gb:.2f} GB VRAM)"
    )

    try:
        import bitsandbytes as bnb  # type: ignore
    except Exception as exc:  # pragma: no cover - diagnostic script
        fail(f"bitsandbytes import failed: {exc}")

    try:
        layer = bnb.nn.Linear4bit(
            16,
            16,
            bias=False,
            compute_dtype=torch.float16,
            quant_type="nf4",
        ).to(device)
        sample = torch.randn(1, 16, device=device, dtype=torch.float16)
        _ = layer(sample)
        torch.cuda.synchronize()
    except Exception as exc:  # pragma: no cover - diagnostic script
        fail(f"bitsandbytes 4-bit linear layer failed: {exc}")

    print("bitsandbytes 4-bit Linear layer executed successfully.")


if __name__ == "__main__":
    main()
