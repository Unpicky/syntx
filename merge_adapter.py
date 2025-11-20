#!/usr/bin/env python3
"""
Merge a trained LoRA adapter into the base model weights and optionally export to GGUF.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Merge a LoRA adapter into the base model.")
    parser.add_argument(
        "--base_model_name_or_path",
        type=str,
        required=True,
        help="Original Hugging Face model name or path (same as used during fine-tuning).",
    )
    parser.add_argument(
        "--adapter_path",
        type=str,
        required=True,
        help="Directory containing the trained LoRA adapter checkpoints.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="merged-model",
        help="Where to store the merged full model + tokenizer.",
    )
    parser.add_argument(
        "--gguf_output",
        type=str,
        default=None,
        help="Optional path to write a GGUF file via llama_cpp.convert.",
    )
    parser.add_argument(
        "--gguf_outtype",
        type=str,
        default="f16",
        help="GGUF quantization type to pass to llama_cpp.convert (e.g. f16, q4_k_m).",
    )
    return parser.parse_args()


def export_to_gguf(model_dir: Path, gguf_path: Path, outtype: str) -> None:
    cmd = [
        sys.executable,
        "-m",
        "llama_cpp.convert",
        "--model",
        str(model_dir),
        "--outfile",
        str(gguf_path),
        "--outtype",
        outtype,
    ]
    print(f"[merge_adapter] Exporting GGUF via: {' '.join(cmd)}")
    try:
        subprocess.run(cmd, check=True)
    except FileNotFoundError as exc:
        raise SystemExit(
            "llama_cpp.convert not found. Install llama-cpp-python>=0.2.20 for GGUF export."
        ) from exc


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("[merge_adapter] Loading base model and tokenizer on CPU...")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model_name_or_path, use_fast=False)
    base_model = AutoModelForCausalLM.from_pretrained(
        args.base_model_name_or_path,
        torch_dtype=torch.float16,
        device_map="cpu",
        low_cpu_mem_usage=True,
    )

    print("[merge_adapter] Attaching LoRA adapter and merging weights...")
    lora_model = PeftModel.from_pretrained(base_model, args.adapter_path)
    merged_model = lora_model.merge_and_unload()
    merged_model.save_pretrained(output_dir, safe_serialization=True)
    tokenizer.save_pretrained(output_dir)
    print(f"[merge_adapter] Saved merged model to {output_dir}")

    if args.gguf_output:
        export_to_gguf(output_dir, Path(args.gguf_output), args.gguf_outtype)


if __name__ == "__main__":
    main()
