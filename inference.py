#!/usr/bin/env python3
"""
Apply a saved LoRA adapter to a base LLaMA model and run inference in 4-bit mode.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Tuple

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

PROMPT_TEMPLATE = "### Инструкция:\n{instruction}\n\n### Ответ:\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run inference with a QLoRA adapter.")
    parser.add_argument(
        "--base_model_name_or_path",
        type=str,
        default="baffo32/decapoda-research-llama-7b-hf",
        help="Base HF model (same one used during training).",
    )
    parser.add_argument(
        "--adapter_path",
        type=str,
        default="qlora-llama7b-checkpoints",
        help="Directory containing the saved LoRA adapter.",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default="### Инструкция:\nРасскажи о QLoRA.\n\n### Ответ:\n",
        help="Prompt text. Overridden by --prompt_file if provided.",
    )
    parser.add_argument("--prompt_file", type=str, help="Optional path to prompt text.")
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--do_sample", action="store_true", help="Enable sampling (default: greedy).")
    parser.add_argument("--use_bf16", action="store_true", help="Use bfloat16 compute when available.")
    return parser.parse_args()


def format_prompt(user_prompt: str) -> str:
    """
    Apply the QLoRA chat template so the model sees the expected structure.
    """
    instruction = (user_prompt or "").strip()
    return PROMPT_TEMPLATE.format(instruction=instruction)


def load_prompt(args: argparse.Namespace) -> str:
    if args.prompt_file:
        return Path(args.prompt_file).read_text(encoding="utf-8").strip()
    return args.prompt


def load_model_and_tokenizer(
    base_model_name_or_path: str,
    adapter_path: str,
    use_bf16: bool = False,
) -> Tuple[PeftModel, AutoTokenizer]:
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16 if use_bf16 else torch.float16,
    )

    tokenizer = AutoTokenizer.from_pretrained(base_model_name_or_path, use_fast=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "right"

    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_name_or_path,
        quantization_config=bnb_config,
        device_map="auto",
    )

    model = PeftModel.from_pretrained(base_model, adapter_path)
    model.eval()
    return model, tokenizer


def generate_response(
    model: PeftModel,
    tokenizer: AutoTokenizer,
    prompt: str,
    *,
    max_new_tokens: int = 128,
    temperature: float = 0.1,
    top_p: float = 0.9,
    do_sample: bool = False,
    apply_prompt_template: bool = True,
) -> str:
    prompt_text = format_prompt(prompt) if apply_prompt_template else prompt
    inputs = tokenizer(prompt_text, return_tensors="pt", padding=False).to(model.device)
    generation_kwargs = dict(
        max_new_tokens=max_new_tokens,
        do_sample=do_sample,
        temperature=temperature,
        top_p=top_p,
    )
    with torch.inference_mode():
        outputs = model.generate(**inputs, **generation_kwargs)

    decoded = tokenizer.decode(outputs[0], skip_special_tokens=True)
    if apply_prompt_template and decoded.startswith(prompt_text):
        return decoded[len(prompt_text) :].lstrip()
    return decoded


def main() -> None:
    args = parse_args()
    prompt = load_prompt(args)
    model, tokenizer = load_model_and_tokenizer(
        args.base_model_name_or_path,
        args.adapter_path,
        use_bf16=args.use_bf16,
    )
    response = generate_response(
        model,
        tokenizer,
        prompt,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        do_sample=args.do_sample,
        apply_prompt_template=True,
    )
    print(response)


if __name__ == "__main__":
    main()
