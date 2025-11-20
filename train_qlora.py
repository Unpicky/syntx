#!/usr/bin/env python3
"""
QLoRA fine-tuning script for LLaMA 7B (or compatible causal LMs).

The script follows the workflow described in ProjektInfo.txt:
 - loads a json dataset with ~400 prompt/response pairs,
 - quantizes the base model to 4-bit NF4 via bitsandbytes,
 - attaches LoRA adapters with PEFT,
 - trains via Hugging Face Trainer using the 8-bit AdamW optimizer,
 - saves the resulting adapter and tokenizer for inference.
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from typing import Dict, List

import torch
from datasets import Dataset, load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
)

from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from peft import PeftModel


LOG = logging.getLogger("qlora_train")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune LLaMA 7B with QLoRA on a single GPU.")
    parser.add_argument(
        "--model_name_or_path",
        type=str,
        default="baffo32/decapoda-research-llama-7b-hf",
        help="Base HF model name or local path.",
    )
    parser.add_argument(
        "--dataset_path",
        type=str,
        default="train.json",
        help="Path to JSON/JSONL training file.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="qlora-llama7b-checkpoints",
        help="Directory for checkpoints and the final adapter.",
    )
    parser.add_argument("--num_train_epochs", type=float, default=3.0)
    parser.add_argument("--per_device_train_batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--max_length", type=int, default=512, help="Maximum tokenized length.")
    parser.add_argument("--max_train_samples", type=int, default=None, help="Optional cap for dataset size.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gradient_checkpointing", action="store_true", default=True)
    parser.add_argument("--no_gradient_checkpointing", action="store_false", dest="gradient_checkpointing")
    parser.add_argument("--use_bf16", action="store_true", help="Use bfloat16 compute for forwards/backwards.")

    # Text formatting options
    parser.add_argument("--text_field", type=str, default=None, help="If provided, use this field directly as text.")
    parser.add_argument("--prompt_field", type=str, default="prompt")
    parser.add_argument("--input_field", type=str, default="input")
    parser.add_argument("--response_field", type=str, default="response")
    parser.add_argument("--instruction_field", type=str, default="instruction")
    parser.add_argument("--output_field", type=str, default="output")
    parser.add_argument("--instruction_header", type=str, default="### Инструкция:")
    parser.add_argument("--input_header", type=str, default="### Контекст:")
    parser.add_argument("--response_header", type=str, default="### Ответ:")

    # LoRA hyper-parameters
    parser.add_argument("--lora_r", type=int, default=8)
    parser.add_argument("--lora_alpha", type=int, default=16)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument(
        "--target_modules",
        type=str,
        default="q_proj,v_proj",
        help="Comma-separated module names to equip with LoRA adapters.",
    )

    parser.add_argument("--logging_steps", type=int, default=10)
    parser.add_argument("--save_total_limit", type=int, default=1)
    parser.add_argument("--save_strategy", type=str, default="epoch", choices=["epoch", "steps", "no"])
    parser.add_argument("--report_to", type=str, default="none")
    parser.add_argument(
        "--resume_from_checkpoint",
        type=str,
        default=None,
        help="Path to a previous LoRA checkpoint to resume training from (e.g., models/adapter-v1).",
    )

    args = parser.parse_args()
    return args


def configure_logging() -> None:
    logging.basicConfig(
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        level=logging.INFO,
    )


def load_training_dataset(args: argparse.Namespace) -> Dataset:
    data_files = {"train": args.dataset_path}
    dataset_dict = load_dataset("json", data_files=data_files)
    train_dataset: Dataset = dataset_dict["train"]

    if args.max_train_samples:
        train_dataset = train_dataset.select(range(min(len(train_dataset), args.max_train_samples)))

    LOG.info("Loaded %d rows from %s", len(train_dataset), args.dataset_path)
    return train_dataset


@dataclass
class TextFormatter:
    args: argparse.Namespace

    def build_text(self, example: Dict[str, str]) -> str:
        if self.args.text_field and example.get(self.args.text_field):
            return str(example[self.args.text_field])

        prompt = self._extract_prompt(example)
        response = self._extract_response(example)

        sections: List[str] = []
        if prompt:
            sections.append(f"{self.args.instruction_header}\n{prompt.strip()}")

        user_input = self._extract_input(example)
        if user_input:
            sections.append(f"{self.args.input_header}\n{user_input.strip()}")

        if response:
            sections.append(f"{self.args.response_header}\n{response.strip()}")

        text = "\n\n".join(sections).strip()
        return text

    def _extract_prompt(self, example: Dict[str, str]) -> str:
        for key in (self.args.prompt_field, self.args.instruction_field):
            if example.get(key):
                return str(example[key])
        return ""

    def _extract_input(self, example: Dict[str, str]) -> str:
        val = example.get(self.args.input_field)
        return str(val) if val else ""

    def _extract_response(self, example: Dict[str, str]) -> str:
        for key in (self.args.response_field, self.args.output_field):
            if example.get(key):
                return str(example[key])
        return ""


def prepare_text_dataset(dataset: Dataset, formatter: TextFormatter) -> Dataset:
    column_names = list(dataset.column_names)

    def _format(example: Dict[str, str]) -> Dict[str, str]:
        text = formatter.build_text(example)
        return {"text": text}

    processed = dataset.map(_format, remove_columns=column_names)
    processed = processed.filter(lambda example: bool(example["text"].strip()))
    processed = processed.shuffle(seed=formatter.args.seed)
    LOG.info("Prepared dataset with %d formatted samples", len(processed))
    return processed


class PromptCollator:
    def __init__(self, tokenizer: AutoTokenizer, max_length: int):
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __call__(self, features: List[Dict[str, str]]) -> Dict[str, torch.Tensor]:
        texts = [feature["text"] for feature in features]
        batch = self.tokenizer(
            texts,
            max_length=self.max_length,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )
        labels = batch["input_ids"].clone()
        labels[batch["attention_mask"] == 0] = -100
        batch["labels"] = labels
        return batch


def create_model_and_tokenizer(args: argparse.Namespace):
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, use_fast=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "right"

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16 if args.use_bf16 else torch.float16,
    )

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        quantization_config=bnb_config,
        device_map="auto",
    )
    model.config.use_cache = False  # needed for gradient checkpointing

    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=args.gradient_checkpointing,
    )

    target_modules = [m.strip() for m in args.target_modules.split(",") if m.strip()]

    if args.resume_from_checkpoint:
        LOG.info("Loading LoRA adapter from %s", args.resume_from_checkpoint)
        model = PeftModel.from_pretrained(model, args.resume_from_checkpoint, is_trainable=True)
    else:
        lora_config = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=target_modules,
        )
        model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    if getattr(model, "config", None) and model.config.pad_token_id is None:
        model.config.pad_token_id = tokenizer.pad_token_id

    return model, tokenizer


def train(args: argparse.Namespace) -> None:
    configure_logging()
    torch.manual_seed(args.seed)

    raw_dataset = load_training_dataset(args)
    formatter = TextFormatter(args)
    train_dataset = prepare_text_dataset(raw_dataset, formatter)

    model, tokenizer = create_model_and_tokenizer(args)
    collator = PromptCollator(tokenizer, args.max_length)

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        overwrite_output_dir=True,
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        warmup_steps=0,
        fp16=not args.use_bf16,
        bf16=args.use_bf16,
        logging_steps=args.logging_steps,
        optim="adamw_bnb_8bit",
        save_total_limit=args.save_total_limit,
        save_strategy=args.save_strategy,
        logging_strategy="steps",
        dataloader_pin_memory=False,
        report_to=None if args.report_to == "none" else args.report_to,
        gradient_checkpointing=args.gradient_checkpointing,
        remove_unused_columns=False,
        seed=args.seed,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        tokenizer=tokenizer,
        data_collator=collator,
    )

    LOG.info("Starting training for %.2f epochs", args.num_train_epochs)
    trainer.train()

    LOG.info("Saving adapter and tokenizer to %s", args.output_dir)
    trainer.model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)


def main() -> None:
    args = parse_args()
    train(args)


if __name__ == "__main__":
    main()
