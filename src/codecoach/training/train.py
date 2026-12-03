"""QLoRA supervised fine-tuning of a StarCoder2 base model on the tokenized
multi-language coding dataset produced by `codecoach.data.tokenize_dataset`.

Run:
    python -m codecoach.training.train \
        --model-config configs/model.yaml \
        --lora-config configs/lora.yaml \
        --training-config configs/training.yaml \
        --dataset-dir data/processed/tokenized
"""
from __future__ import annotations

import argparse
import dataclasses
from pathlib import Path

import torch
import yaml
from datasets import load_from_disk
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
)


def load_configs(model_cfg_path: str, lora_cfg_path: str, training_cfg_path: str):
    model_cfg = yaml.safe_load(Path(model_cfg_path).read_text(encoding="utf-8"))
    lora_cfg = yaml.safe_load(Path(lora_cfg_path).read_text(encoding="utf-8"))
    training_cfg = yaml.safe_load(Path(training_cfg_path).read_text(encoding="utf-8"))
    return model_cfg, lora_cfg, training_cfg


def build_model_and_tokenizer(model_cfg: dict):
    tokenizer = AutoTokenizer.from_pretrained(
        model_cfg["tokenizer"], trust_remote_code=model_cfg.get("trust_remote_code", False)
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    quant_cfg = model_cfg.get("quantization", {})
    bnb_config = None
    if quant_cfg.get("load_in_4bit", False):
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=quant_cfg.get("bnb_4bit_quant_type", "nf4"),
            bnb_4bit_compute_dtype=getattr(torch, quant_cfg.get("bnb_4bit_compute_dtype", "bfloat16")),
            bnb_4bit_use_double_quant=quant_cfg.get("bnb_4bit_use_double_quant", True),
        )

    model = AutoModelForCausalLM.from_pretrained(
        model_cfg["base_model"],
        quantization_config=bnb_config,
        device_map="auto" if bnb_config is not None else None,
        trust_remote_code=model_cfg.get("trust_remote_code", False),
        torch_dtype=torch.bfloat16 if bnb_config is None else None,
    )

    if bnb_config is not None:
        model = prepare_model_for_kbit_training(model)

    return model, tokenizer


def attach_lora(model, lora_cfg: dict):
    peft_config = LoraConfig(
        r=lora_cfg["r"],
        lora_alpha=lora_cfg["lora_alpha"],
        lora_dropout=lora_cfg["lora_dropout"],
        bias=lora_cfg.get("bias", "none"),
        task_type=lora_cfg.get("task_type", "CAUSAL_LM"),
        target_modules=lora_cfg["target_modules"],
    )
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()
    return model


def run_training(model_cfg_path: str, lora_cfg_path: str, training_cfg_path: str, dataset_dir: str):
    model_cfg, lora_cfg, training_cfg = load_configs(model_cfg_path, lora_cfg_path, training_cfg_path)

    model, tokenizer = build_model_and_tokenizer(model_cfg)
    model = attach_lora(model, lora_cfg)

    dataset = load_from_disk(dataset_dir)

    args_kwargs = dict(
        output_dir=training_cfg["output_dir"],
        num_train_epochs=training_cfg["num_train_epochs"],
        per_device_train_batch_size=training_cfg["per_device_train_batch_size"],
        per_device_eval_batch_size=training_cfg["per_device_eval_batch_size"],
        gradient_accumulation_steps=training_cfg["gradient_accumulation_steps"],
        learning_rate=training_cfg["learning_rate"],
        lr_scheduler_type=training_cfg["lr_scheduler_type"],
        weight_decay=training_cfg["weight_decay"],
        logging_steps=training_cfg["logging_steps"],
        eval_strategy=training_cfg["eval_strategy"],
        eval_steps=training_cfg.get("eval_steps"),
        save_strategy=training_cfg["save_strategy"],
        save_steps=training_cfg.get("save_steps"),
        save_total_limit=training_cfg["save_total_limit"],
        bf16=training_cfg.get("bf16", False),
        fp16=training_cfg.get("fp16", False),
        gradient_checkpointing=training_cfg["gradient_checkpointing"],
        report_to=training_cfg["report_to"],
        seed=training_cfg["seed"],
    )

    # `warmup_ratio` was removed in some newer transformers releases in favor of
    # `warmup_steps` only. Support both so configs/training.yaml keeps working
    # across transformers versions.
    supported_fields = {f.name for f in dataclasses.fields(TrainingArguments)}
    if "warmup_ratio" in supported_fields and "warmup_ratio" in training_cfg:
        args_kwargs["warmup_ratio"] = training_cfg["warmup_ratio"]
    elif "warmup_steps" in supported_fields and "warmup_ratio" in training_cfg:
        # Approximate: steps computed once dataset size is known below.
        num_update_steps_per_epoch = max(
            1, len(dataset["train"]) // (
                training_cfg["per_device_train_batch_size"] * training_cfg["gradient_accumulation_steps"]
            )
        )
        total_steps = num_update_steps_per_epoch * training_cfg["num_train_epochs"]
        args_kwargs["warmup_steps"] = int(total_steps * training_cfg["warmup_ratio"])

    args = TrainingArguments(**args_kwargs)

    collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer, model=model, padding=True, label_pad_token_id=-100
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        data_collator=collator,
    )

    trainer.train()
    trainer.save_model(training_cfg["output_dir"])
    tokenizer.save_pretrained(training_cfg["output_dir"])
    print(f"LoRA adapter + tokenizer saved to {training_cfg['output_dir']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-config", default="configs/model.yaml")
    parser.add_argument("--lora-config", default="configs/lora.yaml")
    parser.add_argument("--training-config", default="configs/training.yaml")
    parser.add_argument("--dataset-dir", default="data/processed/tokenized")
    args = parser.parse_args()
    run_training(args.model_config, args.lora_config, args.training_config, args.dataset_dir)


if __name__ == "__main__":
    main()
