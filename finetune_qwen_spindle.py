"""LoRA fine-tune Qwen2.5-7B-Instruct on spindle expert diagnosis data.

Converts the PEP-style instruction data into Qwen chat format and applies QLoRA.
Designed for single GPU (16GB+ VRAM) with 4-bit quantization.

Usage (run on the GPU server / WSL):
    pip install transformers peft bitsandbytes accelerate datasets
    python finetune_qwen_spindle.py

After fine-tuning, the merged model can be served via vLLM:
    python -m vllm.entrypoints.openai.api_server \\
        --model ./spindle_qwen_merged --served-model-name qwen2.5-spindle
"""

import os, sys, json, argparse
from datetime import datetime

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForSeq2Seq,
    BitsAndBytesConfig,
)
from peft import LoraConfig, get_peft_model, PeftModel, TaskType
from datasets import Dataset

# ── Config ────────────────────────────────────────────────────────
MODEL_PATH = "/mnt/e/LLM_Models/Qwen2.5-7B-Instruct"
DATA_PATH = "/mnt/e/Motor_Fault_Diagnosis_APP-1.1.3/Motor_Fault_Diagnosis_APP-1.1.3/spindle_expert_train_data.jsonl"
OUTPUT_DIR = "/mnt/e/eswa/opensource/spindle_qwen_lora"
MERGED_DIR = "/mnt/e/eswa/opensource/spindle_qwen_merged"

# LoRA hyperparams
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
LEARNING_RATE = 2e-4
NUM_EPOCHS = 3
BATCH_SIZE = 2          # small for 4-bit + single GPU
GRAD_ACCUM_STEPS = 8    # effective batch size = 2 * 8 = 16
MAX_LENGTH = 1024
SAVE_STEPS = 100

# Train/val/test split
TRAIN_RATIO = 0.8
VAL_RATIO = 0.1


def format_qwen_chat(instruction, inp, output):
    """Format as Qwen2.5 chat template with system prompt."""
    messages = [
        {"role": "system", "content": instruction},
        {"role": "user", "content": inp},
        {"role": "assistant", "content": output},
    ]
    # Will be tokenized with apply_chat_template later
    return messages


def load_and_prepare_data():
    """Load JSONL, format as chat, split train/val/test."""
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        samples = [json.loads(line) for line in f if line.strip()]

    print(f"Loaded {len(samples)} samples")

    # Format as chat conversations
    conversations = []
    for s in samples:
        conv = format_qwen_chat(s["instruction"], s["input"], s["output"])
        conversations.append({"messages": conv})

    # Shuffle and split
    import random
    random.seed(42)
    random.shuffle(conversations)

    n = len(conversations)
    n_train = int(n * TRAIN_RATIO)
    n_val = int(n * VAL_RATIO)

    train_data = conversations[:n_train]
    val_data = conversations[n_train:n_train + n_val]
    test_data = conversations[n_train + n_val:]

    print(f"Split: train={len(train_data)}, val={len(val_data)}, test={len(test_data)}")
    return train_data, val_data, test_data


def tokenize_function(examples, tokenizer):
    """Tokenize chat messages using Qwen chat template."""
    texts = []
    for messages in examples["messages"]:
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
        )
        texts.append(text)

    result = tokenizer(
        texts,
        truncation=True,
        padding=False,
        max_length=MAX_LENGTH,
        return_tensors=None,
    )
    result["labels"] = result["input_ids"].copy()
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", default=MODEL_PATH)
    parser.add_argument("--data-path", default=DATA_PATH)
    parser.add_argument("--output-dir", default=OUTPUT_DIR)
    parser.add_argument("--merged-dir", default=MERGED_DIR)
    parser.add_argument("--epochs", type=int, default=NUM_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument("--test-only", action="store_true",
                        help="Skip training, just run test evaluation")
    args = parser.parse_args()

    # ── Load data ──
    train_data, val_data, test_data = load_and_prepare_data()

    # ── Load model & tokenizer ──
    print(f"\nLoading model from {args.model_path}...")

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
    )

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path, trust_remote_code=True, padding_side="right")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if args.test_only:
        print("--test-only: skipping training")
    else:
        model = AutoModelForCausalLM.from_pretrained(
            args.model_path,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
        )
        model.config.use_cache = False

        # ── LoRA ──
        lora_config = LoraConfig(
            r=LORA_R,
            lora_alpha=LORA_ALPHA,
            lora_dropout=LORA_DROPOUT,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                           "gate_proj", "up_proj", "down_proj"],
            bias="none",
            task_type=TaskType.CAUSAL_LM,
        )
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()

        # ── Tokenize datasets ──
        print("Tokenizing...")
        train_ds = Dataset.from_list(train_data)
        val_ds = Dataset.from_list(val_data)

        train_ds = train_ds.map(
            lambda x: tokenize_function(x, tokenizer),
            batched=True,
            remove_columns=train_ds.column_names,
        )
        val_ds = val_ds.map(
            lambda x: tokenize_function(x, tokenizer),
            batched=True,
            remove_columns=val_ds.column_names,
        )

        # ── Training ──
        training_args = TrainingArguments(
            output_dir=args.output_dir,
            per_device_train_batch_size=args.batch_size,
            per_device_eval_batch_size=args.batch_size,
            gradient_accumulation_steps=GRAD_ACCUM_STEPS,
            num_train_epochs=args.epochs,
            learning_rate=args.lr,
            warmup_ratio=0.05,
            logging_steps=20,
            eval_strategy="steps",
            eval_steps=SAVE_STEPS,
            save_steps=SAVE_STEPS,
            save_total_limit=3,
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            greater_is_better=False,
            bf16=True,
            dataloader_num_workers=0,
            report_to="none",
            remove_unused_columns=False,
        )

        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_ds,
            eval_dataset=val_ds,
            data_collator=DataCollatorForSeq2Seq(
                tokenizer=tokenizer, model=model, padding=True),
        )

        print(f"\nStarting LoRA fine-tuning ({args.epochs} epochs)...")
        trainer.train()

        # ── Save LoRA adapter ──
        model.save_pretrained(args.output_dir)
        tokenizer.save_pretrained(args.output_dir)
        print(f"LoRA adapter saved to {args.output_dir}")

        # ── Merge and save ──
        print("Merging LoRA weights...")
        del model
        torch.cuda.empty_cache()

        base_model = AutoModelForCausalLM.from_pretrained(
            args.model_path,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        )
        peft_model = PeftModel.from_pretrained(base_model, args.output_dir)
        merged_model = peft_model.merge_and_unload()
        merged_model.save_pretrained(args.merged_dir)
        tokenizer.save_pretrained(args.merged_dir)
        print(f"Merged model saved to {args.merged_dir}")

    # ── Save test set for evaluation ──
    test_path = "/mnt/e/eswa/opensource/data/spindle_test.jsonl"
    os.makedirs(os.path.dirname(test_path), exist_ok=True)
    with open(test_path, "w", encoding="utf-8") as f:
        for item in test_data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"Test set ({len(test_data)} samples) saved to {test_path}")

    print("\nDone! To serve the fine-tuned model:")
    print(f"  python -m vllm.entrypoints.openai.api_server \\")
    print(f"    --model {args.merged_dir} \\")
    print(f"    --served-model-name qwen2.5-spindle \\")
    print(f"    --max-model-len 32768 --gpu-memory-utilization 0.9 --dtype bfloat16")


if __name__ == "__main__":
    main()
