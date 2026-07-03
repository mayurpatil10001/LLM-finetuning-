"""
train_lora.py
-------------
QLoRA fine-tuning of Qwen2.5 on train.jsonl using trl SFTTrainer.

Model selection logic:
  1. Qwen/Qwen2.5-7B-Instruct  (≥ 16 GB VRAM recommended with 4-bit QLoRA)
  2. Qwen/Qwen2.5-3B-Instruct  (≥ 8 GB VRAM)
  3. Qwen/Qwen2.5-1.5B-Instruct (≥ 4 GB VRAM)

On a 4 GB GPU (e.g. RTX 2050) even 1.5B 4-bit is very tight for training.
Set USE_CPU_FALLBACK=True below to run a tiny smoke-test on CPU
(extremely slow, but proves the code path is correct).
"""

import os, sys, time, json, logging
import torch

# ── Config ────────────────────────────────────────────────────────────────────
TRAIN_FILE   = "train.jsonl"
OUTPUT_DIR   = "./qwen-astrologer-lora"
LOG_FILE     = "training_log.txt"

EPOCHS       = 3
BATCH_SIZE   = 1          # keep low for small VRAM
GRAD_ACCUM   = 8          # effective batch = 8
LR           = 2e-4
MAX_SEQ_LEN  = 2048
LORA_RANK    = 16
LORA_ALPHA   = 32
LORA_DROPOUT = 0.05
LOG_STEPS    = 5

# Set to True to force CPU (no GPU training, just a correctness smoke-test)
USE_CPU_FALLBACK = False

# ── VRAM detection & model selection ─────────────────────────────────────────
def pick_model() -> str:
    if USE_CPU_FALLBACK:
        print("CPU fallback mode – using smallest model for smoke-test.")
        return "Qwen/Qwen2.5-1.5B-Instruct"

    if not torch.cuda.is_available():
        print(
            "\n❌  No CUDA GPU found.\n"
            "Fine-tuning requires a GPU. Please run this script on a\n"
            "cloud GPU machine (Colab A100/T4, RunPod, Vast.ai, etc.).\n"
            "Exiting."
        )
        sys.exit(1)

    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
    gpu_name = torch.cuda.get_device_name(0)
    print(f"GPU detected: {gpu_name}  |  VRAM: {vram_gb:.1f} GB")

    if vram_gb >= 14:
        model_id = "Qwen/Qwen2.5-7B-Instruct"
        reason   = f"7B 4-bit QLoRA fits in {vram_gb:.0f} GB VRAM"
    elif vram_gb >= 7:
        model_id = "Qwen/Qwen2.5-3B-Instruct"
        reason   = f"3B chosen: {vram_gb:.0f} GB VRAM is below 14 GB needed for 7B"
    else:
        model_id = "Qwen/Qwen2.5-1.5B-Instruct"
        reason   = f"1.5B chosen: {vram_gb:.0f} GB VRAM is below 7 GB needed for 3B"

    print(f"Selected model : {model_id}")
    print(f"Reason         : {reason}")
    return model_id


# ── Imports that need GPU/packages ────────────────────────────────────────────
def run_training(model_id: str):
    from datasets import load_dataset
    from transformers import (
        AutoTokenizer,
        AutoModelForCausalLM,
        BitsAndBytesConfig,
        TrainingArguments,
    )
    from peft import LoraConfig, get_peft_model, TaskType
    from trl import SFTTrainer, SFTConfig

    # ── Logging setup ─────────────────────────────────────────────────────
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(LOG_FILE, mode="w", encoding="utf-8"),
        ],
    )
    logger = logging.getLogger(__name__)
    logger.info(f"Model : {model_id}")
    logger.info(f"Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")

    # ── Dataset ───────────────────────────────────────────────────────────
    dataset = load_dataset("json", data_files=TRAIN_FILE, split="train")
    logger.info(f"Dataset size: {len(dataset)} examples")

    # ── Tokeniser ─────────────────────────────────────────────────────────
    tokenizer = AutoTokenizer.from_pretrained(
        model_id, trust_remote_code=True, padding_side="right"
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # ── 4-bit quantisation ────────────────────────────────────────────────
    use_4bit = torch.cuda.is_available() and not USE_CPU_FALLBACK
    bnb_config = None
    if use_4bit:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )

    # ── Base model ────────────────────────────────────────────────────────
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map="auto" if torch.cuda.is_available() else "cpu",
        trust_remote_code=True,
        torch_dtype=torch.bfloat16 if not use_4bit else None,
    )
    model.config.use_cache = False

    # ── LoRA config ───────────────────────────────────────────────────────
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=LORA_RANK,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=[
            "q_proj", "k_proj", "v_proj",
            "o_proj", "gate_proj", "up_proj", "down_proj",
        ],
        bias="none",
    )

    # ── Format dataset using the model's own chat template ────────────────
    def format_chat(example):
        return tokenizer.apply_chat_template(
            example["messages"],
            tokenize=False,
            add_generation_prompt=False,
        )

    formatted = dataset.map(
        lambda x: {"text": format_chat(x)},
        remove_columns=dataset.column_names,
    )

    # ── SFTConfig / TrainingArguments ─────────────────────────────────────
    sft_config = SFTConfig(
        output_dir=OUTPUT_DIR,
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM,
        learning_rate=LR,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        bf16=torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False,
        fp16=False,
        logging_steps=LOG_STEPS,
        save_strategy="epoch",
        report_to="none",      # no wandb / tensorboard required
        max_seq_length=MAX_SEQ_LEN,
        dataset_text_field="text",
        packing=False,
    )

    # ── Trainer ───────────────────────────────────────────────────────────
    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=formatted,
        peft_config=lora_config,
        tokenizer=tokenizer,
    )

    logger.info("\n" + "="*60)
    logger.info("Starting training …")
    logger.info("="*60)
    t0 = time.time()
    trainer.train()
    elapsed = time.time() - t0

    logger.info("="*60)
    logger.info(f"Training complete in {elapsed/60:.1f} minutes")
    logger.info(f"Final loss: {trainer.state.log_history[-1]}")
    logger.info("="*60)

    # ── Save LoRA adapter ─────────────────────────────────────────────────
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    logger.info(f"LoRA adapter saved to {OUTPUT_DIR}")

    # ── Summary for the log file ──────────────────────────────────────────
    summary = {
        "model": model_id,
        "epochs": EPOCHS,
        "lora_rank": LORA_RANK,
        "lora_alpha": LORA_ALPHA,
        "learning_rate": LR,
        "batch_size": BATCH_SIZE,
        "grad_accum": GRAD_ACCUM,
        "max_seq_len": MAX_SEQ_LEN,
        "training_time_min": round(elapsed / 60, 1),
        "log_history": trainer.state.log_history,
    }
    with open("training_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    logger.info("Full training summary → training_summary.json")

    return trainer


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    model_id = pick_model()
    trainer  = run_training(model_id)
    print("\n✅  Training complete. Adapter saved to", OUTPUT_DIR)
