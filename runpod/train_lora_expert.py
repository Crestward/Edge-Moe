"""
Train domain-specialized LoRA adapter for Llama 3.2 1B.

Optimized for mobile deployment:
- Rank 16 (44MB per adapter)
- Q8_0 quantization ready
- Fast training (~2-3 hours on A40)
"""

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
)
from peft import LoraConfig, get_peft_model, TaskType
from datasets import Dataset
import json
import sys
import os


def load_domain_data(domain: str, max_samples: int = 50000):
    """Load domain-specific training data."""

    data_files = {
        "code": "data/balanced/code_200k.jsonl",
        "research": "data/balanced/research_200k.jsonl",
        "general": "data/balanced/general_200k.jsonl",
    }

    if domain not in data_files:
        raise ValueError(f"Unknown domain: {domain}. Use: code, research, or general")

    data_file = data_files[domain]

    if not os.path.exists(data_file):
        raise FileNotFoundError(f"Data file not found: {data_file}")

    print(f"Loading {domain} data from {data_file}...")

    texts = []
    with open(data_file, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if i >= max_samples:
                break

            item = json.loads(line)
            # Use first 512 chars for efficiency
            text = item["text"][:512]
            texts.append(text)

    print(f"Loaded {len(texts)} samples")
    return {"text": texts}


def train_lora_expert(domain: str, output_dir: str = None):
    """
    Train LoRA adapter for specific domain.

    Args:
        domain: One of ["code", "research", "general"]
        output_dir: Where to save adapter (default: checkpoints/lora_{domain})
    """

    if output_dir is None:
        output_dir = f"checkpoints/lora_{domain}"

    print("\n" + "="*60)
    print(f"TRAINING {domain.upper()} EXPERT LoRA ADAPTER")
    print("="*60)
    print(f"Rank: 16 (mobile-optimized)")
    print(f"Expected size: ~44MB (q8_0)")
    print(f"Training samples: 50,000")
    print("="*60 + "\n")

    # Load base model
    model_name = "meta-llama/Llama-3.2-1B-Instruct"

    print("Loading base model...")
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token

    # LoRA configuration (optimized for mobile)
    print("\nApplying LoRA configuration...")
    lora_config = LoraConfig(
        r=16,                    # Rank: 16 for mobile (44MB)
        lora_alpha=16,           # Alpha: 1x rank
        target_modules=[         # All attention + MLP layers
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        lora_dropout=0.0,        # No dropout for faster training
        bias="none",             # No bias adaptation
        task_type=TaskType.CAUSAL_LM,
    )

    model = get_peft_model(model, lora_config)

    # Print trainable parameters
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\nTrainable params: {trainable_params:,} ({100 * trainable_params / total_params:.2f}%)")
    print(f"Total params: {total_params:,}")

    # Load and tokenize data
    print(f"\nLoading {domain} domain data...")
    data = load_domain_data(domain, max_samples=50000)

    dataset = Dataset.from_dict(data)

    print("Tokenizing dataset...")
    def tokenize_function(examples):
        return tokenizer(
            examples["text"],
            truncation=True,
            max_length=512,
            padding="max_length",
        )

    tokenized_dataset = dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=["text"],
    )

    # Data collator
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,  # Causal LM, not masked LM
    )

    # Training arguments
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=3,
        per_device_train_batch_size=8,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        fp16=False,
        bf16=True,
        logging_steps=100,
        save_strategy="epoch",
        save_total_limit=1,
        logging_dir=f"{output_dir}/logs",
        report_to="none",  # Disable wandb/tensorboard
        remove_unused_columns=False,
        dataloader_num_workers=4,
    )

    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset,
        data_collator=data_collator,
        tokenizer=tokenizer,
    )

    # Train
    print("\n" + "="*60)
    print("STARTING TRAINING")
    print("="*60 + "\n")

    trainer.train()

    # Save final adapter
    final_dir = f"{output_dir}/final"
    print(f"\nSaving adapter to {final_dir}...")
    model.save_pretrained(final_dir)
    tokenizer.save_pretrained(final_dir)

    print("\n" + "="*60)
    print(f"✓ {domain.upper()} EXPERT TRAINING COMPLETE")
    print("="*60)
    print(f"Adapter saved to: {final_dir}")
    print(f"\nNext steps:")
    print(f"1. Convert to GGUF:")
    print(f"   cd llama.cpp")
    print(f"   python convert_lora_to_gguf.py \\")
    print(f"     --base ../models/Llama-3.2-1B-Instruct \\")
    print(f"     --lora ../{final_dir} \\")
    print(f"     --outtype q8_0 \\")
    print(f"     --outfile ../android/app/src/main/assets/lora_{domain}.gguf")
    print("="*60 + "\n")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python train_lora_expert.py <domain>")
        print("  domain: code, research, or general")
        sys.exit(1)

    domain = sys.argv[1].lower()

    if domain not in ["code", "research", "general"]:
        print(f"Error: Unknown domain '{domain}'")
        print("Use: code, research, or general")
        sys.exit(1)

    train_lora_expert(domain)
