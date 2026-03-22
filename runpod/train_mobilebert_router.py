"""
Train MobileBERT router for EdgeMoE mobile deployment.

Size: ~100MB (ONNX INT8 quantized)
Target Accuracy: 90%+ on 3-way classification (code/research/general)
"""

import os
import sys
import torch
import numpy as np
from datasets import load_dataset
from transformers import (
    MobileBertTokenizer,
    MobileBertForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
)
from sklearn.metrics import accuracy_score, classification_report
import json


# Domain mapping
DOMAIN_MAP = {"code": 0, "research": 1, "general": 2}
ID_TO_DOMAIN = {0: "code", 1: "research", 2: "general"}


def load_edgemoe_data(data_file: str):
    """Load EdgeMoE balanced dataset."""
    print(f"Loading data from {data_file}...")

    texts = []
    labels = []

    with open(data_file, 'r', encoding='utf-8') as f:
        for line in f:
            item = json.loads(line)
            # Use first 512 chars of text for efficiency
            text = item["text"][:512]
            domain = item["domain"]

            texts.append(text)
            labels.append(DOMAIN_MAP[domain])

    print(f"Loaded {len(texts)} samples")
    return {"text": texts, "label": labels}


def tokenize_function(examples, tokenizer):
    """Tokenize texts for MobileBERT."""
    return tokenizer(
        examples["text"],
        padding="max_length",
        truncation=True,
        max_length=128,  # MobileBERT works well with shorter sequences
    )


def compute_metrics(pred):
    """Compute accuracy and per-class metrics."""
    labels = pred.label_ids
    preds = pred.predictions.argmax(-1)

    acc = accuracy_score(labels, preds)

    # Per-class accuracy
    report = classification_report(
        labels, preds,
        target_names=["code", "research", "general"],
        output_dict=True
    )

    return {
        "accuracy": acc,
        "code_f1": report["code"]["f1-score"],
        "research_f1": report["research"]["f1-score"],
        "general_f1": report["general"]["f1-score"],
    }


def main():
    # Paths
    train_file = "data/final/train_balanced.jsonl"
    val_file = "data/final/val_balanced.jsonl"
    output_dir = "checkpoints/mobilebert_router"

    print("="*60)
    print("TRAINING MOBILEBERT ROUTER FOR EDGEMOE")
    print("="*60)

    # Check files exist
    if not os.path.exists(train_file):
        print(f"Error: Training file not found: {train_file}")
        sys.exit(1)

    if not os.path.exists(val_file):
        print(f"Error: Validation file not found: {val_file}")
        sys.exit(1)

    # Load tokenizer and model
    print("\nLoading MobileBERT model...")
    tokenizer = MobileBertTokenizer.from_pretrained("google/mobilebert-uncased")
    model = MobileBertForSequenceClassification.from_pretrained(
        "google/mobilebert-uncased",
        num_labels=3,
        id2label=ID_TO_DOMAIN,
        label2id=DOMAIN_MAP,
    )

    # Load data
    print("\nLoading training data...")
    train_data = load_edgemoe_data(train_file)

    print("Loading validation data...")
    val_data = load_edgemoe_data(val_file)

    # Convert to HuggingFace Dataset
    from datasets import Dataset
    train_dataset = Dataset.from_dict(train_data)
    val_dataset = Dataset.from_dict(val_data)

    # Tokenize
    print("\nTokenizing datasets...")
    train_dataset = train_dataset.map(
        lambda x: tokenize_function(x, tokenizer),
        batched=True,
        remove_columns=["text"]
    )

    val_dataset = val_dataset.map(
        lambda x: tokenize_function(x, tokenizer),
        batched=True,
        remove_columns=["text"]
    )

    # Set format
    train_dataset.set_format("torch")
    val_dataset.set_format("torch")

    # Training arguments
    training_args = TrainingArguments(
        output_dir=output_dir,
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=2e-5,
        per_device_train_batch_size=32,
        per_device_eval_batch_size=64,
        num_train_epochs=3,
        weight_decay=0.01,
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        logging_dir=f"{output_dir}/logs",
        logging_steps=100,
        save_total_limit=2,
        fp16=True,  # Mixed precision for faster training
        dataloader_num_workers=4,
        remove_unused_columns=False,
    )

    # Data collator
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    # Train
    print("\n" + "="*60)
    print("STARTING TRAINING")
    print("="*60)

    trainer.train()

    # Evaluate
    print("\n" + "="*60)
    print("FINAL EVALUATION")
    print("="*60)

    results = trainer.evaluate()

    print(f"\nFinal Results:")
    print(f"  Accuracy: {results['eval_accuracy']:.2%}")
    print(f"  Code F1:     {results['eval_code_f1']:.3f}")
    print(f"  Research F1: {results['eval_research_f1']:.3f}")
    print(f"  General F1:  {results['eval_general_f1']:.3f}")

    # Save best model
    print(f"\nSaving best model to {output_dir}/best_model")
    trainer.save_model(f"{output_dir}/best_model")
    tokenizer.save_pretrained(f"{output_dir}/best_model")

    # Export for mobile (ONNX)
    print("\nExporting to ONNX for mobile deployment...")
    export_to_onnx(
        model=trainer.model,
        tokenizer=tokenizer,
        output_path=f"{output_dir}/router.onnx"
    )

    print("\n" + "="*60)
    print("TRAINING COMPLETE!")
    print("="*60)

    if results['eval_accuracy'] >= 0.90:
        print("[PASS] Accuracy >= 90% - MobileBERT router ready for deployment!")
    elif results['eval_accuracy'] >= 0.85:
        print("[WARN] Accuracy 85-90% - Acceptable but consider more training")
    else:
        print("[FAIL] Accuracy < 85% - May need hyperparameter tuning")

    print(f"\nModel saved to: {output_dir}/best_model")
    print(f"ONNX exported to: {output_dir}/router.onnx")
    print("="*60)


def export_to_onnx(model, tokenizer, output_path):
    """Export MobileBERT model to ONNX format for mobile."""
    try:
        from optimum.onnxruntime import ORTModelForSequenceClassification

        print("Converting to ONNX (this may take a few minutes)...")

        # Export using Optimum
        ort_model = ORTModelForSequenceClassification.from_pretrained(
            model,
            export=True,
        )

        # Save ONNX model
        ort_model.save_pretrained(os.path.dirname(output_path))

        print(f"✓ ONNX model exported successfully")

        # Get file size
        onnx_size = os.path.getsize(output_path) / (1024 * 1024)
        print(f"  ONNX model size: {onnx_size:.1f} MB")

        if onnx_size > 150:
            print(f"  [WARN] Model larger than 150MB - consider quantization")

    except ImportError:
        print("[WARN] optimum library not installed - skipping ONNX export")
        print("       Install with: pip install optimum[onnxruntime]")
    except Exception as e:
        print(f"[ERROR] ONNX export failed: {e}")
        print("       You can still use the PyTorch model")


if __name__ == "__main__":
    main()
