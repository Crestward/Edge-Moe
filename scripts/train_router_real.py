"""
Train Router on Real Domain Data
Week 5-6: Initial Expert Training

Trains the domain router to classify texts into 3 domains:
- Domain 0: Code (Python)
- Domain 1: General (Wikipedia)
- Domain 2: Research (ArXiv papers)

Uses 87K real training samples.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import torch
import torch.nn as nn
import json
from transformers import AutoTokenizer, AutoModel
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from src.training import RouterLoss, RouterMetrics, RouterTrainer
from src.models import DomainRouter


class DomainClassificationDataset(Dataset):
    """Dataset for domain classification with real data"""

    def __init__(self, data_files: dict, tokenizer, max_length: int = 256):
        """
        Args:
            data_files: Dict mapping domain_id -> filepath
                       {0: 'code/train.jsonl', 1: 'general/train.jsonl', ...}
            tokenizer: HuggingFace tokenizer
            max_length: Maximum sequence length
        """
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.samples = []

        # Load all domain files
        for domain_id, filepath in data_files.items():
            print(f"Loading domain {domain_id} from: {filepath}")

            with open(filepath, 'r', encoding='utf-8') as f:
                for line in f:
                    data = json.loads(line)
                    self.samples.append({
                        'text': data['text'],
                        'domain_id': domain_id
                    })

        print(f"Total samples loaded: {len(self.samples)}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        # Tokenize
        encoding = self.tokenizer(
            sample['text'],
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )

        return {
            'input_ids': encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0),
            'domain_label': torch.tensor(sample['domain_id'], dtype=torch.long)
        }


class LFM2Router(nn.Module):
    """
    Router that uses LFM2 base model to extract features,
    then classifies into 3 domains.
    """

    def __init__(
        self,
        base_model_name: str = "LiquidAI/LFM2-1.2B",
        num_experts: int = 3,
        freeze_base: bool = True,
        device: str = "cpu"
    ):
        super().__init__()

        print(f"Loading base model: {base_model_name}")

        # Use bfloat16 on GPU for efficiency, float32 on CPU
        dtype = torch.bfloat16 if device == "cuda" else torch.float32

        # Load LFM2 as feature extractor
        self.base_model = AutoModel.from_pretrained(
            base_model_name,
            torch_dtype=dtype,
            device_map=device,
            trust_remote_code=True
        )

        # Freeze base model (only train router head)
        if freeze_base:
            print("Freezing base model parameters")
            for param in self.base_model.parameters():
                param.requires_grad = False

        hidden_size = self.base_model.config.hidden_size

        # Router head
        self.router_head = DomainRouter(hidden_size=hidden_size, num_experts=num_experts)

        print(f"✓ Router initialized")
        print(f"  Hidden size: {hidden_size}")
        print(f"  Num experts: {num_experts}")

    def forward(self, input_ids, attention_mask=None):
        """
        Args:
            input_ids: [batch_size, seq_len]
            attention_mask: [batch_size, seq_len]

        Returns:
            router_logits: [batch_size, num_experts]
        """
        # Get base model hidden states
        with torch.set_grad_enabled(self.training):
            outputs = self.base_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True
            )

        # Use last hidden state, mean pool across sequence
        hidden_states = outputs.last_hidden_state  # [batch, seq_len, hidden]

        # Mean pooling (with attention mask)
        if attention_mask is not None:
            mask_expanded = attention_mask.unsqueeze(-1).expand(hidden_states.size()).float()
            sum_hidden = torch.sum(hidden_states * mask_expanded, dim=1)
            sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
            pooled = sum_hidden / sum_mask
        else:
            pooled = hidden_states.mean(dim=1)

        # Router classification
        _, router_logits = self.router_head(pooled.unsqueeze(1))  # Add seq_len dim
        router_logits = router_logits.squeeze(1)  # [batch, num_experts]

        return router_logits


def train_router_real_data(
    data_dir: str = "./data/processed",
    output_dir: str = "./models/router_real",
    num_epochs: int = 5,
    batch_size: int = 16,
    learning_rate: float = 1e-4,
    device: str = None
):
    """
    Train router on real domain data.

    Args:
        data_dir: Directory with processed domain splits
        output_dir: Directory to save trained router
        num_epochs: Number of training epochs
        batch_size: Batch size
        learning_rate: Learning rate
        device: Device to train on (auto-detect if None)
    """

    print("=" * 70)
    print("TRAINING ROUTER ON REAL DOMAIN DATA")
    print("=" * 70)

    # Auto-detect device and ensure GPU is used if available
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    if not torch.cuda.is_available():
        print("\n⚠️  WARNING: CUDA not available, using CPU. Training will be slow.")
        print("   Consider using Google Colab or Kaggle for GPU access.")
    else:
        print(f"\n✓ GPU detected: {torch.cuda.get_device_name(0)}")
        print(f"  GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

    print(f"\nTraining configuration:")
    print(f"  Device: {device}")
    print(f"  Batch size: {batch_size}")
    print(f"  Learning rate: {learning_rate}")
    print(f"  Epochs: {num_epochs}")

    # Load tokenizer
    print("\n1. Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained("LiquidAI/LFM2-1.2B")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Prepare data files
    train_files = {
        0: os.path.join(data_dir, "code/train.jsonl"),
        1: os.path.join(data_dir, "general/train.jsonl"),
        2: os.path.join(data_dir, "research/train.jsonl")
    }

    val_files = {
        0: os.path.join(data_dir, "code/val.jsonl"),
        1: os.path.join(data_dir, "general/val.jsonl"),
        2: os.path.join(data_dir, "research/val.jsonl")
    }

    # Create datasets
    print("\n2. Loading training data...")
    train_dataset = DomainClassificationDataset(train_files, tokenizer, max_length=256)

    print("\n3. Loading validation data...")
    val_dataset = DomainClassificationDataset(val_files, tokenizer, max_length=256)

    # Create data loaders with pin_memory for GPU
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=(device == "cuda")
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(device == "cuda")
    )

    print(f"\nDataset sizes:")
    print(f"  Train: {len(train_dataset):,} samples ({len(train_loader)} batches)")
    print(f"  Val:   {len(val_dataset):,} samples ({len(val_loader)} batches)")

    # Create router model
    print("\n4. Creating router model...")
    router = LFM2Router(
        base_model_name="LiquidAI/LFM2-1.2B",
        num_experts=3,
        freeze_base=True,
        device=device
    )

    # Ensure model is on correct device
    router = router.to(device)

    # Log GPU memory usage if on GPU
    if device == "cuda":
        torch.cuda.empty_cache()
        allocated = torch.cuda.memory_allocated() / 1e9
        reserved = torch.cuda.memory_reserved() / 1e9
        print(f"\nGPU memory after model load:")
        print(f"  Allocated: {allocated:.2f} GB")
        print(f"  Reserved: {reserved:.2f} GB")

    # Count parameters
    total_params = sum(p.numel() for p in router.parameters())
    trainable_params = sum(p.numel() for p in router.parameters() if p.requires_grad)

    print(f"\nModel parameters:")
    print(f"  Total:     {total_params:,} ({total_params/1e6:.2f}M)")
    print(f"  Trainable: {trainable_params:,} ({trainable_params/1e6:.2f}M)")
    print(f"  Trainable: {100*trainable_params/total_params:.2f}%")

    # Create optimizer and loss
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, router.parameters()),
        lr=learning_rate
    )

    loss_fn = RouterLoss(num_experts=3, load_balance_weight=0.01)

    # Create trainer with mixed precision on GPU
    use_amp = (device == "cuda")  # Enable AMP only on GPU

    trainer = RouterTrainer(
        router=router,
        optimizer=optimizer,
        loss_fn=loss_fn,
        device=device,
        use_amp=use_amp,
        checkpoint_dir=output_dir
    )

    if use_amp:
        print("\n✓ Mixed precision training (BFloat16) enabled")

    # Train
    print("\n5. Starting training...")
    print("=" * 70)

    history = trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=num_epochs,
        log_interval=50,
        save_interval=1
    )

    # Final evaluation
    print("\n" + "=" * 70)
    print("TRAINING COMPLETE")
    print("=" * 70)

    print(f"\nBest validation loss: {trainer.best_val_loss:.4f}")
    print(f"Final train accuracy: {history['train_accuracy'][-1]:.4f}")
    print(f"Final val accuracy: {history['val_accuracy'][-1]:.4f}")

    # Check if target accuracy reached
    target_accuracy = 0.60  # 60% as per Week 1-2 phase gate
    if history['val_accuracy'][-1] >= target_accuracy:
        print(f"\n✅ Target accuracy achieved: {history['val_accuracy'][-1]:.2%} >= {target_accuracy:.2%}")
    else:
        print(f"\n⚠️  Below target accuracy: {history['val_accuracy'][-1]:.2%} < {target_accuracy:.2%}")
        print("   Consider training for more epochs or tuning hyperparameters")

    print(f"\nModel saved to: {output_dir}")
    print(f"Best checkpoint: {os.path.join(output_dir, 'best_router.pt')}")

    return history


def main():
    """Main training script"""
    import argparse

    parser = argparse.ArgumentParser(description="Train router on real domain data")
    parser.add_argument("--data_dir", default="./data/processed", help="Data directory")
    parser.add_argument("--output_dir", default="./models/router_real", help="Output directory")
    parser.add_argument("--epochs", type=int, default=5, help="Number of epochs")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--device", default=None, help="Device (cuda/cpu)")

    args = parser.parse_args()

    train_router_real_data(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        device=args.device
    )


if __name__ == "__main__":
    main()
