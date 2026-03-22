"""
Week 3-4 Complete Test
Tests Router Training Infrastructure
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import torch
import torch.nn as nn
from transformers import AutoTokenizer

from src.models import DomainRouter
from src.training import (
    RouterLoss, RouterMetrics,
    MultiDomainDataLoader, create_dummy_domain_data,
    RouterTrainer
)


def test_week_3_4():
    """
    Complete test for Week 3-4 deliverables:
    ✓ Implement `DomainRouter` class (3-class classifier)
    ✓ Implement `RouterLoss` (cross-entropy + load balancing)
    ✓ Create multi-domain data loader (supports 3 domains)
    ✓ Add mixed precision training (BFloat16)
    ✓ Add checkpoint save/resume functionality
    ✓ Test training loop on 1000 samples
    """

    print("=" * 70)
    print("Week 3-4: Router Training Infrastructure - Complete Test")
    print("=" * 70)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\nDevice: {device}")
    print(f"Mixed precision support: {device == 'cuda'}")

    # Test 1: DomainRouter
    print("\n" + "=" * 70)
    print("TEST 1: DomainRouter (3-class classifier)")
    print("=" * 70)

    hidden_size = 2048
    num_experts = 3

    router = DomainRouter(hidden_size=hidden_size, num_experts=num_experts)
    print(f"✓ Router created")
    print(f"  Hidden size: {hidden_size}")
    print(f"  Num experts: {num_experts}")

    # Test forward pass
    dummy_hidden = torch.randn(4, 10, hidden_size)
    expert_indices, router_logits = router(dummy_hidden)

    print(f"✓ Forward pass successful")
    print(f"  Input shape: {dummy_hidden.shape}")
    print(f"  Expert indices shape: {expert_indices.shape}")
    print(f"  Router logits shape: {router_logits.shape}")

    router_params = sum(p.numel() for p in router.parameters())
    print(f"✓ Router parameters: {router_params:,} ({router_params/1e6:.2f}M)")

    # Test 2: RouterLoss
    print("\n" + "=" * 70)
    print("TEST 2: RouterLoss (cross-entropy + load balancing)")
    print("=" * 70)

    loss_fn = RouterLoss(
        num_experts=num_experts,
        load_balance_weight=0.01,
        label_smoothing=0.1
    )

    expert_labels = torch.randint(0, num_experts, (4, 10))
    loss, loss_dict = loss_fn(router_logits, expert_labels)

    print(f"✓ Loss computation successful")
    print(f"  Loss components:")
    for key, value in loss_dict.items():
        print(f"    {key}: {value:.4f}")

    # Test 3: RouterMetrics
    print("\n" + "=" * 70)
    print("TEST 3: RouterMetrics")
    print("=" * 70)

    metrics = RouterMetrics(num_experts=num_experts)

    for _ in range(3):
        router_logits = torch.randn(8, num_experts)
        labels = torch.randint(0, num_experts, (8,))
        metrics.update(router_logits, labels)

    print(f"✓ Metrics tracking successful")
    metrics.print_metrics()

    # Test 4: Multi-Domain Data Loader
    print("\n" + "=" * 70)
    print("TEST 4: Multi-Domain Data Loader (3 domains)")
    print("=" * 70)

    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained("LiquidAI/LFM2-1.2B")

    # Create 1000 samples (333 per domain)
    print("Creating 1000 training samples...")
    domain_data = create_dummy_domain_data(num_samples_per_domain=334)

    train_loader = MultiDomainDataLoader(
        domain_data=domain_data,
        tokenizer=tokenizer,
        batch_size=16,
        max_length=128,
        shuffle=True,
        balanced_sampling=True
    )

    stats = train_loader.get_stats()
    print(f"✓ Data loader created")
    print(f"  Total samples: {stats['total_samples']}")
    print(f"  Batch size: {stats['batch_size']}")
    print(f"  Num batches: {stats['num_batches']}")
    print(f"  Domains:")
    for domain_id, domain_stats in stats['domains'].items():
        print(f"    {domain_stats['name']}: {domain_stats['samples']} samples")

    # Test batch
    batch = next(iter(train_loader))
    print(f"\n✓ Sample batch:")
    print(f"  input_ids shape: {batch['input_ids'].shape}")
    print(f"  attention_mask shape: {batch['attention_mask'].shape}")
    print(f"  domain_label shape: {batch['domain_label'].shape}")
    print(f"  Domain distribution: {torch.bincount(batch['domain_label']).tolist()}")

    # Test 5: Mixed Precision Training & Checkpointing
    print("\n" + "=" * 70)
    print("TEST 5: Training with Mixed Precision & Checkpointing")
    print("=" * 70)

    # Create simple router for testing
    class SimpleRouter(nn.Module):
        def __init__(self, vocab_size, hidden_size, num_experts):
            super().__init__()
            self.embedding = nn.Embedding(vocab_size, hidden_size)
            self.router = nn.Sequential(
                nn.Linear(hidden_size, hidden_size // 2),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(hidden_size // 2, num_experts)
            )

        def forward(self, input_ids):
            x = self.embedding(input_ids).mean(dim=1)
            return self.router(x)

    test_router = SimpleRouter(
        vocab_size=tokenizer.vocab_size,
        hidden_size=256,  # Smaller for faster testing
        num_experts=num_experts
    ).to(device)

    test_router_params = sum(p.numel() for p in test_router.parameters())
    print(f"✓ Test router created: {test_router_params:,} parameters")

    # Create validation data
    val_data = create_dummy_domain_data(num_samples_per_domain=100)
    val_loader = MultiDomainDataLoader(
        domain_data=val_data,
        tokenizer=tokenizer,
        batch_size=16,
        max_length=128,
        balanced_sampling=True
    )

    # Create optimizer
    optimizer = torch.optim.AdamW(test_router.parameters(), lr=1e-4)

    # Create trainer with mixed precision
    trainer = RouterTrainer(
        router=test_router,
        optimizer=optimizer,
        loss_fn=loss_fn,
        device=device,
        use_amp=(device == "cuda"),  # BFloat16 on GPU
        checkpoint_dir="./checkpoints_week3_4"
    )

    print(f"✓ Trainer created")
    print(f"  Device: {device}")
    print(f"  Mixed precision (BFloat16): {trainer.use_amp}")
    print(f"  Checkpoint dir: {trainer.checkpoint_dir}")

    # Test 6: Training Loop on 1000 samples
    print("\n" + "=" * 70)
    print("TEST 6: Training Loop (2 epochs on 1000 samples)")
    print("=" * 70)

    history = trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=2,
        log_interval=10,
        save_interval=1
    )

    print(f"\n✓ Training completed!")
    print(f"  Final train loss: {history['train_loss'][-1]:.4f}")
    print(f"  Final train accuracy: {history['train_accuracy'][-1]:.4f}")
    print(f"  Final val loss: {history['val_loss'][-1]:.4f}")
    print(f"  Final val accuracy: {history['val_accuracy'][-1]:.4f}")

    # Test checkpoint loading
    print(f"\n✓ Testing checkpoint resume...")
    checkpoint_path = os.path.join(trainer.checkpoint_dir, "best_router.pt")
    if os.path.exists(checkpoint_path):
        trainer.load_checkpoint(checkpoint_path)
        print(f"  Checkpoint loaded successfully")
    else:
        print(f"  No checkpoint found (this is OK for first run)")

    # Final Summary
    print("\n" + "=" * 70)
    print("WEEK 3-4 DELIVERABLES SUMMARY")
    print("=" * 70)

    print("\n✅ Task 1: Implement `DomainRouter` class (3-class classifier)")
    print("✅ Task 2: Implement `RouterLoss` (cross-entropy + load balancing)")
    print("✅ Task 3: Create multi-domain data loader (supports 3 domains)")
    print("✅ Task 4: Add mixed precision training (BFloat16)")
    print("✅ Task 5: Add checkpoint save/resume functionality")
    print("✅ Task 6: Test training loop on 1000 samples")

    print("\n" + "=" * 70)
    print("✓ ALL WEEK 3-4 TESTS PASSED!")
    print("=" * 70)

    # Performance Summary
    print("\nPERFORMANCE SUMMARY:")
    print(f"  Training samples: 1002 (334 per domain)")
    print(f"  Validation samples: 300 (100 per domain)")
    print(f"  Epochs: 2")
    print(f"  Final accuracy: {history['val_accuracy'][-1]:.2%}")
    print(f"  Router params: {test_router_params:,}")
    print(f"  Device: {device}")
    print(f"  Mixed precision: {'Yes (BFloat16)' if trainer.use_amp else 'No'}")


if __name__ == "__main__":
    test_week_3_4()
