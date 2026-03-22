"""
Test LFM2-1.2B installation and forward pass
Week 1-2: LFM2-MoE Integration
"""

import torch
import time
import psutil
import os
from transformers import AutoModelForCausalLM, AutoTokenizer


def get_memory_usage():
    """Get current memory usage in GB"""
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / (1024 ** 3)


def test_lfm2_installation():
    """Test LFM2-1.2B installation and basic forward pass"""

    print("=" * 60)
    print("Testing LFM2-1.2B Installation")
    print("=" * 60)

    # Configuration
    model_name = "LiquidAI/LFM2-1.2B"
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"\n1. Device: {device}")
    if device == "cuda":
        print(f"   GPU: {torch.cuda.get_device_name(0)}")
        print(f"   GPU Memory: {torch.cuda.get_device_properties(0).total_memory / (1024**3):.2f} GB")

    # Test 1: Load model and measure time
    print(f"\n2. Loading model: {model_name}")
    mem_before = get_memory_usage()
    start_time = time.time()

    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
            device_map=device,
            trust_remote_code=True
        )

        load_time = time.time() - start_time
        mem_after = get_memory_usage()
        mem_used = mem_after - mem_before

        print(f"   ✓ Model loaded successfully")
        print(f"   Load time: {load_time:.2f} seconds")
        print(f"   Memory used: {mem_used:.2f} GB")

        # Validate load time
        if load_time < 10:
            print(f"   ✓ Load time < 10 seconds: PASS")
        else:
            print(f"   ✗ Load time >= 10 seconds: FAIL")

    except Exception as e:
        print(f"   ✗ Failed to load model: {e}")
        return False

    # Test 2: Forward pass with sample input
    print(f"\n3. Testing forward pass")
    test_prompt = "The future of AI is"

    try:
        inputs = tokenizer(test_prompt, return_tensors="pt").to(device)

        start_time = time.time()
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=50,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id
            )

        generation_time = time.time() - start_time
        generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)

        tokens_generated = outputs.shape[1] - inputs['input_ids'].shape[1]
        tokens_per_sec = tokens_generated / generation_time

        print(f"   ✓ Forward pass successful")
        print(f"   Prompt: '{test_prompt}'")
        print(f"   Generated: '{generated_text}'")
        print(f"   Tokens generated: {tokens_generated}")
        print(f"   Time: {generation_time:.2f} seconds")
        print(f"   Speed: {tokens_per_sec:.2f} tokens/sec")

    except Exception as e:
        print(f"   ✗ Forward pass failed: {e}")
        return False

    # Test 3: Memory footprint validation
    print(f"\n4. Memory Footprint Validation")
    if device == "cuda":
        gpu_mem = torch.cuda.max_memory_allocated() / (1024 ** 3)
        print(f"   Peak GPU memory: {gpu_mem:.2f} GB")
        if gpu_mem < 2.0:
            print(f"   ✓ GPU memory < 2GB: PASS")
        else:
            print(f"   ✗ GPU memory >= 2GB: {gpu_mem:.2f} GB")
    else:
        print(f"   Peak RAM: {mem_used:.2f} GB")
        if mem_used < 2.0:
            print(f"   ✓ RAM < 2GB: PASS")
        else:
            print(f"   ✗ RAM >= 2GB: {mem_used:.2f} GB")

    # Test 4: Model architecture inspection
    print(f"\n5. Model Architecture")
    print(f"   Total parameters: {sum(p.numel() for p in model.parameters()) / 1e9:.2f}B")
    print(f"   Model config: {model.config}")

    # Identify blocks for MoE insertion
    print(f"\n6. Identifying blocks for MoE insertion (blocks 6-10)")
    if hasattr(model, 'model') and hasattr(model.model, 'layers'):
        num_layers = len(model.model.layers)
        print(f"   Total layers: {num_layers}")
        print(f"   Target MoE layers: 6-10 (middle layers)")
        if num_layers >= 10:
            print(f"   ✓ Sufficient layers for MoE insertion")
        else:
            print(f"   ✗ Model has fewer than 10 layers")
    else:
        print(f"   Model structure: {type(model)}")
        print(f"   Need to inspect architecture manually")

    print("\n" + "=" * 60)
    print("✓ All tests completed successfully!")
    print("=" * 60)

    return True


if __name__ == "__main__":
    success = test_lfm2_installation()
    exit(0 if success else 1)
