"""
GPU Detection Diagnostic Script
"""

import sys

print("=" * 60)
print("GPU DETECTION DIAGNOSTIC")
print("=" * 60)

# Check Python version
print(f"\n1. Python version: {sys.version}")

# Check PyTorch installation
try:
    import torch
    print(f"\n2. PyTorch installed: ✓")
    print(f"   Version: {torch.__version__}")
except ImportError:
    print(f"\n2. PyTorch installed: ✗ NOT FOUND")
    sys.exit(1)

# Check CUDA availability
print(f"\n3. CUDA available: {torch.cuda.is_available()}")

if torch.cuda.is_available():
    print(f"   ✓ GPU detected!")
    print(f"   GPU count: {torch.cuda.device_count()}")
    print(f"   GPU name: {torch.cuda.get_device_name(0)}")
    print(f"   GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    print(f"   CUDA version: {torch.version.cuda}")
else:
    print(f"   ✗ No GPU detected")
    print(f"\n   Possible reasons:")
    print(f"   1. PyTorch installed without CUDA support (CPU-only)")
    print(f"   2. NVIDIA GPU drivers not installed")
    print(f"   3. CUDA toolkit not installed")

    # Check if it's CPU-only PyTorch
    print(f"\n4. Checking PyTorch build:")
    print(f"   PyTorch version: {torch.__version__}")

    if "+cpu" in torch.__version__:
        print(f"   ⚠️  You have CPU-only PyTorch installed!")
        print(f"\n   To fix, reinstall PyTorch with CUDA:")
        print(f"   pip uninstall torch torchvision torchaudio")
        print(f"   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121")
    else:
        print(f"   PyTorch appears to have CUDA support")
        print(f"   Check NVIDIA drivers: nvidia-smi")

# Check CUDA build info
print(f"\n5. PyTorch CUDA build info:")
print(f"   Built with CUDA: {torch.version.cuda is not None}")
if torch.version.cuda:
    print(f"   CUDA version: {torch.version.cuda}")
print(f"   cuDNN version: {torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else 'N/A'}")

# Test tensor on CUDA
if torch.cuda.is_available():
    print(f"\n6. Testing GPU tensor creation:")
    try:
        test_tensor = torch.randn(100, 100).cuda()
        print(f"   ✓ GPU tensor creation successful")
        print(f"   Tensor device: {test_tensor.device}")
    except Exception as e:
        print(f"   ✗ Error creating GPU tensor: {e}")

print("\n" + "=" * 60)
