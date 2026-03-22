"""
Export Model2Vec router to ONNX format for Android deployment.

This script:
1. Loads the Model2Vec potion-base-8M model
2. Extracts the embedding matrix
3. Creates a PyTorch wrapper for ONNX export
4. Exports to ONNX with INT8 quantization
5. Pre-computes domain embeddings
6. Extracts tokenizer vocabulary

Output files (saved to android/app/src/main/assets/router/):
- model2vec_quantized.onnx (~2-3MB)
- domain_embeddings.json (~2KB)
- tokenizer_vocab.json (~500KB)
"""

import json
import os
from pathlib import Path

import numpy as np
import onnx
import torch
import torch.nn as nn
from onnxruntime.quantization import quantize_dynamic, QuantType


class Model2VecONNX(nn.Module):
    """PyTorch wrapper for Model2Vec embedding model for ONNX export."""

    def __init__(self, embedding_matrix: np.ndarray):
        """
        Initialize with pre-trained embedding matrix.

        Args:
            embedding_matrix: Numpy array of shape (vocab_size, embedding_dim)
        """
        super().__init__()
        # Convert numpy to torch tensor
        embeddings_tensor = torch.from_numpy(embedding_matrix).float()
        self.embeddings = nn.Embedding.from_pretrained(embeddings_tensor, freeze=True)
        self.embedding_dim = embedding_matrix.shape[1]

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        """
        Forward pass: embedding lookup + mean pooling.

        Args:
            token_ids: LongTensor of shape (batch_size, seq_len)

        Returns:
            embeddings: FloatTensor of shape (batch_size, embedding_dim)
        """
        # Embedding lookup: (batch_size, seq_len, embedding_dim)
        embeds = self.embeddings(token_ids)

        # Mean pooling over sequence dimension
        # (batch_size, embedding_dim)
        pooled = torch.mean(embeds, dim=1)

        # L2 normalization (Model2Vec uses normalized embeddings)
        normalized = torch.nn.functional.normalize(pooled, p=2, dim=1)

        return normalized


def load_model2vec():
    """Load Model2Vec potion-base-8M model."""
    print("Loading Model2Vec potion-base-8M...")
    try:
        from model2vec import StaticModel
        model = StaticModel.from_pretrained("minishlab/potion-base-8M")
        print("[OK] Model loaded successfully")
        return model
    except ImportError:
        print("ERROR: model2vec not installed. Run: pip install model2vec")
        raise
    except Exception as e:
        print(f"ERROR: Failed to load model: {e}")
        raise


def extract_embedding_matrix(model):
    """
    Extract embedding matrix from Model2Vec model.

    Returns:
        embedding_matrix: Numpy array of shape (vocab_size, embedding_dim)
    """
    print("Extracting embedding matrix...")
    # Model2Vec stores embeddings in model.embedding attribute
    embedding_matrix = model.embedding  # Shape: (vocab_size, embedding_dim)
    vocab_size, embedding_dim = embedding_matrix.shape
    print(f"[OK] Embedding matrix: {vocab_size} tokens x {embedding_dim} dimensions")
    return embedding_matrix


def extract_tokenizer_vocab(model):
    """
    Extract tokenizer vocabulary from Model2Vec.

    Returns:
        vocab: Dict mapping token string to token ID
    """
    print("Extracting tokenizer vocabulary...")
    # Model2Vec uses Hugging Face tokenizers (BPE)
    tokenizer = model.tokenizer

    # Get vocabulary: token -> id mapping
    vocab = tokenizer.get_vocab()
    print(f"[OK] Vocabulary size: {len(vocab)} tokens")

    # Get special tokens
    special_tokens = {
        "pad_token": tokenizer.pad_token if hasattr(tokenizer, 'pad_token') else "[PAD]",
        "unk_token": tokenizer.unk_token if hasattr(tokenizer, 'unk_token') else "[UNK]",
        "cls_token": tokenizer.cls_token if hasattr(tokenizer, 'cls_token') else "[CLS]",
        "sep_token": tokenizer.sep_token if hasattr(tokenizer, 'sep_token') else "[SEP]",
    }

    return vocab, special_tokens


def create_domain_embeddings(model):
    """
    Pre-compute domain embeddings for code, research, general.

    Args:
        model: Model2Vec StaticModel

    Returns:
        domain_embeddings: Dict mapping domain name to embedding (list of floats)
    """
    print("Creating domain embeddings...")

    domain_texts = {
        "code": "programming code python java function class algorithm implementation debug software development",
        "research": "scientific research paper study experiment hypothesis analysis data methodology academic publication",
        "general": "general knowledge question explanation information facts describe what how why",
    }

    domain_embeddings = {}
    for domain, text in domain_texts.items():
        # Encode using Model2Vec
        embedding = model.encode(text)
        # Convert to list for JSON serialization
        domain_embeddings[domain] = embedding.tolist()
        print(f"  [OK] {domain}: {len(embedding)} dimensions")

    return domain_embeddings


def export_to_onnx(embedding_matrix, output_path):
    """
    Export embedding model to ONNX format.

    Args:
        embedding_matrix: Numpy array (vocab_size, embedding_dim)
        output_path: Path to save ONNX model
    """
    print(f"Exporting to ONNX: {output_path}")

    # Create PyTorch wrapper
    model = Model2VecONNX(embedding_matrix)
    model.eval()

    # Dummy input for tracing
    # Shape: (batch_size=1, seq_len=10)
    dummy_input = torch.randint(0, embedding_matrix.shape[0], (1, 10), dtype=torch.long)

    # Export to ONNX
    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        input_names=["token_ids"],
        output_names=["query_embedding"],
        dynamic_axes={
            "token_ids": {0: "batch_size", 1: "seq_len"},  # Dynamic batch and sequence
            "query_embedding": {0: "batch_size"}
        },
        opset_version=14,  # Stable opset version
        do_constant_folding=True,
    )

    print(f"[OK] ONNX model exported")

    # Verify ONNX model
    onnx_model = onnx.load(output_path)
    onnx.checker.check_model(onnx_model)
    print("[OK] ONNX model validated")


def quantize_onnx_model(input_path, output_path):
    """
    Quantize ONNX model to INT8 for smaller size.

    Args:
        input_path: Path to original ONNX model
        output_path: Path to save quantized model
    """
    print(f"Quantizing ONNX model to INT8...")

    quantize_dynamic(
        input_path,
        output_path,
        weight_type=QuantType.QUInt8
    )

    # Get file sizes
    original_size = os.path.getsize(input_path) / 1024  # KB
    quantized_size = os.path.getsize(output_path) / 1024  # KB
    compression_ratio = (1 - quantized_size / original_size) * 100

    print(f"[OK] Original model: {original_size:.0f} KB")
    print(f"[OK] Quantized model: {quantized_size:.0f} KB ({compression_ratio:.1f}% reduction)")


def save_json(data, filepath):
    """Save data to JSON file."""
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    file_size = os.path.getsize(filepath) / 1024  # KB
    print(f"[OK] Saved {filepath} ({file_size:.1f} KB)")


def main():
    """Main export pipeline."""
    print("=" * 60)
    print("Model2Vec to ONNX Export Pipeline")
    print("=" * 60)

    # Output directory
    output_dir = Path("android/app/src/main/assets/router")
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"\nOutput directory: {output_dir}")

    # 1. Load Model2Vec
    model2vec = load_model2vec()

    # 2. Extract embedding matrix
    embedding_matrix = extract_embedding_matrix(model2vec)

    # 3. Extract tokenizer vocabulary
    vocab, special_tokens = extract_tokenizer_vocab(model2vec)

    # 4. Create domain embeddings
    domain_embeddings = create_domain_embeddings(model2vec)

    # 5. Export to ONNX
    onnx_path = output_dir / "model2vec.onnx"
    export_to_onnx(embedding_matrix, str(onnx_path))

    # 6. Quantize ONNX model
    quantized_path = output_dir / "model2vec_quantized.onnx"
    quantize_onnx_model(str(onnx_path), str(quantized_path))

    # 7. Save domain embeddings
    domain_embeddings_path = output_dir / "domain_embeddings.json"
    save_json(domain_embeddings, str(domain_embeddings_path))

    # 8. Save tokenizer vocabulary
    tokenizer_data = {
        "vocab": vocab,
        "special_tokens": special_tokens
    }
    tokenizer_vocab_path = output_dir / "tokenizer_vocab.json"
    save_json(tokenizer_data, str(tokenizer_vocab_path))

    # 9. Clean up unquantized model (save space)
    if onnx_path.exists():
        os.remove(onnx_path)
        print(f"[OK] Removed unquantized model (keeping quantized version only)")

    # Summary
    print("\n" + "=" * 60)
    print("Export Complete!")
    print("=" * 60)
    print(f"\nGenerated files in {output_dir}:")
    print(f"  1. model2vec_quantized.onnx - Quantized ONNX model (~2-3MB)")
    print(f"  2. domain_embeddings.json - Pre-computed domain embeddings (~2KB)")
    print(f"  3. tokenizer_vocab.json - Tokenizer vocabulary (~500KB)")
    print(f"\nTotal size: ~3-4MB")
    print("\nNext steps:")
    print("  1. Run: python scripts/validate_onnx_router.py")
    print("  2. Integrate into Android app (Phase 2)")


if __name__ == "__main__":
    main()
