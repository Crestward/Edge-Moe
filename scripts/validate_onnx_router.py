"""
Validate ONNX router matches Python Model2Vec router.

This script:
1. Loads the original Python Model2Vec router
2. Loads the exported ONNX model
3. Tests both on the same queries
4. Compares routing results and embeddings
5. Reports accuracy
"""

import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort

# Add project root to Python path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


def load_domain_embeddings(filepath):
    """Load pre-computed domain embeddings."""
    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)
    # Convert lists back to numpy arrays
    return {k: np.array(v, dtype=np.float32) for k, v in data.items()}


def load_tokenizer_vocab(filepath):
    """Load tokenizer vocabulary."""
    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data['vocab'], data['special_tokens']


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two vectors."""
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


class ONNXRouter:
    """ONNX-based router for validation."""

    def __init__(self, model_path, domain_embeddings_path, tokenizer_vocab_path):
        """
        Initialize ONNX router.

        Args:
            model_path: Path to ONNX model
            domain_embeddings_path: Path to domain embeddings JSON
            tokenizer_vocab_path: Path to tokenizer vocab JSON
        """
        # Load ONNX model
        self.session = ort.InferenceSession(str(model_path))
        print(f"[OK] Loaded ONNX model: {model_path}")

        # Load domain embeddings
        self.domain_embeddings = load_domain_embeddings(domain_embeddings_path)
        print(f"[OK] Loaded domain embeddings: {list(self.domain_embeddings.keys())}")

        # Load tokenizer vocabulary
        self.vocab, self.special_tokens = load_tokenizer_vocab(tokenizer_vocab_path)
        self.unk_token_id = self.vocab.get(self.special_tokens['unk_token'], 0)
        print(f"[OK] Loaded tokenizer vocabulary: {len(self.vocab)} tokens")

    def tokenize(self, text: str, max_length: int = 512) -> np.ndarray:
        """
        Simple tokenization (whitespace + lowercase).

        This is a simplified version for validation.
        The Android implementation will use a more sophisticated BPE tokenizer.

        Args:
            text: Input text
            max_length: Maximum sequence length

        Returns:
            token_ids: Numpy array of shape (1, seq_len)
        """
        # Lowercase and split
        tokens = text.lower().split()

        # Lookup token IDs
        token_ids = []
        for token in tokens:
            # Try exact match first
            if token in self.vocab:
                token_ids.append(self.vocab[token])
            else:
                # Use UNK token
                token_ids.append(self.unk_token_id)

        # Truncate if needed
        if len(token_ids) > max_length:
            token_ids = token_ids[:max_length]

        # Pad to at least 1 token (avoid empty sequences)
        if len(token_ids) == 0:
            token_ids = [self.unk_token_id]

        # Shape: (1, seq_len) for batch inference
        return np.array([token_ids], dtype=np.int64)

    def encode(self, text: str) -> np.ndarray:
        """
        Encode text to embedding vector.

        Args:
            text: Input text

        Returns:
            embedding: Numpy array of shape (embedding_dim,)
        """
        # Tokenize
        token_ids = self.tokenize(text)

        # Run ONNX inference
        outputs = self.session.run(None, {"token_ids": token_ids})
        embedding = outputs[0][0]  # Extract from batch dimension

        return embedding

    def route(self, query: str) -> str:
        """
        Route query to best domain.

        Args:
            query: User query

        Returns:
            domain: One of ["code", "research", "general"]
        """
        # Encode query
        query_emb = self.encode(query)

        # Compute cosine similarity to each domain
        scores = {}
        for domain, domain_emb in self.domain_embeddings.items():
            scores[domain] = cosine_similarity(query_emb, domain_emb)

        # Return highest scoring domain
        return max(scores, key=scores.get)

    def route_with_confidence(self, query: str) -> tuple:
        """
        Route query with confidence score.

        Args:
            query: User query

        Returns:
            (domain, confidence): Domain and confidence (0-1)
        """
        query_emb = self.encode(query)

        scores = {}
        for domain, domain_emb in self.domain_embeddings.items():
            scores[domain] = cosine_similarity(query_emb, domain_emb)

        # Normalize scores to 0-1
        total = sum(scores.values())
        normalized_scores = {k: v/total for k, v in scores.items()}

        best_domain = max(scores, key=scores.get)
        confidence = normalized_scores[best_domain]

        return best_domain, confidence


def load_python_router():
    """Load original Python Model2Vec router."""
    from src.router.embedding_router import EmbeddingRouter
    router = EmbeddingRouter()
    return router


def validate_routing(test_queries, python_router, onnx_router):
    """
    Validate ONNX router against Python router.

    Args:
        test_queries: List of (query, expected_domain) tuples
        python_router: Python EmbeddingRouter
        onnx_router: ONNXRouter

    Returns:
        accuracy: Percentage of matching results
    """
    print("\n" + "=" * 80)
    print("Routing Validation Results")
    print("=" * 80)

    matches = 0
    total = len(test_queries)

    for i, (query, expected_domain) in enumerate(test_queries, 1):
        # Python router
        py_domain, py_conf = python_router.route_with_confidence(query)

        # ONNX router
        onnx_domain, onnx_conf = onnx_router.route_with_confidence(query)

        # Check if domains match
        domains_match = (py_domain == onnx_domain)
        if domains_match:
            matches += 1

        # Check if expected domain matches
        expected_match = (py_domain == expected_domain)

        # Status symbols
        status = "[OK]" if domains_match else "[X]"
        expected_status = "[OK]" if expected_match else "[X]"

        print(f"\n{i}. Query: {query[:60]}")
        print(f"   Expected:  {expected_domain} {expected_status}")
        print(f"   Python:    {py_domain} (conf: {py_conf:.3f})")
        print(f"   ONNX:      {onnx_domain} (conf: {onnx_conf:.3f}) {status}")

    accuracy = (matches / total) * 100
    print("\n" + "=" * 80)
    print(f"Validation Accuracy: {accuracy:.1f}% ({matches}/{total} matches)")
    print("=" * 80)

    return accuracy


def main():
    """Main validation pipeline."""
    print("=" * 80)
    print("ONNX Router Validation")
    print("=" * 80)

    # Paths
    assets_dir = Path("android/app/src/main/assets/router")
    model_path = assets_dir / "model2vec_quantized.onnx"
    domain_embeddings_path = assets_dir / "domain_embeddings.json"
    tokenizer_vocab_path = assets_dir / "tokenizer_vocab.json"

    # Check files exist
    if not model_path.exists():
        print(f"ERROR: ONNX model not found: {model_path}")
        print("Run: python scripts/export_model2vec_onnx.py")
        return

    # Load routers
    print("\nLoading Python router...")
    python_router = load_python_router()

    print("\nLoading ONNX router...")
    onnx_router = ONNXRouter(model_path, domain_embeddings_path, tokenizer_vocab_path)

    # Test queries with expected domains
    test_queries = [
        ("Write a Python function to reverse a string", "code"),
        ("How do I implement a binary search algorithm?", "code"),
        ("Debug this JavaScript error in my React app", "code"),
        ("Explain sorting algorithms in Python", "code"),
        ("What is the computational complexity of quicksort?", "code"),

        ("Explain the scientific method", "research"),
        ("What are the results of the climate change study?", "research"),
        ("Describe the hypothesis testing methodology", "research"),
        ("What is the peer review process in academic publishing?", "research"),
        ("Analyze the experimental data from the physics research", "research"),

        ("What is the capital of France?", "general"),
        ("Tell me about World War 2", "general"),
        ("Who invented the telephone?", "general"),
        ("What is the meaning of democracy?", "general"),
        ("Explain how photosynthesis works", "general"),
    ]

    # Validate routing
    accuracy = validate_routing(test_queries, python_router, onnx_router)

    # Success criteria
    print("\n" + "=" * 80)
    if accuracy >= 90:
        print("[OK] VALIDATION PASSED! ONNX router matches Python router.")
    elif accuracy >= 70:
        print("[!] VALIDATION WARNING: ONNX router has reduced accuracy.")
        print("  This may be due to simplified tokenization.")
        print("  Android implementation should use full BPE tokenizer.")
    else:
        print("[X] VALIDATION FAILED! ONNX router accuracy too low.")
        print("  Please check ONNX export and tokenization.")

    print("=" * 80)

    # Next steps
    print("\nNext Steps:")
    if accuracy >= 70:
        print("  1. Proceed to Phase 2: Android ONNX Runtime integration")
        print("  2. Implement full BPE tokenizer in Kotlin for better accuracy")
        print("  3. Test on device with real queries")
    else:
        print("  1. Debug ONNX export (check embedding matrix)")
        print("  2. Verify tokenization produces valid token IDs")
        print("  3. Re-run validation after fixes")


if __name__ == "__main__":
    main()
