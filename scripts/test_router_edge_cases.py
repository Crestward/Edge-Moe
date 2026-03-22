"""
Test router on ambiguous/edge case examples
"""

import torch
from transformers import AutoTokenizer, AutoModel
import sys
import os

# Add parent to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.models import DomainRouter

# Edge cases to test
EDGE_CASES = [
    # Code with lots of comments (looks like prose)
    {
        "text": """
        # This function calculates the fibonacci sequence
        # It uses dynamic programming for efficiency
        # The time complexity is O(n) and space is O(1)
        def fibonacci(n):
            a, b = 0, 1
            for i in range(n):
                a, b = b, a + b
            return a
        """,
        "expected": 0,  # Code
        "description": "Code with many comments"
    },

    # Wikipedia article about programming
    {
        "text": """
        Python is a high-level, general-purpose programming language. Its design
        philosophy emphasizes code readability with the use of significant indentation.
        Python is dynamically typed and garbage-collected. It was created by Guido van
        Rossum and first released in 1991.
        """,
        "expected": 1,  # General (it's about code, but written as encyclopedia)
        "description": "Wikipedia article about programming"
    },

    # Research abstract about Wikipedia
    {
        "text": """
        Analyzing Wikipedia Edit Patterns: A Machine Learning Approach

        We present a comprehensive study of Wikipedia editing patterns using deep
        learning techniques. Our model achieves 94% accuracy in predicting editor
        retention based on their first 10 edits. We analyzed 1.2M editors across
        50 language editions.
        """,
        "expected": 2,  # Research
        "description": "Research paper about Wikipedia"
    },

    # Code snippet in a tutorial (prose-heavy)
    {
        "text": """
        To create a web server in Python, you first need to import the necessary
        modules. Here's how you do it: import http.server and socketserver.
        Then you can create a simple server that listens on port 8000.
        """,
        "expected": 1,  # Could be General or Code - ambiguous!
        "description": "Tutorial text with code mentions"
    },

    # Math-heavy research (looks like code with symbols)
    {
        "text": """
        On the Convergence of Gradient Descent

        We prove that for f(x) = ||Ax - b||^2, gradient descent with step size
        α < 2/λ_max converges at rate O(1/k). Let x_{k+1} = x_k - α∇f(x_k),
        then ||x_k - x*|| ≤ (1 - αλ_min)^k ||x_0 - x*||.
        """,
        "expected": 2,  # Research
        "description": "Math-heavy research paper"
    }
]


def test_router_edge_cases(model_path):
    """Test router on edge cases"""
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("=" * 70)
    print("ROUTER EDGE CASE TESTING")
    print("=" * 70)
    print(f"Device: {device}")
    print(f"Model: {model_path}")

    # Load model
    print("\n1. Loading router...")
    checkpoint = torch.load(os.path.join(model_path, 'best_router.pt'),
                           map_location=device)

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained("LiquidAI/LFM2-1.2B")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Recreate router (simplified - just for testing)
    base_model = AutoModel.from_pretrained(
        "LiquidAI/LFM2-1.2B",
        torch_dtype=torch.bfloat16,
        device_map=device,
        trust_remote_code=True
    )

    hidden_size = base_model.config.hidden_size
    router_head = DomainRouter(hidden_size=hidden_size, num_experts=3).to(device)

    # Load weights (just the router head)
    router_head.load_state_dict(
        {k.replace('router_head.', ''): v
         for k, v in checkpoint['router_state_dict'].items()
         if 'router_head' in k}
    )

    base_model.eval()
    router_head.eval()

    # Test each edge case
    print("\n2. Testing edge cases...")
    print("=" * 70)

    domain_names = ['Code', 'General', 'Research']
    correct = 0

    for i, case in enumerate(EDGE_CASES, 1):
        print(f"\nTest {i}: {case['description']}")
        print(f"Expected: {domain_names[case['expected']]}")

        # Tokenize
        encoding = tokenizer(
            case['text'],
            max_length=256,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        ).to(device)

        # Get prediction
        with torch.no_grad():
            outputs = base_model(
                input_ids=encoding['input_ids'],
                attention_mask=encoding['attention_mask'],
                output_hidden_states=True
            )

            hidden_states = outputs.last_hidden_state

            # Mean pooling
            mask_expanded = encoding['attention_mask'].unsqueeze(-1).expand(hidden_states.size()).float()
            sum_hidden = torch.sum(hidden_states * mask_expanded, dim=1)
            sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
            pooled = sum_hidden / sum_mask

            _, router_logits = router_head(pooled.unsqueeze(1))
            router_logits = router_logits.squeeze(1)

            probs = torch.softmax(router_logits, dim=-1)
            predicted = torch.argmax(probs, dim=-1).item()

        # Show results
        print(f"Predicted: {domain_names[predicted]}")
        print(f"Confidence: Code={probs[0, 0]:.1%}, General={probs[0, 1]:.1%}, Research={probs[0, 2]:.1%}")

        if predicted == case['expected']:
            print("✓ CORRECT")
            correct += 1
        else:
            print("✗ INCORRECT (but this might be okay for ambiguous cases)")

    print("\n" + "=" * 70)
    print(f"Results: {correct}/{len(EDGE_CASES)} correct ({correct/len(EDGE_CASES)*100:.1f}%)")
    print("=" * 70)

    if correct == len(EDGE_CASES):
        print("\n✓ Router handles edge cases perfectly!")
    elif correct >= len(EDGE_CASES) * 0.6:
        print("\n✓ Router performs reasonably on edge cases")
    else:
        print("\n⚠ Router struggles with ambiguous examples")


if __name__ == "__main__":
    model_path = "./models/router_real"

    if not os.path.exists(model_path):
        print(f"Error: Model not found at {model_path}")
        print("Run training first!")
    else:
        test_router_edge_cases(model_path)
