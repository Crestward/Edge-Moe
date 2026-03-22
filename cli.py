#!/usr/bin/env python3
"""
EdgeMoE Command-Line Interface
===============================

A simple CLI for interacting with the EdgeMoE system.

Usage:
    # Single query
    python cli.py "Write a Python function to reverse a string"

    # Interactive mode
    python cli.py --interactive

    # Verbose mode (show routing decisions)
    python cli.py --verbose "Explain quantum entanglement"

    # Force specific domain
    python cli.py --domain code "sort a list"
"""

import sys
import os
import argparse
from typing import Optional

# Add src to path
sys.path.insert(0, os.path.dirname(__file__))

from src.inference.edgemoe_pipeline import EdgeMoEPipeline


class EdgeMoECLI:
    """Command-line interface for EdgeMoE"""

    def __init__(
        self,
        router_path: str = "./checkpoints/router_balanced",
        expert_dir: str = "./checkpoints",
        verbose: bool = False,
        force_domain: Optional[str] = None
    ):
        self.verbose = verbose
        self.force_domain = force_domain
        self.domain_map = {'code': 0, 'general': 1, 'research': 2}

        print("🚀 EdgeMoE - Mixture of Experts Language Model")
        print("=" * 70)

        # Initialize pipeline
        self.pipeline = EdgeMoEPipeline(
            router_path=router_path,
            expert_dir=expert_dir,
            base_model_name="LiquidAI/LFM2-1.2B",
            cache_capacity=2,
            device="cuda" if self._has_cuda() else "cpu"
        )

        print()
        if self.verbose:
            print("💡 Verbose mode: ON (showing routing decisions)")
        if self.force_domain:
            print(f"🎯 Domain: {force_domain.upper()} (forced)")
        print()

    def _has_cuda(self) -> bool:
        """Check if CUDA is available"""
        try:
            import torch
            return torch.cuda.is_available()
        except:
            return False

    def _format_confidence(self, confidence: dict) -> str:
        """Format confidence scores for display"""
        bars = []
        for domain, conf_str in confidence.items():
            conf = float(conf_str.strip('%')) / 100
            bar_length = int(conf * 20)
            bar = '█' * bar_length + '░' * (20 - bar_length)
            bars.append(f"  {domain:8s} [{bar}] {conf_str}")
        return '\n'.join(bars)

    def process_query(self, query: str) -> str:
        """
        Process a single query and return the response

        Args:
            query: User's input query

        Returns:
            Generated response text
        """
        if self.verbose:
            print(f"\n{'=' * 70}")
            print(f"Query: {query}")
            print('-' * 70)

        # Generate with stats for verbose mode
        result = self.pipeline.generate(
            query,
            max_length=150,
            temperature=0.7,
            return_stats=True
        )

        if self.verbose:
            print(f"\n🎯 Routing Decision:")
            print(f"  Selected: {result['domain'].upper()} (Expert {result['expert_id']})")
            print(f"\n📊 Confidence Scores:")
            print(self._format_confidence(result['confidence']))
            print(f"\n⚡ Performance:")
            print(f"  Total time: {result['timing']['total']}")
            print(f"  - Routing: {result['timing']['routing']}")
            print(f"  - Cache: {result['timing']['cache']} {'✅ HIT' if result['cache_hit'] else '❌ MISS'}")
            print(f"  - Generation: {result['timing']['generation']}")
            print(f"\n💬 Response:")
            print('-' * 70)

        response = result['text']

        if not self.verbose:
            # In non-verbose mode, just show a simple indicator
            domain_emoji = {'code': '💻', 'general': '📚', 'research': '🔬'}
            emoji = domain_emoji.get(result['domain'], '🤖')
            print(f"{emoji} [{result['domain'].upper()}]", end=" ")

        return response

    def interactive_mode(self):
        """Run interactive REPL mode"""
        print("=" * 70)
        print("🔄 INTERACTIVE MODE")
        print("=" * 70)
        print()
        print("Commands:")
        print("  /quit, /exit, /q - Exit interactive mode")
        print("  /stats          - Show session statistics")
        print("  /verbose        - Toggle verbose mode")
        print("  /clear          - Clear statistics")
        print("  /help           - Show this help")
        print()
        print("Type your query and press Enter. Ctrl+C to exit.")
        print("=" * 70)
        print()

        while True:
            try:
                # Get input
                query = input("\n💭 You: ").strip()

                if not query:
                    continue

                # Handle commands
                if query.lower() in ['/quit', '/exit', '/q']:
                    print("\n👋 Goodbye!")
                    break

                elif query.lower() == '/stats':
                    stats = self.pipeline.get_statistics()
                    print("\n📊 Session Statistics:")
                    print(f"  Total queries: {stats['total_queries']}")
                    print(f"  Domain distribution: {stats['domain_distribution']}")
                    print(f"  Avg latency: {stats['avg_latency_ms']:.1f}ms")
                    print(f"  Cache hit rate: {stats['cache_hit_rate']:.1%}")
                    continue

                elif query.lower() == '/verbose':
                    self.verbose = not self.verbose
                    print(f"\n💡 Verbose mode: {'ON' if self.verbose else 'OFF'}")
                    continue

                elif query.lower() == '/clear':
                    self.pipeline.reset_statistics()
                    print("\n🗑️  Statistics cleared")
                    continue

                elif query.lower() == '/help':
                    print("\n📖 Commands:")
                    print("  /quit, /exit, /q - Exit")
                    print("  /stats          - Show statistics")
                    print("  /verbose        - Toggle verbose mode")
                    print("  /clear          - Clear statistics")
                    continue

                # Process query
                response = self.process_query(query)
                print(response)

            except KeyboardInterrupt:
                print("\n\n👋 Goodbye!")
                break
            except Exception as e:
                print(f"\n❌ Error: {e}")
                if self.verbose:
                    import traceback
                    traceback.print_exc()

    def single_query(self, query: str):
        """Process a single query and exit"""
        response = self.process_query(query)
        print(response)
        print()  # Add newline at end


def main():
    """Main CLI entry point"""
    parser = argparse.ArgumentParser(
        description="EdgeMoE - Mixture of Experts Language Model CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Single query
  python cli.py "Write a Python function to reverse a string"

  # Interactive mode
  python cli.py --interactive

  # Verbose mode
  python cli.py --verbose "Explain quantum mechanics"

  # Force domain
  python cli.py --domain code "sort a list"

Domains: code, general, research
        """
    )

    parser.add_argument(
        'query',
        nargs='*',
        help='Query to process (omit for interactive mode)'
    )

    parser.add_argument(
        '-i', '--interactive',
        action='store_true',
        help='Run in interactive mode (REPL)'
    )

    parser.add_argument(
        '-v', '--verbose',
        action='store_true',
        help='Show routing decisions and performance stats'
    )

    parser.add_argument(
        '-d', '--domain',
        choices=['code', 'general', 'research'],
        help='Force specific domain (skip routing)'
    )

    parser.add_argument(
        '--router-path',
        default='./checkpoints/router_balanced',
        help='Path to router checkpoint'
    )

    parser.add_argument(
        '--expert-dir',
        default='./checkpoints',
        help='Directory containing expert checkpoints'
    )

    args = parser.parse_args()

    # Combine query parts into single string
    query_text = ' '.join(args.query) if args.query else None

    # Validate arguments
    if not args.interactive and not query_text:
        print("❌ Error: Provide a query or use --interactive mode")
        print()
        parser.print_help()
        sys.exit(1)

    try:
        # Initialize CLI
        cli = EdgeMoECLI(
            router_path=args.router_path,
            expert_dir=args.expert_dir,
            verbose=args.verbose,
            force_domain=args.domain
        )

        # Run appropriate mode
        if args.interactive:
            cli.interactive_mode()
        else:
            cli.single_query(query_text)

    except KeyboardInterrupt:
        print("\n\n👋 Interrupted by user")
        sys.exit(0)
    except Exception as e:
        print(f"\n❌ Fatal error: {e}")
        if args.verbose:
            import traceback
            traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
