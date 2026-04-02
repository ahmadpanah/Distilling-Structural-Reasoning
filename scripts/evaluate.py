#!/usr/bin/env python3
"""
Evaluate a trained DSR student model on benchmark datasets.

Reproduces results from Table 2 of the paper:
    - TOP:   87.42% EM (our Distilled CoT-SR)
    - ATIS:  91.25% EM
    - SNIPS: 92.88% EM

Example:
    python scripts/evaluate.py \\
        --student_checkpoint ./checkpoints/student \\
        --dataset top \\
        --data_dir ./data/top \\
        --split test

    # Run ablation: no CFS retrieval
    python scripts/evaluate.py \\
        --student_checkpoint ./checkpoints/student \\
        --dataset top \\
        --data_dir ./data/top \\
        --no_cfs

    # Zero-shot domain transfer
    python scripts/evaluate.py \\
        --student_checkpoint ./checkpoints/student \\
        --dataset topv2 \\
        --data_dir ./data/topv2 \\
        --domain weather \\
        --zero_shot
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate DSR on semantic parsing benchmarks",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Model
    parser.add_argument("--student_checkpoint", type=str, required=True)
    parser.add_argument("--retriever_checkpoint", type=str, default=None)
    parser.add_argument("--use_vllm", action="store_true", default=False)

    # Data
    parser.add_argument(
        "--dataset",
        type=str,
        default="top",
        choices=["top", "topv2", "atis", "snips"],
    )
    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["train", "dev", "test"],
    )
    parser.add_argument("--domain", type=str, default=None, help="Filter by domain (TOPv2)")
    parser.add_argument(
        "--max_examples",
        type=int,
        default=None,
        help="Limit number of evaluation examples",
    )

    # Pipeline options
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument("--no_cfs", action="store_true", help="Disable CFS retrieval (ablation)")
    parser.add_argument("--no_critic", action="store_true", help="Disable Parser-Critic (ablation)")
    parser.add_argument("--zero_shot", action="store_true", help="Zero-shot: no domain-specific demos")

    # Output
    parser.add_argument("--output_file", type=str, default=None)

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    print(f"\nEvaluating DSR on {args.dataset.upper()} ({args.split})")
    print(f"Student checkpoint: {args.student_checkpoint}\n")

    # Load dataset
    from src.data.datasets import load_dataset

    dataset = load_dataset(args.dataset, args.data_dir)
    examples = dataset.get_split(args.split)

    if args.domain:
        examples = [ex for ex in examples if ex.get("domain") == args.domain]
        print(f"Filtered to domain '{args.domain}': {len(examples)} examples")

    if args.max_examples:
        examples = examples[:args.max_examples]

    print(f"Evaluating on {len(examples)} examples\n")

    # Build demo bank
    demo_bank = []
    if not args.no_cfs and not args.zero_shot:
        demo_bank = dataset.get_split("train")
        print(f"Demo bank: {len(demo_bank)} training examples")

    # Load pipeline
    from src.pipeline import DSRPipeline, DSRConfig

    config = DSRConfig(
        student_checkpoint=args.student_checkpoint,
        retriever_checkpoint=args.retriever_checkpoint,
        use_vllm=args.use_vllm,
        top_k_demos=0 if args.no_cfs else args.top_k,
        use_critic=not args.no_critic,
    )

    pipeline = DSRPipeline(config=config, demo_bank=demo_bank)
    pipeline.load()

    # Evaluate
    from src.evaluation.metrics import Evaluator

    evaluator = Evaluator(dataset_name=args.dataset.upper(), verbose=True)

    def parser_fn(query: str) -> str:
        result = pipeline.parse(query)
        return result["logical_form"]

    result = evaluator.evaluate(parser_fn, examples)
    print(f"\n{result}")

    # Save results
    if args.output_file:
        with open(args.output_file, "w") as f:
            json.dump(
                {
                    "dataset": args.dataset,
                    "split": args.split,
                    "exact_match": result.exact_match_pct,
                    "tree_f1": result.tree_f1,
                    "struct_error_rate": result.struct_error_rate,
                    "num_examples": result.num_examples,
                    "per_depth_em": result.per_depth_em,
                    "domain_results": result.domain_results,
                },
                f,
                indent=2,
            )
        print(f"\nResults saved to {args.output_file}")


if __name__ == "__main__":
    main()
