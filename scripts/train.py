#!/usr/bin/env python3
"""
Train the DSR (Distilling Structural Reasoning) framework.

This script runs the full training pipeline:
    1. Train CFS retriever on hard negative triplets
    2. Build augmented dataset D_aug with structural rationales
    3. Distill student model (Llama-3-8B) on Teacher rationales

Example usage:
    python scripts/train.py --dataset top --data_dir ./data/top --output_dir ./checkpoints

    # With specific model sizes
    python scripts/train.py \\
        --dataset top \\
        --data_dir ./data/top \\
        --student_model meta-llama/Meta-Llama-3-8B-Instruct \\
        --output_dir ./checkpoints \\
        --use_gold_rationale  # Faster: no teacher inference
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train DSR: Distilling Structural Reasoning for Semantic Parsing",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Dataset
    parser.add_argument(
        "--dataset",
        type=str,
        default="top",
        choices=["top", "topv2", "atis", "snips"],
        help="Dataset to train on",
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default="./data",
        help="Root directory containing dataset files",
    )

    # Models
    parser.add_argument(
        "--student_model",
        type=str,
        default="meta-llama/Meta-Llama-3-8B-Instruct",
        help="HuggingFace student model name or path",
    )
    parser.add_argument(
        "--teacher_model",
        type=str,
        default="meta-llama/Llama-2-70b-chat-hf",
        help="HuggingFace teacher model name or path",
    )
    parser.add_argument(
        "--retriever_model",
        type=str,
        default="roberta-large",
        help="HuggingFace model for CFS retriever initialization",
    )

    # CFS Training
    parser.add_argument(
        "--cfs_epochs",
        type=int,
        default=10,
        help="Number of CFS retriever training epochs",
    )
    parser.add_argument(
        "--cfs_temperature",
        type=float,
        default=0.05,
        help="InfoNCE temperature τ for CFS training",
    )
    parser.add_argument(
        "--jaccard_threshold",
        type=float,
        default=0.5,
        help="Jaccard similarity threshold for hard negative mining",
    )
    parser.add_argument(
        "--top_k_demos",
        type=int,
        default=5,
        help="Number of demonstrations to retrieve per example",
    )

    # Distillation
    parser.add_argument(
        "--use_gold_rationale",
        action="store_true",
        default=True,
        help="Use gold logical forms to generate rationales (no teacher inference needed)",
    )
    parser.add_argument(
        "--student_epochs",
        type=int,
        default=3,
        help="Number of student training epochs",
    )
    parser.add_argument(
        "--student_batch_size",
        type=int,
        default=4,
        help="Student training batch size",
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=2e-4,
        help="Learning rate for student training",
    )
    parser.add_argument(
        "--use_lora",
        action="store_true",
        default=True,
        help="Use LoRA for parameter-efficient fine-tuning",
    )
    parser.add_argument(
        "--lora_r",
        type=int,
        default=16,
        help="LoRA rank",
    )

    # Output
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./checkpoints",
        help="Directory to save checkpoints",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    print("\n" + "=" * 60)
    print("Distilling Structural Reasoning (DSR)")
    print("Efficient Semantic Parsing via CoT Rationalization")
    print("=" * 60)
    print(f"\nConfiguration:")
    print(f"  Dataset:          {args.dataset}")
    print(f"  Data directory:   {args.data_dir}")
    print(f"  Student model:    {args.student_model}")
    print(f"  Output directory: {args.output_dir}")
    print(f"  Use gold rationale: {args.use_gold_rationale}")
    print()

    from src.pipeline import DSRTrainingPipeline

    pipeline = DSRTrainingPipeline(
        dataset_name=args.dataset,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        top_k_demos=args.top_k_demos,
        use_gold_rationale=args.use_gold_rationale,
    )
    pipeline.run()


if __name__ == "__main__":
    main()
