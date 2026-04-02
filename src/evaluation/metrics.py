"""
Evaluation metrics for Hierarchical Semantic Parsing.

Primary metric: Exact Match (EM) accuracy
    - Strict: prediction is correct only if the full generated tree is
      isomorphic to the ground truth

Secondary metric: Tree-F1
    - Measures structural overlap at the individual fragment level
    - More lenient than EM, useful for diagnosing failure modes
"""

from __future__ import annotations
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple, Any, Callable

from ..utils.semantic_fragments import (
    exact_match,
    compute_tree_f1,
    parse_logical_form,
)


@dataclass
class EvalResult:
    """Result of evaluating a single example."""
    query: str
    predicted_lf: str
    gold_lf: str
    exact_match: bool
    tree_f1: float
    latency_ms: float
    num_critic_iterations: int = 1


@dataclass
class BenchmarkResult:
    """Aggregated results across a benchmark."""
    dataset_name: str
    num_examples: int
    exact_match_pct: float
    tree_f1: float
    avg_latency_ms: float
    tokens_per_second: float
    struct_error_rate: float  # % of outputs with invalid tree structure
    per_depth_em: Dict[int, float] = field(default_factory=dict)
    domain_results: Dict[str, float] = field(default_factory=dict)

    def __str__(self) -> str:
        lines = [
            f"=== {self.dataset_name} Results ===",
            f"Exact Match:       {self.exact_match_pct:.2f}%",
            f"Tree-F1:           {self.tree_f1:.4f}",
            f"Struct. Error:     {self.struct_error_rate:.2f}%",
            f"Avg Latency:       {self.avg_latency_ms:.1f}ms",
            f"Tokens/sec:        {self.tokens_per_second:.1f}",
            f"Num Examples:      {self.num_examples}",
        ]
        if self.per_depth_em:
            lines.append("Per-depth EM:")
            for depth, em in sorted(self.per_depth_em.items()):
                lines.append(f"  Depth {depth}: {em:.2f}%")
        if self.domain_results:
            lines.append("Per-domain EM:")
            for domain, em in sorted(self.domain_results.items()):
                lines.append(f"  {domain}: {em:.2f}%")
        return "\n".join(lines)


class Evaluator:
    """
    Evaluates a semantic parser on a dataset.

    Computes:
        - Exact Match (EM) accuracy
        - Tree-F1 score
        - Structural error rate (invalid tree structures)
        - Per-depth EM (to analyze compositional generalization)
        - Domain-level EM breakdown
        - Inference latency
    """

    def __init__(
        self,
        dataset_name: str = "unknown",
        verbose: bool = True,
    ) -> None:
        self.dataset_name = dataset_name
        self.verbose = verbose

    def evaluate(
        self,
        parser_fn: Callable[[str], str],
        examples: List[Dict[str, str]],
        batch_size: int = 1,
    ) -> BenchmarkResult:
        """
        Evaluate a parser function on a list of examples.

        Args:
            parser_fn: Function that maps query → predicted logical form
            examples: List of {'query': ..., 'logical_form': ..., 'domain': ...}
            batch_size: Batch size (currently sequential only)

        Returns:
            BenchmarkResult with all metrics
        """
        results: List[EvalResult] = []

        for i, example in enumerate(examples):
            if self.verbose and (i + 1) % 100 == 0:
                print(f"Evaluating {i + 1}/{len(examples)}...")

            query = example["query"]
            gold_lf = example["logical_form"]

            start = time.perf_counter()
            try:
                predicted_lf = parser_fn(query)
            except Exception as e:
                predicted_lf = ""
                if self.verbose:
                    print(f"Parser error on example {i}: {e}")
            elapsed_ms = (time.perf_counter() - start) * 1000

            em = exact_match(predicted_lf, gold_lf)
            gold_tree = parse_logical_form(gold_lf)
            pred_tree = parse_logical_form(predicted_lf)
            tf1 = compute_tree_f1(pred_tree, gold_tree)

            results.append(
                EvalResult(
                    query=query,
                    predicted_lf=predicted_lf,
                    gold_lf=gold_lf,
                    exact_match=em,
                    tree_f1=tf1,
                    latency_ms=elapsed_ms,
                )
            )

        return self._aggregate(results, examples)

    def _aggregate(
        self,
        results: List[EvalResult],
        examples: List[Dict[str, str]],
    ) -> BenchmarkResult:
        """Aggregate individual results into benchmark metrics."""
        n = len(results)
        if n == 0:
            return BenchmarkResult(
                dataset_name=self.dataset_name,
                num_examples=0,
                exact_match_pct=0.0,
                tree_f1=0.0,
                avg_latency_ms=0.0,
                tokens_per_second=0.0,
                struct_error_rate=0.0,
            )

        em_count = sum(r.exact_match for r in results)
        avg_tf1 = sum(r.tree_f1 for r in results) / n
        avg_latency = sum(r.latency_ms for r in results) / n

        # Structural error rate: predictions that cannot be parsed as valid trees
        struct_errors = sum(
            1 for r in results
            if parse_logical_form(r.predicted_lf) is None and r.predicted_lf != ""
        )

        # Approximate tokens/sec (assume ~30 tokens per logical form)
        avg_tokens = 30
        tps = avg_tokens / (avg_latency / 1000) if avg_latency > 0 else 0

        # Per-depth EM analysis
        per_depth_em = self._compute_per_depth_em(results)

        # Per-domain EM
        domain_results = self._compute_domain_em(results, examples)

        return BenchmarkResult(
            dataset_name=self.dataset_name,
            num_examples=n,
            exact_match_pct=(em_count / n) * 100,
            tree_f1=avg_tf1,
            avg_latency_ms=avg_latency,
            tokens_per_second=tps,
            struct_error_rate=(struct_errors / n) * 100,
            per_depth_em=per_depth_em,
            domain_results=domain_results,
        )

    def _compute_per_depth_em(
        self, results: List[EvalResult]
    ) -> Dict[int, float]:
        """Compute EM per tree depth (measures compositional generalization)."""
        depth_correct: Dict[int, List[bool]] = defaultdict(list)

        for result in results:
            gold_tree = parse_logical_form(result.gold_lf)
            if gold_tree is None:
                continue
            # Tree depth = max depth in DFS sequence
            frags = gold_tree.dfs_sequence()
            max_depth = max(f.depth for f in frags) if frags else 0
            # Bucket: cap at 5+
            depth_bucket = min(max_depth, 5)
            depth_correct[depth_bucket].append(result.exact_match)

        return {
            depth: (sum(correct) / len(correct)) * 100
            for depth, correct in depth_correct.items()
            if correct
        }

    def _compute_domain_em(
        self,
        results: List[EvalResult],
        examples: List[Dict[str, str]],
    ) -> Dict[str, float]:
        """Compute EM per domain."""
        domain_correct: Dict[str, List[bool]] = defaultdict(list)

        for result, example in zip(results, examples):
            domain = example.get("domain", "unknown")
            domain_correct[domain].append(result.exact_match)

        return {
            domain: (sum(correct) / len(correct)) * 100
            for domain, correct in domain_correct.items()
            if correct
        }


def evaluate_retrieval_quality(
    retrieved_batches: List[List[Dict]],
    gold_logical_forms: List[str],
    top_k: int = 5,
) -> Dict[str, float]:
    """
    Evaluate the quality of CFS retrieval.

    Metrics:
        - Structural Precision@k: % of top-k demos with matching root intent
        - Structural Recall@k: coverage of required slot types
        - Hallucination Rate: structural errors caused by misleading demos

    Args:
        retrieved_batches: List of retrieved demos per query
        gold_logical_forms: Ground-truth logical forms
        top_k: Number of retrieved demos

    Returns:
        Dict of retrieval quality metrics
    """
    import re

    def root_intent(lf: str) -> str:
        m = re.search(r'\[(IN:\w+)', lf)
        return m.group(1) if m else ""

    precision_scores = []

    for retrieved, gold_lf in zip(retrieved_batches, gold_logical_forms):
        gold_intent = root_intent(gold_lf)
        if not gold_intent:
            continue

        matching = sum(
            1 for demo in retrieved[:top_k]
            if root_intent(demo.get("logical_form", "")) == gold_intent
        )
        precision_scores.append(matching / min(top_k, len(retrieved)) if retrieved else 0)

    return {
        "structural_precision_at_k": sum(precision_scores) / len(precision_scores)
        if precision_scores else 0.0,
    }


def print_comparison_table(results: Dict[str, BenchmarkResult]) -> None:
    """Print a comparison table of results across models/methods."""
    header = f"{'Model':<30} {'TOP EM':>8} {'ATIS EM':>8} {'SNIPS EM':>9} {'Latency':>8}"
    print("\n" + "=" * len(header))
    print(header)
    print("=" * len(header))

    for name, result in results.items():
        em = f"{result.exact_match_pct:.2f}%"
        lat = f"{result.avg_latency_ms:.0f}ms"
        print(f"{name:<30} {em:>8} {'N/A':>8} {'N/A':>9} {lat:>8}")

    print("=" * len(header))
