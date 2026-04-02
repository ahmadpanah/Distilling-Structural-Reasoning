"""
Semantic Fragment utilities for Hierarchical Semantic Parsing.

A Semantic Fragment is an atomic unit of a hierarchical logical form tree,
consisting of a non-terminal node (Intent or Slot) and its corresponding
span in the natural language query.
"""

from __future__ import annotations
import re
from dataclasses import dataclass, field
from typing import List, Optional, Tuple


@dataclass
class SemanticFragment:
    """
    Atomic unit of a hierarchical logical form tree.

    Attributes:
        label: The intent or slot label (e.g., 'IN:FLIGHT', 'SL:DEST')
        span: The text span this fragment covers
        children: Child fragments (nested intents/slots)
        depth: Tree depth (0 = root)
    """
    label: str
    span: str
    children: List["SemanticFragment"] = field(default_factory=list)
    depth: int = 0

    @property
    def is_intent(self) -> bool:
        return self.label.startswith("IN:")

    @property
    def is_slot(self) -> bool:
        return self.label.startswith("SL:")

    @property
    def root_intent(self) -> str:
        """Return root-level intent label."""
        return self.label if self.is_intent else ""

    def to_logical_form(self) -> str:
        """Convert fragment tree back to logical form string."""
        if not self.children:
            return f"[{self.label} {self.span} ]"
        child_str = " ".join(c.to_logical_form() for c in self.children)
        return f"[{self.label} {self.span} {child_str} ]"

    def dfs_sequence(self) -> List["SemanticFragment"]:
        """
        Depth-First Search linearization of the fragment tree.
        Used to generate the Structural Chain-of-Thought sequence.
        """
        result = [self]
        for child in self.children:
            result.extend(child.dfs_sequence())
        return result

    def __repr__(self) -> str:
        return f"SemanticFragment(label={self.label!r}, span={self.span!r}, depth={self.depth})"


def parse_logical_form(logical_form: str) -> Optional[SemanticFragment]:
    """
    Parse a hierarchical logical form string into a SemanticFragment tree.

    Example input: "[IN:FLIGHT [SL:DEST Boston ] [SL:ORG New York ] ]"

    Args:
        logical_form: String representation of the logical form

    Returns:
        Root SemanticFragment or None if parsing fails
    """
    tokens = _tokenize_logical_form(logical_form)
    if not tokens:
        return None
    try:
        fragment, _ = _parse_tokens(tokens, 0, depth=0)
        return fragment
    except (IndexError, ValueError, AssertionError):
        return None


def _tokenize_logical_form(logical_form: str) -> List[str]:
    """Tokenize a logical form string into bracket tokens and words."""
    # Split on brackets while keeping them
    pattern = r'(\[|\])'
    parts = re.split(pattern, logical_form)
    tokens = []
    for part in parts:
        part = part.strip()
        if part in ('[', ']'):
            tokens.append(part)
        elif part:
            tokens.extend(part.split())
    return [t for t in tokens if t]


def _parse_tokens(
    tokens: List[str], idx: int, depth: int
) -> Tuple[SemanticFragment, int]:
    """Recursively parse tokens into a SemanticFragment tree."""
    # Expect '['
    assert tokens[idx] == '[', f"Expected '[', got {tokens[idx]!r}"
    idx += 1

    # Next token is the label
    label = tokens[idx]
    idx += 1

    span_words = []
    children = []

    while idx < len(tokens) and tokens[idx] != ']':
        if tokens[idx] == '[':
            child, idx = _parse_tokens(tokens, idx, depth + 1)
            children.append(child)
        else:
            span_words.append(tokens[idx])
            idx += 1

    # Consume ']'
    if idx < len(tokens):
        idx += 1

    span = " ".join(span_words)
    fragment = SemanticFragment(label=label, span=span, children=children, depth=depth)
    return fragment, idx


def extract_all_fragments(root: SemanticFragment) -> List[SemanticFragment]:
    """Extract all fragments from a tree via DFS."""
    return root.dfs_sequence()


def compute_tree_f1(predicted: Optional[SemanticFragment],
                    gold: Optional[SemanticFragment]) -> float:
    """
    Compute Tree-F1 score between predicted and gold fragment trees.
    Measures structural overlap at the fragment level.
    """
    if predicted is None and gold is None:
        return 1.0
    if predicted is None or gold is None:
        return 0.0

    pred_fragments = set(
        (f.label, f.span) for f in predicted.dfs_sequence()
    )
    gold_fragments = set(
        (f.label, f.span) for f in gold.dfs_sequence()
    )

    if not gold_fragments:
        return 1.0 if not pred_fragments else 0.0

    true_positive = len(pred_fragments & gold_fragments)
    precision = true_positive / len(pred_fragments) if pred_fragments else 0.0
    recall = true_positive / len(gold_fragments)

    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def logical_form_to_dfs_steps(logical_form: str) -> List[str]:
    """
    Convert a logical form into Structural CoT steps (DFS order).

    Returns a list of natural-language reasoning steps that describe
    the hierarchical decomposition of the logical form.

    Example:
        Input:  "[IN:FLIGHT [SL:DEST Boston ] ]"
        Output: [
            "Step 1: Identify Root Intent [IN:FLIGHT] - The user wants flight information.",
            "Step 2: Identify Slot [SL:DEST] with value 'Boston' under [IN:FLIGHT]."
        ]
    """
    root = parse_logical_form(logical_form)
    if root is None:
        return []

    fragments = root.dfs_sequence()
    steps = []
    for i, frag in enumerate(fragments, 1):
        indent = "  " * frag.depth
        if frag.depth == 0:
            steps.append(
                f"Step {i}: {indent}Identify Root Intent [{frag.label}]"
                + (f" spanning '{frag.span}'" if frag.span else "")
                + "."
            )
        elif frag.is_intent:
            steps.append(
                f"Step {i}: {indent}Identify Nested Intent [{frag.label}]"
                + (f" spanning '{frag.span}'" if frag.span else "")
                + f" (depth {frag.depth})."
            )
        else:
            steps.append(
                f"Step {i}: {indent}Identify Slot [{frag.label}]"
                + (f" with value '{frag.span}'" if frag.span else "")
                + f" (depth {frag.depth})."
            )
    return steps


def exact_match(predicted_lf: str, gold_lf: str) -> bool:
    """
    Strict Exact Match check: predicted logical form must be isomorphic
    to the gold standard. Normalizes whitespace before comparison.
    """
    def normalize(lf: str) -> str:
        return " ".join(lf.split())

    return normalize(predicted_lf) == normalize(gold_lf)
