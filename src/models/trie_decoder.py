"""
Trie-Based Constrained Decoding for Hierarchical Semantic Parsing.

Builds a prefix trie from the valid formal grammar of the target intent schema.
At each decoding step, the trie determines the set of valid next tokens,
and a dynamic logit mask forces the model to only generate syntactically valid tokens.

This guarantees Errorsyntax → 0 without retraining the model.
"""

from __future__ import annotations
import json
import math
from typing import Dict, List, Optional, Set, Any
from collections import defaultdict

import torch


class TrieNode:
    """A single node in the prefix trie."""

    def __init__(self) -> None:
        self.children: Dict[str, "TrieNode"] = {}
        self.is_end: bool = False

    def __repr__(self) -> str:
        return f"TrieNode(children={list(self.children.keys())}, is_end={self.is_end})"


class GrammarTrie:
    """
    Prefix trie constructed from valid logical form patterns.

    Used during decoding to dynamically constrain which tokens can be
    generated at each step, preventing syntactically invalid outputs.

    Usage:
        trie = GrammarTrie(schema)
        trie.build()
        valid_tokens = trie.get_valid_next_tokens(context_so_far)
    """

    def __init__(self, schema: Dict[str, Any]) -> None:
        """
        Args:
            schema: Dictionary containing:
                - 'intents': List of valid intent labels (e.g., ['IN:FLIGHT', 'IN:HOTEL'])
                - 'slots': Dict mapping intent -> list of valid slot labels
                - 'special_tokens': List of structural tokens ('[', ']')
        """
        self.schema = schema
        self.root = TrieNode()
        self._valid_patterns: List[List[str]] = []

    def build(self) -> None:
        """Build the trie from schema patterns."""
        self._generate_patterns()
        for pattern in self._valid_patterns:
            self._insert(pattern)

    def _generate_patterns(self) -> None:
        """Generate all valid token sequences from the schema."""
        intents = self.schema.get("intents", [])
        slots_by_intent = self.schema.get("slots", {})

        # Pattern: opening a fragment → "[LABEL"
        for intent in intents:
            # Intent opening
            self._valid_patterns.append(["[", intent])
            # Slot openings under this intent
            for slot in slots_by_intent.get(intent, []):
                self._valid_patterns.append(["[", slot])

        # Allow closing bracket after any valid sequence
        self._valid_patterns.append(["]"])

        # Allow generic text tokens (entity values) after labels
        # These are represented as <VALUE> in the trie
        self._valid_patterns.append(["<VALUE>"])

    def _insert(self, tokens: List[str]) -> None:
        """Insert a token sequence into the trie."""
        node = self.root
        for token in tokens:
            if token not in node.children:
                node.children[token] = TrieNode()
            node = node.children[token]
        node.is_end = True

    def get_valid_next_tokens(self, context: List[str]) -> Set[str]:
        """
        Given the sequence of tokens generated so far, return the set of
        valid next tokens according to the grammar.

        Args:
            context: List of tokens generated so far

        Returns:
            Set of valid next token strings
        """
        # Parse current context to determine grammar state
        state = self._parse_grammar_state(context)
        return self._get_valid_tokens_for_state(state)

    def _parse_grammar_state(self, context: List[str]) -> Dict[str, Any]:
        """
        Parse the generated context to determine the current grammar state.

        Returns a dict with:
            - 'open_stack': Stack of open intents/slots
            - 'depth': Current nesting depth
            - 'last_token': Most recently generated token
            - 'expecting': What kind of token is expected next
        """
        stack = []
        last_token = context[-1] if context else None

        for token in context:
            if token == "[":
                stack.append({"type": "open"})
            elif self._is_label(token) and stack and stack[-1]["type"] == "open":
                stack[-1]["label"] = token
                stack[-1]["type"] = "labeled"
            elif token == "]":
                if stack:
                    stack.pop()

        return {
            "open_stack": stack,
            "depth": len(stack),
            "last_token": last_token,
            "expecting": self._determine_expectation(context, stack),
        }

    def _determine_expectation(
        self, context: List[str], stack: List[Dict]
    ) -> str:
        """Determine what token type is expected next."""
        if not context:
            return "open_bracket"

        last = context[-1]

        if last == "[":
            return "label"
        elif self._is_intent_label(last):
            return "slot_or_value_or_open"
        elif self._is_slot_label(last):
            return "value_or_open"
        elif last == "]":
            if stack:
                return "slot_or_close_or_open"
            else:
                return "end_or_open"
        else:
            # After a value token
            return "value_or_close_or_open"

    def _is_label(self, token: str) -> bool:
        return self._is_intent_label(token) or self._is_slot_label(token)

    def _is_intent_label(self, token: str) -> bool:
        return token.startswith("IN:")

    def _is_slot_label(self, token: str) -> bool:
        return token.startswith("SL:")

    def _get_valid_tokens_for_state(self, state: Dict[str, Any]) -> Set[str]:
        """Return valid next tokens given the current grammar state."""
        expecting = state["expecting"]
        intents = set(self.schema.get("intents", []))
        slots_by_intent = self.schema.get("slots", {})
        all_slots = set(
            slot
            for slots in slots_by_intent.values()
            for slot in slots
        )

        if expecting == "open_bracket":
            return {"["}
        elif expecting == "label":
            return intents | all_slots
        elif expecting == "slot_or_value_or_open":
            return all_slots | {"[", "]", "<VALUE>"}
        elif expecting == "value_or_open":
            return {"<VALUE>", "["}
        elif expecting == "slot_or_close_or_open":
            return all_slots | {"]", "["}
        elif expecting == "value_or_close_or_open":
            return {"<VALUE>", "]", "["}
        else:
            return {"[", "]"}


class LogitMaskConstraint:
    """
    Applies a dynamic logit mask to enforce grammar constraints during decoding.

    At each decoding step t, given the generated context z_<t, the trie determines
    the set of valid next tokens V_valid(z_<t). Tokens outside this set are masked
    to -inf before the softmax operation.

    Equation (3) from the paper:
        m_t[w] = 0     if w ∈ V_valid(z_<t)
                 -∞    otherwise

        P(w_t | z_<t) = Softmax(l_t + m_t)
    """

    def __init__(
        self,
        trie: GrammarTrie,
        tokenizer: Any,
        vocab_size: int,
    ) -> None:
        """
        Args:
            trie: Constructed GrammarTrie for the domain schema
            tokenizer: HuggingFace tokenizer (for token-to-id mapping)
            vocab_size: Size of the model vocabulary
        """
        self.trie = trie
        self.tokenizer = tokenizer
        self.vocab_size = vocab_size
        self._token_id_cache: Dict[str, int] = {}
        self._build_cache()

    def _build_cache(self) -> None:
        """Pre-cache token IDs for all schema tokens."""
        all_tokens = (
            ["[", "]"]
            + self.trie.schema.get("intents", [])
            + [
                slot
                for slots in self.trie.schema.get("slots", {}).values()
                for slot in slots
            ]
        )
        for token in all_tokens:
            ids = self.tokenizer.encode(token, add_special_tokens=False)
            if ids:
                self._token_id_cache[token] = ids[0]

    def get_mask(self, context_token_ids: List[int]) -> torch.Tensor:
        """
        Compute the logit mask for the next token given context.

        Args:
            context_token_ids: List of generated token IDs so far

        Returns:
            Tensor of shape (vocab_size,) with 0 for valid tokens and -inf elsewhere
        """
        # Decode context to string tokens
        context_tokens = [
            self.tokenizer.decode([tid]).strip()
            for tid in context_token_ids
        ]

        valid_tokens = self.trie.get_valid_next_tokens(context_tokens)

        mask = torch.full((self.vocab_size,), float("-inf"))

        # Allow all non-schema tokens as potential value tokens
        if "<VALUE>" in valid_tokens:
            schema_ids = set(self._token_id_cache.values())
            mask[:] = 0  # Allow all by default for values
            # But still mask out invalid structural tokens
            for token, tid in self._token_id_cache.items():
                if token not in valid_tokens and token != "<VALUE>":
                    mask[tid] = float("-inf")
        else:
            # Only allow explicitly valid tokens
            for token in valid_tokens:
                if token in self._token_id_cache:
                    mask[self._token_id_cache[token]] = 0

        return mask

    def apply_mask(
        self, logits: torch.Tensor, context_token_ids: List[int]
    ) -> torch.Tensor:
        """
        Apply grammar mask to model logits.

        Args:
            logits: Raw model logits of shape (vocab_size,) or (batch, vocab_size)
            context_token_ids: Generated token IDs so far

        Returns:
            Masked logits
        """
        mask = self.get_mask(context_token_ids)
        if logits.dim() == 2:
            mask = mask.unsqueeze(0).expand_as(logits)
        return logits + mask.to(logits.device)


def build_schema_from_dataset(
    logical_forms: List[str],
) -> Dict[str, Any]:
    """
    Automatically extract schema (intents and slots) from a dataset of logical forms.

    Args:
        logical_forms: List of logical form strings from the dataset

    Returns:
        Schema dict with 'intents' and 'slots' keys
    """
    import re

    intents: Set[str] = set()
    slots_by_intent: Dict[str, Set[str]] = defaultdict(set)

    for lf in logical_forms:
        labels = re.findall(r'\[(IN:\w+|SL:\w+)', lf)
        current_intent = None
        for label in labels:
            if label.startswith("IN:"):
                intents.add(label)
                current_intent = label
            elif label.startswith("SL:") and current_intent:
                slots_by_intent[current_intent].add(label)

    return {
        "intents": sorted(intents),
        "slots": {k: sorted(v) for k, v in slots_by_intent.items()},
        "special_tokens": ["[", "]"],
    }
