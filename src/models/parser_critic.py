"""
Parser-Critic Feedback Loop

A post-hoc verification mechanism based on cycle consistency.
Addresses semantic inconsistencies where the generated logical form is
syntactically valid but factually misaligned with the query
(e.g., dropping a quantity constraint).

Mechanism:
  1. Parser generates candidate logical form ŷ
  2. Critic reconstructs natural language query x̂ from ŷ
  3. Accept ŷ only if cos(E(x), E(x̂)) > δ
  4. If rejected: increase temperature, resample, re-verify

Equation (4) from the paper:
    Score(ŷ) = cos(E(x), E(x̂)) > δ

where δ = 0.85 (balances latency and semantic fidelity),
maximum K = 3 regeneration iterations.
"""

from __future__ import annotations
import math
from dataclasses import dataclass
from typing import List, Optional, Callable, Any, Tuple

import torch
import torch.nn.functional as F


@dataclass
class VerificationResult:
    """Result of Parser-Critic verification."""
    accepted: bool
    logical_form: str
    score: float
    num_attempts: int
    reconstruction: str


class Critic:
    """
    Lightweight Critic module that approximates the inverse mapping P_θ(x|y).

    Given a candidate logical form ŷ, reconstructs a natural language query x̂.
    Can be implemented as:
      - A prompted Student model (zero-cost, used in paper experiments)
      - A separate lightweight seq2seq model
    """

    def __init__(
        self,
        reconstruct_fn: Optional[Callable[[str], str]] = None,
        sentence_encoder: Optional[Any] = None,
    ) -> None:
        """
        Args:
            reconstruct_fn: Function that maps logical_form → natural language query.
                            If None, uses a rule-based fallback.
            sentence_encoder: Sentence encoder for similarity scoring (e.g., Sentence-BERT).
                              If None, uses a mock encoder.
        """
        self.reconstruct_fn = reconstruct_fn or self._rule_based_reconstruct
        self.sentence_encoder = sentence_encoder

    def reconstruct(self, logical_form: str) -> str:
        """
        Reconstruct a natural language query from a logical form.

        Args:
            logical_form: Candidate logical form ŷ

        Returns:
            Reconstructed query x̂
        """
        return self.reconstruct_fn(logical_form)

    def score(self, original_query: str, reconstructed_query: str) -> float:
        """
        Compute semantic similarity between original and reconstructed query.

        Score(ŷ) = cos(E(x), E(x̂))

        Args:
            original_query: Original natural language query x
            reconstructed_query: Reconstructed query x̂ from the logical form

        Returns:
            Cosine similarity score in [0, 1]
        """
        if self.sentence_encoder is not None:
            return self._score_with_encoder(original_query, reconstructed_query)
        else:
            return self._lexical_similarity(original_query, reconstructed_query)

    def _score_with_encoder(self, q1: str, q2: str) -> float:
        """Compute cosine similarity using sentence encoder."""
        try:
            embs = self.sentence_encoder.encode([q1, q2])
            e1 = torch.tensor(embs[0])
            e2 = torch.tensor(embs[1])
            return F.cosine_similarity(e1.unsqueeze(0), e2.unsqueeze(0)).item()
        except Exception:
            return self._lexical_similarity(q1, q2)

    def _lexical_similarity(self, q1: str, q2: str) -> float:
        """
        Fallback: compute Jaccard similarity between query tokens.
        Used when no sentence encoder is available.
        """
        t1 = set(q1.lower().split())
        t2 = set(q2.lower().split())
        if not t1 | t2:
            return 1.0
        return len(t1 & t2) / len(t1 | t2)

    def _rule_based_reconstruct(self, logical_form: str) -> str:
        """
        Rule-based logical form → natural language reconstruction.
        Used as a fallback when no LLM-based critic is available.

        Extracts slot values and root intent to construct a basic query.
        """
        import re

        # Extract root intent
        intent_match = re.search(r'\[(IN:\w+)', logical_form)
        intent = intent_match.group(1) if intent_match else "IN:UNKNOWN"

        # Extract all slot values
        slot_values = re.findall(r'\[SL:\w+\s+([^\[\]]+?)\s*\]', logical_form)

        # Simple intent → verb mapping
        intent_to_verb = {
            "IN:FLIGHT": "book a flight",
            "IN:HOTEL": "book a hotel",
            "IN:WEATHER": "check the weather",
            "IN:REMINDER": "set a reminder",
            "IN:NAVIGATION": "navigate",
            "IN:CANCEL": "cancel",
            "IN:SEARCH": "search for",
        }
        verb = intent_to_verb.get(intent, intent.replace("IN:", "").lower())
        reconstruction = verb
        if slot_values:
            reconstruction += " " + " ".join(slot_values)

        return reconstruction


class ParserCriticLoop:
    """
    Parser-Critic Feedback Loop for semantic self-correction.

    Wraps any parser function with a cycle-consistency verification step.
    Regenerates if the logical form is semantically misaligned with the query.

    Parameters (from paper):
        δ = 0.85  (acceptance threshold)
        K = 3     (maximum regeneration iterations)
        T = 0.7   (temperature for regeneration sampling)
    """

    def __init__(
        self,
        critic: Critic,
        threshold: float = 0.85,
        max_iterations: int = 3,
        regen_temperature: float = 0.7,
    ) -> None:
        """
        Args:
            critic: Critic module for verification
            threshold: Acceptance threshold δ (paper uses 0.85)
            max_iterations: Maximum K regeneration attempts (paper uses 3)
            regen_temperature: Temperature for regeneration T (paper uses 0.7)
        """
        self.critic = critic
        self.threshold = threshold
        self.max_iterations = max_iterations
        self.regen_temperature = regen_temperature

    def verify_and_correct(
        self,
        query: str,
        parser_fn: Callable[..., str],
        initial_lf: str,
        *parser_args: Any,
        **parser_kwargs: Any,
    ) -> VerificationResult:
        """
        Verify a candidate logical form and regenerate if needed.

        Algorithm:
            1. Score initial ŷ
            2. If score > δ: accept
            3. Else: resample with T=0.7, re-score
            4. Repeat up to K times, return best result

        Args:
            query: Original natural language query x
            parser_fn: Parser callable that generates a new logical form
            initial_lf: Initial logical form candidate ŷ
            *parser_args, **parser_kwargs: Arguments to pass to parser_fn for regeneration

        Returns:
            VerificationResult with accepted logical form and metadata
        """
        best_lf = initial_lf
        best_score = -1.0
        best_reconstruction = ""

        candidates = [(initial_lf, 0)]  # (lf, attempt_num)

        # Regenerate up to K times
        for attempt in range(1, self.max_iterations):
            # Try to generate with higher temperature
            try:
                new_lf = parser_fn(
                    *parser_args,
                    temperature=self.regen_temperature,
                    **{k: v for k, v in parser_kwargs.items() if k != "temperature"},
                )
                candidates.append((new_lf, attempt))
            except Exception:
                break

        # Evaluate all candidates
        for lf, attempt in candidates:
            reconstruction = self.critic.reconstruct(lf)
            score = self.critic.score(query, reconstruction)

            if score > best_score:
                best_score = score
                best_lf = lf
                best_reconstruction = reconstruction

            # Accept immediately if above threshold
            if score > self.threshold:
                return VerificationResult(
                    accepted=True,
                    logical_form=lf,
                    score=score,
                    num_attempts=attempt + 1,
                    reconstruction=reconstruction,
                )

        # Return best candidate even if below threshold
        return VerificationResult(
            accepted=best_score > self.threshold,
            logical_form=best_lf,
            score=best_score,
            num_attempts=len(candidates),
            reconstruction=best_reconstruction,
        )

    def batch_verify(
        self,
        queries: List[str],
        logical_forms: List[str],
    ) -> Tuple[List[VerificationResult], float]:
        """
        Verify a batch of (query, logical_form) pairs.

        Args:
            queries: List of original queries
            logical_forms: List of candidate logical forms

        Returns:
            Tuple of (results, rejection_rate)
        """
        results = []
        rejected = 0

        for query, lf in zip(queries, logical_forms):
            reconstruction = self.critic.reconstruct(lf)
            score = self.critic.score(query, reconstruction)
            accepted = score > self.threshold

            if not accepted:
                rejected += 1

            results.append(
                VerificationResult(
                    accepted=accepted,
                    logical_form=lf,
                    score=score,
                    num_attempts=1,
                    reconstruction=reconstruction,
                )
            )

        rejection_rate = rejected / len(queries) if queries else 0.0
        return results, rejection_rate
