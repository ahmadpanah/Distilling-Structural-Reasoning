"""
Structural Chain-of-Thought (CoT) Prompting

Decomposes hierarchical parsing trees into a sequence of semantic fragment
decoding steps in Depth-First Search (DFS) order.

The Teacher model generates Structural CoT traces:
    X → r (structural rationale) → Y (logical form)

These traces become supervision signals for the Student via Rationale Distillation.
"""

from __future__ import annotations
import json
from typing import List, Dict, Optional, Any, Tuple

from ..utils.semantic_fragments import (
    SemanticFragment,
    parse_logical_form,
    logical_form_to_dfs_steps,
)
from ..models.cfs import RetrievedDemo


# ─────────────────────────────────────────────────────────────────
# Prompt Templates
# ─────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are an expert hierarchical semantic parser. Your task is to parse natural language queries into structured logical forms using a step-by-step reasoning process.

A logical form is a hierarchical tree where:
- Intents are labeled [IN:LABEL ...] and represent the user's goal
- Slots are labeled [SL:LABEL ...] and represent entities or attributes

Always reason step by step using Depth-First Search (DFS) order before producing the final logical form."""

STRUCTURAL_COT_TEMPLATE = """Parse the following query into a hierarchical logical form. Think step by step using DFS order.

{demonstrations}

Now parse:
Query: {query}

Reason step by step:
Step 1: Identify the root intent of the query.
"""

DEMONSTRATION_TEMPLATE = """Example {idx}:
Query: {query}
Reasoning:
{rationale}
Logical Form: {logical_form}
"""

DIRECT_PARSE_TEMPLATE = """Parse the following query into a hierarchical logical form.

{demonstrations}

Query: {query}
Logical Form:"""


# ─────────────────────────────────────────────────────────────────
# Rationale Generation
# ─────────────────────────────────────────────────────────────────

def generate_structural_rationale(
    query: str,
    logical_form: str,
) -> str:
    """
    Generate a Structural CoT rationale for a (query, logical_form) pair.

    This is used to create the augmented dataset D_aug = {(x_i, r_i, y_i)}
    for Rationale Distillation.

    Args:
        query: Natural language query
        logical_form: Ground-truth logical form

    Returns:
        Rationale string as step-by-step DFS decomposition
    """
    steps = logical_form_to_dfs_steps(logical_form)
    if not steps:
        return f"Parse '{query}' directly to: {logical_form}"

    rationale_lines = []
    for step in steps:
        rationale_lines.append(step)

    rationale_lines.append(
        f"Final: Combine all fragments to form the complete logical form."
    )
    return "\n".join(rationale_lines)


def build_structural_cot_prompt(
    query: str,
    retrieved_demos: List[RetrievedDemo],
    include_rationale: bool = True,
) -> str:
    """
    Build a Structural CoT prompt with CFS-retrieved demonstrations.

    Args:
        query: Test query to parse
        retrieved_demos: Retrieved demonstrations from CFS
        include_rationale: Whether to include CoT reasoning in demonstrations

    Returns:
        Full prompt string for the Teacher/Student model
    """
    demo_strings = []
    for i, demo in enumerate(retrieved_demos, 1):
        if include_rationale and demo.rationale:
            demo_str = DEMONSTRATION_TEMPLATE.format(
                idx=i,
                query=demo.query,
                rationale=demo.rationale,
                logical_form=demo.logical_form,
            )
        else:
            demo_str = f"Example {i}:\nQuery: {demo.query}\nLogical Form: {demo.logical_form}\n"
        demo_strings.append(demo_str)

    demonstrations = "\n".join(demo_strings) if demo_strings else "No demonstrations available."

    if include_rationale:
        return STRUCTURAL_COT_TEMPLATE.format(
            demonstrations=demonstrations,
            query=query,
        )
    else:
        return DIRECT_PARSE_TEMPLATE.format(
            demonstrations=demonstrations,
            query=query,
        )


def extract_logical_form_from_response(response: str) -> str:
    """
    Extract the logical form from a model response that may contain
    both reasoning steps and the final logical form.

    Args:
        response: Raw model output (may include reasoning + logical form)

    Returns:
        Extracted logical form string
    """
    import re

    # Look for explicit "Logical Form:" marker
    lf_match = re.search(r'Logical Form:\s*(\[.*)', response, re.DOTALL)
    if lf_match:
        candidate = lf_match.group(1).strip()
        # Take the first complete bracketed expression
        return _extract_first_complete_bracket(candidate)

    # Look for the first bracketed structure starting with IN:
    bracket_match = re.search(r'(\[IN:\w+.*)', response, re.DOTALL)
    if bracket_match:
        return _extract_first_complete_bracket(bracket_match.group(1))

    # Fallback: return everything after "Final:" if present
    final_match = re.search(r'Final:.*?(\[.*)', response, re.DOTALL)
    if final_match:
        return _extract_first_complete_bracket(final_match.group(1))

    return response.strip()


def _extract_first_complete_bracket(text: str) -> str:
    """Extract the first balanced bracket expression from text."""
    depth = 0
    start = -1
    for i, ch in enumerate(text):
        if ch == '[':
            if depth == 0:
                start = i
            depth += 1
        elif ch == ']':
            depth -= 1
            if depth == 0 and start != -1:
                return text[start:i + 1]
    # Return as-is if no complete bracket found
    return text.split('\n')[0].strip()


# ─────────────────────────────────────────────────────────────────
# Teacher Model Interface
# ─────────────────────────────────────────────────────────────────

class TeacherModel:
    """
    Interface to the Teacher LLM (e.g., Llama-2-70B-Chat).

    Generates Structural CoT traces for the augmented dataset D_aug.
    Supports both local HuggingFace models and API-based models.
    """

    def __init__(
        self,
        model_name: str = "meta-llama/Llama-2-70b-chat-hf",
        use_api: bool = False,
        api_key: Optional[str] = None,
        max_new_tokens: int = 512,
        temperature: float = 0.0,
        device: str = "auto",
    ) -> None:
        """
        Args:
            model_name: HuggingFace model name or API model identifier
            use_api: Whether to use an API (OpenAI-compatible) instead of local model
            api_key: API key for API-based models
            max_new_tokens: Maximum tokens to generate
            temperature: Generation temperature (0.0 for greedy)
            device: Device for local model ('auto', 'cuda', 'cpu')
        """
        self.model_name = model_name
        self.use_api = use_api
        self.api_key = api_key
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.device = device
        self._model = None
        self._tokenizer = None

    def load(self) -> None:
        """Load the model (if using local inference)."""
        if self.use_api:
            return

        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            import torch

            print(f"Loading teacher model: {self.model_name}")
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                torch_dtype=torch.bfloat16,
                device_map=self.device,
            )
            print("Teacher model loaded.")
        except Exception as e:
            print(f"Failed to load teacher model: {e}")

    def generate(
        self,
        query: str,
        retrieved_demos: List[RetrievedDemo],
    ) -> Tuple[str, str]:
        """
        Generate a Structural CoT trace and logical form for a query.

        Args:
            query: Input natural language query
            retrieved_demos: CFS-retrieved demonstrations

        Returns:
            Tuple of (rationale, logical_form)
        """
        prompt = build_structural_cot_prompt(query, retrieved_demos, include_rationale=True)

        if self.use_api:
            response = self._generate_via_api(prompt)
        else:
            response = self._generate_local(prompt)

        logical_form = extract_logical_form_from_response(response)
        return response, logical_form

    def _generate_local(self, prompt: str) -> str:
        """Generate using a locally-loaded HuggingFace model."""
        if self._model is None:
            raise RuntimeError("Model not loaded. Call load() first.")

        import torch
        inputs = self._tokenizer(prompt, return_tensors="pt").to(self._model.device)

        with torch.no_grad():
            outputs = self._model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                temperature=self.temperature if self.temperature > 0 else None,
                do_sample=self.temperature > 0,
                pad_token_id=self._tokenizer.eos_token_id,
            )

        generated = outputs[0][inputs["input_ids"].shape[1]:]
        return self._tokenizer.decode(generated, skip_special_tokens=True)

    def _generate_via_api(self, prompt: str) -> str:
        """Generate via an OpenAI-compatible API."""
        import requests

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            "max_tokens": self.max_new_tokens,
            "temperature": self.temperature,
        }
        response = requests.post(
            "https://api.openai.com/v1/chat/completions",
            headers=headers,
            json=payload,
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"]


# ─────────────────────────────────────────────────────────────────
# Augmented Dataset Builder
# ─────────────────────────────────────────────────────────────────

def build_augmented_dataset(
    queries: List[str],
    logical_forms: List[str],
    demo_selector: Any,  # ContrastiveFragmentSelector
    teacher: TeacherModel,
    top_k: int = 5,
    use_gold_rationale: bool = True,
) -> List[Dict[str, str]]:
    """
    Build the augmented dataset D_aug = {(x_i, r_i, y_i)} for Rationale Distillation.

    For each training example:
      1. Retrieve top-k demonstrations via CFS
      2. Generate Structural CoT trace via Teacher
      3. Store (query, rationale, logical_form) tuple

    Args:
        queries: Training queries
        logical_forms: Ground-truth logical forms
        demo_selector: ContrastiveFragmentSelector instance
        teacher: TeacherModel instance
        top_k: Number of demonstrations to retrieve
        use_gold_rationale: If True, use gold LF to generate deterministic rationale
                            (faster, no teacher inference needed)

    Returns:
        List of augmented training examples
    """
    augmented = []

    for i, (query, lf) in enumerate(zip(queries, logical_forms)):
        if use_gold_rationale:
            # Deterministic rationale from gold logical form (no teacher needed)
            rationale = generate_structural_rationale(query, lf)
        else:
            # Retrieve demos and use teacher to generate rationale
            demos = demo_selector.retrieve(query, top_k=top_k)
            rationale, _ = teacher.generate(query, demos)

        augmented.append({
            "query": query,
            "logical_form": lf,
            "rationale": rationale,
        })

        if (i + 1) % 100 == 0:
            print(f"Processed {i + 1}/{len(queries)} examples")

    return augmented
