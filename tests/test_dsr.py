"""
Tests for DSR core components.

Run with: pytest tests/ -v
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
import torch


# ─────────────────────────────────────────────────────────────────
# Semantic Fragment Tests
# ─────────────────────────────────────────────────────────────────

class TestSemanticFragments:

    def test_parse_simple_logical_form(self):
        from src.utils.semantic_fragments import parse_logical_form

        lf = "[IN:FLIGHT [SL:DEST Boston ] ]"
        root = parse_logical_form(lf)

        assert root is not None
        assert root.label == "IN:FLIGHT"
        assert root.depth == 0
        assert len(root.children) == 1
        assert root.children[0].label == "SL:DEST"
        assert root.children[0].span == "Boston"

    def test_parse_nested_logical_form(self):
        from src.utils.semantic_fragments import parse_logical_form

        lf = "[IN:FLIGHT [SL:DEST [IN:CITY Boston ] ] [SL:ORG New York ] ]"
        root = parse_logical_form(lf)

        assert root is not None
        assert len(root.children) == 2

    def test_parse_returns_none_on_invalid(self):
        from src.utils.semantic_fragments import parse_logical_form

        root = parse_logical_form("not a logical form")
        assert root is None

    def test_dfs_sequence_order(self):
        from src.utils.semantic_fragments import parse_logical_form

        lf = "[IN:FLIGHT [SL:DEST Boston ] [SL:ORG New York ] ]"
        root = parse_logical_form(lf)
        fragments = root.dfs_sequence()

        # DFS: root, then first child, then second child
        assert fragments[0].label == "IN:FLIGHT"
        assert fragments[1].label == "SL:DEST"
        assert fragments[2].label == "SL:ORG"

    def test_exact_match_true(self):
        from src.utils.semantic_fragments import exact_match

        lf = "[IN:FLIGHT [SL:DEST Boston ] ]"
        assert exact_match(lf, lf) is True

    def test_exact_match_whitespace_normalization(self):
        from src.utils.semantic_fragments import exact_match

        lf1 = "[IN:FLIGHT [SL:DEST Boston ] ]"
        lf2 = "[IN:FLIGHT  [SL:DEST  Boston ]  ]"  # extra spaces
        assert exact_match(lf1, lf2) is True

    def test_exact_match_false_different_structure(self):
        from src.utils.semantic_fragments import exact_match

        lf1 = "[IN:FLIGHT [SL:DEST Boston ] ]"
        lf2 = "[IN:FLIGHT [SL:ORG Boston ] ]"  # different slot
        assert exact_match(lf1, lf2) is False

    def test_tree_f1_perfect(self):
        from src.utils.semantic_fragments import parse_logical_form, compute_tree_f1

        lf = "[IN:FLIGHT [SL:DEST Boston ] ]"
        root = parse_logical_form(lf)
        assert compute_tree_f1(root, root) == 1.0

    def test_tree_f1_partial(self):
        from src.utils.semantic_fragments import parse_logical_form, compute_tree_f1

        pred_lf = "[IN:FLIGHT [SL:DEST Boston ] ]"
        gold_lf = "[IN:FLIGHT [SL:DEST Boston ] [SL:ORG New York ] ]"
        pred = parse_logical_form(pred_lf)
        gold = parse_logical_form(gold_lf)
        f1 = compute_tree_f1(pred, gold)
        assert 0 < f1 < 1.0

    def test_to_logical_form_roundtrip(self):
        from src.utils.semantic_fragments import parse_logical_form

        lf = "[IN:FLIGHT [SL:DEST Boston ] ]"
        root = parse_logical_form(lf)
        reconstructed = root.to_logical_form()
        # Re-parse the reconstructed form
        root2 = parse_logical_form(reconstructed)
        assert root2 is not None
        assert root2.label == root.label

    def test_logical_form_to_dfs_steps(self):
        from src.utils.semantic_fragments import logical_form_to_dfs_steps

        lf = "[IN:FLIGHT [SL:DEST Boston ] ]"
        steps = logical_form_to_dfs_steps(lf)

        assert len(steps) >= 2  # At least root + one slot + final
        assert "IN:FLIGHT" in steps[0]
        assert "SL:DEST" in steps[1]

    def test_is_intent_is_slot(self):
        from src.utils.semantic_fragments import parse_logical_form

        lf = "[IN:FLIGHT [SL:DEST Boston ] ]"
        root = parse_logical_form(lf)

        assert root.is_intent is True
        assert root.is_slot is False
        assert root.children[0].is_slot is True
        assert root.children[0].is_intent is False


# ─────────────────────────────────────────────────────────────────
# Trie Decoder Tests
# ─────────────────────────────────────────────────────────────────

class TestTrieDecoder:

    @pytest.fixture
    def flight_schema(self):
        return {
            "intents": ["IN:FLIGHT", "IN:HOTEL"],
            "slots": {
                "IN:FLIGHT": ["SL:DEST", "SL:ORG", "SL:DATE"],
                "IN:HOTEL": ["SL:CITY", "SL:DATE"],
            },
            "special_tokens": ["[", "]"],
        }

    def test_build_trie(self, flight_schema):
        from src.models.trie_decoder import GrammarTrie

        trie = GrammarTrie(flight_schema)
        trie.build()
        assert trie.root is not None

    def test_valid_tokens_at_start(self, flight_schema):
        from src.models.trie_decoder import GrammarTrie

        trie = GrammarTrie(flight_schema)
        trie.build()

        valid = trie.get_valid_next_tokens([])
        assert "[" in valid

    def test_valid_tokens_after_open_bracket(self, flight_schema):
        from src.models.trie_decoder import GrammarTrie

        trie = GrammarTrie(flight_schema)
        trie.build()

        valid = trie.get_valid_next_tokens(["["])
        # After '[', should expect a label
        assert "IN:FLIGHT" in valid
        assert "IN:HOTEL" in valid

    def test_build_schema_from_dataset(self):
        from src.models.trie_decoder import build_schema_from_dataset

        logical_forms = [
            "[IN:FLIGHT [SL:DEST Boston ] ]",
            "[IN:HOTEL [SL:CITY Paris ] ]",
            "[IN:FLIGHT [SL:ORG New York ] [SL:DEST London ] ]",
        ]
        schema = build_schema_from_dataset(logical_forms)

        assert "IN:FLIGHT" in schema["intents"]
        assert "IN:HOTEL" in schema["intents"]
        assert "SL:DEST" in schema["slots"].get("IN:FLIGHT", [])
        assert "SL:CITY" in schema["slots"].get("IN:HOTEL", [])


# ─────────────────────────────────────────────────────────────────
# CFS Tests
# ─────────────────────────────────────────────────────────────────

class TestCFS:

    def test_infoNCE_loss(self):
        from src.models.cfs import InfoNCELoss

        loss_fn = InfoNCELoss(temperature=0.05)
        B, D = 4, 256
        anchor = torch.randn(B, D)
        positive = torch.randn(B, D)
        negatives = torch.randn(B, D)

        loss = loss_fn(anchor, positive, negatives.unsqueeze(1))
        assert loss.item() > 0
        assert not torch.isnan(loss)

    def test_mine_hard_negatives(self):
        from src.models.cfs import mine_hard_negatives

        queries = [
            "Book a flight to Boston",
            "Book a flight from Boston",
            "Reserve a hotel in Paris",
            "Find a flight to New York",
        ]
        logical_forms = [
            "[IN:FLIGHT [SL:DEST Boston ] ]",
            "[IN:FLIGHT [SL:ORG Boston ] ]",
            "[IN:HOTEL [SL:CITY Paris ] ]",
            "[IN:FLIGHT [SL:DEST New York ] ]",
        ]

        triplets = mine_hard_negatives(queries, logical_forms, jaccard_threshold=0.3)
        # Should find some triplets where flight vs flight with same words
        assert isinstance(triplets, list)

    def test_contrastive_selector_retrieve(self):
        from src.models.cfs import CFSEncoder, ContrastiveFragmentSelector

        # Use a minimal mock encoder
        encoder = CFSEncoder.__new__(CFSEncoder)
        encoder.encoder = None
        encoder.tokenizer = None
        encoder.embedding_dim = 256
        encoder.projection_dim = 256

        # Patch encode to return random embeddings
        import torch
        def mock_encode(texts, batch_size=32):
            return torch.randn(len(texts), 256)
        encoder.encode = mock_encode

        demo_bank = [
            {"query": "Book a flight to Paris", "logical_form": "[IN:FLIGHT [SL:DEST Paris ] ]", "rationale": ""},
            {"query": "Find a hotel in London", "logical_form": "[IN:HOTEL [SL:CITY London ] ]", "rationale": ""},
        ]
        selector = ContrastiveFragmentSelector(encoder, demo_bank=demo_bank, top_k=2)
        selector.index_demo_bank()

        results = selector.retrieve("Book a flight to New York")
        assert len(results) <= 2
        assert all(hasattr(r, "query") for r in results)


# ─────────────────────────────────────────────────────────────────
# Structural CoT Tests
# ─────────────────────────────────────────────────────────────────

class TestStructuralCoT:

    def test_generate_structural_rationale(self):
        from src.models.structural_cot import generate_structural_rationale

        query = "Book a flight to Boston"
        lf = "[IN:FLIGHT [SL:DEST Boston ] ]"
        rationale = generate_structural_rationale(query, lf)

        assert isinstance(rationale, str)
        assert len(rationale) > 0
        assert "IN:FLIGHT" in rationale

    def test_build_prompt_no_demos(self):
        from src.models.structural_cot import build_structural_cot_prompt

        prompt = build_structural_cot_prompt("Book a flight", retrieved_demos=[])
        assert "Book a flight" in prompt

    def test_extract_logical_form_from_response(self):
        from src.models.structural_cot import extract_logical_form_from_response

        response = """
Step 1: Root Intent is [IN:FLIGHT].
Step 2: Slot [SL:DEST] with value 'Boston'.
Logical Form: [IN:FLIGHT [SL:DEST Boston ] ]
"""
        lf = extract_logical_form_from_response(response)
        assert "[IN:FLIGHT" in lf

    def test_extract_logical_form_no_marker(self):
        from src.models.structural_cot import extract_logical_form_from_response

        response = "The result is [IN:FLIGHT [SL:DEST Boston ] ]"
        lf = extract_logical_form_from_response(response)
        assert "[IN:FLIGHT" in lf


# ─────────────────────────────────────────────────────────────────
# Parser-Critic Tests
# ─────────────────────────────────────────────────────────────────

class TestParserCritic:

    def test_critic_lexical_similarity(self):
        from src.models.parser_critic import Critic

        critic = Critic()
        score = critic._lexical_similarity("book a flight to Boston", "book a flight to Boston")
        assert score == 1.0

    def test_critic_lexical_similarity_different(self):
        from src.models.parser_critic import Critic

        critic = Critic()
        score = critic._lexical_similarity("book a flight to Boston", "reserve a hotel in Paris")
        assert score < 0.5

    def test_critic_rule_based_reconstruct(self):
        from src.models.parser_critic import Critic

        critic = Critic()
        lf = "[IN:FLIGHT [SL:DEST Boston ] ]"
        reconstruction = critic._rule_based_reconstruct(lf)
        assert isinstance(reconstruction, str)
        assert len(reconstruction) > 0

    def test_critic_loop_accepts_high_score(self):
        from src.models.parser_critic import Critic, ParserCriticLoop

        # Mock critic that always returns score 1.0
        critic = Critic(
            reconstruct_fn=lambda lf: "book a flight to Boston",
            sentence_encoder=None,
        )
        critic._lexical_similarity = lambda q1, q2: 1.0

        loop = ParserCriticLoop(critic=critic, threshold=0.85)

        result = loop.verify_and_correct(
            query="book a flight to Boston",
            parser_fn=lambda **kw: "[IN:FLIGHT [SL:DEST Boston ] ]",
            initial_lf="[IN:FLIGHT [SL:DEST Boston ] ]",
        )
        # Should accept since score will be high
        assert result.logical_form == "[IN:FLIGHT [SL:DEST Boston ] ]"

    def test_batch_verify(self):
        from src.models.parser_critic import Critic, ParserCriticLoop

        critic = Critic()
        loop = ParserCriticLoop(critic=critic, threshold=0.85)

        queries = ["book a flight to Boston", "find a hotel in Paris"]
        lfs = [
            "[IN:FLIGHT [SL:DEST Boston ] ]",
            "[IN:HOTEL [SL:CITY Paris ] ]",
        ]

        results, rejection_rate = loop.batch_verify(queries, lfs)
        assert len(results) == 2
        assert 0.0 <= rejection_rate <= 1.0


# ─────────────────────────────────────────────────────────────────
# Evaluation Tests
# ─────────────────────────────────────────────────────────────────

class TestEvaluation:

    def test_evaluator_basic(self):
        from src.evaluation.metrics import Evaluator

        evaluator = Evaluator(dataset_name="test", verbose=False)
        examples = [
            {"query": "q1", "logical_form": "[IN:A ]", "domain": "x"},
            {"query": "q2", "logical_form": "[IN:B ]", "domain": "x"},
        ]

        def perfect_parser(query):
            return {"q1": "[IN:A ]", "q2": "[IN:B ]"}[query]

        result = evaluator.evaluate(perfect_parser, examples)
        assert result.exact_match_pct == 100.0

    def test_evaluator_partial(self):
        from src.evaluation.metrics import Evaluator

        evaluator = Evaluator(dataset_name="test", verbose=False)
        examples = [
            {"query": "q1", "logical_form": "[IN:A ]", "domain": "x"},
            {"query": "q2", "logical_form": "[IN:B ]", "domain": "x"},
        ]

        def half_parser(query):
            return "[IN:A ]" if query == "q1" else "[IN:WRONG ]"

        result = evaluator.evaluate(half_parser, examples)
        assert result.exact_match_pct == 50.0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
