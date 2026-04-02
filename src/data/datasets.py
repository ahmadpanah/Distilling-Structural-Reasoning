"""
Dataset loaders for hierarchical semantic parsing benchmarks.

Supported datasets:
    - TOP: Task-Oriented Parsing (navigation + events) ~44K examples
    - TOPv2: Extended TOP with Reminder and Weather domains
    - ATIS: Airline Travel Information Systems (flight booking)
    - SNIPS: Snips Voice Platform (simpler, shallower structures)
"""

from __future__ import annotations
import csv
import json
import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Iterator


# ─────────────────────────────────────────────────────────────────
# Base Dataset Class
# ─────────────────────────────────────────────────────────────────

class SemanticParsingDataset:
    """Base class for semantic parsing datasets."""

    def __init__(self, name: str, data_dir: str) -> None:
        self.name = name
        self.data_dir = Path(data_dir)
        self._splits: Dict[str, List[Dict[str, str]]] = {}

    def load(self) -> None:
        """Load all splits."""
        raise NotImplementedError

    def get_split(self, split: str) -> List[Dict[str, str]]:
        """Get examples for a split ('train', 'dev', 'test')."""
        if not self._splits:
            self.load()
        return self._splits.get(split, [])

    @property
    def train(self) -> List[Dict[str, str]]:
        return self.get_split("train")

    @property
    def dev(self) -> List[Dict[str, str]]:
        return self.get_split("dev")

    @property
    def test(self) -> List[Dict[str, str]]:
        return self.get_split("test")

    def __len__(self) -> int:
        return sum(len(v) for v in self._splits.values())

    def __repr__(self) -> str:
        splits_info = {k: len(v) for k, v in self._splits.items()}
        return f"{self.name}Dataset({splits_info})"

    @staticmethod
    def _make_example(query: str, logical_form: str, domain: str = "") -> Dict[str, str]:
        return {
            "query": query.strip(),
            "logical_form": logical_form.strip(),
            "domain": domain,
            "rationale": "",  # Filled in later by augmented dataset builder
        }


# ─────────────────────────────────────────────────────────────────
# TOP Dataset
# ─────────────────────────────────────────────────────────────────

class TOPDataset(SemanticParsingDataset):
    """
    Task-Oriented Parsing (TOP) dataset.
    ~44,000 queries in navigation and event domains.
    Deep, nested semantic structures.

    Expected directory structure:
        data_dir/
            train.tsv
            eval.tsv
            test.tsv

    TSV format: query\tlogical_form
    """

    def __init__(self, data_dir: str = "./data/top") -> None:
        super().__init__("TOP", data_dir)

    def load(self) -> None:
        split_files = {
            "train": "train.tsv",
            "dev": "eval.tsv",
            "test": "test.tsv",
        }
        for split, filename in split_files.items():
            filepath = self.data_dir / filename
            if filepath.exists():
                self._splits[split] = self._load_tsv(filepath)
            else:
                print(f"Warning: {filepath} not found. Split '{split}' will be empty.")
                self._splits[split] = []

    def _load_tsv(self, filepath: Path) -> List[Dict[str, str]]:
        examples = []
        with open(filepath, "r", encoding="utf-8") as f:
            reader = csv.reader(f, delimiter="\t")
            for row in reader:
                if len(row) >= 2:
                    query, logical_form = row[0], row[1]
                    # Detect domain from logical form
                    domain = self._detect_domain(logical_form)
                    examples.append(self._make_example(query, logical_form, domain))
        return examples

    def _detect_domain(self, lf: str) -> str:
        if "IN:GET_DIRECTIONS" in lf or "IN:NAVIGATE" in lf:
            return "navigation"
        elif "IN:GET_EVENT" in lf or "IN:CREATE_EVENT" in lf:
            return "event"
        return "other"


# ─────────────────────────────────────────────────────────────────
# TOPv2 Dataset
# ─────────────────────────────────────────────────────────────────

class TOPv2Dataset(SemanticParsingDataset):
    """
    TOPv2 dataset with additional Reminder and Weather domains.
    Used for zero-shot domain transfer experiments.

    Expected directory structure:
        data_dir/
            {domain}/
                train.tsv
                eval.tsv
                test.tsv
    """

    DOMAINS = ["navigation", "event", "reminder", "weather", "alarm", "timer", "music"]

    def __init__(
        self,
        data_dir: str = "./data/topv2",
        domains: Optional[List[str]] = None,
    ) -> None:
        super().__init__("TOPv2", data_dir)
        self.domains = domains or self.DOMAINS

    def load(self) -> None:
        all_splits: Dict[str, List[Dict[str, str]]] = {
            "train": [], "dev": [], "test": []
        }

        for domain in self.domains:
            domain_dir = self.data_dir / domain
            if not domain_dir.exists():
                print(f"Warning: Domain directory {domain_dir} not found.")
                continue

            for split in ["train", "dev", "test"]:
                filename = "eval.tsv" if split == "dev" else f"{split}.tsv"
                filepath = domain_dir / filename
                if filepath.exists():
                    examples = self._load_tsv_with_domain(filepath, domain)
                    all_splits[split].extend(examples)

        self._splits = all_splits

    def _load_tsv_with_domain(
        self, filepath: Path, domain: str
    ) -> List[Dict[str, str]]:
        examples = []
        with open(filepath, "r", encoding="utf-8") as f:
            reader = csv.reader(f, delimiter="\t")
            for row in reader:
                if len(row) >= 2:
                    examples.append(self._make_example(row[0], row[1], domain))
        return examples

    def get_domain_split(
        self, domain: str, split: str = "test"
    ) -> List[Dict[str, str]]:
        """Get examples for a specific domain and split."""
        return [
            ex for ex in self.get_split(split)
            if ex.get("domain") == domain
        ]


# ─────────────────────────────────────────────────────────────────
# ATIS Dataset
# ─────────────────────────────────────────────────────────────────

class ATISDataset(SemanticParsingDataset):
    """
    Airline Travel Information Systems (ATIS) dataset.
    Complex constraints in the flight booking domain.

    Expected format: JSON lines with 'utterance' and 'logical_form' fields,
    or classic ATIS format with separate query and MR files.
    """

    def __init__(self, data_dir: str = "./data/atis") -> None:
        super().__init__("ATIS", data_dir)

    def load(self) -> None:
        # Try JSON format first
        for split, filename in [("train", "train.json"), ("dev", "dev.json"), ("test", "test.json")]:
            filepath = self.data_dir / filename
            if filepath.exists():
                self._splits[split] = self._load_json(filepath)
            else:
                # Try TSV format
                tsv_path = self.data_dir / f"{split}.tsv"
                if tsv_path.exists():
                    self._splits[split] = self._load_tsv(tsv_path)
                else:
                    print(f"Warning: {filepath} not found.")
                    self._splits[split] = []

    def _load_json(self, filepath: Path) -> List[Dict[str, str]]:
        examples = []
        with open(filepath, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    item = json.loads(line)
                    query = item.get("utterance", item.get("query", ""))
                    lf = item.get("logical_form", item.get("target", ""))
                    if query and lf:
                        examples.append(self._make_example(query, lf, "flight"))
                except json.JSONDecodeError:
                    continue
        return examples

    def _load_tsv(self, filepath: Path) -> List[Dict[str, str]]:
        examples = []
        with open(filepath, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) >= 2:
                    examples.append(self._make_example(parts[0], parts[1], "flight"))
        return examples


# ─────────────────────────────────────────────────────────────────
# SNIPS Dataset
# ─────────────────────────────────────────────────────────────────

class SNIPSDataset(SemanticParsingDataset):
    """
    SNIPS Voice Platform dataset.
    Simpler, shallower hierarchical structures than TOP/ATIS.

    Intents: SearchCreativeWork, GetWeather, BookRestaurant,
             PlayMusic, AddToPlaylist, RateBook, SearchScreeningEvent
    """

    def __init__(self, data_dir: str = "./data/snips") -> None:
        super().__init__("SNIPS", data_dir)

    def load(self) -> None:
        for split, filename in [("train", "train.json"), ("dev", "dev.json"), ("test", "test.json")]:
            filepath = self.data_dir / filename
            if filepath.exists():
                self._splits[split] = self._load_snips_json(filepath)
            else:
                tsv_path = self.data_dir / f"{split}.tsv"
                if tsv_path.exists():
                    self._splits[split] = self._load_tsv_format(tsv_path)
                else:
                    print(f"Warning: {filepath} not found.")
                    self._splits[split] = []

    def _load_snips_json(self, filepath: Path) -> List[Dict[str, str]]:
        """Load SNIPS in its native JSON format and convert to standard format."""
        examples = []
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)

        for intent_name, samples in data.items():
            for sample in samples:
                if isinstance(sample, dict):
                    query_parts = []
                    slot_parts = []
                    for entity in sample.get("data", []):
                        text = entity.get("text", "")
                        query_parts.append(text)
                        slot_label = entity.get("entity", None)
                        if slot_label:
                            slot_name = f"SL:{slot_label.upper().replace(' ', '_')}"
                            slot_parts.append(f"[{slot_name} {text} ]")
                        else:
                            slot_parts.append(text)

                    query = " ".join(query_parts).strip()
                    inner = " ".join(slot_parts)
                    intent_label = f"IN:{intent_name.upper().replace(' ', '_')}"
                    logical_form = f"[{intent_label} {inner} ]"
                    examples.append(self._make_example(query, logical_form, intent_name))

        return examples

    def _load_tsv_format(self, filepath: Path) -> List[Dict[str, str]]:
        examples = []
        with open(filepath, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) >= 2:
                    examples.append(self._make_example(parts[0], parts[1]))
        return examples


# ─────────────────────────────────────────────────────────────────
# Dataset Factory
# ─────────────────────────────────────────────────────────────────

def load_dataset(
    name: str,
    data_dir: str,
    **kwargs,
) -> SemanticParsingDataset:
    """
    Factory function to load a named dataset.

    Args:
        name: Dataset name ('top', 'topv2', 'atis', 'snips')
        data_dir: Path to dataset directory
        **kwargs: Additional arguments passed to dataset constructor

    Returns:
        Loaded SemanticParsingDataset
    """
    datasets = {
        "top": TOPDataset,
        "topv2": TOPv2Dataset,
        "atis": ATISDataset,
        "snips": SNIPSDataset,
    }
    name_lower = name.lower()
    if name_lower not in datasets:
        raise ValueError(f"Unknown dataset: {name}. Choose from {list(datasets.keys())}")

    dataset_cls = datasets[name_lower]
    dataset = dataset_cls(data_dir=data_dir, **kwargs)
    dataset.load()
    return dataset


def create_demo_bank(
    dataset: SemanticParsingDataset,
    split: str = "train",
    max_examples: Optional[int] = None,
) -> List[Dict[str, str]]:
    """
    Create a demonstration bank from a dataset split.

    Args:
        dataset: Loaded SemanticParsingDataset
        split: Which split to use as demo bank ('train')
        max_examples: Optional limit on bank size

    Returns:
        List of demonstration dicts
    """
    examples = dataset.get_split(split)
    if max_examples:
        examples = examples[:max_examples]
    return examples
