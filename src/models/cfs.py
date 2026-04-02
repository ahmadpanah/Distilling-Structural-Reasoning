"""
Contrastive Fragment Selection (CFS)

A retrieval mechanism trained to separate lexical noise from structural intent.
Uses a bi-encoder architecture (RoBERTa-Large) trained with InfoNCE loss on
triplets (anchor, positive, hard-negative) where:
  - Positive: Same semantic fragments, different surface phrasing
  - Hard Negative: High lexical overlap (Jaccard > 0.5) but different root intent

This overcomes the failure mode of standard dense retrievers (BM25, Sentence-BERT)
that group queries by keyword overlap rather than structural intent.

Reference: Equation (1) from the paper:
    L_CFS = -log [ exp(sim(h_x, h_{x+}) / τ) / Σ_j exp(sim(h_x, h_j) / τ) ]
"""

from __future__ import annotations
import json
import math
import random
from dataclasses import dataclass
from typing import List, Optional, Tuple, Dict, Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


@dataclass
class CFSTriplet:
    """A contrastive triplet for CFS training."""
    anchor: str         # Input query
    positive: str       # Same structure, different surface form
    negative: str       # High lexical overlap, different intent (hard negative)
    anchor_lf: str = "" # Logical form for anchor
    positive_lf: str = ""
    negative_lf: str = ""


@dataclass
class RetrievedDemo:
    """A retrieved demonstration with its similarity score."""
    query: str
    logical_form: str
    rationale: str
    similarity: float
    rank: int


class InfoNCELoss(nn.Module):
    """
    InfoNCE contrastive loss for CFS training.

    L_CFS = -log [ exp(sim(h_x, h_{x+}) / τ) / Σ_j exp(sim(h_x, h_j) / τ) ]

    where τ is the temperature hyperparameter (default 0.05 per paper).
    """

    def __init__(self, temperature: float = 0.05) -> None:
        super().__init__()
        self.temperature = temperature

    def forward(
        self,
        anchor: torch.Tensor,
        positive: torch.Tensor,
        negatives: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute InfoNCE loss.

        Args:
            anchor: Anchor embeddings, shape (B, D)
            positive: Positive sample embeddings, shape (B, D)
            negatives: Negative sample embeddings, shape (B, N, D)

        Returns:
            Scalar loss value
        """
        # Normalize embeddings for cosine similarity
        anchor = F.normalize(anchor, dim=-1)
        positive = F.normalize(positive, dim=-1)

        # Positive similarity: (B,)
        pos_sim = torch.sum(anchor * positive, dim=-1) / self.temperature

        # Negative similarities: (B, N)
        if negatives.dim() == 3:
            negatives = F.normalize(negatives, dim=-1)
            neg_sim = torch.bmm(negatives, anchor.unsqueeze(-1)).squeeze(-1) / self.temperature
        else:
            negatives = F.normalize(negatives, dim=-1)
            neg_sim = (anchor @ negatives.T) / self.temperature  # (B, B-1)

        # Concatenate positive and negatives for denominator
        all_sim = torch.cat([pos_sim.unsqueeze(1), neg_sim], dim=1)  # (B, 1+N)

        # Cross-entropy loss: maximize positive similarity
        labels = torch.zeros(anchor.size(0), dtype=torch.long, device=anchor.device)
        loss = F.cross_entropy(all_sim, labels)
        return loss


class CFSEncoder(nn.Module):
    """
    Bi-encoder for Contrastive Fragment Selection.

    Maps input queries into a metric space where distance explicitly
    correlates with structural divergence rather than textual coincidence.

    Architecture: RoBERTa-Large (initialized) + projection head
    """

    def __init__(
        self,
        model_name: str = "roberta-large",
        embedding_dim: int = 1024,
        projection_dim: int = 256,
    ) -> None:
        """
        Args:
            model_name: Pretrained model to initialize from
            embedding_dim: Dimension of encoder output
            projection_dim: Dimension of projected embeddings for contrastive loss
        """
        super().__init__()
        self.model_name = model_name
        self.embedding_dim = embedding_dim
        self.projection_dim = projection_dim

        try:
            from transformers import AutoModel, AutoTokenizer
            self.encoder = AutoModel.from_pretrained(model_name)
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        except Exception as e:
            print(f"Warning: Could not load {model_name}: {e}")
            print("Initializing with a mock encoder for testing.")
            self.encoder = None
            self.tokenizer = None

        # Projection head for contrastive learning
        self.projection = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim),
            nn.GELU(),
            nn.Linear(embedding_dim, projection_dim),
        )

    def encode(self, texts: List[str], batch_size: int = 32) -> torch.Tensor:
        """
        Encode a list of texts into embeddings.

        Args:
            texts: List of input strings
            batch_size: Encoding batch size

        Returns:
            Embeddings tensor of shape (N, projection_dim)
        """
        if self.encoder is None:
            # Mock encoder for testing
            return torch.randn(len(texts), self.projection_dim)

        all_embeddings = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            inputs = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=128,
                return_tensors="pt",
            )
            with torch.no_grad():
                outputs = self.encoder(**inputs)
                # Mean pooling over token embeddings
                attention_mask = inputs["attention_mask"]
                token_embeddings = outputs.last_hidden_state
                input_mask_expanded = (
                    attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
                )
                pooled = torch.sum(token_embeddings * input_mask_expanded, 1)
                pooled /= torch.clamp(input_mask_expanded.sum(1), min=1e-9)

            projected = self.projection(pooled)
            all_embeddings.append(projected)

        return torch.cat(all_embeddings, dim=0)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Forward pass for training."""
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        # Mean pooling
        mask_expanded = attention_mask.unsqueeze(-1).expand(outputs.last_hidden_state.size()).float()
        pooled = torch.sum(outputs.last_hidden_state * mask_expanded, 1)
        pooled /= torch.clamp(mask_expanded.sum(1), min=1e-9)
        return self.projection(pooled)


class ContrastiveFragmentSelector:
    """
    Main CFS retrieval system.

    Given a test query, retrieves top-k demonstrations from the training corpus
    that maximize structural similarity (not just lexical overlap).

    The embedding space is trained so that:
      - Structurally isomorphic queries → close together
      - Lexically similar but structurally different queries → far apart
    """

    def __init__(
        self,
        encoder: CFSEncoder,
        demo_bank: Optional[List[Dict[str, str]]] = None,
        top_k: int = 5,
    ) -> None:
        """
        Args:
            encoder: Trained CFSEncoder
            demo_bank: List of {'query': ..., 'logical_form': ..., 'rationale': ...}
            top_k: Number of demonstrations to retrieve
        """
        self.encoder = encoder
        self.top_k = top_k
        self.demo_bank: List[Dict[str, str]] = demo_bank or []
        self._bank_embeddings: Optional[torch.Tensor] = None

    def index_demo_bank(self) -> None:
        """Pre-compute embeddings for all demonstrations in the bank."""
        if not self.demo_bank:
            return
        queries = [d["query"] for d in self.demo_bank]
        print(f"Indexing {len(queries)} demonstrations...")
        self._bank_embeddings = self.encoder.encode(queries)
        print("Indexing complete.")

    def retrieve(self, query: str, top_k: Optional[int] = None) -> List[RetrievedDemo]:
        """
        Retrieve top-k structurally similar demonstrations for a query.

        Args:
            query: Input natural language query
            top_k: Override default top_k

        Returns:
            List of RetrievedDemo objects sorted by similarity (descending)
        """
        k = top_k or self.top_k

        if not self.demo_bank:
            return []

        if self._bank_embeddings is None:
            self.index_demo_bank()

        # Encode query
        query_emb = self.encoder.encode([query])  # (1, D)
        query_emb = F.normalize(query_emb, dim=-1)

        # Compute cosine similarities
        bank_emb = F.normalize(self._bank_embeddings, dim=-1)
        similarities = (query_emb @ bank_emb.T).squeeze(0)  # (N,)

        # Get top-k indices
        top_indices = similarities.topk(min(k, len(self.demo_bank))).indices

        results = []
        for rank, idx in enumerate(top_indices, 1):
            demo = self.demo_bank[idx.item()]
            results.append(
                RetrievedDemo(
                    query=demo["query"],
                    logical_form=demo.get("logical_form", ""),
                    rationale=demo.get("rationale", ""),
                    similarity=similarities[idx].item(),
                    rank=rank,
                )
            )
        return results

    def add_to_bank(self, demo: Dict[str, str]) -> None:
        """Add a new demonstration to the bank and update index."""
        self.demo_bank.append(demo)
        new_emb = self.encoder.encode([demo["query"]])
        if self._bank_embeddings is None:
            self._bank_embeddings = new_emb
        else:
            self._bank_embeddings = torch.cat([self._bank_embeddings, new_emb], dim=0)


class CFSTripletDataset(Dataset):
    """Dataset of (anchor, positive, hard_negative) triplets for CFS training."""

    def __init__(
        self,
        triplets: List[CFSTriplet],
        tokenizer: Any,
        max_length: int = 128,
    ) -> None:
        self.triplets = triplets
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.triplets)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        triplet = self.triplets[idx]
        anchor = self._encode(triplet.anchor)
        positive = self._encode(triplet.positive)
        negative = self._encode(triplet.negative)
        return {
            "anchor_input_ids": anchor["input_ids"].squeeze(0),
            "anchor_attention_mask": anchor["attention_mask"].squeeze(0),
            "positive_input_ids": positive["input_ids"].squeeze(0),
            "positive_attention_mask": positive["attention_mask"].squeeze(0),
            "negative_input_ids": negative["input_ids"].squeeze(0),
            "negative_attention_mask": negative["attention_mask"].squeeze(0),
        }

    def _encode(self, text: str) -> Dict[str, torch.Tensor]:
        return self.tokenizer(
            text,
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )


def mine_hard_negatives(
    queries: List[str],
    logical_forms: List[str],
    jaccard_threshold: float = 0.5,
) -> List[CFSTriplet]:
    """
    Mine hard negative triplets from the dataset.

    Hard negatives are queries with:
      - Jaccard similarity > jaccard_threshold (high lexical overlap)
      - Different root intent (structurally distinct)

    Args:
        queries: List of natural language queries
        logical_forms: Corresponding logical forms
        jaccard_threshold: Minimum Jaccard similarity for hard negatives

    Returns:
        List of CFSTriplet objects
    """
    import re

    def get_root_intent(lf: str) -> str:
        match = re.search(r'\[(IN:\w+)', lf)
        return match.group(1) if match else ""

    def jaccard(s1: str, s2: str) -> float:
        t1 = set(s1.lower().split())
        t2 = set(s2.lower().split())
        if not t1 | t2:
            return 0.0
        return len(t1 & t2) / len(t1 | t2)

    root_intents = [get_root_intent(lf) for lf in logical_forms]
    triplets = []

    for i, (q_anchor, lf_anchor) in enumerate(zip(queries, logical_forms)):
        anchor_intent = root_intents[i]

        # Find positive: same intent, different surface form
        positives = [
            j for j, intent in enumerate(root_intents)
            if j != i and intent == anchor_intent
        ]
        # Find hard negatives: high lexical overlap, different intent
        hard_negatives = [
            j for j, (q, intent) in enumerate(zip(queries, root_intents))
            if j != i
            and intent != anchor_intent
            and jaccard(q_anchor, q) >= jaccard_threshold
        ]

        if positives and hard_negatives:
            pos_idx = random.choice(positives)
            neg_idx = random.choice(hard_negatives)
            triplets.append(
                CFSTriplet(
                    anchor=q_anchor,
                    positive=queries[pos_idx],
                    negative=queries[neg_idx],
                    anchor_lf=lf_anchor,
                    positive_lf=logical_forms[pos_idx],
                    negative_lf=logical_forms[neg_idx],
                )
            )

    return triplets


def train_cfs_encoder(
    encoder: CFSEncoder,
    triplets: List[CFSTriplet],
    num_epochs: int = 10,
    batch_size: int = 32,
    learning_rate: float = 2e-5,
    temperature: float = 0.05,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
) -> CFSEncoder:
    """
    Train the CFS encoder using InfoNCE contrastive loss.

    Args:
        encoder: CFSEncoder to train (initialized with RoBERTa-Large)
        triplets: List of training triplets
        num_epochs: Training epochs (paper uses 10)
        batch_size: Batch size
        learning_rate: Learning rate
        temperature: InfoNCE temperature τ (paper uses 0.05)
        device: Training device

    Returns:
        Trained CFSEncoder
    """
    if encoder.tokenizer is None:
        print("Encoder not properly initialized. Skipping training.")
        return encoder

    dataset = CFSTripletDataset(triplets, encoder.tokenizer)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    encoder = encoder.to(device)
    optimizer = torch.optim.AdamW(encoder.parameters(), lr=learning_rate)
    criterion = InfoNCELoss(temperature=temperature)

    for epoch in range(num_epochs):
        encoder.train()
        total_loss = 0.0

        for batch in dataloader:
            optimizer.zero_grad()

            anchor_emb = encoder(
                batch["anchor_input_ids"].to(device),
                batch["anchor_attention_mask"].to(device),
            )
            positive_emb = encoder(
                batch["positive_input_ids"].to(device),
                batch["positive_attention_mask"].to(device),
            )
            negative_emb = encoder(
                batch["negative_input_ids"].to(device),
                batch["negative_attention_mask"].to(device),
            )

            # In-batch negatives: use all other positives as additional negatives
            loss = criterion(anchor_emb, positive_emb, negative_emb.unsqueeze(1))
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(dataloader) if dataloader else 0
        print(f"Epoch {epoch + 1}/{num_epochs} - Loss: {avg_loss:.4f}")

    return encoder
