"""Read multi-domain source-summary pairs and dynamically pad each batch."""

import json
from itertools import islice
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from .config import DOMAINS, MAX_SOURCE_LENGTH, MAX_TARGET_LENGTH


# ============================================================================
# Article-Summary Dataset
# ============================================================================
class SummarizationDataset(Dataset):
    """Tokenize bounded source inputs while retaining complete reference summaries."""

    def __init__(
        self,
        path,
        tokenizer,
        require_target=True,
        max_source_length=MAX_SOURCE_LENGTH,
        max_target_length=MAX_TARGET_LENGTH,
    ):
        self.samples = []
        self.pad_id = tokenizer.pad_token_id

        # Read JSONL records in small groups to limit memory use for long articles.
        seen = set()
        with Path(path).open(encoding="utf-8") as stream:
            records = (json.loads(line) for line in stream if line.strip())
            while True:
                rows = list(islice(records, 128))
                if not rows:
                    break

                # Truncate source inputs while retaining complete reference summaries.
                sources = tokenizer(
                    [row["source"] for row in rows],
                    truncation=True,
                    max_length=max_source_length,
                )["input_ids"]
                targets = None
                if require_target:
                    targets = tokenizer(
                        [row["summary"] for row in rows],
                        truncation=False,
                    )["input_ids"]

                # Check IDs, domains, and sequence lengths before storing each example.
                for index, (row, source) in enumerate(zip(rows, sources)):
                    if not row["id"] or row["id"] in seen:
                        raise ValueError("Example IDs must be nonempty and unique")
                    seen.add(row["id"])
                    if row["domain"] not in DOMAINS:
                        raise ValueError(f"Unknown domain: {row['domain']}")
                    target = targets[index] if require_target else None
                    if len(source) > max_source_length or len(source) < 2:
                        raise ValueError(f"{row['id']}: source exceeds the configured token limit")
                    if target is not None and not 3 <= len(target) <= max_target_length:
                        raise ValueError(f"{row['id']}: target exceeds the configured token limit")

                    self.samples.append({
                        "id": row["id"],
                        "domain": row["domain"],
                        "input_ids": source,
                        "labels": target,
                        "reference": row.get("summary"),
                    })

        if not self.samples:
            raise ValueError(f"Empty dataset: {path}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return self.samples[index]


# ============================================================================
# Batch Collation
# ============================================================================
class SummaryCollator:
    """Pad each batch to its longest source and target sequences."""

    def __init__(self, pad_id):
        self.pad_id = pad_id

    def __call__(self, batch):
        """Return source IDs and masks, optional target IDs, and per-example metadata."""
        ########################################################################
        # TODO 1: Pad source and target sequences to their batch maximum lengths.
        # Return input_ids, attention_mask, labels, ids, domains, and references.
        # Use None for labels when the batch contains test examples.
        ########################################################################
        # 1. 把每篇文章的token清單轉成Tensor，再補齊長度
        sources = [
            torch.tensor(sample["input_ids"], dtype=torch.long)
            for sample in batch
        ]

        input_ids = pad_sequence(
            sources,
            batch_first=True,
            padding_value=self.pad_id,
        )

        # 2. 真正的token為1，PAD為0
        attention_mask = (input_ids != self.pad_id).long()

        # 3. 訓練或驗證資料有摘要；Test沒有摘要
        labels = None

        if batch[0]["labels"] is not None:
            targets = [
                torch.tensor(sample["labels"], dtype=torch.long)
                for sample in batch
            ]

            labels = pad_sequence(
                targets,
                batch_first=True,
                padding_value=self.pad_id,
            )

        # 4. 回傳模型輸入和其他資訊
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "ids": [sample["id"] for sample in batch],
            "domains": [sample["domain"] for sample in batch],
            "references": [sample["reference"] for sample in batch],
        }
        ########################################################################
        # End of your code
        ########################################################################
