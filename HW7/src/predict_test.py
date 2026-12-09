"""Load a saved model and write the competition prediction CSV."""

from contextlib import nullcontext
import csv
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from .config import SEED
from .dataset import SummarizationDataset, SummaryCollator
from .train import load_model


# ============================================================================
# Test Inference & CSV Output
# ============================================================================
@torch.inference_mode()
def predict_test(
    checkpoint_path="checkpoints/best.pt",
    data_root="dataset",
    output_path="result.csv",
    batch_size=4,
    device=None,
    use_amp=True,
    max_new_tokens=None,
    seed=SEED,
):
    """Generate one summary per test article and write the id/summary columns."""
    device = torch.device(device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    model = load_model(checkpoint_path, device).eval()

    # Tokenize test articles with the checkpoint tokenizer and preserve their order.
    dataset = SummarizationDataset(
        Path(data_root) / "test.jsonl",
        model.tokenizer,
        require_target=False,
        max_source_length=model.max_source_length,
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=SummaryCollator(model.pad_id),
    )

    # Reset the sampling seed independently of earlier training or evaluation.
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    # Replace the final CSV only after every prediction has been written.
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(".csv.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["id", "summary"])

        for batch in tqdm(loader, desc="test", leave=False):
            context = (
                torch.autocast("cuda", dtype=torch.float16)
                if use_amp and device.type == "cuda"
                else nullcontext()
            )
            with context:
                summaries = model.generate(
                    batch["input_ids"].to(device),
                    batch["attention_mask"].to(device),
                    max_new_tokens=max_new_tokens,
                )
            writer.writerows(zip(batch["ids"], summaries))

    temporary.replace(output_path)
    return output_path
