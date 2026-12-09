"""Generate summaries and calculate domain-weighted ROUGE-L F1."""

from collections import defaultdict
from contextlib import nullcontext

import torch
from rouge_score import rouge_scorer
from tqdm.auto import tqdm

from .config import DOMAINS, DOMAIN_WEIGHTS, SEED


# ============================================================================
# Domain-Weighted ROUGE-L
# ============================================================================
def rouge_l(predictions, references, domains):
    """Average article scores within each domain, then apply the configured domain weights."""

    if not predictions or not len(predictions) == len(references) == len(domains):
        raise ValueError("Provide equally sized, nonempty prediction, reference, and domain lists")
    if set(domains) != set(DOMAINS):
        raise ValueError("Evaluation requires examples from all three domains")

    # Compute one whole-summary F1 score for each reference/prediction pair.
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    scores = defaultdict(list)
    
    for prediction, reference, domain in zip(predictions, references, domains):
        if not isinstance(reference, str) or not reference.strip():
            raise ValueError("Reference summaries must be nonempty text")
        scores[domain].append(scorer.score(reference, prediction)["rougeL"].fmeasure)

    # Average within each domain, then apply the fixed domain weights.
    per_domain = {domain: sum(scores[domain]) / len(scores[domain]) for domain in DOMAINS}
    score = sum(DOMAIN_WEIGHTS[domain] * per_domain[domain] for domain in DOMAINS)
    return {"rougeL": score, "per_domain": per_domain}


# ============================================================================
# Validation Summary Generation
# ============================================================================
@torch.inference_mode()
def evaluate(model, loader, device, use_amp=False, max_new_tokens=None, seed=SEED):
    """Generate without reference inputs and return overall and per-domain scores."""
    device = torch.device(device)
    model.eval()
    predictions, references, domains = [], [], []

    # Start sampling from the same random state each time evaluation is called.
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    # Generate from source inputs only; references are used after decoding.
    for batch in tqdm(loader, desc="ROUGE-L", leave=False):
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

        predictions.extend(summaries)
        references.extend(batch["references"])
        domains.extend(batch["domains"])

    return rouge_l(predictions, references, domains)
