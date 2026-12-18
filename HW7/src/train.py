"""Teacher forcing, token-normalized training, and model checkpoints."""

from contextlib import nullcontext
import csv
import json
from pathlib import Path
import time

import torch
import torch.nn.functional as F
from torch.nn.utils import clip_grad_norm_
from torch.utils.checkpoint import checkpoint
from tqdm.auto import tqdm
from transformers import AutoConfig, get_linear_schedule_with_warmup

from .config import (
    ACCUMULATION_STEPS, EARLY_STOPPING_PATIENCE, ENCODER_LEARNING_RATE, EPOCHS, LEARNING_RATE,
    WARMUP_RATIO, WEIGHT_DECAY,
)
from .transformer.Models import Seq2SeqModel


# ============================================================================
# Teacher Forcing & Token Loss
# ============================================================================
def teacher_forcing_loss(model, batch):
    """Return summed cross-entropy and the number of nonpadding prediction targets."""
    ########################################################################
    # TODO 7: Shift target sequences for teacher forcing and compute summed CE.
    # Feed labels[:, :-1] into the decoder and predict labels[:, 1:].
    # Ignore PAD tokens; return (summed_loss, number_of_nonpadding_targets).
    ########################################################################
    # 1. 將標準摘要錯開一個位置
    labels = batch["labels"]

    decoder_input_ids = labels[:, :-1]
    targets = labels[:, 1:]

    # 2. 輸入文章及正確的摘要前文，預測下一個token
    logits = model(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        decoder_input_ids=decoder_input_ids,
    )

    # 3. 計算所有有效位置的cross-entropy總和
    summed_loss = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        targets.reshape(-1),
        ignore_index=model.pad_id,
        reduction="sum",
    )

    # 4. 計算有效的答案token數，排除PAD
    token_count = targets.ne(model.pad_id).sum()

    return summed_loss, token_count
    ########################################################################
    # End of your code
    ########################################################################


# ============================================================================
# Training & Validation Epoch
# ============================================================================
def run_epoch(
    model,
    loader,
    device,
    optimizer=None,
    scheduler=None,
    scaler=None,
    accumulation_steps=1,
    max_grad_norm=1.0,
    use_amp=False,
):
    """Run one epoch, normalizing loss and accumulated gradients by target token count."""
    training = optimizer is not None
    model.train(training)
    loss_sum, token_count = 0.0, 0
    iterator = iter(loader)
    progress = tqdm(
        total=len(loader),
        desc="train" if training else "validation",
        leave=False,
        mininterval=10,
    )

    while True:
        # Include the final partial accumulation window in the optimizer updates.
        window = []
        for _ in range(accumulation_steps if training else 1):
            try:
                window.append(next(iterator))
            except StopIteration:
                break
        if not window:
            break

        # Weight all microbatches by their token counts instead of averaging batch losses.
        denominator = sum(
            int(batch["labels"][:, 1:].ne(model.pad_id).sum())
            for batch in window
        )
        if denominator == 0:
            raise ValueError("A batch has no prediction targets")
        if training:
            optimizer.zero_grad(set_to_none=True)

        for raw_batch in window:
            batch = {
                key: value.to(device) if torch.is_tensor(value) else value
                for key, value in raw_batch.items()
            }
            context = (
                torch.autocast("cuda", dtype=torch.float16)
                if use_amp
                else nullcontext()
            )
            with torch.set_grad_enabled(training), context:
                loss, count = teacher_forcing_loss(model, batch)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite loss; check inputs, masks, and learning rate")
            if training:
                scaler.scale(loss / denominator).backward()

            loss_sum += float(loss.detach())
            token_count += int(count)
            progress.update(1)
            progress.set_postfix(loss=f"{loss_sum / token_count:.4f}", refresh=False)

        if training:
            # Unscale gradients before clipping; AMP may skip non-finite updates.
            scaler.unscale_(optimizer)
            clip_grad_norm_(
                (p for p in model.parameters() if p.requires_grad),
                max_grad_norm,
                error_if_nonfinite=not scaler.is_enabled(),
            )
            previous_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()

            # Advance the scheduler only when the optimizer update was not skipped.
            if scheduler is not None and scaler.get_scale() >= previous_scale:
                scheduler.step()

    progress.close()
    return loss_sum / max(token_count, 1)


# ============================================================================
# Checkpoint Saving & Loading
# ============================================================================
def save_checkpoint(path, model, optimizer, scheduler, scaler, epoch):
    """Save model settings and training state, then replace the checkpoint file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "model_config": model.model_config(),
        },
        temporary,
    )
    temporary.replace(path)


def load_model(path, device="cpu"):
    """Rebuild the saved architecture and restore its weights for evaluation or prediction."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    options = dict(state["model_config"])
    # Legacy checkpoints used a 2*hidden FFN and stochastic generation.
    options.setdefault("decoder_ffn_dim", None)
    options.setdefault("generation_sampling", True)

    # Restore the encoder architecture without downloading pretrained weights again.
    encoder_config = dict(options.pop("encoder_config"))
    model_type = encoder_config.pop("model_type")
    encoder_config = AutoConfig.for_model(model_type, **encoder_config)
    model = Seq2SeqModel(pretrained=False, encoder_config=encoder_config, **options)
    model.load_state_dict(state["model_state_dict"])
    return model.to(device)


def optimizer_parameter_groups(model, learning_rate, encoder_learning_rate):
    """Separate encoder LR by parameter identity; tied weights occur exactly once."""
    encoder_ids = {id(p) for p in model.encoder.parameters()}
    groups = {"decoder": [], "encoder": []}
    seen = set()
    for parameter in model.parameters():
        if not parameter.requires_grad or id(parameter) in seen:
            continue
        seen.add(id(parameter))
        name = "encoder" if id(parameter) in encoder_ids else "decoder"
        groups[name].append(parameter)
    return [
        {"params": parameters, "lr": encoder_learning_rate if name == "encoder" else learning_rate,
         "name": name}
        for name, parameters in groups.items() if parameters
    ]


# ============================================================================
# Model Training
# ============================================================================
def fit(
    model,
    train_loader,
    val_loader,
    output_dir,
    device,
    epochs=EPOCHS,
    learning_rate=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY,
    accumulation_steps=ACCUMULATION_STEPS,
    use_amp=True,
    resume=False,
    encoder_learning_rate=ENCODER_LEARNING_RATE,
    warmup_ratio=WARMUP_RATIO,
    early_stopping_patience=EARLY_STOPPING_PATIENCE,
):
    """Train the model and select the checkpoint with the lowest validation token loss."""
    if epochs < 1 or accumulation_steps < 1:
        raise ValueError("epochs and accumulation_steps must be positive")

    if not 0 <= warmup_ratio < 1:
        raise ValueError("warmup_ratio must be in [0, 1)")
    if learning_rate <= 0 or encoder_learning_rate <= 0:
        raise ValueError("learning rates must be positive")

    if not isinstance(early_stopping_patience, int) or early_stopping_patience < 1:
        raise ValueError("early_stopping_patience must be a positive integer")

    device = torch.device(device)
    use_amp = bool(use_amp and device.type == "cuda")
    model.to(device)

    optimizer = torch.optim.AdamW(
        optimizer_parameter_groups(model, learning_rate, encoder_learning_rate),
        weight_decay=weight_decay,
    )

    # Build the schedule for the full epoch cap, regardless of early stopping.
    updates_per_epoch = (len(train_loader) + accumulation_steps - 1) // accumulation_steps
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(epochs * updates_per_epoch * warmup_ratio),
        num_training_steps=epochs * updates_per_epoch,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    history = []
    best_val_loss = float("inf")
    first_epoch = 1
    best_epoch = 0
    epochs_without_improvement = 0
    history_path = output_dir / "history.csv"
    latest_path = output_dir / "latest.pt"

    # Resume model weights, optimizer state, and the completed-epoch history together.
    if resume:
        if not latest_path.exists():
            raise FileNotFoundError("resume=True requires latest.pt")
        state = torch.load(latest_path, map_location=device, weights_only=True)
        model.load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        scheduler.load_state_dict(state["scheduler_state_dict"])
        scaler.load_state_dict(state["scaler_state_dict"])
        first_epoch = state["epoch"] + 1
        with history_path.open(newline="") as stream:
            history = list(csv.DictReader(stream))
        for row in history:
            row.setdefault("encoder_learning_rate", 0.0)
        # Reconstruct strict-improvement patience from completed history.
        for row in history:
            value = float(row["val_loss"])
            if value < best_val_loss:
                best_val_loss = value
                best_epoch = int(row["epoch"])
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
        del state
    else:
        # Only reset artifacts when the user actually starts fit(), never on import.
        # Remove stale checkpoints so a failed new run cannot evaluate old weights.
        for name in ("best.pt", "latest.pt", "history.csv", "status.json"):
            (output_dir / name).unlink(missing_ok=True)
        history_path.write_text("epoch,train_loss,val_loss,learning_rate,encoder_learning_rate,seconds\n")
        (output_dir / "status.json").write_text(
            json.dumps({"state": "training", "completed": False, "epoch": 0, "epochs": epochs}, indent=2) + "\n"
        )

    if resume and epochs_without_improvement >= early_stopping_patience:
        raise ValueError("This run already reached early stopping; start a fresh run instead")

    for epoch in range(first_epoch, epochs + 1):
        started = time.monotonic()

        # Training
        train_loss = run_epoch(
            model,
            train_loader,
            device,
            optimizer,
            scheduler,
            scaler,
            accumulation_steps=accumulation_steps,
            use_amp=use_amp,
        )

        # Validation
        val_loss = run_epoch(model, val_loader, device, use_amp=use_amp)

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "encoder_learning_rate": next(
                (group["lr"] for group in optimizer.param_groups if group["name"] == "encoder"),
                0.0,
            ),
            "seconds": time.monotonic() - started,
        })

        # Keep both the most recent weights and the best validation-loss weights.
        save_checkpoint(output_dir / "latest.pt", model, optimizer, scheduler, scaler, epoch)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            epochs_without_improvement = 0
            save_checkpoint(output_dir / "best.pt", model, optimizer, scheduler, scaler, epoch)
        else:
            epochs_without_improvement += 1
        early_stopped = epochs_without_improvement >= early_stopping_patience
        completed = early_stopped or epoch == epochs

        with (output_dir / "history.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(history[0]))
            writer.writeheader()
            writer.writerows(history)

        print(
            f"Epoch {epoch}/{epochs} | "
            f"Train loss: {train_loss:.4f} | Val loss: {val_loss:.4f}",
            flush=True,
        )

        status = {
            "state": "trained" if completed else "training",
            "completed": completed,
            "early_stopped": early_stopped,
            "stop_reason": ("early_stopping" if early_stopped else "max_epochs") if completed else None,
            "best_epoch": best_epoch,
            "best_val_loss": best_val_loss,
            "epochs_without_improvement": epochs_without_improvement,
            "early_stopping_patience": early_stopping_patience,
            "scheduler_total_steps": epochs * updates_per_epoch,
            "scheduler_warmup_steps": int(epochs * updates_per_epoch * warmup_ratio),
            "epoch": epoch,
            "epochs": epochs,
            "train_loss": train_loss,
            "val_loss": val_loss,
        }
        (output_dir / "status.json").write_text(json.dumps(status, indent=2) + "\n")

        if early_stopped:
            print(f"Early stopping at epoch {epoch}; best epoch: {best_epoch}", flush=True)
            break

    return history
