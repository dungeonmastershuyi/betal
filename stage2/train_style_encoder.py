"""Shared masked-word training utilities for the chess-language encoder."""

import hashlib
import json
import math
import random
from pathlib import Path

import torch
from torch.nn import functional as F


ROOT = Path(__file__).resolve().parents[1]
REVISION = "387825ce42dbb39b87911cdf8e383ee3b25184f8"
MODEL = ROOT / "data/raw/chess-language-models/google-bert-mini" / REVISION


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def batches(chunks, order, tokenizer, batch_size, seed):
    rng = torch.Generator().manual_seed(seed)
    for offset in range(0, len(order), batch_size):
        batch = [torch.tensor(chunks[i]) for i in order[offset:offset + batch_size]]
        ids = torch.nn.utils.rnn.pad_sequence(batch, batch_first=True, padding_value=tokenizer.pad_token_id)
        attention = ids.ne(tokenizer.pad_token_id)
        words = attention & ids.ne(tokenizer.cls_token_id) & ids.ne(tokenizer.sep_token_id)
        selected = torch.rand(ids.shape, generator=rng).lt(0.15) & words
        if not selected.any():
            continue
        labels = ids[selected]
        draws = torch.rand(ids.shape, generator=rng)
        random_tokens = torch.randint(len(tokenizer), ids.shape, generator=rng)
        ids[selected & (draws < 0.8)] = tokenizer.mask_token_id
        replace = selected & (draws >= 0.8) & (draws < 0.9)
        ids[replace] = random_tokens[replace]
        yield ids, attention, selected.nonzero(as_tuple=True), labels


def run_pass(model, chunks, tokenizer, device, batch_size, seed, optimizer=None):
    model.train(optimizer is not None)
    order = list(range(len(chunks)))
    if optimizer:
        random.Random(seed).shuffle(order)
    total_loss = correct = count = steps = 0
    with torch.set_grad_enabled(optimizer is not None):
        for ids, attention, (rows, cols), labels in batches(chunks, order, tokenizer, batch_size, seed):
            labels = labels.to(device)
            hidden = model.bert(input_ids=ids.to(device), attention_mask=attention.to(device)).last_hidden_state
            # The vocabulary head is needed only where a prediction contributes to the loss.
            logits = model.cls(hidden[rows.to(device), cols.to(device)])
            loss = F.cross_entropy(logits, labels)
            if optimizer:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            correct += (logits.detach().argmax(dim=-1) == labels).sum().item()
            total_loss += loss.detach().item() * labels.numel()
            count += labels.numel()
            steps += 1
    nll = total_loss / count
    return {"mean_loss": nll, "masked_accuracy": correct / count, "masked_tokens": count,
            "exp_mean_loss": math.exp(nll), "batches": steps}


def write_metrics(path, metrics):
    temp = path.with_suffix(".part")
    temp.write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


if __name__ == "__main__":
    from train_style_encoder_v2 import main
    main()
