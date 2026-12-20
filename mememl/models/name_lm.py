"""H.O.M.E.R text model: a small pretrained transformer (MiniLM-L6, 22M params) fine-tuned on CPU to predict,
from nothing but the token's name and symbol, whether a pump.fun launch eventually graduates.

This is deliberately a narrow, honest "LLM" task. Name text is a weak signal on its own; the interesting
question is whether it adds anything *on top of* the market-data models (see ``scripts/eval_stack.py``).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer

BASE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
MAX_LEN = 24


def make_text(name: str | None, symbol: str | None) -> str:
    return f"{(name or '').strip()[:40]} | {(symbol or '').strip()[:16]}"


class NameClassifier(nn.Module):
    def __init__(self, base: str = BASE_MODEL):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(base)
        h = self.encoder.config.hidden_size
        self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(h, 1))

    def forward(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        m = attention_mask.unsqueeze(-1).float()
        pooled = (out * m).sum(1) / m.sum(1).clamp(min=1)
        return self.head(pooled).squeeze(-1)


def _batches(tokenizer, texts, labels, batch_size, shuffle, rng):
    idx = np.arange(len(texts))
    if shuffle:
        rng.shuffle(idx)
    for i in range(0, len(idx), batch_size):
        j = idx[i : i + batch_size]
        enc = tokenizer([texts[k] for k in j], padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt")
        y = torch.tensor(labels[j], dtype=torch.float32) if labels is not None else None
        yield enc["input_ids"], enc["attention_mask"], y


@torch.no_grad()
def predict_logits(model: NameClassifier, tokenizer, texts: list[str], batch_size: int = 256) -> np.ndarray:
    model.eval()
    out = []
    for ids, am, _ in _batches(tokenizer, texts, None, batch_size, False, None):
        out.append(model(ids, am).float().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def train_name_model(train_texts, train_y, epochs=2, lr=5e-5, batch_size=64, seed=7, log=print, time_budget_s=None):
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    rng = np.random.default_rng(seed)
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = NameClassifier()
    opt = torch.optim.AdamW(
        [{"params": model.encoder.parameters(), "lr": lr}, {"params": model.head.parameters(), "lr": lr * 10}],
        weight_decay=0.01,
    )
    steps_total = epochs * int(np.ceil(len(train_texts) / batch_size))
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=[lr, lr * 10], total_steps=steps_total, pct_start=0.1, anneal_strategy="linear"
    )
    loss_fn = nn.BCEWithLogitsLoss()
    t0, step = time.time(), 0
    for ep in range(epochs):
        model.train()
        run = 0.0
        for ids, am, y in _batches(tokenizer, train_texts, train_y, batch_size, True, rng):
            opt.zero_grad()
            loss = loss_fn(model(ids, am), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            run = 0.98 * run + 0.02 * float(loss) if step > 1 else float(loss)
            if step % 50 == 0:
                log(f"ep {ep} step {step}/{steps_total} loss~{run:.4f} {time.time() - t0:.0f}s")
            if time_budget_s and time.time() - t0 > time_budget_s:
                log("time budget reached; stopping early")
                return model, tokenizer
    return model, tokenizer


def save_name_model(model: NameClassifier, tokenizer, out_dir: Path, meta: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    from safetensors.torch import save_file

    sd = {k: v.detach().to(torch.float16).contiguous() for k, v in model.state_dict().items()}
    save_file(sd, str(out_dir / "model.fp16.safetensors"))
    tokenizer.save_pretrained(out_dir / "tokenizer")
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))


def load_name_model(model_dir: Path):
    from safetensors.torch import load_file

    tokenizer = AutoTokenizer.from_pretrained(model_dir / "tokenizer")
    model = NameClassifier()
    sd = load_file(str(model_dir / "model.fp16.safetensors"))
    model.load_state_dict({k: v.float() for k, v in sd.items()})
    model.eval()
    return model, tokenizer
