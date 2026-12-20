"""TapeGPT: a small GPT-style language model over the *tape* (the minute-by-minute trading history) of a launch.

Each minute of a token's life becomes one discrete token (return bucket x volume bucket x curve-progress bucket,
or SILENT when nothing traded). The model is trained from scratch on CPU with two heads:
  * the usual next-token language-modelling head (learns the grammar of launches: pumps, dumps, dead tape),
  * a classification head on every position predicting "will this launch eventually graduate?",
    using only the minutes seen so far (causal attention => no look-ahead).

``p = 2`` corresponds to a decision 120s after launch, ``p = 5`` to 300s.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

N_MIN = 16  # minutes of tape per sequence
PAD, BOS, SILENT = 0, 1, 2
RET_EDGES = np.array([-0.20, -0.08, -0.02, 0.02, 0.08, 0.20])          # -> 7 return buckets
VOL_EDGES = np.array([0.5, 2.0, 6.0, 15.0])                            # SOL -> 5 volume buckets
CURVE_EDGES = np.array([20.0, 40.0, 60.0, 80.0])                       # % -> 5 curve buckets
N_R, N_V, N_C = len(RET_EDGES) + 1, len(VOL_EDGES) + 1, len(CURVE_EDGES) + 1
VOCAB = 3 + N_R * N_V * N_C


def tokenize_minute(ret, vol_sol, curve) -> np.ndarray:
    """Vectorised: arrays in, int token ids out. ``vol_sol`` NaN or 0 => SILENT."""
    r = np.digitize(ret, RET_EDGES)
    v = np.digitize(vol_sol, VOL_EDGES)
    c = np.digitize(np.nan_to_num(curve, nan=0.0), CURVE_EDGES)
    tok = 3 + (r * N_V + v) * N_C + c
    return np.where(~np.isfinite(vol_sol) | (vol_sol <= 0) | ~np.isfinite(ret), SILENT, tok).astype(np.int64)


class TapeGPT(nn.Module):
    def __init__(self, vocab=VOCAB, d=128, layers=4, heads=4, ctx=N_MIN + 1, dropout=0.1):
        super().__init__()
        self.ctx = ctx
        self.tok = nn.Embedding(vocab, d, padding_idx=PAD)
        self.pos = nn.Embedding(ctx, d)
        block = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout, batch_first=True, norm_first=True, activation="gelu")
        self.blocks = nn.TransformerEncoder(block, layers)
        self.norm = nn.LayerNorm(d)
        self.lm = nn.Linear(d, vocab, bias=False)
        self.cls = nn.Linear(d, 1)
        mask = torch.triu(torch.ones(ctx, ctx, dtype=torch.bool), diagonal=1)
        self.register_buffer("mask", mask, persistent=False)

    def forward(self, x):
        T = x.shape[1]
        h = self.tok(x) + self.pos(torch.arange(T, device=x.device))[None]
        h = self.blocks(h, mask=self.mask[:T, :T])
        h = self.norm(h)
        return self.lm(h), self.cls(h).squeeze(-1)


def build_sequences(bars: "pd.DataFrame", mints: list[str], pos_by_mint: dict | None = None):
    """Return (tokens[n, N_MIN+1], cum_trades[n, N_MIN+1]) from minute bars (mint, off, price_open, price_close,
    buy_volume_sol, sell_volume_sol, curve, trade_count)."""
    idx = {m: i for i, m in enumerate(mints)}
    n = len(mints)
    toks = np.full((n, N_MIN), SILENT, dtype=np.int64)
    trades = np.zeros((n, N_MIN), dtype=np.float32)
    b = bars[(bars["off"] < N_MIN * 60) & bars["mint"].isin(idx)]
    rows = b["mint"].map(idx).to_numpy().astype(np.int64)
    cols = (b["off"].to_numpy() // 60).astype(int)
    ret = (b["price_close"] / b["price_open"] - 1).to_numpy(dtype=float)
    vol = (b["buy_volume_sol"] + b["sell_volume_sol"]).to_numpy(dtype=float)
    t = tokenize_minute(ret, vol, b["curve"].to_numpy(dtype=float))
    toks[rows, cols] = t
    trades[rows, cols] = b["trade_count"].to_numpy(dtype=np.float32)
    x = np.concatenate([np.full((n, 1), BOS, dtype=np.int64), toks], axis=1)  # [n, 17]
    cum = np.concatenate([np.zeros((n, 1), dtype=np.float32), np.cumsum(trades, axis=1)], axis=1)  # trades before pos p
    return x, cum


def train_tape_gpt(x, y, elig, epochs=6, batch=256, lr=2e-3, seed=7, log=print, time_budget_s=None, x_val=None, y_val=None, elig_val=None):
    """x: [n,17] tokens; y: [n] graduation label; elig: [n,17] bool mask where the class loss applies."""
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    rng = np.random.default_rng(seed)
    model = TapeGPT()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05, betas=(0.9, 0.95))
    n = len(x)
    steps = epochs * math.ceil(n / batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    xt, yt, et = torch.from_numpy(x), torch.from_numpy(y.astype(np.float32)), torch.from_numpy(elig)
    pos_w = float(min(30.0, (1 - y.mean()) / max(y.mean(), 1e-6)) ** 0.5)  # soften class imbalance
    t0, step = time.time(), 0
    for ep in range(epochs):
        model.train()
        perm = rng.permutation(n)
        for i in range(0, n, batch):
            j = torch.from_numpy(perm[i : i + batch])
            xb, yb, eb = xt[j], yt[j], et[j]
            lm_logits, cls_logits = model(xb[:, :-1])
            lm_loss = F.cross_entropy(lm_logits.reshape(-1, VOCAB), xb[:, 1:].reshape(-1), ignore_index=PAD)
            e = eb[:, :-1].float()
            w = e * (1 + (pos_w - 1) * yb[:, None])
            bce = F.binary_cross_entropy_with_logits(cls_logits, yb[:, None].expand_as(cls_logits), reduction="none")
            cls_loss = (bce * w).sum() / w.sum().clamp(min=1)
            loss = lm_loss + 2.0 * cls_loss
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            if step % 100 == 0:
                log(f"ep {ep} step {step}/{steps} lm {float(lm_loss):.3f} cls {float(cls_loss):.4f} {time.time() - t0:.0f}s")
            if time_budget_s and time.time() - t0 > time_budget_s:
                log("time budget reached")
                return model
    return model


@torch.no_grad()
def predict_positions(model: TapeGPT, x: np.ndarray, batch: int = 2048):
    """Return (cls_logits[n,16], lm_nll[n,16]) for positions 0..15 (position p has seen p minutes)."""
    model.eval()
    cl, nll = [], []
    xt = torch.from_numpy(x)
    for i in range(0, len(x), batch):
        xb = xt[i : i + batch]
        lm, c = model(xb[:, :-1])
        cl.append(c.numpy())
        nll.append(F.cross_entropy(lm.reshape(-1, VOCAB), xb[:, 1:].reshape(-1), reduction="none").reshape(len(xb), -1).numpy())
    return np.concatenate(cl), np.concatenate(nll)


def save_tape_gpt(model: TapeGPT, out_dir: Path, meta: dict) -> None:
    from safetensors.torch import save_file

    out_dir.mkdir(parents=True, exist_ok=True)
    save_file({k: v.detach().contiguous() for k, v in model.state_dict().items()}, str(out_dir / "model.safetensors"))
    (out_dir / "meta.json").write_text(json.dumps({"vocab": VOCAB, "n_min": N_MIN, **meta}, indent=2))


def load_tape_gpt(out_dir: Path) -> TapeGPT:
    from safetensors.torch import load_file

    m = TapeGPT()
    m.load_state_dict(load_file(str(Path(out_dir) / "model.safetensors")), strict=False)
    m.eval()
    return m
