"""
Pokemon behavioral cloning training script.

Usage (autoresearch venv, after running pokemon_prepare.py in main venv):
    uv run pokemon_train.py

Outputs the final metrics in the same format as the autoresearch harness,
keyed as val_loss (lower is better) instead of val_bpb.

Edit the hyperparameters section below, nothing else.
"""

import os
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"

import gc
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

import copy
from pokemon_prepare import (
    TIME_BUDGET, NUM_SLOTS, NUM_GIMMICKS, D_MODEL, SEQ_LEN,
    get_loaders, evaluate,
)

DROP_PATH_RATE = 0.15  # stochastic depth: max layer-drop probability (linearly increases with depth)


class StochasticEncoder(nn.Module):
    """TransformerEncoder with stochastic depth (layer drop)."""
    def __init__(self, encoder_layer, n_layers, drop_path_rate):
        super().__init__()
        self.layers = nn.ModuleList([copy.deepcopy(encoder_layer) for _ in range(n_layers)])
        self.drop_rates = [i * drop_path_rate / max(n_layers - 1, 1) for i in range(n_layers)]

    def forward(self, x):
        for layer, p in zip(self.layers, self.drop_rates):
            if self.training and p > 0 and torch.rand(1).item() < p:
                continue
            x = layer(x)
        return x

# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class PokemonBC(nn.Module):
    """
    Transformer encoder + factored classification heads for move prediction.

    Input:  [B, SEQ_LEN, D_MODEL] pre-computed state tensors (from GameStateInputProcessor)
    Output: (slot_logits [B, NUM_SLOTS], gimmick_logits [B, NUM_GIMMICKS])

    slot_head:    always 9 outputs (move 0-3, switch 4-8), never changes.
    gimmick_head: grows with GIMMICK_ACTIONS. To add tera/dynamax/etc:
                    1. Append to GIMMICK_ACTIONS in pokemon_prepare.py
                    2. Update _action_to_gimmick() in pokemon_prepare.py
                    3. Rebuild cache (python pokemon_prepare.py --force)
                    4. Load checkpoint, replace gimmick_head, fine-tune.
    """

    def __init__(self, d_model: int, n_head: int, n_layers: int, dim_ff: int,
                 dropout: float = 0.1):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_head, dim_feedforward=dim_ff,
            dropout=dropout, batch_first=True, norm_first=True,
        )
        self.encoder = StochasticEncoder(encoder_layer, n_layers, DROP_PATH_RATE)
        self.slot_head    = nn.Linear(d_model, NUM_SLOTS)
        self.gimmick_head = nn.Linear(d_model, NUM_GIMMICKS)

    def forward(self, x: torch.Tensor):
        # x: [B, SEQ_LEN, D_MODEL]
        x = self.encoder(x)
        cls = x[:, 0, :]   # index 0 = p1_active token, used as CLS
        return self.slot_head(cls), self.gimmick_head(cls)


# ---------------------------------------------------------------------------
# Hyperparameters — edit freely
# ---------------------------------------------------------------------------

N_LAYERS     = 10
N_HEAD       = 8
DIM_FF       = 1024
DROPOUT      = 0.5
BATCH_SIZE   = 512
LR           = 1.5e-3
WEIGHT_DECAY = 0.4
LABEL_SMOOTHING = 0.1
GRAD_CLIP    = 1.0     # gradient norm clip
WARMUP_FRAC  = 0.0     # fraction of time budget for linear LR warmup
WARMDOWN_FRAC = 0.5    # fraction for cosine cooldown
FINAL_LR_FRAC = 0.0   # final LR as fraction of peak

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------

t_start = time.time()
torch.manual_seed(42)
torch.set_float32_matmul_precision("high")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
autocast_ctx = torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16)

train_loader, val_loader = get_loaders(batch_size=BATCH_SIZE)
print(f"Val: {len(val_loader.dataset):,} samples")

model = PokemonBC(D_MODEL, N_HEAD, N_LAYERS, DIM_FF, DROPOUT).to(device)
model = torch.compile(model, dynamic=False)

num_params = sum(p.numel() for p in model.parameters())
print(f"Parameters: {num_params:,}")

optimizer = torch.optim.AdamW(
    model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY, betas=(0.9, 0.95),
)


# ---------------------------------------------------------------------------
# LR schedule: linear warmup → flat → cosine cooldown
# ---------------------------------------------------------------------------

def get_lr(progress: float) -> float:
    warmup_end = WARMUP_FRAC
    cooldown_start = 1.0 - WARMDOWN_FRAC
    if progress < warmup_end:
        return LR * (progress / warmup_end) if warmup_end > 0 else LR
    elif progress < cooldown_start:
        return LR
    else:
        t = (progress - cooldown_start) / WARMDOWN_FRAC
        return LR * (FINAL_LR_FRAC + 0.5 * (1 - FINAL_LR_FRAC) * (1 + math.cos(math.pi * t)))


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

t_start_training = time.time()
total_training_time = 0.0
step = 0
smooth_loss = 0.0
train_iter = iter(train_loader)
last_checkpoint_time = 0.0
CHECKPOINT_INTERVAL = 180  # log every 3 minutes

while True:
    t0 = time.time()

    try:
        states, slots, gimmicks = next(train_iter)
    except StopIteration:
        train_iter = iter(train_loader)
        states, slots, gimmicks = next(train_iter)

    states   = states.to(device, non_blocking=True)
    slots    = slots.to(device, non_blocking=True)
    gimmicks = gimmicks.to(device, non_blocking=True)

    progress = min(total_training_time / TIME_BUDGET, 1.0)
    lr = get_lr(progress)
    for g in optimizer.param_groups:
        g["lr"] = lr

    optimizer.zero_grad(set_to_none=True)
    with autocast_ctx:
        slot_logits, gimmick_logits = model(states)
        loss = (F.cross_entropy(slot_logits, slots, label_smoothing=LABEL_SMOOTHING)
                + F.cross_entropy(gimmick_logits, gimmicks, label_smoothing=LABEL_SMOOTHING))
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
    optimizer.step()

    loss_f = loss.item()
    if math.isnan(loss_f) or loss_f > 100:
        print("FAIL")
        exit(1)

    torch.cuda.synchronize()
    t1 = time.time()
    dt = t1 - t0

    if step > 10:
        total_training_time += dt

    ema = 0.95
    smooth_loss = ema * smooth_loss + (1 - ema) * loss_f
    debiased = smooth_loss / (1 - ema ** (step + 1))

    slot_acc = (slot_logits.argmax(1) == slots).float().mean().item()
    remaining = max(0, TIME_BUDGET - total_training_time)
    pct_done = 100 * progress
    print(
        f"\rstep {step:05d} ({pct_done:.1f}%) | "
        f"loss: {debiased:.4f} | slot_acc: {slot_acc:.3f} | "
        f"lr: {lr:.2e} | dt: {dt*1000:.0f}ms | remaining: {remaining:.0f}s    ",
        end="", flush=True,
    )

    if total_training_time - last_checkpoint_time >= CHECKPOINT_INTERVAL:
        last_checkpoint_time = total_training_time
        print(f"\n[checkpoint] t={total_training_time:.0f}s | loss: {debiased:.4f} | slot_acc: {slot_acc:.3f}")

    if step == 0:
        gc.collect()
        gc.freeze()
        gc.disable()

    step += 1

    if step > 10 and total_training_time >= TIME_BUDGET:
        break

print()  # newline after \r log

# Final eval
val_loss = evaluate(model, val_loader, device)

t_end = time.time()
peak_vram_mb = torch.cuda.max_memory_allocated() / 1024 / 1024 if torch.cuda.is_available() else 0

print("---")
print(f"val_loss:         {val_loss:.6f}")
print(f"training_seconds: {total_training_time:.1f}")
print(f"total_seconds:    {t_end - t_start:.1f}")
print(f"peak_vram_mb:     {peak_vram_mb:.1f}")
print(f"num_steps:        {step}")
print(f"num_params_M:     {num_params / 1e6:.2f}")

ckpt_dir = Path("/app/checkpoints/bc")
ckpt_dir.mkdir(parents=True, exist_ok=True)
ckpt_path = ckpt_dir / f"bc_{int(t_end)}_valloss{val_loss:.4f}.pt"
torch.save({
    "model_state_dict": model.state_dict(),
    "val_loss": val_loss,
    "num_steps": step,
    "hyperparams": {
        "n_layers": N_LAYERS, "n_head": N_HEAD, "dim_ff": DIM_FF,
        "dropout": DROPOUT, "batch_size": BATCH_SIZE, "lr": LR,
        "d_model": D_MODEL, "seq_len": SEQ_LEN,
        "num_slots": NUM_SLOTS, "num_gimmicks": NUM_GIMMICKS,
    },
}, ckpt_path)
print(f"checkpoint:       {ckpt_path}")
