"""Pretraining loop.

    python train.py --config configs/tiny_15m.yaml
    python train.py --config configs/tiny_15m.yaml train.lr=3e-4 run_name=tiny_lr3e-4

Outputs in <out_dir> (default runs/<run_name>):
    config.yaml      the exact configuration of this run
    tokenizer.json   copy of the tokenizer, so the run directory is self-contained
    log.csv          training and validation metrics (also sent to wandb)
    samples.txt      text generated at every evaluation
    ckpt_last.pt     full state for resuming (model, optimizer, counters, RNG)
    ckpt_best.pt     weights with the lowest validation loss so far
    summary.json     final numbers for result tables
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import math
import os
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from config import Config, load_config, resolve
from data import TokenData, load_tokenizer
from model import LanguageModel

LOG_FIELDS = ["step", "tokens_seen", "train_seconds", "lr", "train_loss", "val_loss", "tokens_per_sec", "peak_mem_gb"]


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def pick_amp_dtype(device: torch.device, mode: str) -> torch.dtype | None:
    """Mixed-precision dtype. T4/P100 have no native bf16, so 'auto' gives fp16 there."""
    if device.type != "cuda" or mode in ("none", "off", "false"):
        return None
    if mode == "auto":
        mode = "bf16" if torch.cuda.get_device_capability()[0] >= 8 else "fp16"
    if mode not in ("bf16", "fp16"):
        raise ValueError(f"train.amp must be auto, bf16, fp16 or none, got {mode!r}")
    return torch.bfloat16 if mode == "bf16" else torch.float16


def lr_at(step: int, cfg) -> float:
    """Linear warmup, then cosine decay from lr to min_lr."""
    if step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / cfg.warmup_steps
    progress = (step - cfg.warmup_steps) / max(1, cfg.max_steps - cfg.warmup_steps)
    return cfg.min_lr + 0.5 * (cfg.lr - cfg.min_lr) * (1 + math.cos(math.pi * min(1.0, progress)))


def build_optimizer(model: torch.nn.Module, cfg, device: torch.device) -> torch.optim.Optimizer:
    # Weight decay on matrices (linear layers, embeddings), none on gains/biases.
    decay = [p for p in model.parameters() if p.requires_grad and p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.requires_grad and p.dim() < 2]
    groups = [
        {"params": decay, "weight_decay": cfg.weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=cfg.lr, betas=(cfg.beta1, cfg.beta2), fused=device.type == "cuda")


@torch.no_grad()
def evaluate(model, data: TokenData, cfg, autocast) -> tuple[float, dict]:
    """Mean per-token loss and expert utilization over fixed validation windows."""
    raw = model._orig_mod if hasattr(model, "_orig_mod") else model
    raw.eval()
    raw.set_expert_tracking(True, reset=True)
    total, count = 0.0, 0
    for x, y in data.val_batches(cfg.batch_size, cfg.eval_batches):
        with autocast():
            _, loss = model(x, y)
        total += loss.item() * x.numel()
        count += x.numel()
    expert_report = raw.get_expert_report()
    raw.set_expert_tracking(False)
    raw.train()
    return total / count, expert_report


def save_atomic(obj: dict, path: Path) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def init_wandb(cfg: Config, out_dir: Path, run_id: str | None):
    mode = cfg.wandb.mode
    if mode == "disabled":
        return None
    try:
        import wandb
    except ImportError:
        print("wandb is not installed -> logging to CSV only")
        return None
    netrc = Path.home() / ".netrc"
    logged_in = bool(os.environ.get("WANDB_API_KEY")) or (netrc.exists() and "api.wandb.ai" in netrc.read_text())
    if mode == "online" and not logged_in:
        print("WANDB_API_KEY is not set -> logging to CSV only")
        return None
    return wandb.init(
        project=cfg.wandb.project,
        entity=cfg.wandb.entity,
        name=cfg.run_name,
        id=run_id,
        resume="allow",
        mode=mode,
        dir=str(out_dir),
        config=cfg.to_dict(),
    )


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #


def main(cfg: Config) -> dict:
    tc = cfg.train
    out_dir = resolve(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = resolve(cfg.data.dir)

    torch.manual_seed(tc.seed)
    np.random.seed(tc.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    device = pick_device()
    amp_dtype = pick_amp_dtype(device, tc.amp)

    def autocast():
        return torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None)

    # ---- data ----
    data = TokenData(data_dir, cfg.model.max_seq_len, device, seed=tc.seed)
    if data.meta["vocab_size"] != cfg.model.vocab_size:
        print(f"model.vocab_size {cfg.model.vocab_size} -> {data.meta['vocab_size']} (taken from the tokenizer)")
        cfg.model.vocab_size = data.meta["vocab_size"]
    tokenizer = load_tokenizer(data_dir)
    eos_id = data.meta["eos_id"]

    # ---- model ----
    raw_model = LanguageModel(cfg.model).to(device)
    counts = raw_model.param_counts()
    optimizer = build_optimizer(raw_model, tc, device)
    scaler = torch.amp.GradScaler(device.type, enabled=amp_dtype == torch.float16)

    # ---- resume ----
    state = {"step": 0, "tokens_seen": 0, "train_seconds": 0.0, "best_val": float("inf"), "last_val": None, "wandb_id": None}
    ckpt_last = out_dir / "ckpt_last.pt"
    resume_path = None
    if tc.resume == "auto":
        resume_path = ckpt_last if ckpt_last.exists() else None
    elif tc.resume != "never":
        resume_path = Path(tc.resume)
    if resume_path is not None:
        ckpt = torch.load(resume_path, map_location=device, weights_only=True)
        raw_model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scaler.load_state_dict(ckpt["scaler"])
        torch.set_rng_state(ckpt["torch_rng"].cpu())
        data.set_rng_state(ckpt["data_rng"])
        state = ckpt["state"]
        print(f"resumed from {resume_path} at step {state['step']}")
    elif (out_dir / "log.csv").exists():
        (out_dir / "log.csv").unlink()  # fresh run in an old directory

    model = torch.compile(raw_model) if tc.compile else raw_model
    model.train()

    print(
        f"parameters : {counts['non_embedding'] / 1e6:.2f}M non-embedding, "
        f"{counts['embedding'] / 1e6:.2f}M embedding | "
        f"ACTIVE: {counts['active_non_embedding'] / 1e6:.2f}M non-emb ({counts['active_total'] / 1e6:.2f}M total)"
    )

    # ---- bookkeeping ----
    with open(out_dir / "config.yaml", "w") as f:
        yaml.safe_dump(cfg.to_dict(), f, sort_keys=False)
    shutil.copy(data_dir / "tokenizer.json", out_dir / "tokenizer.json")

    run = init_wandb(cfg, out_dir, state["wandb_id"])
    if run is not None:
        state["wandb_id"] = run.id
        run.summary.update({f"params/{k}": v for k, v in counts.items()})

    tokens_per_step = tc.batch_size * tc.grad_accum * cfg.model.max_seq_len
    print(f"run        : {cfg.run_name} -> {out_dir}")
    print(f"device     : {device} | amp: {amp_dtype} | compile: {tc.compile}")
    print(f"parameters : {counts['non_embedding'] / 1e6:.2f}M non-embedding, {counts['embedding'] / 1e6:.2f}M embedding")
    if counts["non_embedding"] >= 100e6:
        print("WARNING    : non-embedding parameters exceed the 100M course limit")
    print(f"data       : {data.meta['train_tokens']:,} train tokens, {data.meta['val_tokens']:,} val tokens")
    print(
        f"schedule   : {tc.max_steps} steps x {tokens_per_step:,} tokens "
        f"= {tc.max_steps * tokens_per_step / data.meta['train_tokens']:.2f} epochs"
    )

    log_file = open(out_dir / "log.csv", "a", newline="")
    log_writer = csv.DictWriter(log_file, fieldnames=LOG_FIELDS)
    if log_file.tell() == 0:
        log_writer.writeheader()

    def log(row: dict) -> None:
        log_writer.writerow({k: row.get(k, "") for k in LOG_FIELDS})
        log_file.flush()
        if run is not None:
            run.log({k: v for k, v in row.items() if k != "step"}, step=row["step"])

    def peak_mem_gb() -> float:
        return torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else 0.0

    def checkpoint_and_eval() -> float:
        val_loss, expert_report = evaluate(model, data, tc, autocast)
        row = {
            "step": state["step"],
            "tokens_seen": state["tokens_seen"],
            "train_seconds": round(state["train_seconds"], 1),
            "val_loss": val_loss,
            "peak_mem_gb": round(peak_mem_gb(), 3),
        }
        log(row)
        print(f"step {state['step']:>6} | val loss {val_loss:.4f} | val ppl {math.exp(val_loss):.2f}")
        if expert_report:
            for layer_name, stats in expert_report.items():
                sel = " ".join(f"E{i}:{p:4.1f}%" for i, p in enumerate(stats["selection_pct"]))
                print(f"   {layer_name}: {sel}")

        # Sample text so progress can also be judged by eye.
        prompt_ids = torch.tensor([tokenizer.encode(tc.sample_prompt).ids], device=device)
        with autocast():
            out = raw_model.generate(prompt_ids, tc.sample_tokens, temperature=0.8, top_k=50, eos_id=eos_id)
        text = tokenizer.decode(out[0].tolist())
        with open(out_dir / "samples.txt", "a") as f:
            f.write(f"=== step {state['step']} | val loss {val_loss:.4f} ===\n{text}\n\n")
        print(f"sample: {text[:300]!r}")
        if run is not None:
            import wandb

            run.log({"sample": wandb.Html(f"<pre>{html.escape(text)}</pre>")}, step=state["step"])

        state["last_val"] = val_loss
        if val_loss < state["best_val"]:
            state["best_val"] = val_loss
            save_atomic({"model": raw_model.state_dict(), "config": cfg.to_dict(), "state": dict(state)}, out_dir / "ckpt_best.pt")
        save_atomic(
            {
                "model": raw_model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict(),
                "torch_rng": torch.get_rng_state(),
                "data_rng": data.rng_state(),
                "config": cfg.to_dict(),
                "state": dict(state),
            },
            ckpt_last,
        )
        return val_loss

    # ---- training loop ----
    session_start = time.time()
    interval_start = time.perf_counter()
    interval_tokens = 0
    stopped_early = False
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    while state["step"] < tc.max_steps:
        lr = lr_at(state["step"], tc)
        for group in optimizer.param_groups:
            group["lr"] = lr

        for _ in range(tc.grad_accum):
            x, y = data.train_batch(tc.batch_size)
            with autocast():
                _, loss = model(x, y)
                aux = raw_model.aux_loss()
                total = loss if aux is None else loss + tc.aux_loss_weight * aux
            scaler.scale(total / tc.grad_accum).backward()
        if tc.grad_clip > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), tc.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)

        state["step"] += 1
        state["tokens_seen"] += tokens_per_step
        interval_tokens += tokens_per_step
        step = state["step"]

        at_eval = step % tc.eval_interval == 0 or step == tc.max_steps
        out_of_time = tc.max_hours is not None and (time.time() - session_start) > tc.max_hours * 3600

        if step % tc.log_interval == 0 or at_eval or out_of_time:
            train_loss = loss.item()  # also waits for the GPU, so the timing below is honest
            dt = time.perf_counter() - interval_start
            state["train_seconds"] += dt
            tok_per_sec = interval_tokens / dt
            log(
                {
                    "step": step,
                    "tokens_seen": state["tokens_seen"],
                    "train_seconds": round(state["train_seconds"], 1),
                    "lr": lr,
                    "train_loss": train_loss,
                    "tokens_per_sec": round(tok_per_sec),
                    "peak_mem_gb": round(peak_mem_gb(), 3),
                }
            )
            print(f"step {step:>6} | train loss {train_loss:.4f} | lr {lr:.2e} | {tok_per_sec / 1e3:.1f}k tok/s")
            if not math.isfinite(train_loss):
                raise RuntimeError("loss is NaN/inf - lower the learning rate or check the data")
            if at_eval or out_of_time:
                checkpoint_and_eval()  # not counted in train_seconds
            interval_start = time.perf_counter()
            interval_tokens = 0

        if out_of_time:
            print(f"max_hours={tc.max_hours} reached at step {step}; run the same command again to continue")
            stopped_early = True
            break

    summary = {
        "run_name": cfg.run_name,
        "finished": not stopped_early,
        "step": state["step"],
        "tokens_seen": state["tokens_seen"],
        "train_seconds": round(state["train_seconds"], 1),
        "avg_tokens_per_sec": round(state["tokens_seen"] / max(state["train_seconds"], 1e-9)),
        "final_val_loss": state["last_val"],
        "best_val_loss": state["best_val"],
        "peak_mem_gb": round(peak_mem_gb(), 3),
        "params": counts,
    }
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    log_file.close()
    if run is not None:
        run.summary.update({k: v for k, v in summary.items() if k != "params"})
        run.finish()
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pretrain the language model.")
    parser.add_argument("--config", required=True)
    parser.add_argument("overrides", nargs="*", help="e.g. train.lr=3e-4 run_name=my_run")
    args = parser.parse_args()
    main(load_config(args.config, args.overrides))
