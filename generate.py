"""Generate text from a trained checkpoint.

    python generate.py --run runs/tiny_15m --prompt "Once upon a time" --n 3
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from config import config_from_dict, resolve
from data import EOS, load_tokenizer
from model import LanguageModel
from train import pick_device


def load_run(run_dir: Path, which: str, device: torch.device):
    ckpt = torch.load(run_dir / f"ckpt_{which}.pt", map_location=device, weights_only=True)
    cfg = config_from_dict(ckpt["config"])
    model = LanguageModel(cfg.model).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, load_tokenizer(run_dir), ckpt["state"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True, help="run directory, e.g. runs/tiny_15m")
    parser.add_argument("--which", default="best", choices=["best", "last"])
    parser.add_argument("--prompt", default="Once upon a time")
    parser.add_argument("--n", type=int, default=1)
    parser.add_argument("--max_new_tokens", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top_k", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = pick_device()
    model, tokenizer, state = load_run(resolve(args.run), args.which, device)
    print(f"checkpoint from step {state['step']}, best val loss {state['best_val']:.4f}\n")

    eos_id = tokenizer.token_to_id(EOS)
    ids = torch.tensor([tokenizer.encode(args.prompt).ids] * args.n, device=device)
    out = model.generate(ids, args.max_new_tokens, args.temperature, args.top_k, eos_id=eos_id)
    for i, row in enumerate(out.tolist()):
        if eos_id in row:
            row = row[: row.index(eos_id)]
        print(f"--- sample {i + 1} ---\n{tokenizer.decode(row)}\n")
