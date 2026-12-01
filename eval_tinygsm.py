"""Evaluate a trained run on held-out TinyGSM problems.

    python eval_tinygsm.py --run runs/tinygsm_moe_2h --n 2000

The model gets "Question: <question>\\nAnswer:\\n" and writes a Python function. We run
the generated code and the reference code from the dataset and compare the returned numbers.
Items come from the first rows of the dataset's train split. These are exactly the
`data.val_docs` rows that train.py never trains on (data.py skips them), so keep --n <= val_docs.

Greedy decoding. Prompts are grouped by token length because model.generate has no padding.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path

MARK = "@@RESULT@@"
RUNNER = r"""
import json, sys
src = sys.stdin.read()
code = compile(src, "<gen>", "exec")
ns = {}
exec(code, ns)
fns = [v for v in ns.values() if callable(v) and getattr(getattr(v, "__code__", None), "co_filename", "") == "<gen>"]
fn = ns.get("simple_math_problem") or (fns[0] if fns else None)
res = fn()
try:
    res = float(res)
except Exception:
    res = None
print("@@RESULT@@" + json.dumps(res))
"""


def run_code(src: str, timeout: float = 5.0):
    """Run source in a fresh interpreter. Returns the float the function returned, or None."""
    try:
        p = subprocess.run([sys.executable, "-c", RUNNER], input=src, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return None
    for line in reversed(p.stdout.splitlines()):
        if line.startswith(MARK):
            return json.loads(line[len(MARK):])
    return None


def same(a, b) -> bool:
    return a is not None and b is not None and abs(a - b) <= 1e-4 * max(1.0, abs(b))


def main() -> None:
    import torch

    from config import resolve
    from data import EOS
    from generate import load_run
    from train import pick_device

    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--which", default="best", choices=["best", "last"])
    parser.add_argument("--dataset", default="TinyGSM/TinyGSM")
    parser.add_argument("--n", type=int, default=2000)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    from datasets import load_dataset

    rows = list(islice(load_dataset(args.dataset, split="train", streaming=True), args.n))
    print(f"{len(rows)} problems")

    device = pick_device()
    run_dir = resolve(args.run)
    model, tok, state = load_run(run_dir, args.which, device)
    eos_id = tok.token_to_id(EOS)
    print(f"checkpoint step {state['step']}, best val loss {state['best_val']:.4f}")

    # Gold answers from the reference code.
    with ThreadPoolExecutor(args.workers) as ex:
        gold = list(ex.map(lambda r: run_code(r["code"]), rows))
    usable = [i for i, g in enumerate(gold) if g is not None]
    print(f"reference code runs for {len(usable)}/{len(rows)} problems; evaluating those")

    # Group by prompt length so a batch needs no padding.
    prompts = {i: tok.encode(f"Question: {rows[i]['question']}\nAnswer:\n").ids for i in usable}
    buckets = defaultdict(list)
    for i in usable:
        buckets[len(prompts[i])].append(i)
    batches = [idx[j : j + args.batch_size] for idx in buckets.values() for j in range(0, len(idx), args.batch_size)]

    gens: dict[int, str] = {}
    t0 = time.time()
    use_amp = device.type == "cuda"
    for b, idx in enumerate(batches):
        ids = torch.tensor([prompts[i] for i in idx], device=device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            out = model.generate(ids, args.max_new_tokens, temperature=0, eos_id=eos_id)
        for i, row in zip(idx, out.tolist()):
            new = row[len(prompts[i]) :]
            if eos_id in new:
                new = new[: new.index(eos_id)]
            gens[i] = tok.decode(new)
        if b % 10 == 0:
            print(f"batch {b + 1}/{len(batches)} | {time.time() - t0:.0f}s")

    with ThreadPoolExecutor(args.workers) as ex:
        pred = dict(zip(gens, ex.map(run_code, gens.values())))

    runs = sum(p is not None for p in pred.values())
    correct = sum(same(pred[i], gold[i]) for i in usable)
    result = {
        "run": args.run,
        "problems": len(rows),
        "evaluated": len(usable),
        "code_runs": runs,
        "correct": correct,
        "accuracy": correct / max(1, len(usable)),
        "code_runs_rate": runs / max(1, len(usable)),
    }
    print(json.dumps(result, indent=2))
    with open(run_dir / "eval_tinygsm.json", "w") as f:
        json.dump(result, f, indent=2)
    with open(run_dir / "eval_tinygsm_samples.jsonl", "w") as f:
        for i in usable:
            f.write(json.dumps({"question": rows[i]["question"], "gold": gold[i], "pred": pred[i], "generated": gens[i]}) + "\n")


if __name__ == "__main__":
    main()
