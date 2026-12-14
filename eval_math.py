"""Evaluate a trained run on TinyGSM, SVAMP, and GSM8K broken down by reasoning steps (0-2, 3-4, 5+)
along with active parameter counts and per-step-bucket expert utilization.

Usage:
    python eval_math.py --run runs/tinygsm_moe_95m --n_tinygsm 2000 --batch_size 128
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import subprocess
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import islice

import torch
from datasets import load_dataset

from config import resolve
from data import EOS
from generate import load_run
from train import pick_device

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
    try:
        p = subprocess.run([sys.executable, "-c", RUNNER], input=src, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return None
    for line in reversed(p.stdout.splitlines()):
        if line.startswith(MARK):
            return json.loads(line[len(MARK):])
    return None


def extract_number_from_text(text: str) -> float | None:
    m = re.search(r"####\s*([-+]?\d[\d,]*\.?\d*)", text)
    if m:
        return float(m.group(1).replace(",", ""))
    nums = re.findall(r"[-+]?\d[\d,]*\.?\d*", text)
    if nums:
        try:
            return float(nums[-1].replace(",", ""))
        except ValueError:
            return None
    return None


def predict_answer(generated_text: str) -> tuple[float | None, bool]:
    if "def " in generated_text or "return " in generated_text:
        val = run_code(generated_text)
        if val is not None:
            return val, True
    return extract_number_from_text(generated_text), False


def same(a, b) -> bool:
    return a is not None and b is not None and abs(a - b) <= 1e-4 * max(1.0, abs(b))


def count_steps(dataset_name: str, row: dict) -> int:
    if dataset_name == "tinygsm":
        try:
            tree = ast.parse(row["code"])
            fn = next((n for n in tree.body if isinstance(n, ast.FunctionDef)), None)
            if fn:
                stmts = [s for s in fn.body if not isinstance(s, ast.Return)]
                return max(1, len(stmts))
        except SyntaxError:
            pass
        lines = [l.strip() for l in row["code"].splitlines() if l.strip() and not l.strip().startswith(("#", "def ", "return "))]
        return max(1, len(lines))

    elif dataset_name == "gsm8k":
        body = row["answer"].split("####")[0].strip()
        calc_tags = re.findall(r"<<[^>]+>>", body)
        if calc_tags:
            return len(calc_tags)
        lines = [l for l in body.splitlines() if l.strip()]
        return max(1, len(lines))

    elif dataset_name == "svamp":
        eq = row.get("Equation", "")
        ops = re.findall(r"[\+\-\*/]", eq)
        return max(1, len(ops))

    return 1


def step_bucket(steps: int) -> str:
    if steps <= 2:
        return "0-2 steps"
    elif steps <= 4:
        return "3-4 steps"
    return "5+ steps"


def load_benchmark(name: str, n_tinygsm: int):
    items = []
    if name == "tinygsm":
        rows = list(islice(load_dataset("TinyGSM/TinyGSM", split="train", streaming=True), n_tinygsm))
        with ThreadPoolExecutor(4) as ex:
            golds = list(ex.map(lambda r: run_code(r["code"]), rows))
        for r, g in zip(rows, golds):
            if g is not None:
                items.append({
                    "question": r["question"],
                    "gold": g,
                    "steps": count_steps("tinygsm", r),
                })

    elif name == "gsm8k":
        ds = load_dataset("openai/gsm8k", "main", split="test")
        for r in ds:
            g = extract_number_from_text(r["answer"])
            if g is not None:
                items.append({
                    "question": r["question"],
                    "gold": g,
                    "steps": count_steps("gsm8k", r),
                })

    elif name == "svamp":
        ds = load_dataset("ChilleD/SVAMP", split="test")
        for r in ds:
            q = f"{r['Body'].strip()} {r['Question'].strip()}"
            items.append({
                "question": q,
                "gold": float(r["Answer"]),
                "steps": count_steps("svamp", r),
            })
    return items


def generate_batch_outputs(model, tok, prompts: dict[int, list[int]], batch_size: int, max_new_tokens: int, eos_id: int, device):
    buckets = defaultdict(list)
    for i, ids in prompts.items():
        buckets[len(ids)].append(i)
    batches = [idx[j : j + batch_size] for idx in buckets.values() for j in range(0, len(idx), batch_size)]

    gens: dict[int, str] = {}
    use_amp = device.type == "cuda"
    for idx in batches:
        ids = torch.tensor([prompts[i] for i in idx], device=device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            out = model.generate(ids, max_new_tokens, temperature=0, eos_id=eos_id)
        for i, row in zip(idx, out.tolist()):
            new = row[len(prompts[i]) :]
            if eos_id in new:
                new = new[: new.index(eos_id)]
            gens[i] = tok.decode(new)
    return gens


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--which", default="best", choices=["best", "last"])
    parser.add_argument("--n_tinygsm", type=int, default=2000)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    device = pick_device()
    run_dir = resolve(args.run)
    model, tok, state = load_run(run_dir, args.which, device)
    eos_id = tok.token_to_id(EOS)
    counts = model.param_counts()

    print("=" * 72)
    print(f"RUN: {args.run} | Checkpoint: {args.which} (step {state['step']}, best_val={state['best_val']:.4f})")
    print(f"PARAMETRELER -> Total: {counts['total']/1e6:.2f}M | Non-Emb: {counts['non_embedding']/1e6:.2f}M")
    print(f"AKTİF PARAM  -> Active Total: {counts['active_total']/1e6:.2f}M | Active Non-Emb: {counts['active_non_embedding']/1e6:.2f}M")
    print("=" * 72)

    all_reports = {
        "run": args.run,
        "checkpoint": args.which,
        "step": state["step"],
        "params": counts,
        "benchmarks": {},
    }

    for ds_name in ["tinygsm", "svamp", "gsm8k"]:
        t0 = time.time()
        items = load_benchmark(ds_name, args.n_tinygsm)

        by_bucket = defaultdict(list)
        for idx, it in enumerate(items):
            by_bucket[step_bucket(it["steps"])].append((idx, it))

        bucket_results = {}
        expert_by_bucket = {}
        total_correct, total_count, total_code_runs = 0, 0, 0

        for b_name in ["0-2 steps", "3-4 steps", "5+ steps"]:
            group = by_bucket[b_name]
            if not group:
                bucket_results[b_name] = {"correct": 0, "total": 0, "accuracy": 0.0, "code_exec_rate": 0.0}
                continue

            model.set_expert_tracking(True, reset=True)
            prompts = {idx: tok.encode(f"Question: {it['question']}\nAnswer:\n").ids for idx, it in group}
            gens = generate_batch_outputs(model, tok, prompts, args.batch_size, args.max_new_tokens, eos_id, device)
            expert_by_bucket[b_name] = model.get_expert_report()
            model.set_expert_tracking(False)

            with ThreadPoolExecutor(args.workers) as ex:
                parsed = dict(zip(gens.keys(), ex.map(predict_answer, gens.values())))

            c = sum(same(parsed[idx][0], it["gold"]) for idx, it in group)
            runs = sum(1 for idx, _ in group if parsed[idx][1])
            n = len(group)
            total_correct += c
            total_count += n
            total_code_runs += runs

            bucket_results[b_name] = {
                "correct": c,
                "total": n,
                "accuracy": round(c / n * 100, 2),
                "code_exec_rate": round(runs / n * 100, 2),
            }

        overall_acc = round(total_correct / max(1, total_count) * 100, 2)
        all_reports["benchmarks"][ds_name] = {
            "overall_accuracy": overall_acc,
            "overall_correct": total_correct,
            "overall_total": total_count,
            "by_steps": bucket_results,
            "expert_usage_by_steps": expert_by_bucket,
            "elapsed_sec": round(time.time() - t0, 1),
        }

        print(f"\n>>> {ds_name.upper()} GENEL DOĞRULUK: {overall_acc:.2f}% ({total_correct}/{total_count}) [{time.time() - t0:.1f}s] <<<")
        for b_name in ["0-2 steps", "3-4 steps", "5+ steps"]:
            st = bucket_results[b_name]
            print(
                f"  {b_name:10s} | Doğruluk: {st['accuracy']:6.2f}% ({st['correct']:4d}/{st['total']:4d}) "
                f"| Çalışan Kod: {st['code_exec_rate']:5.1f}%"
            )
            if b_name in expert_by_bucket and expert_by_bucket[b_name]:
                # Tüm katmanların ortalamasını tek satırda özetle
                n_exp = model.cfg.n_experts
                avg_sel = [0.0] * n_exp
                layers = expert_by_bucket[b_name]
                for l_stats in layers.values():
                    for e_i, val in enumerate(l_stats["selection_pct"]):
                        avg_sel[e_i] += val / len(layers)
                summary_str = " ".join(f"E{i}:{v:4.1f}%" for i, v in enumerate(avg_sel))
                print(f"             | Ort. Expert Yoğunluğu: {summary_str}")

    out_path = run_dir / "eval_math_breakdown.json"
    with open(out_path, "w") as f:
        json.dump(all_reports, f, indent=2)
    print(f"\nTüm detaylı katman bazlı sonuçlar kaydedildi -> {out_path}")


if __name__ == "__main__":
    main()