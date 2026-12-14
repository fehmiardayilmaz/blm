"""Data preparation and loading.

Preparation (run once per dataset/tokenizer combination):

    python data.py --config configs/tiny_15m.yaml

writes into <data.dir>:
    tokenizer.json   the tokenizer (our own BPE or GPT-2)
    train.bin        all training tokens as one flat uint16 array
    val.bin          all validation tokens
    meta.json        vocabulary size, special-token ids, token counts

Every document is followed by the <|endoftext|> token. Training reads random
windows from train.bin; validation always reads the same windows from val.bin
so validation loss is comparable between runs.
"""

from __future__ import annotations

import argparse
import json
import time
from itertools import islice
from pathlib import Path

import numpy as np
import torch

from config import DataConfig, load_config, resolve

EOS = "<|endoftext|>"
# Reserved now so that fine-tuning (chat format etc.) does not have to resize
# the embedding matrix later. Unused tokens cost a few rows of the embedding.
SPECIAL_TOKENS = [
    EOS,
    "<|pad|>",
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
    "<|reserved_0|>",
    "<|reserved_1|>",
    "<|reserved_2|>",
    "<|reserved_3|>",
    "<|reserved_4|>",
]


# --------------------------------------------------------------------------- #
# Reading raw text
# --------------------------------------------------------------------------- #


def _load_split(cfg: DataConfig, split: str):
    from datasets import load_dataset

    return load_dataset(
        cfg.dataset,
        cfg.dataset_config,
        data_files=cfg.data_files,
        split=split,
        streaming=cfg.streaming,
    )

def _gsm8k_to_python_doc(row: dict) -> str:
    """GSM8K doğal dil çözümündeki <<hesap=sonuc>> adımlarını Python fonksiyonuna çevirir."""
    import re
    q = row["question"].strip()
    ans_body, _, final_part = row["answer"].partition("####")
    final_num = final_part.strip().replace(",", "")
    calcs = re.findall(r"<<([^=]+)=([^>]+)>>", ans_body)
    lines = ["def simple_math_problem():"]
    for idx, (expr, _) in enumerate(calcs, start=1):
        clean_expr = expr.replace(",", "").strip()
        lines.append(f"    step_{idx} = {clean_expr}")
    lines.append(f"    result = {final_num}")
    lines.append("    return result")
    return f"Question: {q}\nAnswer:\n" + "\n".join(lines)


def iter_texts(cfg: DataConfig, which: str):
    """Yield raw document strings for which = "train" or "val"."""
    if cfg.val_split is not None:
        if which == "val":
            docs = iter(_load_split(cfg, cfg.val_split))
            limit = cfg.val_docs
        else:
            docs = iter(_load_split(cfg, cfg.train_split))
            limit = cfg.max_train_docs
    else:
        if not cfg.val_docs:
            raise ValueError("data.val_docs must be set when data.val_split is null")
        docs = iter(_load_split(cfg, cfg.train_split))
        if which == "val":
            limit = cfg.val_docs
        else:
            docs = islice(docs, cfg.val_docs, None)
            limit = cfg.max_train_docs

    gsm8k_iter = None
    if which == "train" and getattr(cfg, "mix_gsm8k", False):
        from datasets import load_dataset
        gsm_ds = list(load_dataset("openai/gsm8k", "main", split="train"))
        def _cycle_gsm():
            while True:
                for r in gsm_ds:
                    yield _gsm8k_to_python_doc(r)
        gsm8k_iter = _cycle_gsm()

    for step_i, row in enumerate(islice(docs, limit)):
        text = cfg.text_template.format(**row) if cfg.text_template else row[cfg.text_field]
        if text and text.strip():
            yield text
        # Her 6 TinyGSM dökümanında 1 GSM8K PoT örneği karıştır (~%14 oran)
        if gsm8k_iter is not None and (step_i + 1) % 6 == 0:
            yield next(gsm8k_iter)


# --------------------------------------------------------------------------- #
# Tokenizer
# --------------------------------------------------------------------------- #


def train_bpe(texts, vocab_size: int, split_digits: bool = False):
    """Train a byte-level BPE tokenizer (same family as GPT-2's) from scratch."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    tok = Tokenizer(models.BPE())
    byte_level = pre_tokenizers.ByteLevel(add_prefix_space=False)
    if split_digits:
        tok.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Digits(individual_digits=True), byte_level])
    else:
        tok.pre_tokenizer = byte_level
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train_from_iterator(texts, trainer=trainer)
    return tok


def load_tokenizer(data_dir: str | Path):
    from tokenizers import Tokenizer

    return Tokenizer.from_file(str(Path(data_dir) / "tokenizer.json"))


# --------------------------------------------------------------------------- #
# Tokenising to disk
# --------------------------------------------------------------------------- #


def _batched(iterable, n: int):
    it = iter(iterable)
    while chunk := list(islice(it, n)):
        yield chunk


def write_tokens(texts, tok, eos_id: int, path: Path) -> tuple[int, int]:
    """Encode documents and append them to a flat uint16 file. Returns (docs, tokens)."""
    n_docs = n_tokens = 0
    with open(path, "wb") as f:
        for chunk in _batched(texts, 2000):
            ids: list[int] = []
            for enc in tok.encode_batch(chunk):
                ids.extend(enc.ids)
                ids.append(eos_id)
            np.asarray(ids, dtype=np.uint16).tofile(f)
            n_docs += len(chunk)
            n_tokens += len(ids)
    return n_docs, n_tokens


def prepare(cfg: DataConfig) -> dict:
    out = resolve(cfg.dir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    if cfg.tokenizer == "bpe":
        print(f"training BPE tokenizer (vocab {cfg.vocab_size}) on up to {cfg.tokenizer_train_docs} docs ...")
        tok = train_bpe(islice(iter_texts(cfg, "train"), cfg.tokenizer_train_docs), cfg.vocab_size, cfg.split_digits)
    elif cfg.tokenizer == "gpt2":
        from tokenizers import Tokenizer

        tok = Tokenizer.from_pretrained("gpt2")
    else:
        raise ValueError(f"unknown tokenizer {cfg.tokenizer!r} (use 'bpe' or 'gpt2')")
    tok.save(str(out / "tokenizer.json"))

    vocab_size = tok.get_vocab_size()
    if vocab_size > 65_536:
        raise ValueError("vocabulary does not fit in uint16")
    eos_id = tok.token_to_id(EOS)

    meta = {
        "dataset": cfg.dataset,
        "dataset_config": cfg.dataset_config,
        "tokenizer": cfg.tokenizer,
        "vocab_size": vocab_size,
        "eos_id": eos_id,
        "special_tokens": {t: tok.token_to_id(t) for t in SPECIAL_TOKENS if tok.token_to_id(t) is not None},
    }
    for which in ("val", "train"):
        print(f"tokenising {which} ...")
        docs, tokens = write_tokens(iter_texts(cfg, which), tok, eos_id, out / f"{which}.bin")
        meta[f"{which}_docs"], meta[f"{which}_tokens"] = docs, tokens
        print(f"  {which}: {docs:,} docs, {tokens:,} tokens")

    with open(out / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"done in {time.time() - t0:.0f}s -> {out}")
    return meta


# --------------------------------------------------------------------------- #
# Loading batches
# --------------------------------------------------------------------------- #


class TokenData:
    """Random training windows and fixed validation windows over the .bin files."""

    def __init__(self, data_dir: str | Path, seq_len: int, device: torch.device, seed: int) -> None:
        data_dir = Path(data_dir)
        if not (data_dir / "meta.json").exists():
            raise FileNotFoundError(f"{data_dir} is not prepared. Run:  python data.py --config <your config>")
        with open(data_dir / "meta.json") as f:
            self.meta = json.load(f)
        self.train = np.memmap(data_dir / "train.bin", dtype=np.uint16, mode="r")
        self.val = np.memmap(data_dir / "val.bin", dtype=np.uint16, mode="r")
        self.seq_len = seq_len
        self.device = device
        self.rng = np.random.default_rng(seed)
        for name, arr in (("train", self.train), ("val", self.val)):
            if len(arr) < seq_len + 2:
                raise ValueError(f"{name}.bin has only {len(arr)} tokens; need more than seq_len={seq_len}")

    def _batch(self, arr: np.ndarray, starts: np.ndarray):
        T = self.seq_len
        x = np.stack([arr[s : s + T] for s in starts]).astype(np.int64)
        y = np.stack([arr[s + 1 : s + 1 + T] for s in starts]).astype(np.int64)
        x, y = torch.from_numpy(x), torch.from_numpy(y)
        if self.device.type == "cuda":
            return x.pin_memory().to(self.device, non_blocking=True), y.pin_memory().to(self.device, non_blocking=True)
        return x.to(self.device), y.to(self.device)

    def train_batch(self, batch_size: int):
        starts = self.rng.integers(0, len(self.train) - self.seq_len - 1, size=batch_size)
        return self._batch(self.train, starts)

    def val_batches(self, batch_size: int, n_batches: int):
        """The same evenly spaced windows on every call (and in every run)."""
        last_start = len(self.val) - self.seq_len - 1
        n_windows = min(batch_size * n_batches, max(1, last_start // self.seq_len + 1))
        starts = np.linspace(0, last_start, n_windows).astype(np.int64)
        for i in range(0, n_windows, batch_size):
            yield self._batch(self.val, starts[i : i + batch_size])

    # RNG state is checkpointed so that a resumed run sees the same batches
    # an uninterrupted run would have seen.
    def rng_state(self) -> dict:
        return self.rng.bit_generator.state

    def set_rng_state(self, state: dict) -> None:
        self.rng.bit_generator.state = state


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the tokenizer and tokenise the dataset.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--force", action="store_true", help="redo the work even if the data directory is complete")
    parser.add_argument("overrides", nargs="*", help="e.g. data.max_train_docs=10000")
    args = parser.parse_args()
    data_cfg = load_config(args.config, args.overrides).data
    if (resolve(data_cfg.dir) / "meta.json").exists() and not args.force:
        print(f"{resolve(data_cfg.dir)} is already prepared (use --force to redo)")
    else:
        prepare(data_cfg)
