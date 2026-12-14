"""Experiment configuration: YAML file -> dataclasses, with command-line overrides.

Usage:
    cfg = load_config("configs/tiny_15m.yaml", ["train.lr=3e-4", "model.n_layers=6"])
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path

import yaml

from model import ModelConfig


@dataclass
class DataConfig:
    # Anything `datasets.load_dataset` accepts, e.g. "roneneldan/TinyStories",
    # "HuggingFaceFW/fineweb-edu", or "text" together with `data_files`.
    dataset: str = "roneneldan/TinyStories"
    dataset_config: str | None = None
    data_files: dict | None = None
    text_field: str = "text"
    # If set, each document is built as text_template.format(**row), e.g.
    # "Question: {question}\nAnswer:\n{code}". Overrides text_field.
    text_template: str | None = None
    train_split: str = "train"
    # None -> the first `val_docs` documents of the train split become validation.
    val_split: str | None = "validation"
    streaming: bool = False
    max_train_docs: int | None = None
    val_docs: int | None = None
    # "bpe" -> train our own byte-level BPE; "gpt2" -> pretrained GPT-2 vocabulary.
    tokenizer: str = "bpe"
    vocab_size: int = 8192
    # True -> every digit is its own token (helps arithmetic); bpe tokenizer only.
    split_digits: bool = False
    tokenizer_train_docs: int = 200_000
    # Where the tokenizer and token files are written (relative to LM_WORKDIR).
    dir: str = "data/tinystories_bpe8k"
    # True -> openai/gsm8k train setini Python çözüm formatına çevirip eğitim verisine karıştırır
    mix_gsm8k: bool = False


@dataclass
class TrainConfig:
    seed: int = 1337
    batch_size: int = 128
    grad_accum: int = 1
    max_steps: int = 15_000
    lr: float = 6e-4
    min_lr: float = 6e-5
    warmup_steps: int = 500
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    aux_loss_weight: float = 0.01
    # "auto" -> bf16 on GPUs with native support, fp16 otherwise, off on CPU.
    amp: str = "auto"
    compile: bool = False
    log_interval: int = 50
    eval_interval: int = 500
    eval_batches: int = 50
    # Stop cleanly (with a checkpoint) before the platform kills the session.
    max_hours: float | None = None
    # "auto" -> continue from <out_dir>/ckpt_last.pt if it exists; "never"; or a path.
    resume: str = "auto"
    sample_prompt: str = "Once upon a time"
    sample_tokens: int = 120


@dataclass
class WandbConfig:
    mode: str = "online"  # online | offline | disabled
    project: str = "lm-from-scratch"
    entity: str | None = None


@dataclass
class Config:
    run_name: str = "run"
    out_dir: str | None = None  # default: runs/<run_name> (relative to LM_WORKDIR)
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    wandb: WandbConfig = field(default_factory=WandbConfig)

    def to_dict(self) -> dict:
        return asdict(self)


def workdir() -> Path:
    """Root for data and run outputs. On Kaggle set LM_WORKDIR=/kaggle/working."""
    return Path(os.environ.get("LM_WORKDIR", "."))


def resolve(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else workdir() / p


def _build(cls, values: dict, where: str):
    known = {f.name: f for f in fields(cls)}
    unknown = set(values) - set(known)
    if unknown:
        raise ValueError(f"unknown config key(s) in {where}: {sorted(unknown)}")
    kwargs = {}
    for name, value in values.items():
        default = known[name].default_factory() if callable(known[name].default_factory) else None
        if is_dataclass(default) and isinstance(value, dict):
            kwargs[name] = _build(type(default), value, f"{where}.{name}")
        else:
            kwargs[name] = value
    return cls(**kwargs)


def _apply_override(raw: dict, override: str) -> None:
    if "=" not in override:
        raise ValueError(f"override must look like section.key=value, got {override!r}")
    key, value = override.split("=", 1)
    node = raw
    parts = key.split(".")
    for part in parts[:-1]:
        node = node.setdefault(part, {})
    node[parts[-1]] = yaml.safe_load(value)


def load_config(path: str | None, overrides: list[str] | None = None) -> Config:
    raw: dict = {}
    if path:
        with open(path) as f:
            raw = yaml.safe_load(f) or {}
    for override in overrides or []:
        _apply_override(raw, override)
    cfg = _build(Config, raw, "config")
    if cfg.out_dir is None:
        cfg.out_dir = f"runs/{cfg.run_name}"
    return cfg


def config_from_dict(d: dict) -> Config:
    return _build(Config, d, "config")
