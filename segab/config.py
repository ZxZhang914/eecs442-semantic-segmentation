"""YAML config loading with `_base_` inheritance and command-line overrides.

Usage:
    cfg = load_config("configs/combined.yaml", overrides=["train.batch_size=4"])
    cfg.train.batch_size  -> 4
"""
from __future__ import annotations

import copy
from pathlib import Path

import yaml


class Config(dict):
    """dict with attribute access (recursively)."""

    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError as e:
            raise AttributeError(k) from e

    def __setattr__(self, k, v):
        self[k] = v

    @staticmethod
    def wrap(obj):
        if isinstance(obj, dict):
            return Config({k: Config.wrap(v) for k, v in obj.items()})
        if isinstance(obj, list):
            return [Config.wrap(v) for v in obj]
        return obj

    def to_dict(self):
        def unwrap(o):
            if isinstance(o, dict):
                return {k: unwrap(v) for k, v in o.items()}
            if isinstance(o, list):
                return [unwrap(v) for v in o]
            return o
        return unwrap(self)


def _deep_merge(base: dict, new: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in new.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _load_yaml(path: Path) -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    base = cfg.pop("_base_", None)
    if base is not None:
        cfg = _deep_merge(_load_yaml((path.parent / base).resolve()), cfg)
    return cfg


def _apply_override(cfg: dict, item: str):
    if "=" not in item:
        raise ValueError(f"override must be key=value, got {item!r}")
    key, val = item.split("=", 1)
    node = cfg
    *parents, leaf = key.split(".")
    for p in parents:
        node = node.setdefault(p, {})
    node[leaf] = yaml.safe_load(val)  # parses ints/floats/bools/lists


def load_config(path, overrides=None, overlays=None) -> Config:
    """path: cell config; overlays: extra YAML files merged on top (e.g. hardware tweaks);
    overrides: "a.b=value" strings applied last."""
    cfg = _load_yaml(Path(path).resolve())
    for ov in overlays or []:
        cfg = _deep_merge(cfg, _load_yaml(Path(ov).resolve()))
    for item in overrides or []:
        _apply_override(cfg, item)
    if not cfg.get("name"):
        cfg["name"] = Path(path).stem
    return Config.wrap(cfg)


def save_config(cfg: Config, path):
    with open(path, "w") as f:
        yaml.safe_dump(cfg.to_dict(), f, sort_keys=False)
