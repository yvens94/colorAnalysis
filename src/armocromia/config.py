from pathlib import Path

import yaml


def load_config(path: str | Path, **overrides) -> dict:
    """Load a YAML config; non-None keyword overrides replace top-level or dotted keys (e.g. train.epochs)."""
    cfg = yaml.safe_load(Path(path).read_text())
    for key, value in overrides.items():
        if value is None:
            continue
        node = cfg
        *parents, leaf = key.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = value
    return cfg
