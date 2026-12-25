"""Configuration loading, deterministic seeding, and logging helpers."""

from __future__ import annotations

import logging
import os
import random
from pathlib import Path
from typing import Any, Dict

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "default.yaml"


def load_config(config_path: str | os.PathLike[str] | None = None) -> Dict[str, Any]:
    """Load YAML configuration and resolve relative paths against REPO_ROOT."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        cfg: Dict[str, Any] = yaml.safe_load(f)

    # Resolve path entries relative to repository root unless already absolute
    resolved_paths: Dict[str, str] = {}
    for key, val in cfg.get("paths", {}).items():
        p = Path(val)
        if not p.is_absolute():
            p = REPO_ROOT / p
        resolved_paths[key] = str(p)
    cfg["paths"] = resolved_paths
    return cfg


def set_global_seed(seed: int) -> None:
    """Set Python, NumPy, and environment random seeds for reproducibility."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)


def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """Create or retrieve a formatted console logger."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "[%(asctime)s] %(levelname)s %(name)s: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger
