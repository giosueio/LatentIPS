from __future__ import annotations

import json
import os
import platform
import random
import subprocess
from datetime import datetime
from pathlib import Path
import numpy as np
import torch


def set_deterministic(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_git_sha(default: str = "unknown") -> str:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL)
            .decode("utf-8")
            .strip()
        )
    except Exception:
        return default


def build_run_metadata(seed: int, defaults_version: str = "v1") -> dict:
    return {
        "timestamp_utc": datetime.utcnow().isoformat() + "Z",
        "seed": seed,
        "defaults_version": defaults_version,
        "git_sha": get_git_sha(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "cwd": os.getcwd(),
    }


def write_json(path: str | Path, payload: dict) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
    return path

def save_checkpoint(path: str | Path, state_dict: dict) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state_dict, path)
    return path


def load_checkpoint(path: str | Path, map_location: str | None = None) -> dict:
    return torch.load(Path(path), map_location=map_location)
