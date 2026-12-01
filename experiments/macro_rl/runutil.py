"""Run bookkeeping shared by train_ppo.py and train_dqn.py (research plan, section 11.3).

results/<experiment>/<run_id>/{config.json, progress.csv, model.pt, eval.json}
"""

from __future__ import annotations

import csv
import json
import math
import platform
import subprocess
import sys
from pathlib import Path
from typing import Dict, Iterable, Optional

from .core import PF22_DIR, PROJECT_ROOT

SUMMARY_JSON = PROJECT_ROOT / "experiments" / "results" / "baseline_check" / "summary.json"
RESULTS_DIR = PROJECT_ROOT / "experiments" / "results"


PPO_N_STEPS = 128  # rollout length per environment (research plan 4.2)


def rounded_steps(steps: int, n_envs: int) -> int:
    """Total env steps used by BOTH algorithms: --steps rounded up to whole PPO rollouts,
    so PPO and DQN train on exactly the same number of steps (plan 10.1)."""
    block = n_envs * PPO_N_STEPS
    return -(-steps // block) * block


def run_id(algo: str, chip: float, hint: int, seed: int) -> str:
    return f"{algo}_c{chip:g}_h{hint}_s{seed}"


def _git(args, cwd: Path) -> Optional[str]:
    try:
        out = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def environment_info() -> Dict[str, object]:
    import numpy
    import torch

    info: Dict[str, object] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": numpy.__version__,
        "torch": torch.__version__,
        "git_commit": _git(["rev-parse", "HEAD"], PROJECT_ROOT),
        "git_dirty": bool(_git(["status", "--porcelain"], PROJECT_ROOT)),
        "pf22_commit": _git(["rev-parse", "HEAD"], PF22_DIR),
    }
    for name in ("stable_baselines3", "sb3_contrib", "gymnasium"):
        try:
            info[name] = __import__(name).__version__
        except ImportError:
            pass
    return info


def _json_safe(obj):
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    return obj


def write_json(path: Path, data: Dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(_json_safe(data), f, indent=2, ensure_ascii=False)
        f.write("\n")


def prepare_run_dir(experiment: str, rid: str, overwrite: bool) -> Path:
    out = RESULTS_DIR / experiment / rid
    if out.exists() and any(out.iterdir()) and not overwrite:
        raise FileExistsError(f"{out} is not empty; pass --overwrite to replace it")
    out.mkdir(parents=True, exist_ok=True)
    for name in ("config.json", "progress.csv", "model.pt", "eval.json"):
        (out / name).unlink(missing_ok=True)
    return out


class ProgressLog:
    """Append-only CSV whose columns are fixed by the first row."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.fields: Optional[list] = None

    def append(self, row: Dict[str, object]) -> None:
        if self.fields is None:
            self.fields = list(row)
            with open(self.path, "w", newline="", encoding="utf-8") as f:
                csv.DictWriter(f, fieldnames=self.fields).writeheader()
        missing = set(self.fields) - set(row)
        extra = set(row) - set(self.fields)
        if missing or extra:
            raise ValueError(f"progress row columns changed: missing {missing}, extra {extra}")
        with open(self.path, "a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=self.fields).writerow(row)


def mean_or_nan(values: Iterable[float]) -> float:
    vals = [float(v) for v in values]
    return sum(vals) / len(vals) if vals else float("nan")
