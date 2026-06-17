from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import torch


@dataclass
class DatasetConfig:
    repo_id: str
    root: Path
    image_key: str
    task: str
    robot_type: str
    base_height: float


@dataclass
class EvalConfig:
    episodes: int
    max_steps: int
    device: str
    base_height: float
    seed: int
    show_viewer: bool
    step_sleep: float
    task: str
    robot_type: str


@dataclass
class AppConfig:
    config_path: Path
    dataset: DatasetConfig
    eval: EvalConfig


@dataclass
class DatasetInfo:
    state_dim: int
    action_dim: int
    image_key: str
    image_height: int
    image_width: int


@dataclass
class NormalizationStats:
    state_mean: list[float]
    state_std: list[float]
    action_mean: list[float]
    action_std: list[float]


def resolve_path(base_dir: Path, value: str) -> Path:
    path = Path(value).expanduser()
    if path.is_absolute():
        return path
    return (base_dir / path).resolve()


def load_app_config(config_path: str | Path | None = None) -> AppConfig:
    default_path = Path(__file__).resolve().parent.parent / "config.json"
    path = Path(config_path or default_path).expanduser().resolve()
    raw = json.loads(path.read_text())
    base_dir = path.parent
    dataset_raw = raw["dataset"]
    eval_raw = raw["eval"]
    dataset = DatasetConfig(
        repo_id=dataset_raw["repo_id"],
        root=resolve_path(base_dir, dataset_raw["root"]),
        image_key=dataset_raw["image_key"],
        task=dataset_raw["task"],
        robot_type=dataset_raw["robot_type"],
        base_height=float(dataset_raw["base_height"]),
    )
    eval_cfg = EvalConfig(
        episodes=int(eval_raw["episodes"]),
        max_steps=int(eval_raw["max_steps"]),
        device=eval_raw["device"],
        base_height=float(eval_raw["base_height"]),
        seed=int(eval_raw["seed"]),
        show_viewer=bool(eval_raw["show_viewer"]),
        step_sleep=float(eval_raw["step_sleep"]),
        task=eval_raw["task"],
        robot_type=eval_raw["robot_type"],
    )
    return AppConfig(config_path=path, dataset=dataset, eval=eval_cfg)


def read_dataset_info(dataset_root: Path) -> DatasetInfo:
    info_path = dataset_root / "meta" / "info.json"
    raw = json.loads(info_path.read_text())
    features = raw["features"]
    state_shape = features["observation.state"]["shape"]
    action_shape = features["action"]["shape"]
    image_feature = next(
        (key, value) for key, value in features.items() if key.startswith("observation.images.")
    )
    image_key = image_feature[0].split(".", 2)[-1]
    image_shape = image_feature[1]["shape"]
    return DatasetInfo(
        state_dim=int(state_shape[0]),
        action_dim=int(action_shape[0]),
        image_key=image_key,
        image_height=int(image_shape[0]),
        image_width=int(image_shape[1]),
    )


def read_normalization_stats(dataset_root: Path) -> NormalizationStats:
    stats_path = dataset_root / "meta" / "stats.json"
    raw = json.loads(stats_path.read_text())

    def sanitize(values: list[float]) -> list[float]:
        return [1.0 if abs(float(value)) < 1e-6 else float(value) for value in values]

    return NormalizationStats(
        state_mean=[float(v) for v in raw["observation.state"]["mean"]],
        state_std=sanitize(raw["observation.state"]["std"]),
        action_mean=[float(v) for v in raw["action"]["mean"]],
        action_std=sanitize(raw["action"]["std"]),
    )


def parse_device(device: str) -> torch.device:
    if device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device)


def maybe_reexec_with_mjpython(show_viewer: bool, env_key: str = "MINIMAL_ACT_EVAL_REEXEC") -> None:
    if not show_viewer or sys.platform != "darwin":
        return
    if os.environ.get(env_key) == "1":
        return
    if Path(sys.executable).name == "mjpython":
        return

    mjpython_path = Path(sys.executable).with_name("mjpython")
    if not mjpython_path.exists():
        raise RuntimeError(f"`mjpython` not found next to {sys.executable}")

    env = os.environ.copy()
    env[env_key] = "1"
    os.execve(str(mjpython_path), [str(mjpython_path), *sys.argv], env)

